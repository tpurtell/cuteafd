//! One INT8 decode launch of several whole matrices that read the same rows with the same signs (#1119): one input
//! step, one core over every matrix's own payload, one output step over every matrix's own signs. The rows of the
//! matrices lie side by side, with the bits of their single launches ([`DenseTrellisDispatch::bind_a8_decode`]).
use super::*;

/// The matrices of a stack: `input` features, the outputs of each matrix in row order, and their one code. Only
/// [`Self::new`] makes one, so every size of a launch of up to [`FITQ_A8_DECODE_MAX_ROWS`] rows fits a `usize`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct A8StackKey { input: usize, widths: Vec<usize>, bits: usize, codebook: String, output: usize, payloads: Vec<usize>, planar: bool }

impl A8StackKey {
    /// `None`: no stacked launch can serve these matrices.
    pub fn new(input: usize, widths: Vec<usize>, bits: usize, codebook: &str) -> Option<Self> {
        let whole = |n: usize| n > 0 && n % 128 == 0;
        if widths.len() < 2 || !whole(input) || !widths.iter().all(|&n| whole(n)) || !fitq_codebook(codebook, bits) { return None; }
        // Each matrix's own native tiles, then its F32 row scales.
        let tile = tile_bytes(bits)?;
        let payloads = widths.iter().map(|&n| (input / 16).checked_mul(n / 16)?.checked_mul(tile)?.checked_add(n.checked_mul(4)?))
            .collect::<Option<Vec<_>>>()?;
        let output = widths.iter().try_fold(0usize, |sum, &n| sum.checked_add(n))?;
        // F32 rows are the widest plane of either side.
        for features in [input, output] { features.checked_mul(4)?.checked_mul(FITQ_A8_DECODE_MAX_ROWS)?; }
        Some(Self { input, widths, bits, codebook: codebook.to_owned(), output, payloads, planar: false })
    }
    /// Select direct BF16 output planes instead of a row-wise concatenation.
    pub fn planar(mut self) -> Self { self.planar = true; self }
    pub fn input(&self) -> usize { self.input }
    pub fn widths(&self) -> &[usize] { &self.widths }
    pub fn bits(&self) -> usize { self.bits }
    pub fn codebook(&self) -> &str { &self.codebook }
    /// Outputs of all matrices together.
    pub fn output(&self) -> usize { self.output }
    /// Whether this key has the exact Qwen4MoE `shared_gate_up` geometry paired with
    /// [`SHARED_GATE_UP_JOINED_ACT`].
    pub fn is_shared_gate_up(&self) -> bool {
        self.input == SHARED_GATE_UP_INPUT && self.widths.as_slice() == SHARED_GATE_UP_WIDTHS
    }
}

/// A package's programs of one stack ([`package_a8_stack`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct A8StackBundle {
    /// Input step, core, output step.
    pub programs: [String; 3],
    pub capacity_rows: usize,
    /// The input step's scratch, which covers the core's.
    pub scratch: usize,
}

const BAD: DenseTrellisError = DenseTrellisError::Invalid("stacked FITQ INT8 decode record, geometry, pointers or scratch");

fn numbered(prefix: &str, count: usize) -> Vec<String> { (0..count).map(|i| format!("{prefix}_{i}")).collect() }
fn core_pointers(count: usize) -> Vec<String> {
    numbered("payload", count).into_iter().chain(["scratch", "output"].map(String::from)).collect()
}
fn output_pointers(count: usize, planar: bool) -> Vec<String> {
    let outputs = if planar { numbered("output", count) } else { vec!["output".to_owned()] };
    ["input".to_owned()].into_iter().chain(numbered("svh", count)).chain(outputs).collect()
}

/// Stack label and exact geometry of the Qwen4MoE `shared_gate_up` stack paired with
/// [`SHARED_GATE_UP_JOINED_ACT`] (`export_b12x_dense_trellis_k6_aot.py::A8_DECODE_STACKS`).
pub const SHARED_GATE_UP_STACK: &str = "shared_gate_up";
pub const SHARED_GATE_UP_INPUT: usize = 2048;
pub const SHARED_GATE_UP_WIDTHS: [usize; 2] = [512, 512];

/// Joined shared-expert activation exported beside the `shared_gate_up` stack
/// (`export_b12x_dense_trellis_k6_aot.py::QWEN4MOE_JOINED_ACT`).
pub const SHARED_GATE_UP_JOINED_ACT: &str = "dense_trellis_k6_qwen4moe_shared_act_joined";

/// Whether a stack record's label and geometry admit [`SHARED_GATE_UP_JOINED_ACT`].
/// Fails closed if a record is labeled [`SHARED_GATE_UP_STACK`] without matching
/// `([SHARED_GATE_UP_INPUT], [SHARED_GATE_UP_WIDTHS])`.
fn admits_shared_gate_up_joined_act(stack: &str, key: &A8StackKey) -> Result<bool> {
    if stack != SHARED_GATE_UP_STACK {
        return Ok(false);
    }
    if !key.is_shared_gate_up() {
        return Err(DenseTrellisError::Invalid("shared_gate_up stack geometry mismatch"));
    }
    Ok(true)
}

struct StackRecord {
    key: A8StackKey,
    programs: [String; 3],
    owner: usize,
    admits_joined_act: bool,
}

/// Parses and validates every row in `families.dense_trellis_k6.a8_decode_stacks`.
/// Returns `Ok(None)` when `a8_decode_stacks` is absent; malformed, duplicate, or mislabeled
/// records fail closed.
fn parse_records(family: &serde_json::Value) -> Result<Option<Vec<StackRecord>>> {
    let Some(stacks) = family.get("a8_decode_stacks") else { return Ok(None) };
    let rows = stacks.as_array().ok_or(BAD)?;
    let mut seen_keys = std::collections::BTreeSet::new();
    let mut parsed = Vec::with_capacity(rows.len());
    for row in rows {
        let stack = row["stack"].as_str().filter(|s| !s.is_empty()).ok_or(BAD)?;
        let input = row["input_features"].as_u64().and_then(|n| usize::try_from(n).ok()).ok_or(BAD)?;
        let widths = row["output_widths"].as_array().ok_or(BAD)?.iter()
            .map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or(BAD))
            .collect::<Result<Vec<_>>>()?;
        let bits = row["bits"].as_u64().and_then(|n| usize::try_from(n).ok()).ok_or(BAD)?;
        let codebook = row["codebook"].as_str().ok_or(BAD)?;
        let key = A8StackKey::new(input, widths, bits, codebook).ok_or(BAD)?;
        let key = match row.get("planar") {
            None | Some(serde_json::Value::Bool(false)) => key,
            Some(serde_json::Value::Bool(true)) if stack != SHARED_GATE_UP_STACK => key.planar(),
            _ => return Err(BAD),
        };
        let admits_joined_act = admits_shared_gate_up_joined_act(stack, &key)?;
        if !seen_keys.insert(key.clone()) {
            return Err(DenseTrellisError::Invalid("duplicate stacked FITQ INT8 decode record"));
        }
        let owner = row["input_owner"].as_u64().and_then(|n| usize::try_from(n).ok()).ok_or(BAD)?;
        if owner == 0 || owner % 128 != 0 {
            return Err(BAD);
        }
        let name = |field: &str| {
            row[field]
                .as_str()
                .filter(|stem| !stem.is_empty())
                .map(|stem| format!("dense_trellis_k6_{stem}"))
                .ok_or(BAD)
        };
        let programs = [name("input_program")?, name("core_program")?, name("output_program")?];
        parsed.push(StackRecord { key, programs, owner, admits_joined_act });
    }
    Ok(Some(parsed))
}

/// Every full `dense_trellis_k6_*` program name declared by `families.dense_trellis_k6.a8_decode_stacks`
/// (each stack's `input_program`, `core_program`, `output_program`, plus [`SHARED_GATE_UP_JOINED_ACT`]
/// when a `"shared_gate_up"` stack matches the exact `shared_gate_up` geometry). Absent
/// `a8_decode_stacks` yields an empty set; malformed, duplicate, or mislabeled stack records fail
/// closed.
pub fn declared_programs(family: &serde_json::Value) -> Result<std::collections::BTreeSet<String>> {
    let mut names = std::collections::BTreeSet::new();
    let Some(records) = parse_records(family)? else { return Ok(names) };
    for rec in records {
        names.extend(rec.programs);
        if rec.admits_joined_act {
            names.insert(SHARED_GATE_UP_JOINED_ACT.to_owned());
        }
    }
    Ok(names)
}

/// The stack's row in the package's `a8_decode_stacks`: its three program names and the input step's owner width.
fn record(family: &serde_json::Value, key: &A8StackKey) -> Result<Option<([String; 3], usize)>> {
    let Some(records) = parse_records(family)? else { return Ok(None) };
    Ok(records.into_iter().find(|rec| &rec.key == key).map(|rec| (rec.programs, rec.owner)))
}

/// Checks the three program records against the stack and each other; returns their row capacity and scratch.
fn validate([input, core, output]: [&ProgramSpec; 3], key: &A8StackKey, owner: usize) -> Result<(usize, usize)> {
    let (rows, n, count) = (core.capacity_rows as usize, key.output(), key.widths.len());
    if !(1..=FITQ_A8_DECODE_MAX_ROWS).contains(&rows) { return Err(BAD); }
    let counters = core.geometry["counter_owner"].as_bool().ok_or(BAD)?;
    // The core uses arrival counters only behind an input step of its own width, which resets them.
    if counters && owner != n { return Err(BAD); }
    let widths = serde_json::json!(key.widths);
    let numbers = |spec: &ProgramSpec, items: &[(&str, usize)]| items.iter()
        .all(|&(name, value)| spec.geometry[name].as_u64() == Some(value as u64));
    let shape = |spec: &ProgramSpec, pointers: &[String], scratch: Option<usize>| spec.capacity_rows as usize == rows
        && spec.scalar_kinds.as_slice() == b"ii" && spec.pointers == pointers
        && spec.scratch.get("scratch").copied() == scratch.map(|bytes| bytes as u64)
        && spec.scratch.len() == usize::from(scratch.is_some())
        && numbers(spec, &[("max_rows", rows), ("exact_row_cap", rows)]);
    let int8 = |spec: &ProgramSpec, output: usize| spec.geometry["activation_precision"].as_str() == Some("int8_k128")
        && spec.geometry["codebook"].as_str() == Some(&key.codebook)
        && numbers(spec, &[("input_features", key.input), ("output_features", output)]);
    let scratch = fitq_a8_decode_scratch_bytes(rows, key.input, owner)?;
    let core_scratch = fitq_a8_decode_core_scratch_bytes(rows, key.input, n, counters)?;
    let step = A8_DECODE_INPUT.iter().map(|p| (*p).to_owned()).collect::<Vec<_>>();
    if [input, core, output].iter().any(|spec| !rotates_in_128(&spec.geometry)) {
        return Err(DenseTrellisError::Invalid(ROTATION_REFUSED));
    }
    require_fitq_abi(&core.geometry)?;
    if !shape(input, &step, Some(scratch)) || !int8(input, owner)
        || !shape(core, &core_pointers(count), Some(core_scratch)) || !int8(core, n)
        || core.geometry["output_widths"] != widths || core.geometry["prequant_input"].as_bool() != Some(true)
        || core.geometry["input_dtype"].as_str() != Some("bf16")
        || !numbers(core, &[("abi_version", 1), ("bits", key.bits), ("sharded_side", 1), ("rotation_count", 1)])
        || output.geometry.get("planar").map_or(Some(false), serde_json::Value::as_bool) != Some(key.planar)
        || !shape(output, &output_pointers(count, key.planar), None) || output.geometry["widths"] != widths
        || output.geometry["output_dtype"].as_str() != Some("bf16") || !numbers(output, &[("features", n)]) {
        return Err(BAD);
    }
    Ok((rows, scratch))
}

fn with_live_ptr(mut pointers: Vec<String>) -> Vec<String> {
    pointers.push(crate::LIVE_ROWS_POINTER.to_owned());
    pointers
}

/// Offline admission view of a stack's programs, or `None` when the package lists none for it.
pub fn package_a8_stack(manifest: &dyn ProgramManifest, key: &A8StackKey, rows: usize) -> Result<Option<A8StackBundle>> {
    let Some((programs, owner)) = record(&manifest.document()["families"]["dense_trellis_k6"], key)? else { return Ok(None) };
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let [input, core, output] = [0, 1, 2].map(|i| parse_manifest_spec(entries, &programs[i]));
    let (capacity_rows, scratch) = validate([&input?, &core?, &output?], key, owner)?;
    if rows == 0 || rows > capacity_rows { return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity")); }
    Ok(Some(A8StackBundle { programs, capacity_rows, scratch }))
}

/// Offline admission view of a stack's `*_live` twins (`#1147`):
/// - `Ok(None)` when the package lists no exact stack, OR neither core nor output `*_live` twin
///   exists (pre-`#1147` package, or only a shared input-step twin was exported for another family).
/// - `Err(...)` on partial live exports (core or output present without all three), ABI mismatch
///   against the exact stack, or invalid `rows`.
pub fn package_a8_stack_live(manifest: &dyn ProgramManifest, key: &A8StackKey, rows: usize) -> Result<Option<A8StackBundle>> {
    let Some((programs, owner)) = record(&manifest.document()["families"]["dense_trellis_k6"], key)? else { return Ok(None) };
    let entries = manifest.programs().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let [input, core, output] = [0, 1, 2].map(|i| parse_manifest_spec(entries, &programs[i]));
    let (input, core, output) = (input?, core?, output?);
    let (capacity_rows, scratch) = validate([&input, &core, &output], key, owner)?;
    if rows == 0 || rows > capacity_rows { return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity")); }
    let live_names = programs.map(|n| crate::live_program_name(&n));
    let [in_live, core_live, out_live] = [0, 1, 2].map(|i| parse_manifest_spec_optional(entries, &live_names[i]));
    match (in_live?, core_live?, out_live?) {
        (None, None, None) | (Some(_), None, None) => Ok(None),
        (Some(in_l), Some(core_l), Some(out_l)) => {
            crate::validate_live_twin(&input, &in_l, &[])?;
            crate::validate_live_twin(&core, &core_l, &[])?;
            crate::validate_live_twin(&output, &out_l, &[])?;
            Ok(Some(A8StackBundle { programs: live_names, capacity_rows, scratch }))
        }
        _ => Err(DenseTrellisError::Invalid("partial stacked FITQ INT8 decode _live manifest")),
    }
}

/// One launch's device ranges. `payloads` and `svhs`: every matrix's own, in row order.
#[derive(Debug, Clone, Copy)]
pub struct A8StackBuffers<'b, Output = Buffer> {
    pub input: Buffer, pub suh: Buffer, pub payloads: &'b [Buffer], pub svhs: &'b [Buffer],
    pub scratch: Buffer, pub accumulator: Buffer, pub output: Output,
}

struct A8StackLive<'a> {
    input: Program<'a>,
    core: Program<'a>,
    output: Program<'a>,
}

/// A stack's bound programs (exact, plus optional `*_live` twins bound via [`Self::bind_live`]).
pub struct A8Stack<'a> {
    key: A8StackKey, input: Program<'a>, core: Program<'a>, output: Program<'a>,
    live: Option<A8StackLive<'a>>,
    max_rows: usize, scratch: usize, ctas: i32,
}

impl<'a> A8Stack<'a> {
    /// Resolve exact preload names from the same typed record used at mount.
    pub fn declared_names(family: &serde_json::Value, key: &A8StackKey) -> Result<Option<[String; 3]>> {
        Ok(record(family, key)?.map(|(programs, _)| programs))
    }

    /// Whether this deployment lists the requested geometry and layout.
    pub fn listed(programs: &Programs<'_>, key: &A8StackKey) -> Result<bool> {
        Ok(Self::declared_names(programs.family_metadata("dense_trellis_k6")?, key)?.is_some())
    }

    /// Resolve the stack's programs on the caller's current device for steps of up to `rows` rows.
    pub fn load(programs: &'a Programs<'a>, key: A8StackKey, rows: usize) -> Result<Self> {
        let (names, owner) = record(programs.family_metadata("dense_trellis_k6")?, &key)?
            .ok_or(DenseTrellisError::Invalid("stacked FITQ INT8 decode programs absent from the package"))?;
        let [input, core, output] = &names;
        let (max_rows, scratch) = validate([programs.spec(input)?, programs.spec(core)?, programs.spec(output)?], &key, owner)?;
        if rows == 0 || rows > max_rows { return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity")); }
        let bind = |name: &str, pointers: &[String]| programs.program(name, &pointers.iter().map(String::as_str).collect::<Vec<_>>());
        let count = key.widths.len();
        Ok(Self { input: programs.program(input, A8_DECODE_INPUT)?, core: bind(core, &core_pointers(count))?,
            output: bind(output, &output_pointers(count, key.planar))?, live: None, max_rows, scratch, key,
            ctas: programs.library().sm_count()?.checked_mul(4).and_then(|v| i32::try_from(v).ok()).filter(|&v| v > 0)
                .ok_or(DenseTrellisError::Invalid("runtime SM count"))? })
    }
    pub fn key(&self) -> &A8StackKey { &self.key }
    /// The rows its programs were compiled for. The places of the INT8 rows and their scales in the scratch follow it.
    pub fn max_rows(&self) -> usize { self.max_rows }
    /// The INT8 scratch every launch needs, whatever its rows.
    pub fn scratch_bytes(&self) -> usize { self.scratch }
    /// Whether all three `*_live` twins of this stack are bound (`#1147`).
    pub fn has_live(&self) -> bool { self.live.is_some() }

    /// Validate and load all three `*_live` twins (`input`, `core`, `output`) on the caller's current
    /// device for bucket widths in `buckets` (`1..=self.max_rows`). Returns one entry per missing,
    /// malformed, undersized, or unloadable required twin; failed binds stay strictly unbound.
    pub fn bind_live(&mut self, programs: &'a Programs<'a>, buckets: &[usize]) -> Vec<String> {
        let mut issues = Vec::new();
        if buckets.contains(&0) {
            issues.push(format!("{}: invalid live bucket width 0", self.core.spec().name));
            return issues;
        }
        let max_bucket = buckets.iter().copied().max();
        let in_live_name = crate::live_program_name(&self.input.spec().name);
        let core_live_name = crate::live_program_name(&self.core.spec().name);
        let out_live_name = crate::live_program_name(&self.output.spec().name);
        if self.live.is_some() {
            if let Some(max_b) = max_bucket.filter(|&b| b > self.max_rows) {
                issues.push(format!("{core_live_name} (capacity {} below required bucket {max_b})", self.max_rows));
            }
            return issues;
        }
        let probe = |name: &str, issues: &mut Vec<String>| -> Option<&'a ProgramSpec> {
            match programs.spec_optional(name) {
                Ok(Some(spec)) => Some(spec),
                Ok(None) => {
                    issues.push(name.to_owned());
                    None
                }
                Err(err) => {
                    issues.push(format!("{name} (spec error: {err:#})"));
                    None
                }
            }
        };
        let in_spec = probe(&in_live_name, &mut issues);
        let core_spec = probe(&core_live_name, &mut issues);
        let out_spec = probe(&out_live_name, &mut issues);
        let (Some(in_spec), Some(core_spec), Some(out_spec)) = (in_spec, core_spec, out_spec) else {
            return issues;
        };
        let mut valid = true;
        for (base, live, name) in [
            (self.input.spec(), in_spec, &in_live_name),
            (self.core.spec(), core_spec, &core_live_name),
            (self.output.spec(), out_spec, &out_live_name),
        ] {
            if let Err(err) = crate::validate_live_twin(base, live, &[]) {
                issues.push(format!("{name} (ABI mismatch: {err:#})"));
                valid = false;
            }
        }
        if !valid {
            return issues;
        }
        if let Some(max_b) = max_bucket.filter(|&b| b > self.max_rows) {
            issues.push(format!("{core_live_name} (capacity {} below required bucket {max_b})", self.max_rows));
            return issues;
        }
        let count = self.key.widths.len();
        let bind = |name: &str, pointers: Vec<String>| {
            let refs = pointers.iter().map(String::as_str).collect::<Vec<_>>();
            programs.program(name, &refs)
        };
        let in_prog = programs.program(&in_live_name, &with_live_pointer(A8_DECODE_INPUT));
        let core_prog = bind(&core_live_name, with_live_ptr(core_pointers(count)));
        let out_prog = bind(&out_live_name, with_live_ptr(output_pointers(count, self.key.planar)));
        match (in_prog, core_prog, out_prog) {
            (Ok(input), Ok(core), Ok(output)) => {
                self.live = Some(A8StackLive { input, core, output });
            }
            (in_r, core_r, out_r) => {
                if let Err(err) = in_r { issues.push(format!("{in_live_name} (load failed: {err:#})")); }
                if let Err(err) = core_r { issues.push(format!("{core_live_name} (load failed: {err:#})")); }
                if let Err(err) = out_r { issues.push(format!("{out_live_name} (load failed: {err:#})")); }
            }
        }
        issues
    }

    fn validate_launch_buffers(&self, rows: usize, b: A8StackBuffers<'_>) -> Result<Vec<Buffer>> {
        if self.key.planar { return Err(BAD); }
        self.validate_ranges(rows, b, &[b.output], &[self.key.output])
    }

    fn validate_ranges<T>(&self, rows: usize, b: A8StackBuffers<'_, T>, outputs: &[Buffer], widths: &[usize]) -> Result<Vec<Buffer>> {
        // The step header stores live_rows.saturating_sub(64) for stripe 2.
        // Only a full 64-row first stripe may use that counter. Exact and live
        // planar launches share this limit. Joined output is always one stripe.
        let limit = if self.key.planar { a8_decode_max_bucket(self.max_rows) } else { self.max_rows };
        if rows == 0 || rows > limit {
            return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity"));
        }
        if outputs.len() != widths.len() { return Err(BAD); }
        let (k, n, count) = (self.key.input, self.key.output, self.key.widths.len());
        if b.payloads.len() != count || b.svhs.len() != count { return Err(DenseTrellisError::Invalid("stacked matrix count")); }
        // The key's constructor checked these products at the most rows a program may have.
        let mut items = vec![("input", b.input, rows * k * 2), ("suh", b.suh, k * 2), ("a8", b.scratch, self.scratch),
            ("accumulator", b.accumulator, rows.min(self.max_rows) * n * 4)];
        for (&output, &width) in outputs.iter().zip(widths) {
            items.push(("output", output, rows * width * 2));
        }
        for (((&payload, &svh), &width), &bytes) in b.payloads.iter().zip(b.svhs).zip(&self.key.widths).zip(&self.key.payloads) {
            items.extend([("payload", payload, bytes), ("svh", svh, width * 2)]);
        }
        buffers("stacked INT8 decode", &items)?;
        // Only the written ranges may not overlap anything: matrices may share their signs.
        for written in 2..4 + outputs.len() {
            for (other, item) in items.iter().enumerate() {
                if other != written { disjoint(&[items[written].1, item.1])?; }
            }
        }
        Ok(items.into_iter().map(|(_, buf, _)| buf).collect())
    }

    /// `output[rows, sum(widths)]`: the BF16 rows of every matrix, side by side. `accumulator` holds as many F32.
    pub fn launch(&self, rows: usize, b: A8StackBuffers<'_>, stream: *mut c_void) -> Result<()> {
        self.launch_from(rows, b, InputStep::Rotate, stream)
    }

    /// Whether a launch may read the INT8 rows of a launch before it: its core counts no arrivals, which only an input
    /// step of its own resets.
    pub fn reuses_input(&self) -> bool { self.core.spec().geometry["counter_owner"].as_bool() == Some(false) }

    /// [`Self::launch`] with its input step chosen by the caller. For [`InputStep::Reuse`], the launch before it on
    /// `b.scratch` converted the same `rows` of `b.input` with the same signs, and nothing has written the scratch since.
    /// The converted rows depend on nothing else: a matrix in another code leaves the same ones. Their places depend on the
    /// compiled row capacity, which must be [`Self::max_rows`] for that launch too.
    pub fn launch_from(&self, rows: usize, b: A8StackBuffers<'_>, step: InputStep, stream: *mut c_void) -> Result<()> {
        if matches!(step, InputStep::Reuse) && !self.reuses_input() {
            return Err(DenseTrellisError::Invalid("this stacked INT8 decode core needs an input step of its own"));
        }
        self.validate_launch_buffers(rows, b)?;
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.ctas)];
        let core = b.payloads.iter().map(|p| p.ptr).chain([b.scratch.ptr, b.accumulator.ptr]).collect::<Vec<_>>();
        let output = [b.accumulator.ptr].into_iter().chain(b.svhs.iter().map(|s| s.ptr)).chain([b.output.ptr]).collect::<Vec<_>>();
        // SAFETY: extents, devices and nonaliasing checked and rows within the compiled capacity; the caller keeps
        // every buffer and the stream live until the work has drained.
        unsafe {
            if matches!(step, InputStep::Rotate) {
                self.input.launch(&[b.input.ptr, b.suh.ptr, b.scratch.ptr], &scalars, stream)?;
            }
            self.core.launch(&core, &scalars, stream)?;
            self.output.launch(&output, &scalars, stream)?;
        }
        Ok(())
    }

    /// Write separate contiguous BF16 planes, reusing the same scratch for both 64-row stripes.
    /// Validate every operand across the entire step before submitting the first stripe.
    pub fn launch_planar(
        &self,
        rows: usize,
        b: A8StackBuffers<'_, &[Buffer]>,
        header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.key.planar { return Err(BAD); }
        let ranges = self.validate_ranges(rows, b, b.output, &self.key.widths)?;
        let (input, core, output) = if let Some(h) = header {
            validate_step_header("planar INT8 decode", h, b.input.device_id, &ranges)?;
            let last_stripe = rows.div_ceil(self.max_rows).saturating_sub(1);
            h.stripe_live_rows_ptr(last_stripe)
                .map_err(|_| DenseTrellisError::Invalid("decode step header too small for planar INT8 decode"))?;
            let live = self.live.as_ref().ok_or(BAD)?;
            (&live.input, &live.core, &live.output)
        } else {
            (&self.input, &self.core, &self.output)
        };
        for first in (0..rows).step_by(self.max_rows) {
            let stripe = first / self.max_rows;
            let count = self.max_rows.min(rows - first);
            let scalars = [Scalar::I32(count as i32), Scalar::I32(self.ctas)];
            let live = header
                .map(|h| {
                    h.stripe_live_rows_ptr(stripe)
                        .map(|ptr| ptr.cast_mut().cast::<c_void>())
                })
                .transpose()
                .map_err(|_| DenseTrellisError::Invalid("decode step header too small for planar INT8 decode"))?;
            let x = b.input.ptr.wrapping_byte_add(first * self.key.input * 2);
            let ingress = [x, b.suh.ptr, b.scratch.ptr].into_iter().chain(live).collect::<Vec<_>>();
            let multiply = b.payloads.iter().map(|p| p.ptr)
                .chain([b.scratch.ptr, b.accumulator.ptr]).chain(live).collect::<Vec<_>>();
            let planes = b.output.iter().zip(&self.key.widths)
                .map(|(out, w)| out.ptr.wrapping_byte_add(first * w * 2));
            let egress = [b.accumulator.ptr].into_iter().chain(b.svhs.iter().map(|s| s.ptr))
                .chain(planes).chain(live).collect::<Vec<_>>();
            // SAFETY: full input and plane ranges, scratch, header and disjointness checked above.
            // The stream retires each stripe before reusing its counters and accumulator.
            unsafe {
                input.launch(&ingress, &scalars, stream)?;
                core.launch(&multiply, &scalars, stream)?;
                output.launch(&egress, &scalars, stream)?;
            }
        }
        Ok(())
    }

    /// Zero-waste step-header variant of [`Self::launch`] (`#1147`): `None` delegates to exact-row
    /// [`Self::launch`]; `Some(header)` requires bound `*_live` twins, validates ALL operands and
    /// 16-byte `header` disjointness before launching, and forwards `header.live_rows_ptr` to all
    /// three stacked programs (`input`, `core`, `output`).
    pub fn launch_live(
        &self,
        rows: usize,
        b: A8StackBuffers<'_>,
        step_header: Option<crate::DecodeStepHeaderDeviceRef>,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(header) = step_header else {
            return self.launch(rows, b, stream);
        };
        let live = self.live.as_ref()
            .ok_or(DenseTrellisError::Invalid("stacked FITQ INT8 decode _live twins not bound"))?;
        let all_bufs = self.validate_launch_buffers(rows, b)?;
        validate_step_header("stacked INT8 decode live", header, b.input.device_id, &all_bufs)?;
        let live_ptr = header.live_rows_ptr().cast_mut().cast();
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.ctas)];
        let core = b.payloads.iter().map(|p| p.ptr)
            .chain([b.scratch.ptr, b.accumulator.ptr, live_ptr])
            .collect::<Vec<_>>();
        let output = [b.accumulator.ptr].into_iter()
            .chain(b.svhs.iter().map(|s| s.ptr))
            .chain([b.output.ptr, live_ptr])
            .collect::<Vec<_>>();
        // SAFETY: extents, devices, nonaliasing, and 16-byte `header` checked and rows within the
        // compiled capacity; `*live_rows_ptr` stays constant across input, core, and output on `stream`.
        unsafe {
            live.input.launch(&[b.input.ptr, b.suh.ptr, b.scratch.ptr, live_ptr], &scalars, stream)?;
            live.core.launch(&core, &scalars, stream)?;
            live.output.launch(&output, &scalars, stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn key() -> A8StackKey {
        A8StackKey::new(SHARED_GATE_UP_INPUT, SHARED_GATE_UP_WIDTHS.to_vec(), 6, "fitq_q4k6").unwrap()
    }

    /// Every size of a launch is checked once, where the key is made.
    #[test]
    fn a_key_refuses_sizes_no_launch_can_have() {
        let new = |input, widths: &[usize]| A8StackKey::new(input, widths.to_vec(), 6, "fitq_q4k6");
        let key = new(2048, &[8192, 512, 512, 640]).unwrap();
        assert_eq!((key.input(), key.output()), (2048, 9856));
        assert_eq!(key.payloads, [8192, 512, 512, 640].map(|n| 128 * (n / 16) * 192 + n * 4));
        // Sizes that would wrap: the tiles of one matrix through its outputs, through the inputs, and by the bytes per tile.
        let top = 1usize << (usize::BITS - 1);
        for (input, widths) in [(2048, [top, top]), (2048, [512, top]), (top, [128, 128]), (128, [128, top >> 6])] {
            assert_eq!(new(input, &widths), None, "K{input} {widths:?}");
        }
        // At K128 a matrix takes 100 bytes per output and 64 F32 rows take 256: here only the rows of all matrices wrap.
        let part = |of: usize| usize::MAX / of & !127;
        assert!(new(128, &[part(300), 128]).is_some());
        assert_eq!(new(128, &[part(200), 128]), None);
        assert_eq!(new(128, &[part(300), part(300)]), None);
        assert_eq!(new(2048, &[512]), None, "a single matrix is no stack");
        for widths in [[0, 512], [512, 100]] { assert_eq!(new(2048, &widths), None); }
        assert!(new(0, &[512, 512]).is_none() && new(2000, &[512, 512]).is_none());
        assert!(A8StackKey::new(2048, vec![512, 512], 6, "mul1").is_none() && A8StackKey::new(2048, vec![512, 512], 8, "fitq_q4k6").is_none());
    }

    /// A package with one stack; `owner`: the width its input step is compiled for.
    fn manifest(key: &A8StackKey, owner: usize) -> Value {
        let (k, n, count) = (key.input, key.output(), key.widths.len());
        let entry = |name: &str, pointers: Vec<String>, scratch: Value, mut geometry: Value| {
            for (field, value) in [("max_rows", 64), ("exact_row_cap", 64)] { geometry[field] = json!(value); }
            json!({"name": format!("dense_trellis_k6_{name}"), "capacity_rows": 64, "geometry": geometry,
                "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": scratch})
        };
        let counters = owner == n;
        let int8 = |n: usize| json!({"input_features": k, "output_features": n, "codebook": key.codebook, "activation_precision": "int8_k128"});
        let mut core = int8(n);
        core.as_object_mut().unwrap().extend(json!({"abi_version": 1, "fitq_abi": 1, "bits": key.bits, "sharded_side": 1,
            "rotation_count": 1, "input_dtype": "bf16", "prequant_input": true, "counter_owner": counters,
            "output_widths": key.widths}).as_object().unwrap().clone());
        json!({"families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [], "a8_decode_stacks": [{
                "stack": "s", "planar": key.planar, "input_features": k, "output_widths": key.widths, "bits": key.bits, "codebook": key.codebook,
                "input_program": "in", "input_owner": owner, "core_program": "core", "output_program": "out"}]}},
            "programs": [
                entry("in", A8_DECODE_INPUT.iter().map(|p| p.to_string()).collect(),
                    json!({"scratch": fitq_a8_decode_scratch_bytes(64, k, owner).unwrap()}), int8(owner)),
                entry("core", core_pointers(count),
                    json!({"scratch": fitq_a8_decode_core_scratch_bytes(64, k, n, counters).unwrap()}), core),
                entry("out", output_pointers(count, key.planar), json!({}), json!({"features": n, "widths": key.widths, "planar": key.planar, "output_dtype": "bf16"}))]})
    }

    #[test]
    fn a_package_stack_is_opt_in_typed_and_fails_closed() {
        let key = key();
        assert_eq!(package_a8_stack(&json!({"families": {"dense_trellis_k6": {}}, "programs": []}), &key, 64).unwrap(), None);
        // Behind the shared input step of a wider matrix, and behind its own with counters.
        for owner in [8192, 1024] {
            let bundle = package_a8_stack(&manifest(&key, owner), &key, 64).unwrap().unwrap();
            assert_eq!((bundle.capacity_rows, bundle.scratch), (64, fitq_a8_decode_scratch_bytes(64, 2048, owner).unwrap()));
            assert_eq!(bundle.programs, ["in", "core", "out"].map(|n| format!("dense_trellis_k6_{n}")));
        }
        let ok = manifest(&key, 8192);
        // A record cannot opt a joined consumer into a different output ABI.
        let mut planar = ok.clone();
        let record = &mut planar["families"]["dense_trellis_k6"]["a8_decode_stacks"][0];
        record["planar"] = json!(true);
        assert_eq!(package_a8_stack(&planar, &key, 64).unwrap(), None);
        assert!(package_a8_stack(&planar, &key.clone().planar(), 64).is_err());
        planar["families"]["dense_trellis_k6"]["a8_decode_stacks"][0]["stack"] = json!(SHARED_GATE_UP_STACK);
        assert!(package_a8_stack(&planar, &key, 64).is_err());
        assert!(package_a8_stack(&ok, &key, 65).is_err() && package_a8_stack(&ok, &key, 0).is_err());
        for other in [A8StackKey::new(2048, vec![512, 640], 6, "fitq_q4k6").unwrap(), A8StackKey::new(2048, vec![512, 512], 8, "fitq_plain8").unwrap()] {
            assert_eq!(package_a8_stack(&ok, &other, 64).unwrap(), None, "another stack");
        }
        for (path, value) in [("/programs/1/geometry/counter_owner", json!(true)), ("/programs/1/geometry/output_widths", json!([640, 384])),
            ("/programs/1/geometry/fitq_abi", json!(2)), ("/programs/1/geometry/bits", json!(8)), ("/programs/1/capacity_rows", json!(32)),
            ("/programs/1/geometry/prequant_input", json!(false)), ("/programs/1/pointers/1/name", json!("payload_0")),
            ("/programs/1/scratch_bytes_at_capacity/scratch", json!(256)), ("/programs/1/geometry/rotation", json!(4096)),
            ("/programs/0/geometry/output_features", json!(4096)), ("/programs/0/geometry/codebook", json!("fitq_t4")),
            ("/programs/0/scratch_bytes_at_capacity/scratch", json!(256)), ("/programs/2/geometry/widths", json!([1024])),
            ("/programs/2/geometry/output_dtype", json!("f32")), ("/programs/2/geometry/features", json!(512)),
            ("/programs/2/pointers/0/name", json!("x")), ("/programs/2/name", json!("gone")),
            ("/families/dense_trellis_k6/a8_decode_stacks/0/input_owner", json!(4096)),
            ("/families/dense_trellis_k6/a8_decode_stacks/0/core_program", json!(""))] {
            let mut bad = ok.clone();
            if path.ends_with("/rotation") { bad["programs"][1]["geometry"]["rotation"] = value; }
            else { *bad.pointer_mut(path).unwrap() = value; }
            assert!(package_a8_stack(&bad, &key, 64).is_err(), "{path}");
        }
        let mut twice = ok.clone();
        let row = twice["families"]["dense_trellis_k6"]["a8_decode_stacks"][0].clone();
        twice["families"]["dense_trellis_k6"]["a8_decode_stacks"].as_array_mut().unwrap().push(row);
        assert!(package_a8_stack(&twice, &key, 64).is_err());
    }

    /// Input step, core and output step in this order, every matrix through its own payload and signs.
    #[test]
    fn a_stack_launches_three_programs_and_checks_its_buffers() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.accept_program_launches(&library).unwrap();
        let key = key();
        let value = manifest(&key, 8192);
        fixture.register_programs(&library, value["programs"].as_array().unwrap()).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(value).unwrap();
        let stack = A8Stack::load(&programs, key.clone(), 64).unwrap();
        assert!(A8Stack::load(&programs, key.clone(), 65).is_err());
        assert_eq!(stack.scratch_bytes(), fitq_a8_decode_scratch_bytes(64, 2048, 8192).unwrap());
        assert_eq!((stack.max_rows(), A8Stack::load(&programs, key.clone(), 16).unwrap().max_rows()), (64, 64), "the compiled rows, not the plan's");
        let mut base = 0x1000_0000usize;
        let mut buf = |bytes: usize| {
            let b = Buffer { ptr: std::ptr::without_provenance_mut(base), bytes, device_id: 0, flags: 0 };
            base += (bytes + 0xfff) & !0xfff;
            b
        };
        let payload = 128 * 32 * 192 + 512 * 4;
        let (payloads, svhs) = ([buf(payload), buf(payload)], [buf(1024), buf(1024)]);
        let b = A8StackBuffers { input: buf(64 * 4096), suh: buf(4096), payloads: &payloads, svhs: &svhs,
            scratch: buf(stack.scratch_bytes()), accumulator: buf(64 * 1024 * 4), output: buf(64 * 1024 * 2) };
        let run = |rows, b| {
            fixture.record_program_launches(&library).unwrap();
            stack.launch(rows, b, std::ptr::null_mut()).map(|()| fixture.program_launches(&library).unwrap())
        };
        for rows in [1usize, 16, 64] {
            let launches = run(rows, b).unwrap();
            let want = [vec![b.input, b.suh, b.scratch], vec![payloads[0], payloads[1], b.scratch, b.accumulator],
                vec![b.accumulator, svhs[0], svhs[1], b.output]];
            assert_eq!(launches.len(), 3);
            for (launch, want) in launches.iter().zip(want) {
                assert_eq!(launch.ptrs[..want.len()], want.iter().map(|b| b.ptr as usize).collect::<Vec<_>>());
                assert_eq!(launch.scalars[0], rows as u64);
            }
        }
        // Behind another launch on the same rows the input step falls away; a core with counters needs its own.
        assert!(stack.reuses_input());
        fixture.record_program_launches(&library).unwrap();
        stack.launch_from(64, b, InputStep::Reuse, std::ptr::null_mut()).unwrap();
        let reused = fixture.program_launches(&library).unwrap();
        assert_eq!(reused.iter().map(|launch| launch.index).collect::<Vec<_>>(), run(64, b).unwrap()[1..].iter().map(|launch| launch.index).collect::<Vec<_>>());
        let short = Buffer { bytes: b.output.bytes - 2, ..b.output };
        let swapped = [payloads[0], svhs[1]];
        for (rows, bad) in [(0, b), (65, b), (64, A8StackBuffers { output: short, ..b }), (1, A8StackBuffers { output: b.input, ..b }),
            (1, A8StackBuffers { accumulator: b.scratch, ..b }), (1, A8StackBuffers { payloads: &payloads[..1], ..b }),
            (1, A8StackBuffers { payloads: &swapped, ..b })] {
            assert!(run(rows, bad).is_err(), "{rows}");
        }
        assert!(run(1, A8StackBuffers { svhs: &[svhs[0]; 2], ..b }).is_ok(), "matrices may share their signs");
        let other = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = other.load().unwrap();
        let value = manifest(&key, 1024);
        other.register_programs(&library, value["programs"].as_array().unwrap()).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(value).unwrap();
        let counting = A8Stack::load(&programs, key, 64).unwrap();
        assert!(!counting.reuses_input());
        let error = counting.launch_from(1, b, InputStep::Reuse, std::ptr::null_mut()).unwrap_err();
        assert!(error.to_string().contains("input step of its own"), "{error}");
    }

    #[test]
    fn declared_programs_lists_stacks_joined_act_and_fails_closed_on_malformed() {
        use std::collections::BTreeSet;
        assert!(declared_programs(&json!({})).unwrap().is_empty());
        assert!(declared_programs(&Value::Null).unwrap().is_empty());
        assert!(declared_programs(&json!({"a8_decode_stacks": []})).unwrap().is_empty());

        let qkv = json!({
            "stack": "qkv_index",
            "input_features": 2048,
            "output_widths": [8192, 512, 512, 640],
            "bits": 6,
            "codebook": "fitq_q4k6",
            "input_program": "trellis_input_qwen4moe_qkv_index_fitq_q4k6_a8_decode",
            "input_owner": 9856,
            "core_program": "trellis_qwen4moe_qkv_index_fitq_q4k6_a8_decode",
            "output_program": "trellis_output_qwen4moe_qkv_index",
        });
        let only_qkv = declared_programs(&json!({"a8_decode_stacks": [qkv]})).unwrap();
        assert_eq!(only_qkv, BTreeSet::from([
            "dense_trellis_k6_trellis_input_qwen4moe_qkv_index_fitq_q4k6_a8_decode".to_owned(),
            "dense_trellis_k6_trellis_qwen4moe_qkv_index_fitq_q4k6_a8_decode".to_owned(),
            "dense_trellis_k6_trellis_output_qwen4moe_qkv_index".to_owned(),
        ]));
        assert!(!only_qkv.contains(SHARED_GATE_UP_JOINED_ACT));

        let shared = json!({
            "stack": "shared_gate_up",
            "input_features": 2048,
            "output_widths": [512, 512],
            "bits": 6,
            "codebook": "fitq_q4k6",
            "input_program": "trellis_input_k2048_fitq_q4k6_a8_decode",
            "input_owner": 8192,
            "core_program": "trellis_qwen4moe_shared_gate_up_fitq_q4k6_a8_decode",
            "output_program": "trellis_output_qwen4moe_shared_gate_up",
        });
        let both = declared_programs(&json!({"a8_decode_stacks": [shared, qkv]})).unwrap();
        assert!(both.contains(SHARED_GATE_UP_JOINED_ACT));
        assert!(both.contains("dense_trellis_k6_trellis_qwen4moe_shared_gate_up_fitq_q4k6_a8_decode"));
        assert!(both.contains("dense_trellis_k6_trellis_output_qwen4moe_shared_gate_up"));

        for bad in [
            json!({"a8_decode_stacks": null}),
            json!({"a8_decode_stacks": {}}),
            json!({"a8_decode_stacks": "bad"}),
            json!({"a8_decode_stacks": [shared, shared]}),
        ] {
            assert!(declared_programs(&bad).is_err(), "{bad}");
        }
        for (field, bad_val) in [
            ("stack", json!("")),
            ("input_program", json!("")),
            ("core_program", json!("")),
            ("output_program", json!("")),
            ("input_owner", json!(0)),
            ("input_owner", json!(100)),
            ("codebook", json!("mul1")),
            ("output_widths", json!([512])),
        ] {
            let mut row = shared.clone();
            row[field] = bad_val;
            assert!(declared_programs(&json!({"a8_decode_stacks": [row]})).is_err(), "{field}");
        }
    }

    #[test]
    fn mislabeled_shared_gate_up_stack_fails_closed() {
        let qkv_key = A8StackKey::new(2048, vec![8192, 512, 512, 640], 6, "fitq_q4k6").unwrap();
        assert!(!qkv_key.is_shared_gate_up());
        assert!(key().is_shared_gate_up());

        // A qkv_index record relabeled "shared_gate_up" must fail closed rather than admitting SHARED_GATE_UP_JOINED_ACT.
        let relabeled_qkv = json!({
            "stack": SHARED_GATE_UP_STACK,
            "input_features": 2048,
            "output_widths": [8192, 512, 512, 640],
            "bits": 6,
            "codebook": "fitq_q4k6",
            "input_program": "trellis_input_qwen4moe_qkv_index_fitq_q4k6_a8_decode",
            "input_owner": 9856,
            "core_program": "trellis_qwen4moe_qkv_index_fitq_q4k6_a8_decode",
            "output_program": "trellis_output_qwen4moe_qkv_index",
        });
        let err = declared_programs(&json!({"a8_decode_stacks": [relabeled_qkv]})).unwrap_err();
        assert!(err.to_string().contains("shared_gate_up stack geometry mismatch"), "{err}");

        // Runtime lookup via package_a8_stack also rejects a mislabeled "shared_gate_up" record.
        let mut mislabeled_pkg = manifest(&qkv_key, 9856);
        mislabeled_pkg["families"]["dense_trellis_k6"]["a8_decode_stacks"][0]["stack"] =
            json!(SHARED_GATE_UP_STACK);
        let err = package_a8_stack(&mislabeled_pkg, &qkv_key, 64).unwrap_err();
        assert!(err.to_string().contains("shared_gate_up stack geometry mismatch"), "{err}");

        // Other geometry mismatches claiming "shared_gate_up" (wrong input_features or output_widths) fail closed.
        for (input, widths) in [
            (4096usize, vec![512usize, 512]),
            (SHARED_GATE_UP_INPUT, vec![512, 640]),
            (SHARED_GATE_UP_INPUT, vec![512, 512, 512]),
            (SHARED_GATE_UP_INPUT, vec![1024, 1024]),
        ] {
            let row = json!({
                "stack": SHARED_GATE_UP_STACK,
                "input_features": input,
                "output_widths": widths,
                "bits": 6,
                "codebook": "fitq_q4k6",
                "input_program": "in_prog",
                "input_owner": 8192,
                "core_program": "core_prog",
                "output_program": "out_prog",
            });
            let err = declared_programs(&json!({"a8_decode_stacks": [row]})).unwrap_err();
            assert!(
                err.to_string().contains("shared_gate_up stack geometry mismatch"),
                "K={input} widths={widths:?}: {err}"
            );
        }

        // Exact shared_gate_up geometry under another label does not admit SHARED_GATE_UP_JOINED_ACT.
        let other_label = json!({
            "stack": "other_stack",
            "input_features": SHARED_GATE_UP_INPUT,
            "output_widths": SHARED_GATE_UP_WIDTHS,
            "bits": 6,
            "codebook": "fitq_q4k6",
            "input_program": "in_prog",
            "input_owner": 8192,
            "core_program": "core_prog",
            "output_program": "out_prog",
        });
        let names = declared_programs(&json!({"a8_decode_stacks": [other_label]})).unwrap();
        assert!(!names.contains(SHARED_GATE_UP_JOINED_ACT));
    }

    #[test]
    fn runtime_package_a8_stack_rejects_missing_non_string_or_empty_stack_label() {
        let key = key();
        let ok = manifest(&key, 8192);
        assert!(package_a8_stack(&ok, &key, 64).unwrap().is_some());
        assert!(!declared_programs(&ok["families"]["dense_trellis_k6"]).unwrap().is_empty());

        // Missing `stack` field.
        let mut missing = ok.clone();
        missing["families"]["dense_trellis_k6"]["a8_decode_stacks"][0]
            .as_object_mut()
            .unwrap()
            .remove("stack");
        assert!(
            package_a8_stack(&missing, &key, 64).is_err(),
            "missing stack label must fail closed in package_a8_stack"
        );
        assert!(
            declared_programs(&missing["families"]["dense_trellis_k6"]).is_err(),
            "missing stack label must fail closed in declared_programs"
        );

        // Non-string (null, integer, bool, array, object) and empty `""` `stack` labels.
        for bad_label in [json!(null), json!(42), json!(true), json!(["s"]), json!({}), json!("")] {
            let mut bad = ok.clone();
            bad["families"]["dense_trellis_k6"]["a8_decode_stacks"][0]["stack"] = bad_label.clone();
            assert!(
                package_a8_stack(&bad, &key, 64).is_err(),
                "stack={bad_label} must fail closed in package_a8_stack"
            );
            assert!(
                declared_programs(&bad["families"]["dense_trellis_k6"]).is_err(),
                "stack={bad_label} must fail closed in declared_programs"
            );
        }
    }

    #[test]
    fn a_stack_live_validates_binds_launches_and_fails_closed() {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.accept_program_launches(&library).unwrap();
        let make_live = |spec: &Value| {
            let mut live = spec.clone();
            live["name"] = json!(crate::live_program_name(spec["name"].as_str().unwrap()));
            live["pointers"].as_array_mut().unwrap().push(json!({"name": crate::LIVE_ROWS_POINTER}));
            live["geometry"]["live_rows"] = json!(true);
            live
        };

        for (k_stack, owner) in [
            (A8StackKey::new(2048, vec![512, 512], 6, "fitq_q4k6").unwrap(), 8192usize),
            (A8StackKey::new(2048, vec![8192, 512, 512, 640], 6, "fitq_q4k6").unwrap(), 9856usize),
            (A8StackKey::new(2048, vec![2048, 128, 128, 2048], 6, "fitq_q4k6").unwrap().planar(), 4352),
        ] {
            let exact_m = manifest(&k_stack, owner);
            // Absent all 3 live twins -> Ok(None).
            assert_eq!(package_a8_stack_live(&exact_m, &k_stack, 64).unwrap(), None);

            let mut full_m = exact_m.clone();
            let live_progs: Vec<Value> = exact_m["programs"].as_array().unwrap().iter().map(make_live).collect();
            full_m["programs"].as_array_mut().unwrap().extend(live_progs);
            let bundle = package_a8_stack_live(&full_m, &k_stack, 64).unwrap().unwrap();
            assert_eq!(bundle.programs, ["in_live", "core_live", "out_live"].map(|n| format!("dense_trellis_k6_{n}")));
            assert_eq!((bundle.capacity_rows, bundle.scratch), (64, fitq_a8_decode_scratch_bytes(64, 2048, owner).unwrap()));
            assert!(package_a8_stack_live(&full_m, &k_stack, 0).is_err());
            assert!(package_a8_stack_live(&full_m, &k_stack, 65).is_err());

            // Shared input-step twin alone (no stack core/output twins) -> Ok(None).
            let mut input_only = exact_m.clone();
            input_only["programs"].as_array_mut().unwrap().push(make_live(&exact_m["programs"][0]));
            assert_eq!(package_a8_stack_live(&input_only, &k_stack, 64).unwrap(), None);

            // Partial live exports (drop any 1 of 3) fail closed.
            for drop_idx in 3..6 {
                let mut partial = full_m.clone();
                partial["programs"].as_array_mut().unwrap().remove(drop_idx);
                assert!(package_a8_stack_live(&partial, &k_stack, 64).is_err());
            }
            // Malformed live twin (missing live_rows_ptr / flag / wrong scratch) fails closed.
            for (idx, edit) in [
                (3, Box::new(|e: &mut Value| { e["geometry"]["live_rows"] = json!(false); }) as Box<dyn Fn(&mut Value)>),
                (4, Box::new(|e: &mut Value| { e["pointers"].as_array_mut().unwrap().pop(); })),
                (5, Box::new(|e: &mut Value| { e["capacity_rows"] = json!(32); })),
            ] {
                let mut bad = full_m.clone();
                edit(&mut bad["programs"][idx]);
                assert!(package_a8_stack_live(&bad, &k_stack, 64).is_err());
            }

            // Runtime: without live twins -> bind_live reports missing, launch_live fails closed.
            fixture.register_programs(&library, exact_m["programs"].as_array().unwrap()).unwrap();
            let exact_programs = library.programs().unwrap().with_manifest_value(exact_m.clone()).unwrap();
            let mut stack_exact = A8Stack::load(&exact_programs, k_stack.clone(), 64).unwrap();
            let missing = stack_exact.bind_live(&exact_programs, &[1, 64]);
            assert_eq!(missing.len(), 3, "{missing:?}");
            assert!(!stack_exact.has_live());

            // Runtime: with live twins -> bind_live succeeds and launch_live forwards live_rows_ptr.
            fixture.register_programs(&library, full_m["programs"].as_array().unwrap()).unwrap();
            let full_programs = library.programs().unwrap().with_manifest_value(full_m.clone()).unwrap();
            let mut stack = A8Stack::load(&full_programs, k_stack.clone(), 64).unwrap();
            assert!(!stack.bind_live(&full_programs, &[0, 64]).is_empty());
            assert!(!stack.bind_live(&full_programs, &[1, 65]).is_empty());
            assert!(!stack.has_live());
            assert!(stack.bind_live(&full_programs, &[1, 4, 8, 16, 32, 48, 64]).is_empty());
            assert!(stack.has_live());

            let mut base = 0x4000_0000usize;
            let mut buf = |bytes: usize| {
                let b = Buffer { ptr: std::ptr::without_provenance_mut(base), bytes, device_id: 0, flags: 0 };
                base += (bytes + 0xfff) & !0xfff;
                b
            };
            let payloads: Vec<_> = k_stack.payloads.iter().map(|&bytes| buf(bytes)).collect();
            let svhs: Vec<_> = k_stack.widths.iter().map(|&w| buf(w * 2)).collect();
            let b = A8StackBuffers {
                input: buf(64 * k_stack.input * 2),
                suh: buf(k_stack.input * 2),
                payloads: &payloads,
                svhs: &svhs,
                scratch: buf(stack.scratch_bytes()),
                accumulator: buf(64 * k_stack.output * 4),
                output: buf(64 * k_stack.output * 2),
            };
            let hdr_buf = buf(16);
            let header = crate::DecodeStepHeaderDeviceRef::from_buffer(hdr_buf).unwrap();

            if k_stack.planar {
                let outputs: Vec<_> = k_stack.widths.iter().map(|w| buf(128 * w * 2)).collect();
                let planes = A8StackBuffers {
                    input: buf(128 * k_stack.input * 2), output: outputs.as_slice(), suh: b.suh,
                    payloads: b.payloads, svhs: b.svhs, scratch: b.scratch, accumulator: b.accumulator,
                };
                let mut partial = crate::DecodeStepHeader::new(71, 96, false).unwrap();
                assert_eq!(partial.stripe2_live_rows, 7);
                let partial_ref = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer {
                    ptr: std::ptr::from_mut(&mut partial).cast(), ..hdr_buf
                }).unwrap();
                for rows in [1, 64, 65, 96, 128] {
                    let hdr = if rows == 96 { partial_ref } else { header };
                    for step in [None, Some(hdr)] {
                        fixture.record_program_launches(&library).unwrap();
                        stack.launch_planar(rows, planes, step, std::ptr::null_mut()).unwrap();
                        let launches = fixture.program_launches(&library).unwrap();
                        assert_eq!(launches.len(), 3 * rows.div_ceil(64));
                        for (stripe, group) in launches.chunks_exact(3).enumerate() {
                            let first = stripe * 64;
                            assert_eq!(group[0].ptrs[0], planes.input.ptr as usize + first * k_stack.input * 2);
                            for (i, (out, width)) in outputs.iter().zip(&k_stack.widths).enumerate() {
                                assert_eq!(group[2].ptrs[5 + i], out.ptr as usize + first * width * 2);
                            }
                            for launch in group {
                                assert_eq!(launch.scalars[0], (rows - first).min(64) as u64);
                                if let Some(h) = step {
                                    let count = if stripe == 0 { h.live_rows_ptr() } else { h.stripe2_live_rows_ptr() };
                                    assert_eq!(*launch.ptrs.last().unwrap(), count as usize);
                                }
                            }
                        }
                    }
                }
                fixture.record_program_launches(&library).unwrap();
                assert!(stack.launch(64, b, std::ptr::null_mut()).is_err());
                for (capacity, rows) in [(64, 0), (64, 513), (32, 33), (32, 64)] {
                    stack.max_rows = capacity;
                    for step in [None, Some(header)] {
                        assert!(matches!(stack.launch_planar(rows, planes, step, std::ptr::null_mut()),
                            Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity"))));
                    }
                }
                // 16-byte header must fail closed on stripe 3 (> 128 rows).
                stack.max_rows = 64;
                assert!(stack.launch_planar(129, planes, Some(header), std::ptr::null_mut()).is_err());
                stack.max_rows = 64;
                let mut bad = outputs.clone();
                bad[1] = bad[0];
                for invalid in [bad.as_slice(), &outputs[..3]] {
                    let invalid = A8StackBuffers { output: invalid, ..planes };
                    assert!(stack.launch_planar(96, invalid, Some(header), std::ptr::null_mut()).is_err());
                }
                assert!(fixture.program_launches(&library).unwrap().is_empty());
                continue;
            }

            // Unbound stack_exact fails closed with zero launches.
            fixture.record_program_launches(&library).unwrap();
            assert!(stack_exact.launch_live(16, b, Some(header), std::ptr::null_mut()).is_err());
            assert!(fixture.program_launches(&library).unwrap().is_empty());

            let live_ptr = header.live_rows_ptr() as usize;
            let want_ptrs = [
                vec![b.input.ptr as usize, b.suh.ptr as usize, b.scratch.ptr as usize, live_ptr],
                payloads.iter().map(|p| p.ptr as usize)
                    .chain([b.scratch.ptr as usize, b.accumulator.ptr as usize, live_ptr])
                    .collect::<Vec<_>>(),
                [b.accumulator.ptr as usize].into_iter()
                    .chain(svhs.iter().map(|s| s.ptr as usize))
                    .chain([b.output.ptr as usize, live_ptr])
                    .collect::<Vec<_>>(),
            ];
            for rows in [1usize, 16, 64] {
                fixture.record_program_launches(&library).unwrap();
                stack.launch_live(rows, b, Some(header), std::ptr::null_mut()).unwrap();
                let launches = fixture.program_launches(&library).unwrap();
                assert_eq!(launches.len(), 3);
                for (launch, want) in launches.iter().zip(&want_ptrs) {
                    assert_eq!(launch.scalars[0], rows as u64);
                    assert_eq!(launch.ptrs, *want);
                }
            }

            // Header overlap and wrong device fail closed with zero launches.
            let overlap = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer {
                ptr: b.output.ptr, bytes: 16, device_id: 0, flags: 0,
            }).unwrap();
            let wrong_dev = crate::DecodeStepHeaderDeviceRef::from_buffer(Buffer {
                device_id: 1, ..hdr_buf
            }).unwrap();
            fixture.record_program_launches(&library).unwrap();
            assert!(stack.launch_live(16, b, Some(overlap), std::ptr::null_mut()).is_err());
            assert!(stack.launch_live(16, b, Some(wrong_dev), std::ptr::null_mut()).is_err());
            assert!(stack.launch_live(65, b, Some(header), std::ptr::null_mut()).is_err());
            assert!(fixture.program_launches(&library).unwrap().is_empty());
        }
    }
}
