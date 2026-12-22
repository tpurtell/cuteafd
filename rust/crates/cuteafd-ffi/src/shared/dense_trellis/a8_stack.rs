//! One INT8 decode launch of several whole matrices that read the same rows with the same signs (#1119): one input
//! step, one core over every matrix's own payload, one output step over every matrix's own signs. The rows of the
//! matrices lie side by side, with the bits of their single launches ([`DenseTrellisDispatch::bind_a8_decode`]).
use super::*;

/// The matrices of a stack: `input` features, the outputs of each matrix in row order, and their one code.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct A8StackKey { pub input: usize, pub widths: Vec<usize>, pub bits: usize, pub codebook: String }

impl A8StackKey {
    pub fn output(&self) -> usize { self.widths.iter().sum() }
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
fn output_pointers(count: usize) -> Vec<String> {
    ["input".to_owned()].into_iter().chain(numbered("svh", count)).chain(["output".to_owned()]).collect()
}

/// The stack's row in the package's `a8_decode_stacks`: its three program names and the input step's owner width.
fn record(family: &serde_json::Value, key: &A8StackKey) -> Result<Option<([String; 3], usize)>> {
    let Some(stacks) = family.get("a8_decode_stacks") else { return Ok(None) };
    let mut rows = stacks.as_array().ok_or(BAD)?.iter().filter(|row| row["input_features"].as_u64() == Some(key.input as u64)
        && row["output_widths"] == serde_json::json!(key.widths) && row["bits"].as_u64() == Some(key.bits as u64)
        && row["codebook"].as_str() == Some(&key.codebook));
    let Some(row) = rows.next() else { return Ok(None) };
    if rows.next().is_some() { return Err(DenseTrellisError::Invalid("duplicate stacked FITQ INT8 decode record")); }
    let name = |field: &str| row[field].as_str().filter(|name| !name.is_empty())
        .map(|name| format!("dense_trellis_k6_{name}")).ok_or(BAD);
    let owner = row["input_owner"].as_u64().and_then(|n| usize::try_from(n).ok()).ok_or(BAD)?;
    Ok(Some(([name("input_program")?, name("core_program")?, name("output_program")?], owner)))
}

/// Checks the three program records against the stack and each other; returns their row capacity and scratch.
fn validate([input, core, output]: [&ProgramSpec; 3], key: &A8StackKey, owner: usize) -> Result<(usize, usize)> {
    let (rows, n, count) = (core.capacity_rows as usize, key.output(), key.widths.len());
    if !(1..=FITQ_A8_DECODE_MAX_ROWS).contains(&rows) || !fitq_codebook(&key.codebook, key.bits) || count < 2
        || key.widths.iter().any(|w| *w == 0 || w % 128 != 0) { return Err(BAD); }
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
        || !shape(output, &output_pointers(count), None) || output.geometry["widths"] != widths
        || output.geometry["output_dtype"].as_str() != Some("bf16") || !numbers(output, &[("features", n)]) {
        return Err(BAD);
    }
    Ok((rows, scratch))
}

/// Offline admission view of a stack's programs, or `None` when the package lists none for it.
pub fn package_a8_stack(manifest: &serde_json::Value, key: &A8StackKey, rows: usize) -> Result<Option<A8StackBundle>> {
    let Some((programs, owner)) = record(&manifest["families"]["dense_trellis_k6"], key)? else { return Ok(None) };
    let entries = manifest["programs"].as_array().ok_or(DenseTrellisError::Invalid("program inventory"))?;
    let [input, core, output] = [0, 1, 2].map(|i| parse_manifest_spec(entries, &programs[i]));
    let (capacity_rows, scratch) = validate([&input?, &core?, &output?], key, owner)?;
    if rows == 0 || rows > capacity_rows { return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity")); }
    Ok(Some(A8StackBundle { programs, capacity_rows, scratch }))
}

/// One launch's device ranges. `payloads` and `svhs`: every matrix's own, in row order.
#[derive(Debug, Clone, Copy)]
pub struct A8StackBuffers<'b> {
    pub input: Buffer, pub suh: Buffer, pub payloads: &'b [Buffer], pub svhs: &'b [Buffer],
    pub scratch: Buffer, pub accumulator: Buffer, pub output: Buffer,
}

/// A stack's bound programs.
pub struct A8Stack<'a> {
    key: A8StackKey, input: Program<'a>, core: Program<'a>, output: Program<'a>,
    max_rows: usize, scratch: usize, ctas: i32,
}

impl<'a> A8Stack<'a> {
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
            output: bind(output, &output_pointers(count))?, max_rows, scratch, key,
            ctas: programs.library().sm_count()?.checked_mul(4).and_then(|v| i32::try_from(v).ok()).filter(|&v| v > 0)
                .ok_or(DenseTrellisError::Invalid("runtime SM count"))? })
    }
    pub fn key(&self) -> &A8StackKey { &self.key }
    /// The INT8 scratch every launch needs, whatever its rows.
    pub fn scratch_bytes(&self) -> usize { self.scratch }

    /// `output[rows, sum(widths)]`: the BF16 rows of every matrix, side by side. `accumulator` holds as many F32.
    pub fn launch(&self, rows: usize, b: A8StackBuffers<'_>, stream: *mut c_void) -> Result<()> {
        // The kernels skip row counts above their compiled capacity without an error.
        if rows == 0 || rows > self.max_rows { return Err(DenseTrellisError::Invalid("FITQ INT8 decode row capacity")); }
        let (k, n, count) = (self.key.input, self.key.output(), self.key.widths.len());
        if b.payloads.len() != count || b.svhs.len() != count { return Err(DenseTrellisError::Invalid("stacked matrix count")); }
        let mut items = vec![("input", b.input, rows * k * 2), ("suh", b.suh, k * 2), ("a8", b.scratch, self.scratch),
            ("accumulator", b.accumulator, rows * n * 4), ("output", b.output, rows * n * 2)];
        for ((&payload, &svh), &width) in b.payloads.iter().zip(b.svhs).zip(&self.key.widths) {
            let tiles = (k / 16) * (width / 16) * tile_bytes(self.key.bits).ok_or(BAD)?;
            items.extend([("payload", payload, tiles + width * 4), ("svh", svh, width * 2)]);
        }
        buffers("stacked INT8 decode", &items)?;
        // Only the written ranges may not overlap anything: matrices may share their signs.
        for written in 2..5 {
            for (other, item) in items.iter().enumerate() {
                if other != written { disjoint(&[items[written].1, item.1])?; }
            }
        }
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.ctas)];
        let core = b.payloads.iter().map(|p| p.ptr).chain([b.scratch.ptr, b.accumulator.ptr]).collect::<Vec<_>>();
        let output = [b.accumulator.ptr].into_iter().chain(b.svhs.iter().map(|s| s.ptr)).chain([b.output.ptr]).collect::<Vec<_>>();
        // SAFETY: extents, devices and nonaliasing checked and rows within the compiled capacity; the caller keeps
        // every buffer and the stream live until the work has drained.
        unsafe {
            self.input.launch(&[b.input.ptr, b.suh.ptr, b.scratch.ptr], &scalars, stream)?;
            self.core.launch(&core, &scalars, stream)?;
            self.output.launch(&output, &scalars, stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn key() -> A8StackKey { A8StackKey { input: 2048, widths: vec![512, 512], bits: 6, codebook: "fitq_q4k6".into() } }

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
                "stack": "s", "input_features": k, "output_widths": key.widths, "bits": key.bits, "codebook": key.codebook,
                "input_program": "in", "input_owner": owner, "core_program": "core", "output_program": "out"}]}},
            "programs": [
                entry("in", A8_DECODE_INPUT.iter().map(|p| p.to_string()).collect(),
                    json!({"scratch": fitq_a8_decode_scratch_bytes(64, k, owner).unwrap()}), int8(owner)),
                entry("core", core_pointers(count),
                    json!({"scratch": fitq_a8_decode_core_scratch_bytes(64, k, n, counters).unwrap()}), core),
                entry("out", output_pointers(count), json!({}), json!({"features": n, "widths": key.widths, "output_dtype": "bf16"}))]})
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
        assert!(package_a8_stack(&ok, &key, 65).is_err() && package_a8_stack(&ok, &key, 0).is_err());
        for other in [A8StackKey { widths: vec![512, 640], ..key.clone() }, A8StackKey { bits: 8, codebook: "fitq_plain8".into(), ..key.clone() }] {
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
        let short = Buffer { bytes: b.output.bytes - 2, ..b.output };
        let swapped = [payloads[0], svhs[1]];
        for (rows, bad) in [(0, b), (65, b), (64, A8StackBuffers { output: short, ..b }), (1, A8StackBuffers { output: b.input, ..b }),
            (1, A8StackBuffers { accumulator: b.scratch, ..b }), (1, A8StackBuffers { payloads: &payloads[..1], ..b }),
            (1, A8StackBuffers { payloads: &swapped, ..b })] {
            assert!(run(rows, bad).is_err(), "{rows}");
        }
        assert!(run(1, A8StackBuffers { svhs: &[svhs[0]; 2], ..b }).is_ok(), "matrices may share their signs");
    }
}
