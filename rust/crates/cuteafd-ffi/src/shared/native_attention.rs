//! Native attention projections over row-major E4M3 weights and exact F32 block-128 scales.
//!
//! BF16 activations stay BF16 at every row count: canonical GEMV through 64 rows (128 in the
//! `m128` decode stage), W8A16 TMA above, never W8A8. Changing prefill to W8A8 changes the admitted
//! HQA arithmetic. F32 output preserves unrotated TP2 partial accumulators.
use crate::{CuteafdDeviceBuffer, draft_projection::{ProjectionOutput, ProjectionSchedule},
    programs::{Program, ProgramSpec, Programs, Scalar}};
use std::{collections::BTreeMap, ffi::c_void};
use anyhow::Context;

#[derive(Debug, thiserror::Error)]
pub enum NativeProjectionError {
    #[error("invalid native FP8 projection: {0}")]
    Invalid(String),
    #[error(transparent)]
    Output(#[from] crate::draft_projection::ProjectionError),
    #[error("native FP8 projection: {0}")]
    Program(#[from] anyhow::Error),
    #[error("native FP8 projection extent overflow: {0}")]
    Extent(#[from] std::num::TryFromIntError),
}

type Result<T> = std::result::Result<T, NativeProjectionError>;

fn require(condition: bool, reason: impl Into<String>) -> Result<()> {
    if condition { Ok(()) } else { Err(NativeProjectionError::Invalid(reason.into())) }
}

pub struct Fp8Projections<'a> {
    programs: BTreeMap<(usize, usize), Program<'a>>,
    /// Zero-waste `{name}_live` twins (#309), present only when the package exports them.
    live: BTreeMap<(usize, usize), Program<'a>>,
    output: ProjectionOutput,
    schedule: ProjectionSchedule,
}

const POINTERS: [&str; 5] = ["x", "weight", "scales", "out", "scratch"];
const LIVE_POINTERS: [&str; 6] = ["x", "weight", "scales", "out", "scratch", crate::LIVE_ROWS_POINTER];

#[cfg(test)]
fn name(k: usize, n: usize, capacity: usize, output: ProjectionOutput) -> String {
    name_scheduled(k, n, capacity, output, ProjectionSchedule::RowTiled)
}

/// Names coexist with legacy live-row tiled variants for other families.
pub fn name_scheduled(k: usize, n: usize, capacity: usize, output: ProjectionOutput,
    schedule: ProjectionSchedule) -> String {
    let suffix = if output == ProjectionOutput::F32 { "_f32" } else { "" };
    let schedule = if schedule == ProjectionSchedule::Static { "_static" } else { "" };
    format!("native_attention_n{n}_k{k}_m{capacity}{suffix}{schedule}")
}

fn capacity(rows: usize) -> Result<usize> {
    require((1..=4096).contains(&rows), "native FP8 projection capacity must be 1..4096")?;
    Ok(if rows <= 64 { 64 } else { 4096 })
}

/// Static-schedule decode capacity stage: `<= 64` stays on `m64_static`,
/// `65..=128` selects `m128_static` (Ergo wide decode vocabulary head).
pub fn static_decode_capacity(rows: usize) -> Result<usize> {
    require((1..=128).contains(&rows), "static decode native FP8 projection capacity must be 1..128")?;
    Ok(if rows <= 64 { 64 } else { 128 })
}

fn validate_at_capacity(spec: &ProgramSpec, k: usize, n: usize, capacity: usize,
    output: ProjectionOutput, schedule: ProjectionSchedule) -> Result<()> {
    let g = &spec.geometry;
    let static_route = schedule == ProjectionSchedule::Static;
    let route = if static_route {
        g["reduction"] == "canonical_fp8_static_w8a16"
        && g["exact_row_cap"].as_u64().is_some_and(|cap| cap >= capacity as u64)
        && g["decode_route_thresholds"].as_array().is_some_and(|edges| edges.is_empty())
        && spec.scratch.get("scratch") == Some(&256)
    } else if capacity == 128 {
        g["reduction"] == "canonical_fp8_gemv128_w8a16" && g["decode_rows"] == 128
    } else {
        g["reduction"] == "canonical_fp8_gemv64_w8a16" && g["decode_rows"] == 64
    };
    require(spec.capacity_rows as usize == capacity && spec.name == name_scheduled(k, n, capacity, output, schedule)
        && k > 0 && n > 0 && k % 128 == 0 && n % 64 == 0
        && spec.pointers.iter().map(String::as_str).eq(["x", "weight", "scales", "out", "scratch"])
        && spec.scalar_kinds == b"i"
        && spec.scratch.len() == 1 && spec.scratch.get("scratch").is_some_and(|&b| b >= 256)
        && g["input_features"].as_u64() == Some(k as u64)
        && g["output_features"].as_u64() == Some(n as u64)
        && g["output_dtype"].as_str() == Some(output.torch_dtype())
        && g["scale_block"] == 128 && route
        && g["max_rows"].as_u64() == Some(capacity as u64)
        && g["storage"] == "row_major_e4m3",
        format!("{}: expected native block-128 FP8 ABI with {schedule:?} W8A16 route", spec.name))?;
    Ok(())
}

/// Row-capacity stage for wide decode callers opting into canonical 128-row GEMV (`m64` or `m128`).
pub fn decode_capacity(rows: usize) -> Result<usize> {
    require((1..=128).contains(&rows), "native FP8 decode projection capacity must be 1..128")?;
    Ok(if rows <= 64 { 64 } else { 128 })
}

/// Validate a decode native FP8 projection using the canonical GEMV stage (`m64` for <= 64,
/// `m128` for 65..=128) so decode/verify never crosses the row-65 GEMV->TMA boundary.
pub fn validate_decode_spec(spec: &ProgramSpec, k: usize, n: usize, rows: usize,
    output: ProjectionOutput) -> Result<()> {
    let stage = decode_capacity(rows)?;
    validate_at_capacity(spec, k, n, stage, output, ProjectionSchedule::RowTiled)
}

/// Validate the cached typed entry using the same capacity selection as runtime loading.
pub fn validate_spec(spec: &ProgramSpec, k: usize, n: usize, rows: usize,
    output: ProjectionOutput) -> Result<()> {
    validate_spec_scheduled(spec, k, n, rows, output, ProjectionSchedule::RowTiled)
}

pub fn validate_spec_scheduled(spec: &ProgramSpec, k: usize, n: usize, rows: usize,
    output: ProjectionOutput, schedule: ProjectionSchedule) -> Result<()> {
    let expected = capacity(rows)?;
    require(spec.capacity_rows as usize == expected,
        "native FP8 projection does not match the requested row-capacity stage")?;
    validate_at_capacity(spec, k, n, expected, output, schedule)
}

/// Validate a static-schedule decode projection (`m64_static` for `<= 64`, `m128_static` for `65..=128`).
pub fn validate_static_decode_spec(spec: &ProgramSpec, k: usize, n: usize, rows: usize,
    output: ProjectionOutput) -> Result<()> {
    let expected = static_decode_capacity(rows)?;
    require(spec.capacity_rows as usize == expected,
        "static decode native FP8 projection does not match the requested row-capacity stage")?;
    validate_at_capacity(spec, k, n, expected, output, ProjectionSchedule::Static)
}

impl<'a> Fp8Projections<'a> {
    /// Resolve all programs and scratch metadata before capture/allocation.
    /// Shapes use the existing projection convention (K,N).
    pub fn load(programs: &'a Programs<'a>, shapes: &[(usize, usize)], max_rows: usize,
        output: ProjectionOutput) -> Result<Self> {
        Self::load_scheduled(programs, shapes, max_rows, output, ProjectionSchedule::RowTiled)
    }

    /// Resolve only exact-row base programs without probing, validating, or loading optional
    /// `*_live` twins. Call [`Self::bind_live`] during bucket admission when live graphs activate.
    pub fn load_base_only(programs: &'a Programs<'a>, shapes: &[(usize, usize)], max_rows: usize,
        output: ProjectionOutput) -> Result<Self> {
        Self::load_scheduled_base_only(programs, shapes, max_rows, output, ProjectionSchedule::RowTiled)
    }

    /// Resolve base decode programs using the canonical GEMV stage (`m64` for <= 64 rows,
    /// `m128` for 65..=128 rows) without probing optional `*_live` twins.
    pub fn load_decode_base_only(programs: &'a Programs<'a>, shapes: &[(usize, usize)], max_rows: usize,
        output: ProjectionOutput) -> Result<Self> {
        let stage = decode_capacity(max_rows)?;
        let schedule = ProjectionSchedule::RowTiled;
        for &(k, n) in shapes {
            validate_decode_spec(programs.spec(&name_scheduled(k, n, stage, output, schedule))?, k, n, max_rows, output)?;
        }
        let mut loaded = BTreeMap::new();
        for &(k, n) in shapes {
            if loaded.contains_key(&(k, n)) { continue; }
            let name = name_scheduled(k, n, stage, output, schedule);
            let program = programs.program(&name, &POINTERS)?;
            loaded.insert((k, n), program);
        }
        Ok(Self { programs: loaded, live: BTreeMap::new(), output, schedule })
    }

    pub fn load_scheduled_base_only(programs: &'a Programs<'a>, shapes: &[(usize, usize)], max_rows: usize,
        output: ProjectionOutput, schedule: ProjectionSchedule) -> Result<Self> {
        let capacity = capacity(max_rows)?;
        for &(k, n) in shapes {
            validate_spec_scheduled(programs.spec(&name_scheduled(k,n,capacity,output,schedule))?, k, n, max_rows, output, schedule)?;
        }
        let mut loaded = BTreeMap::new();
        for &(k, n) in shapes {
            if loaded.contains_key(&(k, n)) { continue; }
            let name = name_scheduled(k, n, capacity, output, schedule);
            let program = programs.program(&name, &POINTERS)?;
            loaded.insert((k, n), program);
        }
        Ok(Self { programs: loaded, live: BTreeMap::new(), output, schedule })
    }

    pub fn load_scheduled(programs: &'a Programs<'a>, shapes: &[(usize, usize)], max_rows: usize,
        output: ProjectionOutput, schedule: ProjectionSchedule) -> Result<Self> {
        let registry = Self::load_scheduled_base_only(programs, shapes, max_rows, output, schedule)?;
        // Static schedules have no live route; a row-tiled twin must keep the exact ABI.
        if schedule == ProjectionSchedule::RowTiled { registry.with_live(programs) } else { Ok(registry) }
    }

    /// Bind the packaged `*_live` twins: an absent one stays listed by [`Self::missing_live`], a
    /// malformed or unloadable one is this load's error.
    fn with_live(mut self, programs: &'a Programs<'a>) -> Result<Self> {
        for (&(k, n), program) in &self.programs {
            let live_name = crate::live_program_name(&program.spec().name);
            if let Some(live_spec) = programs.spec_optional(&live_name)? {
                crate::validate_live_twin(program.spec(), live_spec, &[])?;
                self.live.insert((k, n), programs.program(&live_name, &LIVE_POINTERS)?);
            }
        }
        Ok(self)
    }

    /// Resolve static-schedule decode FP8 projections (`m64_static` for `<= 64`,
    /// `m128_static` for `65..=128`), keeping `m64` untouched for narrow decode.
    pub fn load_static_decode(programs: &'a Programs<'a>, shapes: &[(usize, usize)], max_rows: usize,
        output: ProjectionOutput) -> Result<Self> {
        let capacity = static_decode_capacity(max_rows)?;
        for &(k, n) in shapes {
            let name = name_scheduled(k, n, capacity, output, ProjectionSchedule::Static);
            validate_static_decode_spec(programs.spec(&name)?, k, n, max_rows, output)?;
        }
        let mut loaded = BTreeMap::new();
        for &(k, n) in shapes {
            if loaded.contains_key(&(k, n)) { continue; }
            let name = name_scheduled(k, n, capacity, output, ProjectionSchedule::Static);
            let program = programs.program(&name, &POINTERS)?;
            loaded.insert((k, n), program);
        }
        Ok(Self { programs: loaded, live: BTreeMap::new(), output, schedule: ProjectionSchedule::Static })
    }

    /// Validate and load every admitted shape's zero-waste `*_live` twin on the caller's
    /// current CUDA device (deferred bucket admission). Returns one entry per missing,
    /// malformed, or unloadable twin (bare `*_live` name when absent, or `{name} (<reason>)`
    /// on spec lookup, ABI mismatch, or CUDA load error). Failed twins stay unbound so
    /// [`Self::launch_live`] stays fail-closed.
    pub fn bind_live(&mut self, programs: &'a Programs<'a>) -> Vec<String> {
        if self.schedule != ProjectionSchedule::RowTiled {
            return self.missing_live();
        }
        let mut issues = Vec::new();
        for (&shape, program) in &self.programs {
            if self.live.contains_key(&shape) { continue; }
            let live_name = crate::live_program_name(&program.spec().name);
            let live_spec = match programs.spec_optional(&live_name) {
                Ok(Some(spec)) => spec,
                Ok(None) => {
                    issues.push(live_name);
                    continue;
                }
                Err(err) => {
                    issues.push(format!("{live_name} (spec error: {err:#})"));
                    continue;
                }
            };
            if let Err(err) = crate::validate_live_twin(program.spec(), live_spec, &[]) {
                issues.push(format!("{live_name} (ABI mismatch: {err:#})"));
                continue;
            }
            match programs.program(&live_name, &LIVE_POINTERS) {
                Ok(live_program) => {
                    self.live.insert(shape, live_program);
                }
                Err(err) => {
                    issues.push(format!("{live_name} (load failed: {err:#})"));
                }
            }
        }
        issues
    }

    /// Whether every admitted shape has its zero-waste `*_live` twin.
    pub fn has_live(&self) -> bool {
        !self.programs.is_empty() && self.programs.keys().all(|shape| self.live.contains_key(shape))
    }

    /// `*_live` program names a bucketed decode graph needs but the package lacks (sorted).
    pub fn missing_live(&self) -> Vec<String> {
        self.programs.iter().filter(|(shape, _)| !self.live.contains_key(shape))
            .map(|(_, program)| crate::live_program_name(&program.spec().name)).collect()
    }

    /// Loaded programs participating in the family's packing exactness proof.
    pub fn program_names(&self) -> impl Iterator<Item = &str> {
        self.programs.values().map(|program| program.spec().name.as_str())
    }

    /// Charge this named manifest owner before allocating the projection workspace.
    pub fn scratch_bytes(&self, k: usize, n: usize) -> Result<usize> {
        let spec = self.programs.get(&(k,n)).context("native FP8 shape not admitted")?.spec();
        usize::try_from(*spec.scratch.get("scratch").context("native FP8 scratch missing")?)
            .context("native FP8 scratch extent overflow").map_err(Into::into)
    }

    /// # Safety
    /// All buffers are nonoverlapping device memory on `stream`'s device. Input
    /// is BF16 [rows,K], weight is E4M3 [N,K], scales are F32 [ceil(N/128),K/128].
    /// Every owner survives the queued work; no allocation or resolution occurs here.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(&self, x: *const c_void, weight: *const c_void, scales: *const c_void,
        out: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer, rows: usize, k: usize, n: usize,
        stream: *mut c_void) -> Result<()> {
        let program = self.programs.get(&(k,n)).context("native FP8 shape not admitted")?;
        self.output.require_output(out,rows,n)?;
        require(rows <= program.spec().capacity_rows as usize && rows <= i32::MAX as usize
            && scratch.bytes >= self.scratch_bytes(k,n)? && out.device_id == scratch.device_id
            && [x,weight,scales,scratch.ptr.cast_const()].iter()
                .all(|p| !p.is_null() && *p as usize % 16 == 0),
            "native FP8 projection buffers or rows invalid")?;
        // SAFETY: caller retains the documented owners and stream; dtype/extent/capacity checked above.
        unsafe { program.launch(&[x.cast_mut(),weight.cast_mut(),scales.cast_mut(),out.ptr,scratch.ptr],
            &[Scalar::I32(rows as i32)],stream)?; }
        Ok(())
    }

    /// Zero-waste variant of [`Self::launch`] for bucketed decode graphs: `rows` is the bucket,
    /// `*live_rows_ptr` bounds the rows computed and stored. A null `live_rows_ptr` is
    /// [`Self::launch`]; a non-null one requires the shape's `_live` twin (never falls back).
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` points to a live 4-byte aligned
    /// `u32` on `stream`'s device holding at most `rows`, kept alive through graph replays.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(&self, x: *const c_void, weight: *const c_void, scales: *const c_void,
        out: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer, rows: usize, k: usize, n: usize,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        if live_rows_ptr.is_null() {
            // SAFETY: forwarded caller contract.
            return unsafe { self.launch(x, weight, scales, out, scratch, rows, k, n, stream) };
        }
        let program = self.live.get(&(k,n)).ok_or_else(|| NativeProjectionError::Invalid(format!(
            "native FP8 K={k} N={n}: bucketed decode requires its _live twin")))?;
        self.output.require_output(out,rows,n)?;
        require(rows <= program.spec().capacity_rows as usize && rows <= i32::MAX as usize
            && scratch.bytes >= self.scratch_bytes(k,n)? && out.device_id == scratch.device_id
            && live_rows_ptr as usize % 4 == 0
            && [x,weight,scales,scratch.ptr.cast_const()].iter()
                .all(|p| !p.is_null() && *p as usize % 16 == 0),
            "native FP8 live projection buffers, rows or live_rows_ptr invalid")?;
        // SAFETY: as `launch`, plus the caller keeps `live_rows_ptr` valid through every replay.
        unsafe { program.launch(&[x.cast_mut(),weight.cast_mut(),scales.cast_mut(),out.ptr,scratch.ptr,
            live_rows_ptr.cast_mut().cast()], &[Scalar::I32(rows as i32)],stream)?; }
        Ok(())
    }
}

/// What a launch without export `name` of row stage `stage` says.
pub fn absent(name: &str, stage: usize) -> String {
    let mut message = format!("{name} is not among this build's exported programs (PROGRAMS.json)");
    if stage == 128 {
        message += "; it is the decode program for DECODE_ROWS above 64: export it, or launch with DECODE_ROWS=64";
    }
    message
}

fn validate_package_geometry_at(manifest: &serde_json::Value, k: usize, n: usize, stage: usize,
    output: ProjectionOutput, schedule: ProjectionSchedule, check: impl FnOnce(&ProgramSpec) -> Result<()>) -> Result<(String, usize)> {
    let name = name_scheduled(k, n, stage, output, schedule);
    let entries = manifest["programs"].as_array().context("native FP8 program inventory")?;
    let mut matches = entries.iter().filter(|entry| entry["name"].as_str() == Some(&name));
    let entry = matches.next().with_context(|| absent(&name, stage))?;
    require(matches.next().is_none(), "duplicate native FP8 projection export")?;
    let pointers = entry["pointers"].as_array().context("native FP8 pointers")?.iter()
        .map(|p| p["name"].as_str().map(str::to_owned).context("native FP8 pointer name").map_err(Into::into))
        .collect::<Result<Vec<_>>>()?;
    let scalars = entry["scalars"].as_array().context("native FP8 scalar ABI")?;
    require(scalars.len() == 1 && scalars[0]["type"] == "int32", "native FP8 scalar ABI")?;
    let scratch = entry["scratch_bytes_at_capacity"].as_object().context("native FP8 scratch")?.iter()
        .map(|(k,v)| Ok((k.clone(),v.as_u64().context("native FP8 scratch bytes")?)))
        .collect::<Result<_>>()?;
    let spec = ProgramSpec { name:name.clone(), pointers, scalar_kinds:b"i".to_vec(), scratch,
        capacity_rows:u32::try_from(entry["capacity_rows"].as_u64().context("native FP8 capacity")?)?,
        geometry:entry["geometry"].clone() };
    check(&spec)?;
    Ok((name,usize::try_from(spec.scratch["scratch"])?))
}

/// CPU-only admission uses the same manifest geometry as the runtime registry.
pub fn validate_package_geometry(manifest: &serde_json::Value, k: usize, n: usize, rows: usize,
    output: ProjectionOutput) -> Result<(String, usize)> {
    let stage = capacity(rows)?;
    validate_package_geometry_at(manifest, k, n, stage, output, ProjectionSchedule::RowTiled,
        |spec| validate_spec(spec, k, n, rows, output))
}

/// CPU-only admission of the static schedule's prefill program, `m4096_static`. It runs every smaller unit too.
pub fn validate_static_prefill_package_geometry(manifest: &serde_json::Value, k: usize, n: usize, rows: usize,
    output: ProjectionOutput) -> Result<(String, usize)> {
    let schedule = ProjectionSchedule::Static;
    require((1..=4096).contains(&rows), format!("{} runs 1 to 4096 rows, not {rows}", name_scheduled(k, n, 4096, output, schedule)))?;
    validate_package_geometry_at(manifest, k, n, 4096, output, schedule,
        |spec| validate_at_capacity(spec, k, n, 4096, output, schedule))
}

/// CPU-only admission for the canonical decode GEMV stage (`m64` for `<= 64`, `m128` for `65..=128`).
pub fn validate_decode_package_geometry(manifest: &serde_json::Value, k: usize, n: usize, rows: usize,
    output: ProjectionOutput) -> Result<(String, usize)> {
    let stage = decode_capacity(rows)?;
    validate_package_geometry_at(manifest, k, n, stage, output, ProjectionSchedule::RowTiled,
        |spec| validate_decode_spec(spec, k, n, rows, output))
}

/// The projections of a coordinator that binds decode and prefill steps together. Up to 64 decode
/// rows the wide program (`m64` or `m4096`) serves every step. A larger decode budget adds the `m128`
/// stage for steps of up to 128 rows, so a row keeps one K order in every decode and verify batch.
pub struct Fp8Steps<'a> {
    wide: Fp8Projections<'a>,
    decode: Option<Fp8Projections<'a>>,
}

impl<'a> Fp8Steps<'a> {
    pub fn load(programs: &'a Programs<'a>, shapes: &[(usize, usize)], decode_rows: usize, max_rows: usize,
        output: ProjectionOutput) -> Result<Self> {
        let decode = if decode_capacity(decode_rows)? > 64 {
            Some(Fp8Projections::load_decode_base_only(programs, shapes, decode_rows, output)?.with_live(programs)?)
        } else { None };
        Ok(Self { wide: Fp8Projections::load(programs, shapes, max_rows, output)?, decode })
    }

    fn at(&self, rows: usize) -> &Fp8Projections<'a> {
        self.decode.as_ref().filter(|_| rows <= 128).unwrap_or(&self.wide)
    }

    /// The `*_live` names a bucketed decode graph needs but the package lacks.
    pub fn missing_live(&self) -> Vec<String> {
        self.decode.as_ref().unwrap_or(&self.wide).missing_live()
    }

    pub fn scratch_bytes(&self, k: usize, n: usize) -> Result<usize> {
        let decode = self.decode.as_ref().map_or(Ok(0), |decode| decode.scratch_bytes(k, n))?;
        Ok(self.wide.scratch_bytes(k, n)?.max(decode))
    }

    /// # Safety
    /// As [`Fp8Projections::launch_live`]; a null `live_rows_ptr` launches the exact program.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(&self, x: *const c_void, weight: *const c_void, scales: *const c_void,
        out: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer, rows: usize, k: usize, n: usize,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract.
        unsafe { self.at(rows).launch_live(x, weight, scales, out, scratch, rows, k, n, live_rows_ptr, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn manifest(output: ProjectionOutput) -> serde_json::Value {
        serde_json::json!({"programs":[{"name":name(4096,8192,64,output),"capacity_rows":64,
            "pointers":[{"name":"x"},{"name":"weight"},{"name":"scales"},{"name":"out"},{"name":"scratch"}],
            "scalars":[{"type":"int32"}],"scratch_bytes_at_capacity":{"scratch":256},
            "geometry":{"input_features":4096,"output_features":8192,"output_dtype":output.torch_dtype(),
                "max_rows":64,"decode_rows":64,"scale_block":128,"storage":"row_major_e4m3",
                "reduction":"canonical_fp8_gemv64_w8a16"}}]})
    }
    #[test]
    fn program_names_reports_only_loaded_programs() {
        for output in [ProjectionOutput::Bf16, ProjectionOutput::F32] {
            let registry = Fp8Projections { programs: BTreeMap::new(), live: BTreeMap::new(), output,
                schedule: ProjectionSchedule::RowTiled };
            assert!(!registry.has_live() && registry.missing_live().is_empty());
            assert_eq!(registry.program_names().collect::<Vec<&str>>(), Vec::<&str>::new());
        }
    }

    #[test]
    fn static_prefill_wants_m4096_at_every_smaller_unit_and_names_it_in_refusals() {
        for output in [ProjectionOutput::Bf16, ProjectionOutput::F32] {
            let name = name_scheduled(4096, 576, 4096, output, ProjectionSchedule::Static);
            let mut manifest = manifest(output);
            let program = &mut manifest["programs"][0];
            (program["name"], program["capacity_rows"]) = (name.clone().into(), 4096.into());
            for (key, value) in [("output_features", 576.into()), ("max_rows", 4096.into()), ("exact_row_cap", 4096.into()),
                ("decode_route_thresholds", serde_json::json!([])), ("reduction", "canonical_fp8_static_w8a16".into())] {
                program["geometry"][key] = value;
            }
            for rows in [1, 1024, 2048, 2752, 4096] {
                assert_eq!(validate_static_prefill_package_geometry(&manifest, 4096, 576, rows, output).unwrap(), (name.clone(), 256));
            }
            for rows in [0, 4097] {
                let error = validate_static_prefill_package_geometry(&manifest, 4096, 576, rows, output).unwrap_err().to_string();
                assert!(error.contains(&name) && error.contains(&rows.to_string()), "{error}");
            }
            manifest["programs"][0]["name"] = "native_attention_n576_k4096_m2048_static".into();
            let error = validate_static_prefill_package_geometry(&manifest, 4096, 576, 2048, output).unwrap_err().to_string();
            assert!(error.contains(&name), "{error}");
        }
    }

    #[test]
    fn typed_spec_selects_exact_runtime_stage() {
        for output in [ProjectionOutput::Bf16, ProjectionOutput::F32] {
            for limit in [64, 4096] {
                let mut geometry = manifest(output)["programs"][0]["geometry"].clone();
                geometry["max_rows"] = limit.into();
                let spec = ProgramSpec { name: name(4096, 8192, limit, output),
                    pointers: ["x", "weight", "scales", "out", "scratch"].map(str::to_owned).to_vec(),
                    scalar_kinds: b"i".to_vec(), scratch: [("scratch".into(), 256)].into_iter().collect(),
                    capacity_rows: limit as u32, geometry };
                let rows = if limit == 64 { 1 } else { 65 };
                assert!(validate_spec(&spec, 4096, 8192, rows, output).is_ok());
                assert!(validate_spec(&spec, 4096, 8192, limit, output).is_ok());
                assert!(validate_spec(&spec, 4096, 8192, 0, output).is_err());
                assert!(validate_spec(&spec, 4096, 8192, 4097, output).is_err());
                let other_stage = if limit == 64 { 65 } else { 64 };
                assert!(validate_spec(&spec, 4096, 8192, other_stage, output).is_err());
            }
        }
    }

    #[test]
    fn manifest_checks_numerics_dtype_capacity_and_scratch() {
        for output in [ProjectionOutput::Bf16,ProjectionOutput::F32] {
            let m=manifest(output);
            assert_eq!(validate_package_geometry(&m,4096,8192,64,output).unwrap().1,256);
            assert!(validate_package_geometry(&m,4096,8192,65,output).is_err());
            let other=if output == ProjectionOutput::Bf16 {ProjectionOutput::F32} else {ProjectionOutput::Bf16};
            assert!(validate_package_geometry(&m,4096,8192,1,other).is_err());
            for (field,value) in [("decode_rows",serde_json::json!(16)),("scale_block",serde_json::json!(1)),
                ("output_dtype",serde_json::json!("torch.float16")),("reduction",serde_json::json!("w8a8"))] {
                let mut bad=m.clone();bad["programs"][0]["geometry"][field]=value;
                assert!(validate_package_geometry(&bad,4096,8192,1,output).is_err(),"{field}");
            }
            let mut bad=m.clone();bad["programs"][0]["scratch_bytes_at_capacity"]=serde_json::json!({});
            assert!(validate_package_geometry(&bad,4096,8192,1,output).is_err());
        }
    }

    #[test]
    fn decode_spec_validates_m128_canonical_gemv_stage() {
        for output in [ProjectionOutput::Bf16, ProjectionOutput::F32] {
            let mut m = manifest(output);
            m["programs"][0]["name"] = name(4096, 8192, 128, output).into();
            m["programs"][0]["capacity_rows"] = 128.into();
            m["programs"][0]["geometry"]["max_rows"] = 128.into();
            m["programs"][0]["geometry"]["decode_rows"] = 128.into();
            m["programs"][0]["geometry"]["reduction"] = "canonical_fp8_gemv128_w8a16".into();
            assert_eq!(validate_decode_package_geometry(&m, 4096, 8192, 128, output).unwrap().1, 256);
            assert_eq!(validate_decode_package_geometry(&m, 4096, 8192, 65, output).unwrap().1, 256);
            assert!(validate_decode_package_geometry(&m, 4096, 8192, 64, output).is_err());
            let empty = serde_json::json!({"programs": []});
            let error = |rows| validate_decode_package_geometry(&empty, 4096, 8192, rows, output).unwrap_err().to_string();
            assert!(error(128).contains(&name(4096, 8192, 128, output)) && error(128).contains("DECODE_ROWS=64"));
            assert!(error(64).contains("PROGRAMS.json") && !error(64).contains("DECODE_ROWS"));
            assert!(validate_decode_package_geometry(&m, 4096, 8192, 129, output).is_err());
            let mut bad = m.clone();
            bad["programs"][0]["geometry"]["reduction"] = "canonical_fp8_gemv64_w8a16".into();
            assert!(validate_decode_package_geometry(&bad, 4096, 8192, 128, output).is_err());
        }
    }

    #[test]
    fn static_decode_spec_selects_m64_and_m128_and_rejects_above_128() {
        for stage in [64usize, 128] {
            let spec = ProgramSpec {
                name: name_scheduled(8192, 262144, stage, ProjectionOutput::F32, ProjectionSchedule::Static),
                pointers: POINTERS.map(str::to_owned).to_vec(),
                scalar_kinds: b"i".to_vec(),
                scratch: [("scratch".into(), 256)].into_iter().collect(),
                capacity_rows: stage as u32,
                geometry: serde_json::json!({
                    "input_features": 8192,
                    "output_features": 262144,
                    "output_dtype": "torch.float32",
                    "max_rows": stage,
                    "scale_block": 128,
                    "storage": "row_major_e4m3",
                    "exact_row_cap": stage,
                    "decode_route_thresholds": [],
                    "reduction": "canonical_fp8_static_w8a16",
                }),
            };
            let (low, high, wrong) = if stage == 64 { (1, 64, 65) } else { (65, 128, 64) };
            assert!(validate_static_decode_spec(&spec, 8192, 262144, low, ProjectionOutput::F32).is_ok());
            assert!(validate_static_decode_spec(&spec, 8192, 262144, high, ProjectionOutput::F32).is_ok());
            assert!(validate_static_decode_spec(&spec, 8192, 262144, wrong, ProjectionOutput::F32).is_err());
            assert!(validate_static_decode_spec(&spec, 8192, 262144, 0, ProjectionOutput::F32).is_err());
            assert!(validate_static_decode_spec(&spec, 8192, 262144, 129, ProjectionOutput::F32).is_err());
        }
    }
}
