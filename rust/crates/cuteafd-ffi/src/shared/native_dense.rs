//! Native MXFP8 W8A8 dense linear bindings (MiniMax-M3 and MXFP8 drafters).
use super::programs::{Program, ProgramSpec, Programs, Scalar};
use std::ffi::c_void;

#[derive(Debug, thiserror::Error)]
#[error("invalid native dense binding: {0}")]
pub struct DenseError(String);

type Result<T> = std::result::Result<T, DenseError>;

fn invalid(message: impl Into<String>) -> DenseError {
    DenseError(message.into())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Mxfp8A8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseGeometry {
    pub encoding: Encoding,
    pub input_features: u64,
    pub output_features: u64,
    pub side: u64,
    pub max_rows: u32,
}

fn keyed_geometry(name: &str) -> Option<(u64, u64, u64)> {
    let shape = name.strip_prefix("mxfp8_k")?;
    let (k, rest) = shape.split_once("_n")?;
    let (n, side) = rest.split_once("_s")?;
    let (k, n, side): (u64, u64, u64) = (k.parse().ok()?, n.parse().ok()?, side.parse().ok()?);
    let canonical = format!("{k}_n{n}_s{side}");
    if canonical != shape || k == 0 || n == 0 || !matches!(side, 1 | 2) || k % 128 != 0 || n % 32 != 0 {
        return None;
    }
    if k > i32::MAX as u64 || n > i32::MAX as u64 || k.checked_mul(n).and_then(|v| v.checked_mul(4096 * 4)).is_none() {
        return None;
    }
    Some((k, n, side))
}

fn geometry(spec: &ProgramSpec) -> Result<DenseGeometry> {
    let name = spec
        .name
        .strip_prefix("exlr8_dense_")
        .ok_or_else(|| invalid("program is not a native dense operand"))?;
    let shape = name
        .strip_suffix("_a8")
        .ok_or_else(|| invalid(format!("unsupported native dense program {}", spec.name)))?;
    let (k, n, side) = keyed_geometry(shape)
        .ok_or_else(|| invalid(format!("unsupported native dense program {}", spec.name)))?;
    let g = &spec.geometry;
    let field = |key: &str, expected| -> Result<()> {
        if g[key].as_u64() != Some(expected) {
            return Err(invalid(format!("{}: geometry.{key}", spec.name)));
        }
        Ok(())
    };
    field("abi_version", 2)?;
    field("max_rows", 4096)?;
    if spec.capacity_rows != 4096 {
        return Err(invalid(
            "native dense row capacity differs from manifest geometry",
        ));
    }
    field("input_features", k)?;
    field("output_features", n)?;
    field("sharded_side", side)?;
    if (k / 32) * 256 > (i32::MAX as u64) / 8 {
        return Err(invalid("native MXFP8 A8 record indexing extent"));
    }
    if g["encoding"].as_str() != Some("mxfp8") || g["input_dtype"].as_str() != Some("bf16") {
        return Err(invalid("native MXFP8 A8 requires BF16 ingress and MXFP8 weights"));
    }
    field("rotation_count", 1)?;
    Ok(DenseGeometry {
        encoding: Encoding::Mxfp8A8,
        input_features: k,
        output_features: n,
        side,
        max_rows: 4096,
    })
}

impl DenseGeometry {
    /// Per-lane MXFP8 record scratch; charge before allocation.
    pub fn scratch_bytes(self, rows: u32) -> Result<u64> {
        if rows == 0 || rows > self.max_rows {
            return Err(invalid("rows outside compiled native dense capacity"));
        }
        Ok(u64::from(rows).div_ceil(16) * (self.input_features / 32) * 528)
    }

    fn launch_scratch_bytes(self, rows: u32) -> Result<u64> {
        self.scratch_bytes(rows)
    }

    fn pointers(self) -> &'static [&'static str] {
        &["rotated_inputs", "payload", "scales", "records", "output"]
    }
}

pub fn validate_spec(spec: &ProgramSpec) -> Result<DenseGeometry> {
    let g = geometry(spec)?;
    if !spec
        .pointers
        .iter()
        .map(String::as_str)
        .eq(g.pointers().iter().copied())
        || spec.scalar_kinds != b"iii"
        || !spec.scratch.is_empty()
    {
        return Err(invalid(
            "native dense pointer order, scalar kinds or scratch",
        ));
    }
    Ok(g)
}

/// Validate the exported contract without loading kernels or allocating GPU storage.
pub fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<DenseGeometry> {
    let g = validate_spec(spec)?;
    let scalar_names: &[&str] = &["rows", "rotation_id", "cta_limit"];
    let scalars = entry["scalars"]
        .as_array()
        .ok_or_else(|| invalid("missing scalar ABI"))?;
    if scalars.len() != scalar_names.len()
        || !scalars
            .iter()
            .zip(scalar_names)
            .all(|(s, n)| s["name"].as_str() == Some(*n) && s["type"].as_str() == Some("int32"))
    {
        return Err(invalid("native dense scalar names/types"));
    }
    let k = g.input_features;
    let n = g.output_features;
    let dtypes = ["int64", "uint8", "uint8", "uint8", "float32"];
    let shapes = [
        "[1]".to_owned(),
        format!("[{}]", k * n),
        format!("[{}]", n * k / 32),
        "[record_bytes]".to_owned(),
        format!("[rows,{n}]"),
    ];
    let roles = ["in", "in", "in", "in", "out"];
    let pointers = entry["pointers"]
        .as_array()
        .ok_or_else(|| invalid("missing pointer metadata"))?;
    if pointers.len() != dtypes.len()
        || !pointers.iter().enumerate().all(|(i, p)| {
            p["name"].as_str() == Some(g.pointers()[i])
                && p["dtype"].as_str() == Some(dtypes[i])
                && p["shape"].as_str() == Some(shapes[i].as_str())
                && p["role"].as_str() == Some(roles[i])
        })
    {
        return Err(invalid("native dense pointer dtype/shape/role"));
    }
    Ok(g)
}

/// Resolved at startup; no live-row compilation, allocation or policy lookup.
pub struct DenseLinear<'a> {
    program: Program<'a>,
    geometry: DenseGeometry,
    cta_limit: i32,
}

impl<'a> DenseLinear<'a> {
    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let g = validate_spec(programs.spec(name).map_err(|e| invalid(e.to_string()))?)?;
        let sms = programs
            .library()
            .sm_count()
            .map_err(|e| invalid(e.to_string()))?;
        let cta_limit = sms
            .checked_mul(4)
            .filter(|&n| n > 0)
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| invalid("invalid runtime SM count"))?;
        let program = programs
            .program(name, g.pointers())
            .map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            program,
            geometry: g,
            cta_limit,
        })
    }

    pub fn geometry(&self) -> DenseGeometry {
        self.geometry
    }

    /// # Safety
    /// All pointers must be device storage for the validated manifest geometry,
    /// on the bound device, and survive until the stream completes. `input` is
    /// an I64 table of one BF16 input.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        input: *mut c_void,
        payload: *mut c_void,
        scales: *mut c_void,
        partial: *mut c_void,
        partial_bytes: u64,
        output: *mut c_void,
        rows: u32,
        rotation: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        validate_linear_launch(self.geometry, [input, payload, scales, partial, output],
            partial_bytes, rows, rotation)?;
        let scalars = [Scalar::I32(rows as i32), Scalar::I32(rotation as i32), Scalar::I32(self.cta_limit)];
        // SAFETY: pointer contracts are delegated to the caller; rows, rotation,
        // scratch extent and manifest ABI are checked before the generic launcher.
        unsafe {
            self.program
                .launch(&[input, payload, scales, partial, output], &scalars, stream)
        }
        .map_err(|e| invalid(e.to_string()))
    }
}

/// Checked native MXFP8 W8A8 execution. Quantize once per distinct BF16 input;
/// sibling projections may reuse its records without another activation read.
/// The caller initializes `inputs[0]` to the stable activation address before
/// enqueue/capture, orders producers and consumers on `stream`, and retains all
/// buffers and the stream through completion and graph replay.
pub struct Mxfp8A8<'a> {
    linear: DenseLinear<'a>,
    quantizer: super::native_dense_glue::Companion<'a>,
    narrow: super::device_ops::F32Bf16Narrow<'a>,
    library: &'a crate::NativeLibrary,
    device: i32,
    /// Zero-waste `{name}_live` twins of the linear and its quantizer, bound
    /// only as a validated pair (#321); a bucketed launch never falls back.
    live: Option<Mxfp8Live<'a>>,
    missing_live: Vec<String>,
}

struct Mxfp8Live<'a> { linear: Program<'a>, quantizer: Program<'a> }

/// Binds both `*_live` twins or reports the absent names. A present twin that is
/// not the exact ABI plus a trailing `live_rows_ptr` fails the bind.
fn bind_mxfp8_live<'a>(programs: &'a Programs<'a>, linear: &str, quantizer: &str)
    -> Result<(Option<Mxfp8Live<'a>>, Vec<String>)> {
    let mut missing = Vec::new();
    let mut names = Vec::new();
    for base in [linear, quantizer] {
        let name = crate::live_program_name(base);
        match programs.spec_optional(&name).map_err(|e| invalid(e.to_string()))? {
            Some(twin) => {
                let exact = programs.spec(base).map_err(|e| invalid(e.to_string()))?;
                crate::validate_live_twin(exact, twin, &[]).map_err(|e| invalid(format!("{e:#}")))?;
                names.push(name);
            }
            None => missing.push(name),
        }
    }
    if !missing.is_empty() { return Ok((None, missing)); }
    let bind = |name: &str| -> Result<Program<'a>> {
        let spec = programs.spec(name).map_err(|e| invalid(e.to_string()))?;
        let pointers = spec.pointers.iter().map(String::as_str).collect::<Vec<_>>();
        programs.program(name, &pointers).map_err(|e| invalid(e.to_string()))
    };
    Ok((Some(Mxfp8Live { linear: bind(&names[0])?, quantizer: bind(&names[1])? }), missing))
}

/// A non-null, 4-byte aligned `*d_live_rows` outside every range the launch writes.
fn validate_live_rows_ptr(live_rows_ptr: *const u32, writes: &[crate::CuteafdDeviceBuffer]) -> Result<()> {
    let at = live_rows_ptr as usize;
    if live_rows_ptr.is_null() || at % 4 != 0 || at.checked_add(4).is_none() {
        return Err(invalid("MXFP8 live_rows_ptr must be a non-null 4-byte aligned device word"));
    }
    for write in writes {
        let start = write.ptr as usize;
        if start.checked_add(write.bytes).is_some_and(|end| at < end && start < at + 4) {
            return Err(invalid("MXFP8 live_rows_ptr overlaps a written operand"));
        }
    }
    Ok(())
}

impl<'a> Mxfp8A8<'a> {
    pub fn bind(programs: &'a Programs<'a>, linear: &str, quantizer: &str) -> Result<Self> {
        use super::native_dense_glue::{op_of, Companion, Op};
        let geometry = validate_spec(programs.spec(linear).map_err(|e| invalid(e.to_string()))?)?;
        if geometry.encoding != Encoding::Mxfp8A8 {
            return Err(invalid("checked MXFP8 execution requires native BF16 A8 geometry"));
        }
        let expected = Op::Mx8QuantBf16 { features: u32::try_from(geometry.input_features)
            .map_err(|_| invalid("MXFP8 input width"))? };
        let spec = programs.spec(quantizer).map_err(|e| invalid(e.to_string()))?;
        let entry = serde_json::json!({"op":"dense_mxfp8_quant", "geometry":spec.geometry});
        if op_of(&entry).map_err(|e| invalid(e.to_string()))? != Some(expected)
            || spec.scalar_kinds != b"iii" || spec.capacity_rows != 4096 || !spec.scratch.is_empty() {
            return Err(invalid("MXFP8 quantizer differs from native linear geometry"));
        }
        let library = programs.library();
        let device = library.cuda_get_device().map_err(|e| invalid(e.to_string()))?;
        let (live, missing_live) = bind_mxfp8_live(programs, linear, quantizer)?;
        let linear = DenseLinear::bind(programs, linear)?;
        let quantizer = Companion::bind(programs, quantizer, expected).map_err(|e| invalid(e.to_string()))?;
        let narrow = library.f32_bf16_narrow().map_err(|e| invalid(e.to_string()))?;
        Ok(Self { linear, quantizer, narrow, library, device, live, missing_live })
    }

    /// Whether both zero-waste twins (linear and quantizer) are bound.
    pub fn has_live(&self) -> bool { self.live.is_some() }

    /// `*_live` program names a bucketed decode graph needs but the package lacks.
    pub fn missing_live(&self) -> &[String] { &self.missing_live }

    fn live(&self) -> Result<&Mxfp8Live<'a>> {
        self.live.as_ref().ok_or_else(|| invalid(format!(
            "bucketed MXFP8 decode requires the _live twins {:?}", self.missing_live)))
    }

    /// Zero-waste [`Self::quantize`]: `rows` is the graph bucket and selects the
    /// record layout; `*live_rows_ptr` bounds the rows quantized on device.
    pub fn quantize_live(&self, rows: u32, inputs: crate::CuteafdDeviceBuffer,
        activation: crate::CuteafdDeviceBuffer, records: crate::CuteafdDeviceBuffer,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        let live = self.live()?;
        validate_mxfp8_quantize(self.geometry(), rows, [inputs, activation, records], self.device)?;
        validate_live_rows_ptr(live_rows_ptr, &[records])?;
        if rows == 0 || rows > 4096 { return Err(invalid("MXFP8 live quantizer rows outside compiled capacity")); }
        self.current_device()?;
        // SAFETY: as `quantize`, plus a checked live word disjoint from the records
        // it bounds; the owner keeps it valid through every graph replay.
        unsafe { live.quantizer.launch(&[inputs.ptr, records.ptr, live_rows_ptr.cast_mut().cast()],
            &[Scalar::I32(rows as i32), Scalar::I32(0), Scalar::I32(self.linear.cta_limit)], stream) }
            .map_err(|e| invalid(e.to_string()))
    }

    /// Zero-waste [`Self::project`]: same bucket route and K order, padded rows skipped.
    #[allow(clippy::too_many_arguments)]
    pub fn project_live(&self, rows: u32, inputs: crate::CuteafdDeviceBuffer,
        payload: crate::CuteafdDeviceBuffer, scales: crate::CuteafdDeviceBuffer,
        records: crate::CuteafdDeviceBuffer, output: crate::CuteafdDeviceBuffer,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        let live = self.live()?;
        validate_mxfp8_project(self.geometry(), rows, [inputs, payload, scales, records, output], self.device)?;
        validate_linear_launch(self.geometry(), [inputs.ptr, payload.ptr, scales.ptr, records.ptr, output.ptr],
            records.bytes as u64, rows, 0)?;
        validate_live_rows_ptr(live_rows_ptr, &[output])?;
        self.current_device()?;
        // SAFETY: as `project`, plus the checked live word the owner retains.
        unsafe { live.linear.launch(&[inputs.ptr, payload.ptr, scales.ptr, records.ptr, output.ptr,
            live_rows_ptr.cast_mut().cast()],
            &[Scalar::I32(rows as i32), Scalar::I32(0), Scalar::I32(self.linear.cta_limit)], stream) }
            .map_err(|e| invalid(e.to_string()))
    }

    /// Zero-waste [`Self::narrow`] (`cuteafd_load_narrow_f32_bf16_live`).
    pub fn narrow_live(&self, rows: u32, source: crate::CuteafdDeviceBuffer,
        destination: crate::CuteafdDeviceBuffer, live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        validate_mxfp8_narrow(self.geometry(), rows, [source, destination], self.device)?;
        validate_live_rows_ptr(live_rows_ptr, &[destination])?;
        self.current_device()?;
        let width = usize::try_from(self.geometry().output_features).map_err(|_| invalid("MXFP8 narrow width"))?;
        // SAFETY: as `narrow`, plus the checked live word the owner retains.
        unsafe { self.narrow.launch_live(source.ptr, destination.ptr, rows as usize, width, live_rows_ptr, stream) }
            .map_err(|e| invalid(e.to_string()))
    }

    pub fn geometry(&self) -> DenseGeometry { self.linear.geometry() }

    /// `activation` is the packed BF16 destination named by the stable table.
    /// No table transfer, workspace allocation or synchronization occurs here.
    pub fn quantize(&self, rows: u32, inputs: crate::CuteafdDeviceBuffer,
        activation: crate::CuteafdDeviceBuffer, records: crate::CuteafdDeviceBuffer,
        stream: *mut c_void) -> Result<()> {
        validate_mxfp8_quantize(self.geometry(), rows, [inputs, activation, records], self.device)?;
        self.current_device()?;
        // SAFETY: the BF16 table/activation/record extents, alignment, device and
        // writable nonaliasing were checked. The owner initializes the table and
        // retains all storage and the ordered stream through completion/replay.
        unsafe { self.quantizer.launch(&[inputs.ptr, records.ptr], rows, 0, stream) }
            .map_err(|e| invalid(e.to_string()))
    }

    /// Consume prepared records; this does not requantize the shared input.
    #[allow(clippy::too_many_arguments)]
    pub fn project(&self, rows: u32, inputs: crate::CuteafdDeviceBuffer,
        payload: crate::CuteafdDeviceBuffer, scales: crate::CuteafdDeviceBuffer,
        records: crate::CuteafdDeviceBuffer, output: crate::CuteafdDeviceBuffer,
        stream: *mut c_void) -> Result<()> {
        validate_mxfp8_project(self.geometry(), rows, [inputs, payload, scales, records, output], self.device)?;
        self.current_device()?;
        // SAFETY: native operand extents, alignment, device and writable
        // nonaliasing checked; the caller retains storage and the ordered stream.
        unsafe { self.linear.launch(inputs.ptr, payload.ptr, scales.ptr, records.ptr,
            records.bytes as u64, output.ptr, rows, 0, stream) }
    }

    /// Consume the F32 projection at the reference's BF16 rounding boundary.
    /// The separately admitted destination remains caller-owned; enqueue this on
    /// the projection stream before the serial F32 temporary is reused.
    pub fn narrow(&self, rows: u32, source: crate::CuteafdDeviceBuffer,
        destination: crate::CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        validate_mxfp8_narrow(self.geometry(), rows, [source, destination], self.device)?;
        self.current_device()?;
        let count = mxfp8_extent(&[u64::from(rows), self.geometry().output_features])?;
        // SAFETY: F32/BF16 extents, alignment, bound device and nonaliasing were
        // checked. The owner orders this after projection and retains both buffers.
        unsafe { self.narrow.launch(source.ptr, destination.ptr, count, stream) }
            .map_err(|e| invalid(e.to_string()))
    }

    fn current_device(&self) -> Result<()> {
        if self.library.cuda_get_device().map_err(|e| invalid(e.to_string()))? != self.device {
            return Err(invalid("MXFP8 launch is not on its bound device"));
        }
        Ok(())
    }
}

fn mxfp8_extent(values: &[u64]) -> Result<usize> {
    values.iter().try_fold(1u64, |a, b| a.checked_mul(*b))
        .and_then(|bytes| usize::try_from(bytes).ok()).ok_or_else(|| invalid("MXFP8 operand extent overflow"))
}

fn validate_mxfp8_narrow(g: DenseGeometry, rows: u32,
    buffers: [crate::CuteafdDeviceBuffer; 2], device: i32) -> Result<()> {
    if g.encoding != Encoding::Mxfp8A8 || buffers[0].device_id != device {
        return Err(invalid("MXFP8 encoding or bound device"));
    }
    g.scratch_bytes(rows)?;
    let count = mxfp8_extent(&[u64::from(rows), g.output_features])?;
    let source = count.checked_mul(4).ok_or_else(|| invalid("MXFP8 narrowing extent"))?;
    let destination = count.checked_mul(2).ok_or_else(|| invalid("MXFP8 narrowing extent"))?;
    super::projected_buffers::validate_buffers(&[(buffers[0], source), (buffers[1], destination)],
        &[4, 2], &[1]).map_err(invalid)
}

fn validate_mxfp8_quantize(g: DenseGeometry, rows: u32,
    buffers: [crate::CuteafdDeviceBuffer; 3], device: i32) -> Result<()> {
    if g.encoding != Encoding::Mxfp8A8 || buffers[0].device_id != device {
        return Err(invalid("MXFP8 encoding or bound device"));
    }
    let records = usize::try_from(g.scratch_bytes(rows)?).map_err(|_| invalid("MXFP8 records extent"))?;
    let activation = mxfp8_extent(&[u64::from(rows), g.input_features, 2])?;
    super::projected_buffers::validate_buffers(&[(buffers[0], 8), (buffers[1], activation),
        (buffers[2], records)], &[8, 8, 16], &[2]).map_err(invalid)
}

fn validate_mxfp8_project(g: DenseGeometry, rows: u32,
    buffers: [crate::CuteafdDeviceBuffer; 5], device: i32) -> Result<()> {
    if g.encoding != Encoding::Mxfp8A8 || buffers[0].device_id != device {
        return Err(invalid("MXFP8 encoding or bound device"));
    }
    let records = usize::try_from(g.scratch_bytes(rows)?).map_err(|_| invalid("MXFP8 records extent"))?;
    let payload = mxfp8_extent(&[g.input_features, g.output_features])?;
    let output = mxfp8_extent(&[u64::from(rows), g.output_features, 4])?;
    super::projected_buffers::validate_buffers(&[(buffers[0], 8), (buffers[1], payload),
        (buffers[2], payload / 32), (buffers[3], records), (buffers[4], output)],
        &[8, 8, 1, 16, 8], &[4]).map_err(invalid)
}

fn validate_linear_launch(g: DenseGeometry, pointers: [*mut c_void; 5],
    partial_bytes: u64, rows: u32, rotation: u32) -> Result<()> {
    let required = g.launch_scratch_bytes(rows)?;
    if partial_bytes < required || (required > 0 && pointers[3].is_null())
        || [pointers[0], pointers[1], pointers[2], pointers[4]].iter().any(|p| p.is_null())
        || rotation != 0 {
        return Err(invalid("native dense launch storage or rotation"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    #[test]
    fn native_mxfp8_a8_manifest_keeps_native_weights_and_bf16_ingress() {
        let entry = json!({
            "scalars": [
                {"name":"rows","type":"int32"}, {"name":"rotation_id","type":"int32"},
                {"name":"cta_limit","type":"int32"}
            ],
            "pointers": [
                {"name":"rotated_inputs","dtype":"int64","shape":"[1]","role":"in"},
                {"name":"payload","dtype":"uint8","shape":"[50331648]","role":"in"},
                {"name":"scales","dtype":"uint8","shape":"[1572864]","role":"in"},
                {"name":"records","dtype":"uint8","shape":"[record_bytes]","role":"in"},
                {"name":"output","dtype":"float32","shape":"[rows,8192]","role":"out"}
            ]
        });
        let spec = ProgramSpec {
            name: "exlr8_dense_mxfp8_k6144_n8192_s1_a8".into(),
            pointers: entry["pointers"].as_array().unwrap().iter()
                .map(|p| p["name"].as_str().unwrap().to_string()).collect(),
            scalar_kinds: b"iii".to_vec(),
            capacity_rows: 4096,
            scratch: HashMap::new(),
            geometry: json!({"input_features":6144,"output_features":8192,
                "encoding":"mxfp8","sharded_side":1,"input_dtype":"bf16",
                "rotation_count":1,"max_rows":4096,"abi_version":2}),
        };
        let g = validate_entry(&spec, &entry).unwrap();
        assert_eq!(g.encoding, Encoding::Mxfp8A8);
        assert_eq!(keyed_geometry("mxfp8_k4096_n32_s1"), Some((4096, 32, 1)));
        assert_eq!(keyed_geometry("mxfp8_k128_n8192_s1"), Some((128, 8192, 1)));
        assert_eq!(keyed_geometry("mxfp8_k128_n31_s1"), None);
        assert_eq!(keyed_geometry("mxfp8_k64_n32_s1"), None);
        for (rows, tiles) in [(1, 1), (16, 1), (17, 2), (4096, 256)] {
            assert_eq!(g.launch_scratch_bytes(rows).unwrap(), tiles * 192 * 528);
        }
        let pointer = std::ptr::NonNull::<u32>::dangling().as_ptr().cast();
        let records = g.scratch_bytes(17).unwrap();
        validate_linear_launch(g, [pointer; 5], records, 17, 0).unwrap();
        assert!(validate_linear_launch(g, [pointer; 5], records - 1, 17, 0).is_err());
        for rows in [0, 4097, u32::MAX] {
            assert!(validate_linear_launch(g, [pointer; 5], records, rows, 0).is_err());
        }
        for rotation in [1, 4, u32::MAX] {
            assert!(validate_linear_launch(g, [pointer; 5], records, 17, rotation).is_err());
        }
        for missing in 0..5 {
            let mut pointers = [pointer; 5];
            pointers[missing] = std::ptr::null_mut();
            assert!(validate_linear_launch(g, pointers, records, 17, 0).is_err());
        }
        for (field, value) in [("input_dtype", json!("f16")), ("encoding", json!("trellis")),
            ("rotation_count", json!(4)), ("abi_version", json!(1)), ("abi_version", json!(null)),
            ("max_rows", json!(64)), ("input_features", json!(4096)),
            ("output_features", json!(4096)), ("sharded_side", json!(2))] {
            let mut bad = spec.clone();
            bad.geometry[field] = value;
            assert!(validate_entry(&bad, &entry).is_err(), "{field}");
        }
        for (pointer, field, value) in [(0, "shape", "[4]"), (1, "name", "weights"),
            (2, "dtype", "float16"), (3, "role", "scratch")] {
            let mut bad = entry.clone();
            bad["pointers"][pointer][field] = json!(value);
            assert!(validate_entry(&spec, &bad).is_err(), "{pointer}/{field}");
        }
        let mut bad = spec.clone();
        bad.pointers.swap(0, 1);
        assert!(validate_entry(&bad, &entry).is_err(), "pointer order");
        let mut bad = spec.clone();
        bad.scalar_kinds[0] = b'l';
        assert!(validate_entry(&bad, &entry).is_err(), "scalar kind");
        let mut bad = spec.clone();
        bad.scalar_kinds.pop();
        assert!(validate_entry(&bad, &entry).is_err(), "scalar count");
        let mut bad = entry.clone();
        bad["scalars"][1]["name"] = json!("groups");
        assert!(validate_entry(&spec, &bad).is_err(), "scalar name");
        let mut bad = entry.clone();
        bad["scalars"][0]["type"] = json!("int64");
        assert!(validate_entry(&spec, &bad).is_err(), "scalar type");
        let mut bad = spec.clone();
        bad.scratch.insert("records".into(), 0);
        assert!(validate_entry(&bad, &entry).is_err(), "non-empty scratch");
        let mut bad = spec.clone();
        bad.capacity_rows = 64;
        assert!(validate_entry(&bad, &entry).is_err(), "capacity_rows");
        for bad_name in [
            "exlr8_dense_mxfp8_k6144_n8192_s1",
            "other_dense_mxfp8_k6144_n8192_s1_a8",
            "exlr8_dense_mxfp8_k06144_n8192_s1_a8",
        ] {
            let mut bad = spec.clone();
            bad.name = bad_name.into();
            assert!(validate_entry(&bad, &entry).is_err(), "{bad_name}");
        }
    }

    #[test]
    fn checked_mxfp8_operands_reject_extent_alignment_device_flags_and_aliasing() {
        use crate::CuteafdDeviceBuffer as Buffer;
        let g = DenseGeometry { encoding: Encoding::Mxfp8A8, input_features: 128,
            output_features: 32, side: 1, max_rows: 4096 };
        let buffer = |address, bytes| Buffer { ptr: address as *mut c_void, bytes, device_id: 1, flags: 0 };
        for rows in [1, 16, 17, 2752, 4096] {
            let records = g.scratch_bytes(rows).unwrap() as usize;
            let quant = [buffer(0x1000usize, 8), buffer(0x100000, rows as usize * 128 * 2),
                buffer(0x10000000, records)];
            let project = [quant[0], buffer(0x20000000, 4096), buffer(0x30000000, 128),
                quant[2], buffer(0x40000000, rows as usize * 32 * 4)];
            validate_mxfp8_quantize(g, rows, quant, 1).unwrap();
            validate_mxfp8_project(g, rows, project, 1).unwrap();
            let narrow = [project[4], buffer(0x50000000, rows as usize * 32 * 2)];
            validate_mxfp8_narrow(g, rows, narrow, 1).unwrap();
            for index in 0..narrow.len() {
                for mutation in 0..6 {
                    let mut bad = narrow;
                    match mutation {
                        0 => bad[index].bytes -= 1,
                        1 => bad[index].ptr = std::ptr::null_mut(),
                        2 => bad[index].device_id = 0,
                        3 => bad[index].flags = 1,
                        4 => bad[index].ptr = ((bad[index].ptr as usize) + 1) as *mut c_void,
                        _ => bad[index].ptr = (usize::MAX - 7) as *mut c_void,
                    }
                    assert!(validate_mxfp8_narrow(g, rows, bad, 1).is_err(), "narrow {index}/{mutation}");
                }
            }
            let mut overlapping = narrow;
            overlapping[1].ptr = overlapping[0].ptr;
            assert!(validate_mxfp8_narrow(g, rows, overlapping, 1).is_err());
            for index in 0..quant.len() {
                for mutation in 0..6 {
                    let mut bad = quant;
                    match mutation {
                        0 => bad[index].bytes -= 1,
                        1 => bad[index].ptr = std::ptr::null_mut(),
                        2 => bad[index].device_id = 0,
                        3 => bad[index].flags = 1,
                        4 => bad[index].ptr = ((bad[index].ptr as usize) + 1) as *mut c_void,
                        _ => bad[index].ptr = (usize::MAX - 7) as *mut c_void,
                    }
                    assert!(validate_mxfp8_quantize(g, rows, bad, 1).is_err(), "quant {index}/{mutation}");
                }
            }
            for index in 0..project.len() {
                for mutation in 0..6 {
                    if index == 2 && mutation == 4 { continue; } // Byte scales have no stronger alignment.
                    let mut bad = project;
                    match mutation {
                        0 => bad[index].bytes -= 1,
                        1 => bad[index].ptr = std::ptr::null_mut(),
                        2 => bad[index].device_id = 0,
                        3 => bad[index].flags = 1,
                        4 => bad[index].ptr = ((bad[index].ptr as usize) + 1) as *mut c_void,
                        _ => bad[index].ptr = (usize::MAX - 7) as *mut c_void,
                    }
                    assert!(validate_mxfp8_project(g, rows, bad, 1).is_err(), "project {index}/{mutation}");
                }
            }
            for source in 0..2 {
                let mut bad = quant;
                bad[2].ptr = bad[source].ptr;
                assert!(validate_mxfp8_quantize(g, rows, bad, 1).is_err());
            }
            for source in 0..4 {
                let mut bad = project;
                bad[4].ptr = bad[source].ptr;
                assert!(validate_mxfp8_project(g, rows, bad, 1).is_err());
            }
            for invalid in [0, 4097, u32::MAX] {
                assert!(validate_mxfp8_quantize(g, invalid, quant, 1).is_err());
                assert!(validate_mxfp8_project(g, invalid, project, 1).is_err());
                assert!(validate_mxfp8_narrow(g, invalid, narrow, 1).is_err());
            }
            assert!(validate_mxfp8_narrow(g, rows, narrow, 0).is_err());
            assert!(validate_mxfp8_quantize(g, rows, quant, 0).is_err());
            assert!(validate_mxfp8_project(g, rows, project, 0).is_err());
        }
    }

    #[test]
    fn checked_mxfp8_dispatch_separates_quantization_from_sibling_projections() -> anyhow::Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        use crate::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let scalars = json!([{"name":"rows","type":"int32"},
            {"name":"rotation_id","type":"int32"},{"name":"cta_limit","type":"int32"}]);
        let manifest = json!({"programs":[
            {"name":"exlr8_dense_mxfp8_k128_n32_s1_a8","op":"dense_mxfp8",
                "capacity_rows":4096,"scratch_bytes_at_capacity":{},"scalars":scalars,
                "geometry":{"input_features":128,"output_features":32,"sharded_side":1,"encoding":"mxfp8",
                    "input_dtype":"bf16","rotation_count":1,"max_rows":4096,"abi_version":2},
                "pointers":[{"name":"rotated_inputs","dtype":"int64","shape":"[1]","role":"in"},
                    {"name":"payload","dtype":"uint8","shape":"[4096]","role":"in"},
                    {"name":"scales","dtype":"uint8","shape":"[128]","role":"in"},
                    {"name":"records","dtype":"uint8","shape":"[record_bytes]","role":"in"},
                    {"name":"output","dtype":"float32","shape":"[rows,32]","role":"out"}]},
            {"name":"exlr8_dense_quant_k128_bf16_a8","op":"dense_mxfp8_quant",
                "capacity_rows":4096,"scratch_bytes_at_capacity":{},"scalars":scalars,
                "geometry":{"input_features":128,"input_dtype":"bf16","rotation_count":1,"max_rows":4096,"abi_version":2},
                "pointers":[{"name":"rotated_inputs","dtype":"int64","shape":"[1]","role":"in"},
                    {"name":"records","dtype":"uint8","shape":"[record_bytes]","role":"out"}]}
        ]});
        fixture.register_programs(&library, manifest["programs"].as_array().unwrap())?;
        let path = fixture.directory().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        let names = manifest["programs"].as_array().unwrap();
        let op = Mxfp8A8::bind(&programs, names[0]["name"].as_str().unwrap(), names[1]["name"].as_str().unwrap())?;
        assert_eq!(fixture.events()?.matches('D').count(), 0);
        let mut buffers = Vec::new();
        for bytes in [8, 17 * 128 * 2, 2 * 4 * 528, 4096, 128, 17 * 32 * 4, 17 * 32 * 2] {
            buffers.push(library.alloc_device_buffer(bytes, crate::memory_ledger::Tag::workspace("fixture/mxfp8"))?);
        }
        library.copy_h2d(buffers[0], &(buffers[1].ptr as u64).to_le_bytes())?;
        // The CPU allocator marks host fallback for correct release accounting.
        // Only dispatch views simulate CUDA flags; keep the originals for free.
        let views = buffers.iter().map(|b| crate::CuteafdDeviceBuffer { flags: 0, ..*b }).collect::<Vec<_>>();
        // The no-math fixture observes dispatch only; it never emulates MXFP8.
        let ready = buffers[1].ptr as usize as u32;
        fixture.register_reply(&library, 0, ready, b'P')?;
        fixture.register_reply(&library, 1, ready, b'Q')?;
        let stream = library.cuda_stream_create()?;
        op.quantize(17, views[0], views[1], views[2], stream)?;
        for _ in 0..2 { op.project(17, views[0], views[3], views[4], views[2], views[5], stream)?; }
        assert_eq!(fixture.events()?.matches('Q').count(), 1);
        assert_eq!(fixture.events()?.matches('P').count(), 2);
        assert_eq!(fixture.events()?.matches('D').count(), 7);
        let values = [1.0f32, 1.00390625, -2.0078125, 0.33333334];
        let expected = [0x3f80u16, 0x3f80, 0xc000, 0x3eab];
        let source = values.iter().cycle().take(17 * 32)
            .flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
        library.copy_h2d(buffers[5], &source)?;
        op.narrow(17, views[5], views[6], stream)?;
        let mut actual = vec![0u8; 17 * 32 * 2];
        // SAFETY: `stream` produced `buffers[6]` and remains live on this device.
        unsafe { library.copy_d2h(&mut actual, buffers[6], stream)?; }
        for (index, bytes) in actual.chunks_exact(2).enumerate() {
            assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), expected[index % expected.len()]);
        }
        library.cuda_set_device(1)?;
        assert!(op.quantize(17, views[0], views[1], views[2], stream).is_err());
        assert!(op.project(17, views[0], views[3], views[4], views[2], views[5], stream).is_err());
        assert!(op.narrow(17, views[5], views[6], stream).is_err());
        library.cuda_set_device(0)?;
        assert_eq!(fixture.events()?.matches('Q').count(), 1);
        assert_eq!(fixture.events()?.matches('P').count(), 2);
        unsafe { library.cuda_stream_destroy(stream)?; }
        for buffer in &mut buffers { library.free_device_buffer(buffer)?; }
        Ok(())
    }

    fn mxfp8_live_manifest(twins: &[&str]) -> serde_json::Value {
        let scalars = json!([{"name":"rows","type":"int32"},
            {"name":"rotation_id","type":"int32"},{"name":"cta_limit","type":"int32"}]);
        let linear = json!({"name":"exlr8_dense_mxfp8_k128_n32_s1_a8","op":"dense_mxfp8",
            "capacity_rows":4096,"scratch_bytes_at_capacity":{},"scalars":scalars,
            "geometry":{"input_features":128,"output_features":32,"sharded_side":1,"encoding":"mxfp8",
                "input_dtype":"bf16","rotation_count":1,"max_rows":4096,"abi_version":2},
            "pointers":[{"name":"rotated_inputs","dtype":"int64","shape":"[1]","role":"in"},
                {"name":"payload","dtype":"uint8","shape":"[4096]","role":"in"},
                {"name":"scales","dtype":"uint8","shape":"[128]","role":"in"},
                {"name":"records","dtype":"uint8","shape":"[record_bytes]","role":"in"},
                {"name":"output","dtype":"float32","shape":"[rows,32]","role":"out"}]});
        let quant = json!({"name":"exlr8_dense_quant_k128_bf16_a8","op":"dense_mxfp8_quant",
            "capacity_rows":4096,"scratch_bytes_at_capacity":{},"scalars":scalars,
            "geometry":{"input_features":128,"input_dtype":"bf16","rotation_count":1,"max_rows":4096,"abi_version":2},
            "pointers":[{"name":"rotated_inputs","dtype":"int64","shape":"[1]","role":"in"},
                {"name":"records","dtype":"uint8","shape":"[record_bytes]","role":"out"}]});
        let mut programs = vec![linear.clone(), quant.clone()];
        for base in [linear, quant] {
            let name = format!("{}_live", base["name"].as_str().unwrap());
            if !twins.contains(&name.as_str()) { continue; }
            let mut twin = base.clone();
            twin["name"] = json!(name);
            twin["geometry"]["live_rows"] = json!(true);
            twin["pointers"].as_array_mut().unwrap().push(
                json!({"name":"live_rows_ptr","dtype":"int32","shape":"[1]","role":"in"}));
            programs.push(twin);
        }
        json!({"programs": programs})
    }

    #[test]
    fn mxfp8_binds_live_twins_as_a_validated_pair_and_never_falls_back() -> anyhow::Result<()> {
        let _ledger = crate::memory_ledger::test_guard();
        use crate::native_library_lifetime_fixture::Fixture;
        const LINEAR: &str = "exlr8_dense_mxfp8_k128_n32_s1_a8";
        const QUANT: &str = "exlr8_dense_quant_k128_bf16_a8";
        const LINEAR_LIVE: &str = "exlr8_dense_mxfp8_k128_n32_s1_a8_live";
        const QUANT_LIVE: &str = "exlr8_dense_quant_k128_bf16_a8_live";
        let bind = |twins: &[&str], corrupt: Option<&str>, test: &dyn Fn(&Fixture, &crate::NativeLibrary,
            anyhow::Result<Mxfp8A8<'_>>) -> anyhow::Result<()>| -> anyhow::Result<()> {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.immediate_copies(&library)?;
            let mut manifest = mxfp8_live_manifest(twins);
            if let Some(field) = corrupt {
                let twin = manifest["programs"].as_array_mut().unwrap().iter_mut()
                    .find(|p| p["name"] == LINEAR_LIVE).unwrap();
                match field {
                    "pointer" => { twin["pointers"].as_array_mut().unwrap().pop(); }
                    _ => { twin["geometry"][field] = json!("prefill"); }
                }
            }
            fixture.register_programs(&library, manifest["programs"].as_array().unwrap())?;
            let path = fixture.directory().join("PROGRAMS.json");
            std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
            let programs = match library.programs()?.with_manifest(&path) {
                Ok(programs) => programs,
                Err(error) => return test(&fixture, &library, Err(error)),
            };
            test(&fixture, &library, Mxfp8A8::bind(&programs, LINEAR, QUANT).map_err(anyhow::Error::from))
        };
        // No twins, or only one: loads exact, reports both/the absent name, refuses live launches.
        for (twins, missing) in [(&[][..], vec![LINEAR_LIVE, QUANT_LIVE]), (&[LINEAR_LIVE][..], vec![QUANT_LIVE]),
            (&[QUANT_LIVE][..], vec![LINEAR_LIVE])] {
            bind(twins, None, &|fixture, library, op| {
                let op = op?;
                assert!(!op.has_live());
                assert_eq!(op.missing_live(), missing.as_slice());
                let mut buffers = Vec::new();
                for bytes in [8, 17 * 128 * 2, 2 * 4 * 528, 4096, 128, 17 * 32 * 4, 17 * 32 * 2, 16] {
                    buffers.push(library.alloc_device_buffer(bytes, crate::memory_ledger::Tag::workspace("fixture/mxfp8"))?);
                }
                let views = buffers.iter().map(|b| crate::CuteafdDeviceBuffer { flags: 0, ..*b }).collect::<Vec<_>>();
                let live = views[7].ptr.cast_const().cast::<u32>();
                let stream = library.cuda_stream_create()?;
                let err = op.quantize_live(17, views[0], views[1], views[2], live, stream).unwrap_err();
                assert!(err.to_string().contains("_live twins"), "{err}");
                let err = op.project_live(17, views[0], views[3], views[4], views[2], views[5], live, stream).unwrap_err();
                assert!(err.to_string().contains("_live twins"), "{err}");
                assert_eq!(fixture.events()?.matches('Q').count() + fixture.events()?.matches('P').count(), 0);
                unsafe { library.cuda_stream_destroy(stream)?; }
                for buffer in &mut buffers { library.free_device_buffer(buffer)?; }
                Ok(())
            })?;
        }
        // Both twins: bound, and the bucket launches dispatch the twins, not the exact programs.
        bind(&[LINEAR_LIVE, QUANT_LIVE], None, &|fixture, library, op| {
            let op = op?;
            assert!(op.has_live() && op.missing_live().is_empty());
            let mut buffers = Vec::new();
            for bytes in [8, 17 * 128 * 2, 2 * 4 * 528, 4096, 128, 17 * 32 * 4, 17 * 32 * 2, 16] {
                buffers.push(library.alloc_device_buffer(bytes, crate::memory_ledger::Tag::workspace("fixture/mxfp8"))?);
            }
            library.copy_h2d(buffers[0], &(buffers[1].ptr as u64).to_le_bytes())?;
            let views = buffers.iter().map(|b| crate::CuteafdDeviceBuffer { flags: 0, ..*b }).collect::<Vec<_>>();
            let ready = buffers[1].ptr as usize as u32;
            for (index, event) in [(0, b'P'), (1, b'Q'), (2, b'p'), (3, b'q')] {
                fixture.register_reply(library, index, ready, event)?;
            }
            let live = views[7].ptr.cast_const().cast::<u32>();
            let stream = library.cuda_stream_create()?;
            op.quantize_live(17, views[0], views[1], views[2], live, stream)?;
            op.project_live(17, views[0], views[3], views[4], views[2], views[5], live, stream)?;
            let events = fixture.events()?;
            assert_eq!((events.matches('q').count(), events.matches('p').count()), (1, 1), "{events}");
            assert_eq!((events.matches('Q').count(), events.matches('P').count()), (0, 0), "{events}");
            // The live word must be aligned and outside every written operand.
            let misaligned = live.cast::<u8>().wrapping_add(2).cast::<u32>();
            assert!(op.quantize_live(17, views[0], views[1], views[2], misaligned, stream).is_err());
            assert!(op.quantize_live(17, views[0], views[1], views[2], std::ptr::null(), stream).is_err());
            let inside = views[5].ptr.cast_const().cast::<u32>();
            assert!(op.project_live(17, views[0], views[3], views[4], views[2], views[5], inside, stream).is_err());
            unsafe { library.cuda_stream_destroy(stream)?; }
            for buffer in &mut buffers { library.free_device_buffer(buffer)?; }
            Ok(())
        })?;
        // A twin that is not the exact ABI plus a trailing live_rows_ptr fails the bind.
        for (field, needle) in [("pointer", "live_rows_ptr"), ("route", "geometry route")] {
            bind(&[LINEAR_LIVE, QUANT_LIVE], Some(field), &|_, _, op| {
                let err = op.err().expect("a malformed twin fails closed");
                assert!(format!("{err:#}").contains(needle), "{field}: {err:#}");
                Ok(())
            })?;
        }
        Ok(())
    }
}
