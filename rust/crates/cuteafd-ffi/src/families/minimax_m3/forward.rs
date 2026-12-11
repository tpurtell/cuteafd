//! Checked launch contracts for the native MiniMax residual/router/KV producers.
use super::{bytes, invalid, validate_buffers, KvLayout, Result};
use cuteafd_core::KV_BMS_WRITER_POINTERS as BMS_WRITER_POINTERS;
#[cfg(test)]
use super::kv_plane_record_bytes;
use crate::{programs::{Program, ProgramSpec, Programs, Scalar}, CuteafdDeviceBuffer as Buffer};
use std::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind { ResidualNorm, RouterScores, KvPack, KvPackHeads }
impl Kind {
    pub const ALL: [Self; 3] = [Self::ResidualNorm, Self::RouterScores, Self::KvPack];
    pub const HEADS: [Self; 3] = [Self::ResidualNorm, Self::RouterScores, Self::KvPackHeads];
    fn kv_heads(self) -> Option<u32> {
        match self { Self::KvPack => Some(4), Self::KvPackHeads => Some(2), _ => None }
    }
    fn op(self) -> &'static str {
        if self == Self::KvPackHeads { "minimax_kv_pack" } else { self.name() }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::ResidualNorm => "minimax_residual_norm",
            Self::RouterScores => "minimax_router_scores",
            Self::KvPack => "minimax_kv_pack",
            Self::KvPackHeads => "minimax_kv_pack_h2",
        }
    }
    pub fn export_name(self, layout: KvLayout) -> String {
        format!("{}{}", self.name(), if self.kv_heads().is_some() { layout.suffix() } else { "" })
    }
    pub(super) fn from_export_name(name: &str) -> Option<(Self, KvLayout)> {
        let (base, layout) = KvLayout::split_export_name(name);
        let kind = Self::ALL.into_iter().chain([Self::KvPackHeads]).find(|k| base == k.name())?;
        (layout == KvLayout::Fp8 || kind.kv_heads().is_some()).then_some((kind, layout))
    }
    fn names(self) -> &'static [&'static str] {
        match self {
            Self::ResidualNorm => &["x", "weight", "bias", "cos", "sin", "positions", "out"],
            Self::RouterScores => &["x", "weight", "logits"],
            Self::KvPack | Self::KvPackHeads => &["k", "v", "slots", "key_cache", "value_cache"],
        }
    }
    /// Every operand of this kind's export over `layout`: a BMS writer appends
    /// the shared GQA writer operands ([`cuteafd_core::KV_BMS_WRITER_POINTERS`]) to its K1 writer's,
    /// and rotated `i4mr` appends its per-layer `k_signs` and `v_signs` sign tables (`int32[4]`).
    pub fn pointer_names(self, layout: KvLayout) -> Vec<&'static str> {
        let bms = self.kv_heads().is_some() && layout.bms().is_some();
        let rht = self.kv_heads().is_some() && layout == KvLayout::Bms(cuteafd_core::GqaBmsKvLayout::I4mr);
        self.names().iter().copied()
            .chain(BMS_WRITER_POINTERS.iter().copied().filter(|_| bms))
            .chain(["k_signs", "v_signs"].into_iter().filter(|_| rht))
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForwardLayout { pub kind: Kind, pub rows: u32, pub kv_layout: KvLayout }
impl ForwardLayout {
    pub fn from_spec(spec: &ProgramSpec) -> Result<Self> {
        let (kind, kv_layout) = Kind::from_export_name(&spec.name)
            .ok_or_else(|| invalid("unknown forward producer"))?;
        let g = &spec.geometry;
        let geometry = match kind {
            Kind::ResidualNorm => g["width"] == 6144 && g["heads"] == 1
                && g["eps"].as_f64() == Some(1e-6) && g["zero_centered"] == true
                && g["subtract_mean"] == false && g["bias"] == false && g["rotary"] == 0,
            Kind::RouterScores => g["hidden"] == 6144 && g["experts"] == 128,
            Kind::KvPack | Kind::KvPackHeads => g["heads"] == kind.kv_heads().unwrap() && g["head_dim"] == 128 && g["page_rows"] == 64
                && kv_layout.matches_geometry(g, kind.kv_heads().unwrap() as usize)
                && kv_layout.bms_channels(kind.kv_heads().unwrap() as usize)
                    .is_none_or(|channels| g["staging_channels"] == channels),
        };
        // A BMS writer takes `staging_slot_stride` and `launch_rows_stride` (`i64`) after `rows`.
        let scalars: &[u8] = if kind.kv_heads().is_some() && kv_layout.bms().is_some() { b"ill" } else { b"i" };
        if !geometry || spec.capacity_rows == 0 || spec.capacity_rows > 4096
            || spec.scalar_kinds != scalars || !spec.scratch.is_empty()
            || spec.pointers.iter().map(String::as_str).ne(kind.pointer_names(kv_layout)) {
            return Err(invalid("forward producer geometry, capacity or ABI"));
        }
        Ok(Self { kind, rows: spec.capacity_rows, kv_layout })
    }
    fn validate<const N: usize>(self, rows: usize, items: [(Buffer, usize); N],
        align: [usize; N], writable: &[usize]) -> Result<[Buffer; N]> {
        if rows == 0 || rows > self.rows as usize { return Err(invalid("forward producer live rows")); }
        validate_buffers(&items, &align, writable).map_err(invalid)?;
        Ok(items.map(|(buffer, _)| buffer))
    }
    fn norm(self, b: NormBatch) -> Result<[Buffer; 7]> {
        if self.kind != Kind::ResidualNorm { return Err(invalid("not a residual norm")); }
        // The shared affine norm ABI retains unused operands. Reuse the weight
        // for them: the specialization never reads bias/tables/positions.
        self.validate(b.rows, [(b.input, bytes(b.rows, 6144 * 4)?), (b.weight, 6144 * 2),
            (b.weight, 0), (b.weight, 0), (b.weight, 0), (b.weight, 0),
            (b.output, bytes(b.rows, 6144 * 2)?)], [16; 7], &[6])
    }
    fn router(self, b: RouterBatch) -> Result<[Buffer; 3]> {
        if self.kind != Kind::RouterScores { return Err(invalid("not router scores")); }
        self.validate(b.rows, [(b.input, bytes(b.rows, 6144 * 2)?), (b.weight, 128 * 6144 * 4),
            (b.output, bytes(b.rows, 128 * 4)?)], [16; 3], &[2])
    }
    fn kv(self, b: KvBatch) -> Result<Vec<Buffer>> {
        let h = self.kind.kv_heads().ok_or_else(|| invalid("not a KV producer"))? as usize;
        let rotated = self.kv_layout == KvLayout::Bms(cuteafd_core::GqaBmsKvLayout::I4mr);
        if b.pool_pages == 0
            || self.kv_layout == KvLayout::Bms(cuteafd_core::GqaBmsKvLayout::I8I4mr)
            || b.bms.is_some() != self.kv_layout.bms().is_some()
            || b.rht_signs.is_some() != rotated
        {
            return Err(invalid("KV producer geometry or BMS staging operands"));
        }
        let [k, v] = self.kv_layout.page_bytes(h);
        let base = [(b.key, bytes(b.rows, h * 256)?), (b.value, bytes(b.rows, h * 256)?),
            (b.slots, bytes(b.rows, 8)?),
            (b.key_cache, bytes(b.pool_pages, k)?),
            (b.value_cache, bytes(b.pool_pages, v)?)];
        let (Some(bms), Some(channels)) = (b.bms, self.kv_layout.bms_channels(h)) else {
            return Ok(self.validate(b.rows, base, [16; 5], &[3, 4])?.to_vec());
        };
        let [key, value, slots, key_cache, value_cache] = base;
        // The writer's strides (`gqa_bms_seal.py` host checks): a non-negative 16 B multiple
        // between request slots of at least one slot's 64 rows, and `C` between launch rows
        // in prefill or 0 in decode and verify (no launch rows written).
        let c = i64::try_from(channels).map_err(|_| invalid("BMS channels"))?;
        if bms.staging_slot_stride < 64 * c || bms.staging_slot_stride % 8 != 0
            || (bms.launch_rows_stride != 0 && bms.launch_rows_stride != c) {
            return Err(invalid("BMS staging slot stride or launch rows stride"));
        }
        // The staging view is this layer's open pages from the first request slot: at
        // least one slot's 64 rows (`[slot][layer][64][C]`, slots `staging_slot_stride` apart).
        if let Some(signs) = b.rht_signs {
            Ok(self.validate(b.rows, [key, value, slots, key_cache, value_cache,
                (bms.staging, bytes(64, channels * 2)?), (bms.staging_slots, bytes(b.rows, 4)?),
                (bms.rows, bytes(b.rows, channels * 2)?), (signs.k_signs, 16), (signs.v_signs, 16)],
                [16, 16, 16, 16, 16, 16, 4, 16, 4, 4], &[3, 4, 5, 7])?.to_vec())
        } else {
            Ok(self.validate(b.rows, [key, value, slots, key_cache, value_cache,
                (bms.staging, bytes(64, channels * 2)?), (bms.staging_slots, bytes(b.rows, 4)?),
                (bms.rows, bytes(b.rows, channels * 2)?)], [16, 16, 16, 16, 16, 16, 4, 16], &[3, 4, 5, 7])?.to_vec())
        }
    }
}

/// The exported scalars: `rows`, and a BMS writer's `staging_slot_stride` and
/// `launch_rows_stride` after it ([`ForwardLayout::from_spec`]'s kinds).
fn scalar_metadata(layout: ForwardLayout) -> serde_json::Value {
    let mut scalars = vec![serde_json::json!({"name": "rows", "type": "int32"})];
    if layout.kind.kv_heads().is_some() && layout.kv_layout.bms().is_some() {
        scalars.extend([serde_json::json!({"name": "staging_slot_stride", "type": "int64"}),
            serde_json::json!({"name": "launch_rows_stride", "type": "int64"})]);
    }
    serde_json::Value::Array(scalars)
}

pub fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<ForwardLayout> {
    let layout = ForwardLayout::from_spec(spec)?;
    let h = layout.kind.kv_heads().unwrap_or(0);
    let [k, v] = if h != 0 { layout.kv_layout.plane_shapes("pages", h as usize) }
        else { [String::new(), String::new()] };
    let mut kv = vec![("bfloat16", format!("[rows,{h},128]"), "in"),
        ("bfloat16", format!("[rows,{h},128]"), "in"),
        ("int64", "[rows] (physical slots; negative skips writes)".into(), "in"),
        (layout.kv_layout.cache_dtype(), k, "out"),
        (layout.kv_layout.cache_dtype(), v, "out")];
    if let Some(channels) = layout.kv_layout.bms_channels(h as usize) {
        kv.extend([("bfloat16", format!("[slots,64,{channels}] (layer open pages)"), "out"),
            ("int32", "[rows] (staging slot; -1 skips staging)".into(), "in"),
            ("bfloat16", format!("[rows,{channels}]"), "out")]);
        if layout.kv_layout == KvLayout::Bms(cuteafd_core::GqaBmsKvLayout::I4mr) {
            kv.extend([("int32", "[4]".into(), "in"), ("int32", "[4]".into(), "in")]);
        }
    }
    let kv_refs = kv.iter().map(|(d, s, r)| (*d, s.as_str(), *r)).collect::<Vec<_>>();
    let operands: &[(&str, &str, &str)] = match layout.kind {
        Kind::ResidualNorm => &[("float32", "[rows,1,6144]", "in"), ("bfloat16", "[6144]", "in"),
            ("bfloat16", "[6144] (ignored unless bias)", "in"),
            ("bfloat16", "[positions,0] (ignored unless rotary)", "in"),
            ("bfloat16", "[positions,0] (ignored unless rotary)", "in"),
            ("int64", "[rows] (ignored unless rotary)", "in"), ("bfloat16", "[rows,1,6144]", "out")],
        Kind::RouterScores => &[("bfloat16", "[rows,6144]", "in"),
            ("float32", "[128,6144]", "in"), ("float32", "[rows,128]", "out")],
        Kind::KvPack | Kind::KvPackHeads => &kv_refs,
    };
    let pointers = entry["pointers"].as_array().ok_or_else(|| invalid("forward pointer metadata"))?;
    if entry["op"] != layout.kind.op() || pointers.len() != operands.len()
        || pointers.iter().zip(layout.kind.pointer_names(layout.kv_layout).iter().zip(operands))
            .any(|(p, (name, (dtype, shape, role)))| p["name"] != *name || p["dtype"] != *dtype
                || p["shape"] != *shape || p["role"] != *role)
        || entry["scalars"] != scalar_metadata(layout) {
        return Err(invalid("forward exported operand or operation contract"));
    }
    Ok(layout)
}

#[derive(Clone, Copy)]
pub struct NormBatch { pub rows: usize, pub input: Buffer, pub weight: Buffer, pub output: Buffer }
#[derive(Clone, Copy)]
pub struct RouterBatch { pub rows: usize, pub input: Buffer, pub weight: Buffer, pub output: Buffer }
#[derive(Clone, Copy)]
pub struct KvBatch {
    pub rows: usize,
    pub pool_pages: usize,
    pub key: Buffer,
    pub value: Buffer,
    pub slots: Buffer,
    pub key_cache: Buffer,
    pub value_cache: Buffer,
    /// A BMS writer's staging operands (absent for every K1 record).
    pub bms: Option<BmsWriterBatch>,
    /// Per-layer RHT-128 K and V sign tables (required iff `kv_layout == i4mr`).
    pub rht_signs: Option<super::RhtSigns>,
}

/// A BMS record writer's operands after its K1 writer's ([`cuteafd_core::KV_BMS_WRITER_POINTERS`]), in agy's
/// locked MiniMax ABI: every buffer row-major with `[K | V]` rows of `C` BF16 channels
/// (`[V]` for `i8:i4m`), like every GQA family's.
#[derive(Clone, Copy)]
pub struct BmsWriterBatch {
    /// This layer's open-page staging from request slot 0 (`[slot][layer][64][C]`).
    pub staging: Buffer,
    /// Each row's staging slot, `i32`; `-1` writes the row without staging it.
    pub staging_slots: Buffer,
    /// The launch's BF16 BMS rows (`[rows][C]`), read by prefill seals.
    pub rows: Buffer,
    /// BF16 elements between request slots of the staging (`layers x 64 x C`).
    pub staging_slot_stride: i64,
    /// BF16 elements between launch rows: `C` in prefill, 0 in decode (no launch rows written).
    pub launch_rows_stride: i64,
}

pub struct ForwardProducer<'a> { program: Program<'a>, pub layout: ForwardLayout }
impl<'a> ForwardProducer<'a> {
    pub fn bind(programs: &'a Programs<'a>, kind: Kind) -> Result<Self> {
        Self::bind_for_layout(programs, kind, KvLayout::Fp8)
    }
    pub fn bind_for_layout(programs: &'a Programs<'a>, kind: Kind, kv_layout: KvLayout) -> Result<Self> {
        let name = kind.export_name(kv_layout);
        let spec = programs.spec(&name).map_err(|e| invalid(e.to_string()))?;
        let layout = ForwardLayout::from_spec(spec)?;
        let program = programs.program(&name, &kind.pointer_names(kv_layout)).map_err(|e| invalid(e.to_string()))?;
        Ok(Self { program, layout })
    }
    /// # Safety
    /// Storage and stream must remain live through queued work and graph use.
    pub unsafe fn norm(&self, batch: NormBatch, stream: *mut c_void) -> Result<()> {
        let buffers = self.layout.norm(batch)?;
        // SAFETY: host extents/devices/aliases checked; caller retains storage.
        unsafe { self.program.launch(&buffers.map(|b| b.ptr), &[Scalar::I32(batch.rows as i32)], stream) }
            .map_err(|e| invalid(e.to_string()))
    }
    /// # Safety
    /// Storage and stream must remain live through queued work and graph use.
    pub unsafe fn router(&self, batch: RouterBatch, stream: *mut c_void) -> Result<()> {
        let buffers = self.layout.router(batch)?;
        // SAFETY: host extents/devices/aliases checked; caller retains storage.
        unsafe { self.program.launch(&buffers.map(|b| b.ptr), &[Scalar::I32(batch.rows as i32)], stream) }
            .map_err(|e| invalid(e.to_string()))
    }
    /// # Safety
    /// Nonnegative slots must be unique and address the scaled cache. Retain all storage
    /// and stream through queued work and graph use. Negative slots skip writes.
    pub unsafe fn kv(&self, batch: KvBatch, stream: *mut c_void) -> Result<()> {
        let buffers = self.layout.kv(batch)?;
        let pointers = buffers.iter().map(|b| b.ptr).collect::<Vec<_>>();
        let mut scalars = vec![Scalar::I32(batch.rows as i32)];
        if let Some(bms) = batch.bms {
            scalars.extend([Scalar::I64(bms.staging_slot_stride), Scalar::I64(bms.launch_rows_stride)]);
        }
        // SAFETY: host extents/devices/aliases checked; device indices and lifetimes are caller-owned.
        unsafe { self.program.launch(&pointers, &scalars, stream) }
            .map_err(|e| invalid(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn buffer(i: usize) -> Buffer {
        Buffer { ptr: ((i + 1) * 0x100000000usize) as *mut c_void, bytes: 1 << 30, device_id: 0, flags: 0 }
    }
    fn spec(kind: Kind) -> ProgramSpec {
        let geometry = match kind {
            Kind::ResidualNorm => serde_json::json!({"width":6144,"heads":1,"eps":1e-6,
                "zero_centered":true,"subtract_mean":false,"bias":false,"rotary":0}),
            Kind::RouterScores => serde_json::json!({"hidden":6144,"experts":128}),
            Kind::KvPack | Kind::KvPackHeads => serde_json::json!({"heads":kind.kv_heads().unwrap(),"head_dim":128,"page_rows":64,
                "record_bytes":kv_plane_record_bytes(kind.kv_heads().unwrap() as usize),"scale_offset":crate::families::minimax_m3::kv_scale_offset(kind.kv_heads().unwrap() as usize),"scale_stride":crate::families::minimax_m3::kv_scale_stride(kind.kv_heads().unwrap() as usize)}),
        };
        ProgramSpec { name: kind.name().into(), pointers: kind.names().iter().map(|s| (*s).into()).collect(),
            scalar_kinds: b"i".to_vec(), scratch: Default::default(), capacity_rows: 4096, geometry }
    }
    #[test]
    fn bf16_writer_accepts_only_native_plane_contract() {
        for kind in [Kind::KvPack, Kind::KvPackHeads] {
            let heads = kind.kv_heads().unwrap();
            let mut export = spec(kind);
            export.name = kind.export_name(KvLayout::Bf16);
            export.geometry["kv_format"] = "bf16".into();
            export.geometry["record_bytes"] = (heads * 256).into();
            export.geometry["value_record_bytes"] = (heads * 256).into();
            for field in ["scale_offset", "scale_stride"] {
                export.geometry.as_object_mut().unwrap().remove(field);
            }
            let shapes = [format!("[rows,{heads},128]"), format!("[rows,{heads},128]"),
                "[rows] (physical slots; negative skips writes)".into(),
                format!("[pages,64,{heads},128]"), format!("[pages,64,{heads},128]")];
            let entry = serde_json::json!({"op":kind.op(),
                "scalars":[{"name":"rows","type":"int32"}],
                "pointers":kind.names().iter().zip(shapes).enumerate().map(|(i,(name,shape))|
                    serde_json::json!({"name":name,"shape":shape,
                        "dtype":if i == 2 {"int64"} else {"bfloat16"},
                        "role":if i >= 3 {"out"} else {"in"}})).collect::<Vec<_>>()});
            assert_eq!(validate_entry(&export, &entry).unwrap().kv_layout, KvLayout::Bf16);
            let mut wrong = entry.clone();
            wrong["pointers"][3]["dtype"] = "uint8".into();
            assert!(validate_entry(&export, &wrong).is_err());
            wrong = entry;
            wrong["pointers"][4]["shape"] = format!("[pages,64,{}]", heads*256).into();
            assert!(validate_entry(&export, &wrong).is_err());
        }
    }

    #[test]
    fn integer_writer_checks_independent_k_and_v_record_geometry() {
        use cuteafd_core::GqaPlaneIntKvLayout::*;
        for (kind, i8_bytes, i4_bytes) in [(Kind::KvPack, 544, 288), (Kind::KvPackHeads, 272, 144)] {
            for (layout, k, v) in [(I8, i8_bytes, i8_bytes), (I8I4, i8_bytes, i4_bytes), (I4, i4_bytes, i4_bytes)] {
                let mut export = spec(kind);
                export.name = format!("{}{}", kind.name(), layout.program_suffix());
                export.geometry["kv_format"] = serde_json::json!(layout.label());
                export.geometry["record_bytes"] = serde_json::json!(k);
                export.geometry["value_record_bytes"] = serde_json::json!(v);
                for field in ["scale_offset", "scale_stride"] {
                    export.geometry.as_object_mut().unwrap().remove(field);
                }
                assert_eq!(ForwardLayout::from_spec(&export).unwrap().kv_layout, KvLayout::Integer(layout));
                assert!(matches!(super::super::entry_validator(&export.name), Some(super::super::EntryValidator::Forward)));
                let mut wrong = export.clone();
                wrong.geometry["value_record_bytes"] = serde_json::json!(v + 16);
                assert!(ForwardLayout::from_spec(&wrong).is_err());
                wrong = export.clone();
                wrong.geometry["kv_format"] = serde_json::json!("fp8");
                assert!(ForwardLayout::from_spec(&wrong).is_err());
                wrong = export.clone();
                wrong.name.push_str("_extra");
                assert!(ForwardLayout::from_spec(&wrong).is_err());
            }
        }
    }

    #[test]
    fn bms_writers_append_staging_operands_and_check_header_pages() {
        use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout::*};
        for kind in [Kind::KvPack, Kind::KvPackHeads] {
            let heads = kind.kv_heads().unwrap() as usize;
            for record in [I4m, I8I4m, I4mr] {
                let layout = KvLayout::Bms(record);
                let [k, v] = BmsPageLayout::gqa_planes(record, heads, 128, 64);
                let channels = record.channels(heads, 128, 128);
                let mut export = spec(kind);
                export.name = kind.export_name(layout);
                export.pointers = kind.pointer_names(layout).iter().map(|&p| p.into()).collect();
                export.scalar_kinds = b"ill".to_vec();
                for (key, value) in [("record_bytes", k.record), ("value_record_bytes", v.record),
                    ("key_header_bytes", k.header), ("value_header_bytes", v.header),
                    ("bms_version", cuteafd_core::KV_BMS_PAGE_VERSION as usize), ("staging_channels", channels)] {
                    export.geometry[key] = value.into();
                }
                export.geometry["kv_format"] = record.label().into();
                if record == I4mr {
                    export.geometry["base_layout"] = "i4m".into();
                    export.geometry["rht_layout_version"] = (cuteafd_core::RHT_LAYOUT_VERSION as usize).into();
                    export.geometry["rht_block"] = super::super::RHT_BLOCK.into();
                }
                for field in ["scale_offset", "scale_stride"] { export.geometry.as_object_mut().unwrap().remove(field); }
                assert_eq!(kind.pointer_names(layout)[5..8], *cuteafd_core::KV_BMS_WRITER_POINTERS);
                let mut shapes = vec![format!("[rows,{heads},128]"), format!("[rows,{heads},128]"),
                    "[rows] (physical slots; negative skips writes)".into(),
                    format!("[pages,{}] BMS pages", k.stride()), format!("[pages,{}] BMS pages", v.stride()),
                    format!("[slots,64,{channels}] (layer open pages)"), "[rows] (staging slot; -1 skips staging)".into(),
                    format!("[rows,{channels}]")];
                let mut dtypes = vec!["bfloat16", "bfloat16", "int64", "uint8", "uint8", "bfloat16", "int32", "bfloat16"];
                let mut roles = vec!["in", "in", "in", "out", "out", "out", "in", "out"];
                if record == I4mr {
                    assert_eq!(&kind.pointer_names(layout)[8..], &["k_signs", "v_signs"]);
                    shapes.extend(["[4]".into(), "[4]".into()]);
                    dtypes.extend(["int32", "int32"]);
                    roles.extend(["in", "in"]);
                } else {
                    assert_eq!(kind.pointer_names(layout).len(), 8);
                }
                let scalars = serde_json::json!([{"name":"rows","type":"int32"},
                    {"name":"staging_slot_stride","type":"int64"}, {"name":"launch_rows_stride","type":"int64"}]);
                let entry = serde_json::json!({"op": kind.op(), "scalars": scalars,
                    "pointers": (0..shapes.len()).map(|i| serde_json::json!({"name": kind.pointer_names(layout)[i],
                        "dtype": dtypes[i], "shape": shapes[i], "role": roles[i]})).collect::<Vec<_>>()});
                let got = validate_entry(&export, &entry).unwrap();
                assert_eq!(got.kv_layout, layout);
                // The manifest's scalar metadata names both strides (SparkInfer's 3-scalar
                // writers); a 1-scalar entry, or one missing either stride, is not this ABI.
                for wrong_scalars in [serde_json::json!([{"name":"rows","type":"int32"}]),
                    serde_json::json!([{"name":"rows","type":"int32"}, {"name":"staging_slot_stride","type":"int64"}]),
                    serde_json::json!([{"name":"rows","type":"int32"}, {"name":"launch_rows_stride","type":"int64"},
                        {"name":"staging_slot_stride","type":"int64"}])] {
                    let mut wrong = entry.clone(); wrong["scalars"] = wrong_scalars;
                    assert!(validate_entry(&export, &wrong).is_err());
                }
                let mut wrong = export.clone(); wrong.geometry["staging_channels"] = (channels * 2).into();
                assert!(ForwardLayout::from_spec(&wrong).is_err());
                let mut wrong = export.clone(); wrong.pointers.truncate(5);
                assert!(ForwardLayout::from_spec(&wrong).is_err(), "a BMS writer without staging operands");
                for kinds in [&b"i"[..], b"il"] {
                    let mut wrong = export.clone(); wrong.scalar_kinds = kinds.to_vec();
                    assert!(ForwardLayout::from_spec(&wrong).is_err(), "a BMS writer without both strides");
                }
                let rht_signs = (record == I4mr).then(|| super::super::RhtSigns {
                    k_signs: Buffer { bytes: 16, ..buffer(8) },
                    v_signs: Buffer { bytes: 16, ..buffer(9) },
                });
                let batch = KvBatch { rows: 7, pool_pages: 11, key: buffer(0), value: buffer(1), slots: buffer(2),
                    key_cache: Buffer { bytes: 11 * k.stride(), ..buffer(3) }, value_cache: Buffer { bytes: 11 * v.stride(), ..buffer(4) },
                    bms: Some(BmsWriterBatch { staging: buffer(5), staging_slots: buffer(6), rows: buffer(7),
                        staging_slot_stride: 64 * channels as i64, launch_rows_stride: channels as i64 }),
                    rht_signs };
                assert_eq!(got.kv(batch).unwrap().len(), if record == I4mr { 10 } else { 8 });
                assert!(got.kv(KvBatch { bms: None, ..batch }).is_err());
                if record == I4mr {
                    assert!(got.kv(KvBatch { rht_signs: None, ..batch }).is_err(), "i4mr writer requires signs");
                    let short_sign = super::super::RhtSigns {
                        k_signs: Buffer { bytes: 15, ..buffer(8) },
                        v_signs: Buffer { bytes: 16, ..buffer(9) },
                    };
                    assert!(got.kv(KvBatch { rht_signs: Some(short_sign), ..batch }).is_err());
                } else {
                    assert!(got.kv(KvBatch { rht_signs: Some(super::super::RhtSigns { k_signs: buffer(8), v_signs: buffer(9) }), ..batch }).is_err());
                }
                // Strides: launch rows exactly `C` apart in prefill or 0 in decode; slots a 16 B
                // multiple holding at least one slot's 64 rows.
                let decode = BmsWriterBatch { launch_rows_stride: 0, ..batch.bms.unwrap() };
                assert!(got.kv(KvBatch { bms: Some(decode), ..batch }).is_ok());
                for (slot, rows) in [(64 * channels as i64, channels as i64 * 2), (64 * channels as i64, channels as i64 / 2),
                    (64 * channels as i64 - 8, channels as i64), (64 * channels as i64 + 4, channels as i64), (-8, 0)] {
                    let wrong = BmsWriterBatch { staging_slot_stride: slot, launch_rows_stride: rows, ..batch.bms.unwrap() };
                    assert!(got.kv(KvBatch { bms: Some(wrong), ..batch }).is_err(), "{slot} {rows}");
                }
                let short = BmsWriterBatch { rows: Buffer { bytes: 7 * channels * 2 - 1, ..buffer(7) }, ..batch.bms.unwrap() };
                assert!(got.kv(KvBatch { bms: Some(short), ..batch }).is_err());
                let pages = KvBatch { key_cache: Buffer { bytes: 11 * 64 * k.record, ..buffer(3) }, ..batch };
                assert_eq!(got.kv(pages).is_ok(), k.header == 0, "BMS pools carry each page's headers");
                // A K1 writer never takes staging operands.
                let k1 = ForwardLayout::from_spec(&spec(kind)).unwrap();
                assert!(k1.kv(KvBatch { key_cache: buffer(3), value_cache: buffer(4), ..batch }).is_err());
            }
            // MiniMax i8:i4mr KV pack is refused fail-closed.
            let bad_layout = KvLayout::Bms(I8I4mr);
            let [k, v] = BmsPageLayout::gqa_planes(I8I4mr, heads, 128, 64);
            let mut bad = spec(kind);
            bad.name = kind.export_name(bad_layout);
            bad.pointers = kind.pointer_names(bad_layout).iter().map(|&p| p.into()).collect();
            bad.scalar_kinds = b"ill".to_vec();
            bad.geometry["kv_format"] = "i8:i4mr".into();
            bad.geometry["record_bytes"] = k.record.into();
            bad.geometry["value_record_bytes"] = v.record.into();
            bad.geometry["key_header_bytes"] = k.header.into();
            bad.geometry["value_header_bytes"] = v.header.into();
            bad.geometry["bms_version"] = (cuteafd_core::KV_BMS_PAGE_VERSION as usize).into();
            bad.geometry["staging_channels"] = I8I4mr.channels(heads, 128, 128).into();
            for field in ["scale_offset", "scale_stride"] { bad.geometry.as_object_mut().unwrap().remove(field); }
            assert!(ForwardLayout::from_spec(&bad).is_err(), "MiniMax refuses i8:i4mr KV pack");
        }
    }

    #[test]
    fn accepts_exact_specs_rejects_wrong_abi_geometry_and_capacity() {
        for kind in Kind::ALL {
            let expected = spec(kind);
            assert_eq!(ForwardLayout::from_spec(&expected).unwrap(), ForwardLayout { kind, rows: 4096, kv_layout: KvLayout::Fp8 });
            let mut wrong = expected.clone(); wrong.pointers.swap(0, 1);
            assert!(ForwardLayout::from_spec(&wrong).is_err());
            let mut wrong = expected.clone(); wrong.scalar_kinds = b"q".to_vec();
            assert!(ForwardLayout::from_spec(&wrong).is_err());
            let mut wrong = expected.clone(); wrong.capacity_rows = 4097;
            assert!(ForwardLayout::from_spec(&wrong).is_err());
            let mut wrong = expected; wrong.geometry = serde_json::json!({});
            assert!(ForwardLayout::from_spec(&wrong).is_err());
        }
    }
    #[test]
    fn validates_forward_manifest_operands_before_loading() {
        for kind in Kind::ALL {
            let spec = spec(kind);
            // The exporter ABI is independently pinned by the fork's GPU oracles.
            let operands = match kind {
                Kind::ResidualNorm => vec![("float32", "[rows,1,6144]"), ("bfloat16", "[6144]"),
                    ("bfloat16", "[6144] (ignored unless bias)"),
                    ("bfloat16", "[positions,0] (ignored unless rotary)"),
                    ("bfloat16", "[positions,0] (ignored unless rotary)"),
                    ("int64", "[rows] (ignored unless rotary)"), ("bfloat16", "[rows,1,6144]")],
                Kind::RouterScores => vec![("bfloat16", "[rows,6144]"),
                    ("float32", "[128,6144]"), ("float32", "[rows,128]")],
                Kind::KvPack => vec![("bfloat16", "[rows,4,128]"), ("bfloat16", "[rows,4,128]"),
                    ("int64", "[rows] (physical slots; negative skips writes)"),
                    ("uint8", "[pages,64,528] scaled E4M3 records"), ("uint8", "[pages,64,528] scaled E4M3 records")],
                Kind::KvPackHeads => unreachable!("whole fixture"),
            };
            let entry = serde_json::json!({"op":kind.name(),
                "scalars":[{"name":"rows","type":"int32"}],
                "pointers":kind.names().iter().zip(operands).enumerate().map(|(i,(n,(d,s)))|
                    serde_json::json!({"name":n,"dtype":d,"shape":s,
                        "role":if i + 1 == kind.names().len() || kind == Kind::KvPack && i == 3 {"out"} else {"in"}}))
                    .collect::<Vec<_>>()});
            assert!(validate_entry(&spec, &entry).is_ok());
            let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
            let library = fixture.load().unwrap();
            let mut installed = entry.clone();
            installed["name"] = spec.name.clone().into();
            installed["geometry"] = spec.geometry.clone();
            installed["capacity_rows"] = spec.capacity_rows.into();
            installed["scratch_bytes_at_capacity"] = serde_json::json!({});
            fixture.register_programs(&library, &[installed.clone()]).unwrap();
            let path = fixture.directory().join("PROGRAMS.json");
            std::fs::write(&path, serde_json::to_vec(&serde_json::json!({"programs":[installed]})).unwrap()).unwrap();
            let programs = library.programs().unwrap().with_manifest(&path).unwrap();
            assert_eq!(ForwardProducer::bind(&programs, kind).unwrap().layout, ForwardLayout { kind, rows: 4096, kv_layout: KvLayout::Fp8 });
            for field in ["name", "dtype", "shape", "role"] {
                let mut wrong = entry.clone(); wrong["pointers"][0][field] = "wrong".into();
                assert!(validate_entry(&spec, &wrong).is_err());
            }
            let mut wrong = entry; wrong["scalars"][0]["type"] = "int64".into();
            assert!(validate_entry(&spec, &wrong).is_err());
        }
    }
    #[test]
    fn narrow_kv_pack_validates_rank_local_scaled_records_and_extents() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/minimax_forward_programs.json")).unwrap();
        let mut entry = fixture["programs"].as_array().unwrap().iter()
            .find(|e| e["name"] == "minimax_kv_pack").unwrap().clone();
        entry["name"] = "minimax_kv_pack_h2".into();
        entry["geometry"]["heads"] = 2.into();
        entry["geometry"]["record_bytes"] = 272.into();
        entry["geometry"]["scale_offset"] = 16384.into(); entry["geometry"]["scale_stride"] = 16.into();
        for p in entry["pointers"].as_array_mut().unwrap() {
            p["shape"] = p["shape"].as_str().unwrap().replace(",4", ",2").replace(",528]", ",272]").into();
        }
        let spec = spec(Kind::KvPackHeads);
        let layout = validate_entry(&spec, &entry).unwrap();
        let mut bad = spec.clone(); bad.name = Kind::KvPack.name().into();
        assert!(validate_entry(&bad, &entry).is_err());
        let mut bad = spec.clone(); bad.geometry["heads"] = 4.into();
        assert!(validate_entry(&bad, &entry).is_err());
        for rows in [1, 63, 64, 2049, 4096] {
            let b = KvBatch { rows, pool_pages: 11,
                key: Buffer { bytes: rows * 512, ..buffer(0) }, value: Buffer { bytes: rows * 512, ..buffer(1) },
                slots: Buffer { bytes: rows * 8, ..buffer(2) },
                key_cache: Buffer { bytes: 11 * 17408, ..buffer(6) },
                value_cache: Buffer { bytes: 11 * 17408, ..buffer(7) }, bms: None, rht_signs: None };
            assert!(layout.kv(b).is_ok());
            assert!(ForwardLayout::from_spec(&spec_for_whole_kv()).unwrap().kv(b).is_err());
            for i in 0..5 {
                let mut short = b;
                let target = match i { 0 => &mut short.key, 1 => &mut short.value,
                    2 => &mut short.slots, 3 => &mut short.key_cache, _ => &mut short.value_cache };
                target.bytes -= 1;
                assert!(layout.kv(short).is_err(), "operand {i}");
            }
            assert!(layout.kv(KvBatch { value_cache: b.key_cache, ..b }).is_err());
        }
    }
    fn spec_for_whole_kv() -> ProgramSpec { spec(Kind::KvPack) }
    #[test]
    fn checks_native_operand_extents_devices_and_writable_aliases() {
        let norm = ForwardLayout::from_spec(&spec(Kind::ResidualNorm)).unwrap();
        let mut n = NormBatch { rows: 3, input: buffer(0), weight: buffer(1), output: buffer(2) };
        assert!(norm.norm(n).is_ok());
        n.output.bytes = 3 * 6144 * 2 - 1; assert!(norm.norm(n).is_err());
        n.output = n.input; assert!(norm.norm(n).is_err());
        let router = ForwardLayout::from_spec(&spec(Kind::RouterScores)).unwrap();
        let mut r = RouterBatch { rows: 1, input: buffer(0), weight: buffer(1), output: buffer(2) };
        assert!(router.router(r).is_ok());
        r.weight.bytes = 128 * 6144 * 2; assert!(router.router(r).is_err());
        let kv = ForwardLayout::from_spec(&spec(Kind::KvPack)).unwrap();
        let mut k = KvBatch { rows: 7, pool_pages: 11, key: buffer(0), value: buffer(1),
            slots: buffer(2),
            key_cache: buffer(6), value_cache: buffer(7), bms: None, rht_signs: None };
        assert!(kv.kv(k).is_ok());
        k.slots.device_id = 1; assert!(kv.kv(k).is_err());
        k.slots.device_id = 0; k.value_cache = k.key_cache; assert!(kv.kv(k).is_err());
        k.value_cache = buffer(7); k.pool_pages = usize::MAX; assert!(kv.kv(k).is_err());
        k.pool_pages = 11; k.rows = 4097; assert!(kv.kv(k).is_err());
    }
}
