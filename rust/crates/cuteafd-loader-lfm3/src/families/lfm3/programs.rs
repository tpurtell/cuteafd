//! Bind only the selected RTX rank geometry and physical cache records.
use super::cache::{KvFormats, PAGE_ROWS};
use anyhow::{ensure, Context, Result};
use cuteafd_core::KV_BMS_PAGE_VERSION;
use cuteafd_ffi::{
    lfm3::BmsFullLayout,
    programs::{BoundProgram, ProgramSpec, Programs},
};
use serde_json::{json, Value};

/// The private SM120 development package is frozen independently of the v8 pin.
pub fn manifest(path: &std::path::Path) -> Result<Value> {
    let value: Value = serde_json::from_reader(std::fs::File::open(path)?)?;
    validate_package(&value)?;
    Ok(value)
}

fn validate_package(value: &Value) -> Result<()> {
    ensure!(
        value["capability"] == json!([12, 0]),
        "LFM3 requires an SM120 native package"
    );
    ensure!(
        value["sparkinfer_revision"]
            .as_str()
            .is_some_and(|rev| !rev.is_empty()),
        "LFM3 package lacks sparkinfer_revision"
    );
    let entries = value["programs"]
        .as_array()
        .context("LFM3 package lacks programs")?;
    for required in [
        "lfm3_rms_norm",
        "lfm3_post_norm_residual",
        "lfm3_post_norm_residual_pre_norm",
    ] {
        let entry = entries
            .iter()
            .find(|e| e["name"] == required)
            .with_context(|| format!("LFM3 package lacks fused norm program {required}"))?;
        cuteafd_ffi::lfm3::validate_record_entry(required, entry)?;
    }
    Ok(())
}

pub struct Contract {
    name: String,
    pointers: &'static [&'static str],
    scalars: &'static [u8],
    geometry: Value,
    exact_scratch: Option<usize>,
}

impl Contract {
    fn new(
        name: impl AsRef<str>,
        pointers: &'static [&'static str],
        scalars: &'static [u8],
        geometry: Value,
    ) -> Self {
        Self {
            name: format!("lfm3_{}", name.as_ref()),
            pointers,
            scalars,
            geometry,
            exact_scratch: None,
        }
    }

    fn with_exact_scratch(mut self, bytes: usize) -> Self {
        self.exact_scratch = Some(bytes);
        self
    }

    fn scratch(&self, spec: &ProgramSpec) -> Result<usize> {
        if let Some(&bytes) = spec.scratch.get("scratch") {
            ensure!(
                spec.scratch.len() == 1 && bytes > 0 && self.pointers.contains(&"scratch"),
                "{}: invalid native scratch",
                self.name
            );
            let bytes = usize::try_from(bytes)?;
            if let Some(expected) = self.exact_scratch {
                ensure!(
                    bytes == expected,
                    "{}: expected native scratch {expected} B, found {bytes} B",
                    self.name
                );
            }
            return Ok(bytes);
        }
        ensure!(
            spec.scratch.is_empty()
                && !self.pointers.contains(&"scratch")
                && self.exact_scratch.is_none(),
            "{}: missing native scratch",
            self.name
        );
        Ok(0)
    }

    fn validate(&self, spec: &ProgramSpec, rows: usize) -> Result<()> {
        ensure!(
            spec.name == self.name
                && spec.capacity_rows as usize >= rows
                && rows > 0
                && spec
                    .pointers
                    .iter()
                    .map(String::as_str)
                    .eq(self.pointers.iter().copied())
                && spec.scalar_kinds == self.scalars,
            "{}: native target ABI or capacity mismatch",
            self.name
        );
        for (field, value) in self
            .geometry
            .as_object()
            .context("invalid LFM3 program geometry")?
        {
            ensure!(
                spec.geometry[field] == *value,
                "{}: expected {field}={value}, found {}",
                self.name,
                spec.geometry[field]
            );
        }
        Ok(())
    }
}

pub struct RankPrograms<K> {
    pub tables: K,
    pub embed: K,
    pub rms_norm: K,
    pub post_norm_residual: K,
    pub post_norm_residual_pre_norm: K,
    pub conv_in: K,
    pub conv: K,
    pub output: K,
    pub qkvg: K,
    pub global: Attention<K>,
    pub sliding: Attention<K>,
    pub ffn: K,
    pub head: K,
    /// Validated manifest `split_row_capacity` compiled into `global.attend`.
    pub full_split_row_capacity: usize,
    /// Private candidate marker; the legacy operator refuses this binding.
    pub bms_full: Option<BmsFullLayout>,
}

pub struct Attention<K> {
    pub qkvg_post: K,
    pub attend: K,
}

/// The one program a bucketed decode step never launches: RoPE tables fill once at startup.
pub const ROPE_TABLES: &str = "lfm3_rope_tables";

/// A bound exact-row program and, once a zero-waste bucketed decode mode binds
/// it ([`RankPrograms::bind_live`], #322), its `{name}_live` twin: the exact ABI
/// plus a trailing `live_rows_ptr` whose word bounds row work on device.
pub struct Twin<'a> {
    pub exact: BoundProgram<'a>,
    live: std::cell::OnceCell<BoundProgram<'a>>,
}

impl<'a> Twin<'a> {
    pub fn new(exact: BoundProgram<'a>) -> Self {
        Self { exact, live: std::cell::OnceCell::new() }
    }
    /// The bound zero-waste twin, when the bucketed decode mode bound it.
    pub fn live(&self) -> Option<&BoundProgram<'a>> {
        self.live.get()
    }
}

/// The scratch rule `exact`'s zero-waste twin declares. The NVFP4 W4A4 FFN twin
/// (`lfm3_tp{1,2}_ffn_live`) cuts 16-row chunks (SparkInfer `A4_LIVE_TILE_ROWS`) where the
/// exact program cuts 128-row chunks, so it needs at most the exact program's scratch, which
/// the rank's shared scratch plane already holds ([`RankPrograms::load`]). Every other
/// twin keeps the exact program's bytes.
pub fn live_scratch_rule(exact: &str) -> cuteafd_ffi::LiveTwinScratch {
    let ffn = exact.strip_prefix("lfm3_tp").and_then(|rest| rest.strip_suffix("_ffn"))
        .is_some_and(|world| matches!(world, "1" | "2"));
    if ffn { cuteafd_ffi::LiveTwinScratch::WithinExact } else { cuteafd_ffi::LiveTwinScratch::Exact }
}

/// The validated `{exact}_live` twin `programs` exports, if any
/// (`validate_live_twin_with_scratch` under [`live_scratch_rule`]).
fn live_spec<'p>(programs: &'p Programs<'_>, exact: &str) -> Result<Option<&'p ProgramSpec>> {
    let Some(live) = programs.spec_optional(&cuteafd_ffi::live_program_name(exact))? else {
        return Ok(None);
    };
    cuteafd_ffi::validate_live_twin_with_scratch(programs.spec(exact)?, live, &[], live_scratch_rule(exact))?;
    Ok(Some(live))
}

impl<K> RankPrograms<K> {
    /// Every program in one fixed order; `tables` comes first.
    pub fn fields(&self) -> [&K; 15] {
        [
            &self.tables,
            &self.embed,
            &self.rms_norm,
            &self.post_norm_residual,
            &self.post_norm_residual_pre_norm,
            &self.conv_in,
            &self.conv,
            &self.output,
            &self.qkvg,
            &self.global.qkvg_post,
            &self.global.attend,
            &self.sliding.qkvg_post,
            &self.sliding.attend,
            &self.ffn,
            &self.head,
        ]
    }

    /// The exported names a rank of `world` binds for `formats`, in [`Self::fields`] order.
    pub fn names(world: usize, formats: KvFormats, capacity: usize) -> Result<RankPrograms<String>> {
        RankPrograms::resolve(world, formats, capacity, |contract| Ok(contract.name))
    }

    fn resolve(
        world: usize,
        formats: KvFormats,
        capacity: usize,
        bind: impl FnMut(Contract) -> Result<K>,
    ) -> Result<Self> {
        let bms = formats
            .full
            .bms_layout()
            .is_some()
            .then(|| BmsFullLayout::new(formats.full, world))
            .transpose()?;
        Self::resolve_inner(world, formats, capacity, bms, bind)
    }

    fn resolve_bms_candidate(
        world: usize,
        formats: KvFormats,
        capacity: usize,
        bind: impl FnMut(Contract) -> Result<K>,
    ) -> Result<Self> {
        let bms = BmsFullLayout::new(formats.full, world)?;
        Self::resolve_inner(world, formats, capacity, Some(bms), bind)
    }

    fn resolve_inner(
        world: usize,
        formats: KvFormats,
        capacity: usize,
        bms: Option<BmsFullLayout>,
        mut bind: impl FnMut(Contract) -> Result<K>,
    ) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2) && capacity > 0 && capacity <= i32::MAX as usize,
            "invalid LFM3 RTX rank or row capacity"
        );
        let heads = 16 / world;
        let kv_heads = 4 / world;
        let channels = 2048 / world;
        let vocab = 128000 / world;
        let qkvg_width = cuteafd_ffi::lfm3::qkvg_width(world);
        let full_split_row_capacity = capacity.max(cuteafd_ffi::lfm3::MAX_SPLITS);
        let full_attention_scratch = cuteafd_ffi::lfm3::checked_full_attention_scratch_bytes(
            full_split_row_capacity,
            heads,
        )?;
        let rank = |suffix: &str| format!("tp{world}_{suffix}");
        let norm_geometry = || {
            json!({
                "width": 2048,
                "eps": 1e-5,
                "round_normalized_before_weight": true,
            })
        };
        let linear = |width, outputs| {
            Contract::new(
                format!("linear_{width}_{outputs}"),
                &["x", "w", "out"],
                b"i",
                json!({"width":width,"outputs":outputs,"output_dtype":"torch.bfloat16"}),
            )
        };
        let mut attention = |sliding: bool| -> Result<Attention<K>> {
            let fmt = if sliding {
                formats.sliding()
            } else {
                formats.full
            };
            let record_bytes = fmt.record_bytes(kv_heads, 128);
            let active_pairs = if sliding { 64 } else { 32 };
            let post_name = if sliding {
                rank(&format!("qkvg_post_swa_{}", fmt.program_tag()))
            } else {
                rank(&format!("qkvg_post_full_{}", fmt.program_tag()))
            };
            let layout = if sliding { None } else { bms };
            const WRITER: &[&str] = &[
                "qkvg",
                "q_weight",
                "k_weight",
                "cos",
                "sin",
                "positions",
                "slots",
                "query",
                "cache",
                "gate",
            ];
            const BMS_WRITER: &[&str] = &[
                "qkvg",
                "q_weight",
                "k_weight",
                "cos",
                "sin",
                "positions",
                "slots",
                "query",
                "cache",
                "gate",
                "staging",
                "staging_slots",
                "launch_rows",
            ];
            let mut post_geometry = json!({
                "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                "in_width": qkvg_width, "active_pairs": active_pairs, "pair_stride": 64,
                "eps": 1e-5, "round_normalized_before_weight": true, "kv_format": fmt.label(),
                "record_bytes": record_bytes, "with_gate": true,
            });
            let (pointers, scalars): (&[&str], &[u8]) = if let Some(layout) = layout {
                post_geometry["page_rows"] = json!(PAGE_ROWS);
                post_geometry["kv_cache"] = json!(fmt.label());
                post_geometry["bms_version"] = json!(KV_BMS_PAGE_VERSION);
                post_geometry["kv_bms_page_version"] = json!(KV_BMS_PAGE_VERSION);
                post_geometry["header_bytes"] = json!(layout.page.header);
                post_geometry["page_stride_bytes"] = json!(layout.page.stride());
                post_geometry["staging_channels"] = json!(layout.channels);
                post_geometry["staging_row_bytes"] = json!(layout.channels * 2);
                (BMS_WRITER, b"ill")
            } else {
                (WRITER, b"i")
            };
            let qkvg_post = bind(Contract::new(post_name, pointers, scalars, post_geometry))?;
            let mut geometry = json!({
                "heads": heads,
                "kv_heads": kv_heads,
                "head_dim": 128,
                "kv_format": fmt.label(),
                "record_bytes": record_bytes,
                "max_rows": capacity,
                "page_rows": PAGE_ROWS,
                "window": if sliding { 256 } else { 0 },
                "gated": true,
            });
            let attend = if sliding {
                geometry["runtime_ring_stride"] = json!(true);
                Contract::new(
                    rank(&format!("swa_gated_{}", fmt.program_tag())),
                    &[
                        "q",
                        "step",
                        "ring",
                        "positions",
                        "ring_slots",
                        "first",
                        "gate",
                        "out",
                    ],
                    b"ii",
                    geometry,
                )
            } else {
                geometry["max_splits"] = json!(cuteafd_ffi::lfm3::MAX_SPLITS);
                geometry["split_row_capacity"] = json!(full_split_row_capacity);
                if let Some(layout) = layout {
                    geometry["bms_version"] = json!(KV_BMS_PAGE_VERSION);
                    geometry["header_bytes"] = json!(layout.page.header);
                    geometry["page_stride_bytes"] = json!(layout.page.stride());
                }
                Contract::new(
                    rank(&format!("full_gated_{}", fmt.program_tag())),
                    &["q", "cache", "positions", "pages", "gate", "out", "scratch"],
                    b"iii",
                    geometry,
                )
                .with_exact_scratch(full_attention_scratch)
            };
            Ok(Attention {
                qkvg_post,
                attend: bind(attend)?,
            })
        };
        let global = attention(false)?;
        let sliding = attention(true)?;
        Ok(Self {
            global,
            sliding,
            tables: bind(Contract::new(
                "rope_tables",
                &["cos", "sin"],
                b"ifffff",
                json!({"rotary_span":128,"llama3":false}),
            ))?,
            embed: bind(Contract::new(
                rank("embed"),
                &["table", "tokens", "out"],
                b"ii",
                json!({"vocab":vocab,"width":2048}),
            ))?,
            rms_norm: bind(Contract::new(
                "rms_norm",
                &["x", "weight", "out"],
                b"i",
                norm_geometry(),
            ))?,
            post_norm_residual: bind(Contract::new(
                "post_norm_residual",
                &["hidden", "branch", "post_weight", "hidden_out"],
                b"i",
                norm_geometry(),
            ))?,
            post_norm_residual_pre_norm: bind(Contract::new(
                "post_norm_residual_pre_norm",
                &[
                    "hidden",
                    "branch",
                    "post_weight",
                    "pre_weight",
                    "hidden_out",
                    "norm_out",
                ],
                b"i",
                norm_geometry(),
            ))?,
            conv_in: bind(linear(2048, 3 * channels))?,
            conv: bind(Contract::new(
                rank("conv"),
                &["proj", "weight", "history", "first", "slots", "out"],
                b"il",
                json!({"channels":channels,"taps":7,"history":"oldest_first","cache_abi":1}),
            ))?,
            output: bind(linear(channels, 2048))?,
            qkvg: bind(linear(2048, qkvg_width))?,
            ffn: bind(Contract::new(
                rank("ffn"),
                &[
                    "x", "ids", "weights", "w1", "s1", "w3", "s3", "w2", "s2", "out", "scratch",
                ],
                b"i",
                json!({"hidden":2048,"experts":1,"top_k":1,"intermediate":7680,"tp":world,"slice":7680/world,"route":"stream",
                    "weights":"nvfp4","activations":"a4","activation":"silu_bf16_product","scale_convention":"modelopt",
                    "arithmetic_routes":[{"end_rows":capacity,"route_id":0}]}),
            ))?,
            head: bind(linear(2048, vocab))?,
            full_split_row_capacity,
            bms_full: bms,
        })
    }
}

impl<'a> RankPrograms<Twin<'a>> {
    pub fn load(
        programs: &Programs<'a>,
        world: usize,
        formats: KvFormats,
        rows: usize,
        max_context: usize,
    ) -> Result<(Self, usize)> {
        let bms = formats.full.bms_layout().is_some();
        if bms {
            BmsFullLayout::new(formats.full, world)?;
        }
        Self::load_inner(programs, world, formats, rows, max_context, bms)
    }

    /// Candidate-only exact forward binder. No public serving entry calls it;
    /// native dual sealers are bound separately through the shared r5 owner.
    pub fn load_bms_candidate(
        programs: &Programs<'a>,
        world: usize,
        formats: KvFormats,
        rows: usize,
        max_context: usize,
    ) -> Result<(Self, usize)> {
        BmsFullLayout::new(formats.full, world)?;
        Self::load_inner(programs, world, formats, rows, max_context, true)
    }

    fn load_inner(
        programs: &Programs<'a>,
        world: usize,
        formats: KvFormats,
        rows: usize,
        max_context: usize,
        bms: bool,
    ) -> Result<(Self, usize)> {
        programs.capacities().require_context("lfm3", max_context)?;
        let capacity = package_capacity(programs)?;
        ensure!(
            rows > 0 && rows <= capacity,
            "requested LFM3 row capacity exceeds the export"
        );
        let mut scratch_bytes = 0;
        let bind = |contract: Contract| {
            let spec = programs.spec(&contract.name)?;
            contract.validate(spec, rows)?;
            scratch_bytes = scratch_bytes.max(contract.scratch(spec)?);
            Ok(Twin::new(programs.bound(&contract.name, contract.pointers)?))
        };
        let rank = if bms {
            Self::resolve_bms_candidate(world, formats, capacity, bind)?
        } else {
            Self::resolve(world, formats, capacity, bind)?
        };
        let required_full_scratch = cuteafd_ffi::lfm3::checked_full_attention_scratch_bytes(
            rank.full_split_row_capacity,
            16 / world,
        )?;
        ensure!(
            scratch_bytes >= required_full_scratch,
            "LFM3 native scratch ({scratch_bytes} B) is smaller than full-attention extent ({required_full_scratch} B) for split_row_capacity={}",
            rank.full_split_row_capacity
        );
        Ok((rank, scratch_bytes))
    }

    /// Binds every `*_live` twin a bucketed decode step launches on the current
    /// device (all but [`ROPE_TABLES`]), failing closed on a missing or
    /// malformed twin. Binding loads the twins' modules, so callers bind only
    /// once `--decode-graph-buckets` resolves active.
    pub fn bind_live(&self, programs: &Programs<'a>, world: usize, formats: KvFormats) -> Result<()> {
        let names = Self::names(world, formats, package_capacity(programs)?)?;
        for (name, twin) in names.fields().into_iter().zip(self.fields()) {
            if name == ROPE_TABLES {
                continue;
            }
            let live = live_spec(programs, name)?
                .with_context(|| format!("bucketed LFM3 decode requires {}", cuteafd_ffi::live_program_name(name)))?;
            let pointers: Vec<&str> = live.pointers.iter().map(String::as_str).collect();
            let bound = programs.bound(&live.name, &pointers)?;
            ensure!(twin.live.set(bound).is_ok(), "{name}: live twin already bound");
        }
        Ok(())
    }
}

/// What a decode step runs in place of `conv` when its rows may be rejected, on the one card that drafts:
/// `record` convolves as `conv` does, writes each row's gated input to a replay record and leaves the history;
/// `commit` shifts the rows a sequence keeps from the record into its history.
pub struct SpecPrograms<K> {
    pub record: K,
    pub commit: K,
}

impl<K> SpecPrograms<K> {
    fn resolve(mut bind: impl FnMut(Contract) -> Result<K>) -> Result<Self> {
        let geometry = || json!({"channels":2048,"taps":7,"history":"oldest_first","cache_abi":1});
        Ok(Self {
            record: bind(Contract::new(
                "tp1_conv_spec",
                &["proj", "weight", "history", "first", "slots", "out", "replay"],
                b"il",
                geometry(),
            ))?,
            commit: bind(Contract::new("tp1_conv_commit", &["history", "replay", "tables"], b"il", geometry()))?,
        })
    }

    /// The exported names, record then commit.
    pub fn names() -> Result<SpecPrograms<String>> {
        SpecPrograms::resolve(|contract| Ok(contract.name))
    }
}

impl<'a> SpecPrograms<Twin<'a>> {
    /// Binds both for steps of at most `rows` rows. Neither takes scratch.
    pub fn load(programs: &Programs<'a>, rows: usize) -> Result<Self> {
        ensure!(rows > 0 && rows <= package_capacity(programs)?, "requested LFM3 row capacity exceeds the export");
        Self::resolve(|contract| {
            let spec = programs.spec(&contract.name)?;
            contract.validate(spec, rows)?;
            ensure!(contract.scratch(spec)? == 0, "{}: takes no scratch", contract.name);
            Ok(Twin::new(programs.bound(&contract.name, contract.pointers)?))
        })
    }

    /// Binds the record's `_live` twin for bucketed decode steps. The commit runs once per accepted step over the
    /// sequences it names and has no twin.
    pub fn bind_live(&self, programs: &Programs<'a>) -> Result<()> {
        let name = Self::names()?.record;
        let live = live_spec(programs, &name)?
            .with_context(|| format!("bucketed LFM3 decode requires {}", cuteafd_ffi::live_program_name(&name)))?;
        let pointers: Vec<&str> = live.pointers.iter().map(String::as_str).collect();
        ensure!(self.record.live.set(programs.bound(&live.name, &pointers)?).is_ok(), "{name}: live twin already bound");
        Ok(())
    }
}

/// The `*_live` twins a bucketed LFM3 decode step on a rank of `world` needs and
/// `programs` lacks, in bind order. Present twins are validated against their
/// exact programs (`validate_live_twin`); a malformed one is an error.
pub fn missing_live(programs: &Programs<'_>, world: usize, formats: KvFormats) -> Result<Vec<String>> {
    let names = RankPrograms::<Twin<'_>>::names(world, formats, package_capacity(programs)?)?;
    let mut missing = Vec::new();
    for name in names.fields() {
        if name != ROPE_TABLES && live_spec(programs, name)?.is_none() {
            missing.push(cuteafd_ffi::live_program_name(name));
        }
    }
    Ok(missing)
}

/// The row capacity every LFM3 program of the package was compiled for.
fn package_capacity(programs: &Programs<'_>) -> Result<usize> {
    let (prefill, decode) = capacities(programs.family_metadata("lfm3")?)?;
    Ok(prefill.max(decode))
}

pub fn capacities(metadata: &Value) -> Result<(usize, usize)> {
    let compiled = |field: &str| -> Result<usize> {
        usize::try_from(
            metadata[field]
                .as_u64()
                .with_context(|| format!("missing LFM3 {field}"))?,
        )
        .map_err(Into::into)
    };
    let rows = compiled("prefill_rows")?;
    let heads = compiled("decode_rows")?;
    ensure!(
        heads > 0 && rows >= heads,
        "invalid LFM3 native row capacities"
    );
    Ok((rows, heads))
}

pub struct Inventory {
    pub rows: usize,
    pub head_rows: usize,
    pub scratch_bytes: usize,
    pub programs: cuteafd_loader_placement::placement::ProgramSet,
}

/// Offline selection uses the same pointer, scalar, capacity and scratch checks as the device binder.
pub fn inventory(manifest: &Value, world: usize, formats: KvFormats) -> Result<Inventory> {
    inventory_inner(manifest, world, formats, formats.full.bms_layout().is_some(), None)
}

/// CPU-only inventory for the private eager BMS candidate. Unlike the
/// public inventory, this requires the selected actual r5 seal pair as well
/// as the forward writer and reader. Callers still have to bind and qualify
/// these programs on each rank before they may execute.
pub fn inventory_bms_candidate(manifest: &Value, world: usize, formats: KvFormats) -> Result<Inventory> {
    inventory_inner(manifest, world, formats, true, None)
}

/// A TP1 target with a drafter records and commits the target convolution
/// history on decode. These two contracts are independent of prefill capacity.
pub fn serving_inventory(manifest: &Value, world: usize, formats: KvFormats, draft_rows: Option<usize>) -> Result<Inventory> {
    if draft_rows.is_some() {
        ensure!(world == 1, "{}", super::draft::ONE_CARD);
        ensure!(formats.full.bms_layout().is_none(), "{}", super::draft::NO_BMS);
    }
    inventory_inner(manifest, world, formats, formats.full.bms_layout().is_some(), draft_rows)
}

fn inventory_inner(manifest: &Value, world: usize, formats: KvFormats, bms: bool, draft_rows: Option<usize>) -> Result<Inventory> {
    use cuteafd_loader_placement::placement::inventory::ProgramEntry;
    use std::collections::BTreeMap;
    validate_package(manifest)?;
    let (rows, heads) = capacities(&manifest["families"]["lfm3"])?;
    let mut entries = BTreeMap::new();
    for e in manifest["programs"]
        .as_array()
        .context("missing LFM3 program list")?
    {
        let name = e["name"].as_str().context("missing program name")?;
        if name.starts_with("lfm3_") {
            cuteafd_ffi::lfm3::validate_record_entry(name, e)?;
            ensure!(
                entries
                    .insert(name, ProgramEntry::from_manifest(e)?)
                    .is_none(),
                "duplicate {name}"
            );
        }
    }
    let mut selected = BTreeMap::new();
    let bind = |contract: Contract| {
        let entry = entries
            .get(contract.name.as_str())
            .with_context(|| format!("missing native program {}", contract.name))?;
        contract.validate(&entry.spec, rows)?;
        selected.insert(contract.name.clone(), contract.scratch(&entry.spec)?);
        Ok(())
    };
    if bms {
        RankPrograms::resolve_bms_candidate(world, formats, rows, bind)?;
        for name in cuteafd_core::bms_seal_names(
            &format!("lfm3_tp{world}"), formats.full.program_suffix(),
        ) {
            let entry = entries.get(name.as_str())
                .with_context(|| format!("missing native seal program {name}"))?;
            // Every LFM3 entry was already checked by the exact record ABI
            // validator above (including this seal's geometry and mode).
            ensure!(entry.spec.capacity_rows as usize >= rows && entry.spec.scratch.is_empty(),
                "{name}: private seal capacity or scratch mismatch");
            ensure!(selected.insert(name.clone(), 0).is_none(), "duplicate native seal {name}");
        }
    } else {
        RankPrograms::resolve(world, formats, rows, bind)?;
    }
    if let Some(decode_rows) = draft_rows {
        ensure!(decode_rows > 0 && decode_rows <= heads, "LFM3 decode rows exceed the private program manifest");
        SpecPrograms::resolve(|contract| {
            let entry = entries.get(contract.name.as_str())
                .with_context(|| format!("missing native program {}", contract.name))?;
            contract.validate(&entry.spec, decode_rows)?;
            ensure!(contract.scratch(&entry.spec)? == 0, "{}: takes no scratch", contract.name);
            selected.insert(contract.name, 0);
            Ok(())
        })?;
    }
    let scratch_bytes = selected
        .values()
        .copied()
        .max()
        .context("missing selected LFM3 programs")?;
    let programs = cuteafd_loader_placement::placement::ProgramSet {
        families: vec!["lfm3".into()],
        names: selected.keys().cloned().collect(),
        scratch: selected
            .into_iter()
            .filter(|(_, bytes)| *bytes > 0)
            .map(|(name, bytes)| (name, bytes as u64))
            .collect(),
    };
    Ok(Inventory {
        rows,
        head_rows: heads,
        scratch_bytes,
        programs,
    })
}

/// [`synthetic_fused_manifest`] with what the one card of a drafter also binds: the recording convolution, its
/// commit, and the BF16 projections of the published drafter's matrices.
#[cfg(any(test, feature = "test-support"))]
pub fn synthetic_drafter_manifest(decode_rows: usize, prefill_rows: usize) -> Value {
    let mut manifest = synthetic_fused_manifest(decode_rows, prefill_rows);
    let cap = decode_rows.max(prefill_rows);
    let ptr = |name: &str, dtype: &str, shape: &str, role: &str| json!({"name": name, "dtype": dtype, "shape": shape, "role": role});
    let scalar = |name: &str, ty: &str| json!({"name": name, "type": ty});
    let geometry = json!({"channels": 2048, "taps": 7, "history": "oldest_first", "cache_abi": 1});
    let programs = manifest["programs"].as_array_mut().expect("programs");
    programs.push(json!({
        "name": "lfm3_tp1_conv_spec", "capacity_rows": cap,
        "pointers": [
            ptr("proj", "bfloat16", "[rows,3,2048]", "in"), ptr("weight", "bfloat16", "[2048,7]", "in"),
            ptr("history", "bfloat16", "[slots,7,2048]", "in"), ptr("first", "int32", "[rows]", "in"),
            ptr("slots", "int32", "[rows]", "in"), ptr("out", "bfloat16", "[rows,2048]", "out"),
            ptr("replay", "bfloat16", "[rows,2048]", "out"),
        ],
        "scalars": [scalar("rows", "int32"), scalar("history_stride", "int64")],
        "geometry": geometry, "scratch_bytes_at_capacity": {},
    }));
    programs.push(json!({
        "name": "lfm3_tp1_conv_commit", "capacity_rows": cap,
        "pointers": [
            ptr("history", "bfloat16", "[slots,7,2048]", "inout"), ptr("replay", "bfloat16", "[rows,2048]", "in"),
            ptr("tables", "int32", "[3,sequences]", "in"),
        ],
        "scalars": [scalar("sequences", "int32"), scalar("history_stride", "int64")],
        "geometry": geometry, "scratch_bytes_at_capacity": {},
    }));
    // Hidden 2,048, five taps, 16 query and 4 KV heads of 128, MLP 6,144; the convolution and selector widths of
    // the shared executor.
    for (k, n) in [(10240, 2048), (2048, 3072), (2048, 1024), (2048, 2048), (2048, 12288), (6144, 2048), (2048, 512), (2048, 256)] {
        programs.push(json!({
            "name": format!("draft_bf16_k{k}_n{n}"),
            "pointers": [{"name": "x"}, {"name": "w"}, {"name": "out"}],
            "scalars": [{"type": "int32"}],
            "capacity_rows": 2048,
            "geometry": {"width": k, "outputs": n, "output_dtype": "torch.bfloat16", "reduction": "ordered_k16",
                "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]},
        }));
    }
    manifest
}

/// Complete 50-program SM120 fused LFM3 manifest matching sparkinfer @ 94d7f416 + modelopt FFN.
#[cfg(any(test, feature = "test-support"))]
pub fn synthetic_fused_manifest(decode_rows: usize, prefill_rows: usize) -> Value {
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
    let ptr = |name: &str, dtype: &str, shape: &str, role: &str| -> Value {
        json!({"name": name, "dtype": dtype, "shape": shape, "role": role})
    };
    let scalar = |name: &str, ty: &str| -> Value { json!({"name": name, "type": ty}) };
    let cap = decode_rows.max(prefill_rows);
    let mut programs = vec![
            json!({
                "name": "lfm3_rope_tables",
                "capacity_rows": cap,
                "pointers": [
                    ptr("cos", "bfloat16", "[positions,64]", "out"),
                    ptr("sin", "bfloat16", "[positions,64]", "out"),
                ],
                "scalars": [
                    scalar("positions", "int32"),
                    scalar("theta", "float32"),
                    scalar("factor", "float32"),
                    scalar("original_max", "float32"),
                    scalar("low_factor", "float32"),
                    scalar("high_factor", "float32"),
                ],
                "geometry": {"rotary_span": 128, "llama3": false},
                "scratch_bytes_at_capacity": {},
            }),
            json!({
                "name": "lfm3_rms_norm",
                "capacity_rows": cap,
                "pointers": [
                    ptr("x", "bfloat16", "[rows,2048]", "in"),
                    ptr("weight", "bfloat16", "[2048]", "in"),
                    ptr("out", "bfloat16", "[rows,2048]", "out"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {"width": 2048, "eps": 1e-5, "round_normalized_before_weight": true},
                "scratch_bytes_at_capacity": {},
            }),
            json!({
                "name": "lfm3_post_norm_residual",
                "capacity_rows": cap,
                "pointers": [
                    ptr("hidden", "bfloat16", "[rows,2048]", "in"),
                    ptr("branch", "bfloat16", "[rows,2048]", "in"),
                    ptr("post_weight", "bfloat16", "[2048]", "in"),
                    ptr("hidden_out", "bfloat16", "[rows,2048]", "out"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {"width": 2048, "eps": 1e-5, "round_normalized_before_weight": true},
                "scratch_bytes_at_capacity": {},
            }),
            json!({
                "name": "lfm3_post_norm_residual_pre_norm",
                "capacity_rows": cap,
                "pointers": [
                    ptr("hidden", "bfloat16", "[rows,2048]", "in"),
                    ptr("branch", "bfloat16", "[rows,2048]", "in"),
                    ptr("post_weight", "bfloat16", "[2048]", "in"),
                    ptr("pre_weight", "bfloat16", "[2048]", "in"),
                    ptr("hidden_out", "bfloat16", "[rows,2048]", "out"),
                    ptr("norm_out", "bfloat16", "[rows,2048]", "out"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {"width": 2048, "eps": 1e-5, "round_normalized_before_weight": true},
                "scratch_bytes_at_capacity": {},
            }),
        ];
        for (width, outputs) in [
            (1024, 2048),
            (2048, 1544),
            (2048, 2048),
            (2048, 3072),
            (2048, 3088),
            (2048, 6144),
            (2048, 64_000),
            (2048, 128_000),
        ] {
            programs.push(json!({
                "name": format!("lfm3_linear_{width}_{outputs}"),
                "capacity_rows": cap,
                "pointers": [
                    ptr("x", "bfloat16", &format!("[rows,{width}]"), "in"),
                    ptr("w", "bfloat16", &format!("[{outputs},{width}]"), "in"),
                    ptr("out", "bfloat16", &format!("[rows,{outputs}]"), "out"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {"width": width, "outputs": outputs, "output_dtype": "torch.bfloat16"},
                "scratch_bytes_at_capacity": {},
            }));
        }
        for world in [1usize, 2] {
            let heads = 16 / world;
            let kv_heads = 4 / world;
            let channels = 2048 / world;
            let vocab = 128_000 / world;
            let slice = 7680 / world;
            let s_bytes = slice * (2048 / 16) + 8;
            let in_width = cuteafd_ffi::lfm3::qkvg_width(world);
            programs.push(json!({
                "name": format!("lfm3_tp{world}_embed"),
                "capacity_rows": cap,
                "pointers": [
                    ptr("table", "bfloat16", &format!("[{vocab},2048]"), "in"),
                    ptr("tokens", "int32", "[rows]", "in"),
                    ptr("out", "bfloat16", "[rows,2048]", "out"),
                ],
                "scalars": [scalar("rows", "int32"), scalar("vocab_start", "int32")],
                "geometry": {"vocab": vocab, "width": 2048},
                "scratch_bytes_at_capacity": {},
            }));
            programs.push(json!({
                "name": format!("lfm3_tp{world}_conv"),
                "capacity_rows": cap,
                "pointers": [
                    ptr("proj", "bfloat16", &format!("[rows,3,{channels}]"), "in"),
                    ptr("weight", "bfloat16", &format!("[{channels},7]"), "in"),
                    ptr("history", "bfloat16", &format!("[slots,7,{channels}]"), "inout"),
                    ptr("first", "int32", "[rows]", "in"),
                    ptr("slots", "int32", "[rows]", "in"),
                    ptr("out", "bfloat16", &format!("[rows,{channels}]"), "out"),
                ],
                "scalars": [scalar("rows", "int32"), scalar("history_stride", "int64")],
                "geometry": {"channels": channels, "taps": 7, "max_rows": cap, "history": "oldest_first", "cache_abi": 1},
                "scratch_bytes_at_capacity": {},
            }));
            programs.push(json!({
                "name": format!("lfm3_tp{world}_ffn"),
                "capacity_rows": cap,
                "pointers": [
                    ptr("x", "bfloat16", "[rows,2048]", "in"),
                    ptr("ids", "int32", "[rows,1]", "in"),
                    ptr("weights", "float32", "[rows,1]", "in"),
                    ptr("w1", "uint8", &format!("[1,{slice},1024]"), "in"),
                    ptr("s1", "uint8", &format!("[{s_bytes}]"), "in"),
                    ptr("w3", "uint8", &format!("[1,{slice},1024]"), "in"),
                    ptr("s3", "uint8", &format!("[{s_bytes}]"), "in"),
                    ptr("w2", "uint8", &format!("[1,2048,{}]", slice / 2), "in"),
                    ptr("s2", "uint8", &format!("[{s_bytes}]"), "in"),
                    ptr("out", "bfloat16", "[rows,2048]", "out"),
                    ptr("scratch", "uint8", "[fp8_moe_scratch_bytes]", "scratch"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {
                    "hidden": 2048, "experts": 1, "top_k": 1, "intermediate": 7680,
                    "tp": world, "slice": slice, "route": "stream", "weights": "nvfp4",
                    "activations": "a4", "activation": "silu_bf16_product",
                    "scale_convention": "modelopt",
                    "arithmetic_routes": [{"end_rows": cap, "route_id": 0}],
                },
                "scratch_bytes_at_capacity": {"scratch": if world == 1 { 39_924_736 } else { 30_800_896 }},
            }));
            for &layout in GqaRowServingLayout::ALL {
                let tag = layout.program_tag();
                let record_bytes = layout.record_bytes(kv_heads, 128);
                let (cache_dtype, cache_width) = if layout == GqaRowServingLayout::Bf16 {
                    ("bfloat16", 2 * kv_heads * 128)
                } else {
                    ("uint8", record_bytes)
                };
                let split_cap = cap.max(32);
                programs.push(json!({
                    "name": format!("lfm3_tp{world}_qkvg_post_full_{tag}"),
                    "capacity_rows": cap,
                    "pointers": [
                        ptr("qkvg", "bfloat16", &format!("[rows,{in_width}]"), "in"),
                        ptr("q_weight", "bfloat16", "[128]", "in"),
                        ptr("k_weight", "bfloat16", "[128]", "in"),
                        ptr("cos", "bfloat16", "[positions,64]", "in"),
                        ptr("sin", "bfloat16", "[positions,64]", "in"),
                        ptr("positions", "int64", "[rows]", "in"),
                        ptr("slots", "int64", "[rows]", "in"),
                        ptr("query", "bfloat16", &format!("[rows,{heads},128]"), "out"),
                        ptr("cache", cache_dtype, &format!("[slots,{cache_width}]"), "inout"),
                        ptr("gate", "bfloat16", &format!("[rows,{heads}]"), "out"),
                    ],
                    "scalars": [scalar("rows", "int32")],
                    "geometry": {
                        "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                        "in_width": in_width, "active_pairs": 32, "pair_stride": 64,
                        "eps": 1e-5, "round_normalized_before_weight": true,
                        "kv_format": layout.label(), "record_bytes": record_bytes,
                        "with_gate": true,
                    },
                    "scratch_bytes_at_capacity": {},
                }));
                programs.push(json!({
                    "name": format!("lfm3_tp{world}_full_gated_{tag}"),
                    "capacity_rows": cap,
                    "pointers": [
                        ptr("q", "bfloat16", &format!("[rows,{heads},128]"), "in"),
                        ptr("cache", cache_dtype, &format!("[page_slots,{cache_width}]"), "in"),
                        ptr("positions", "int64", "[rows]", "in"),
                        ptr("pages", "int32", "[rows|1,table_stride]", "in"),
                        ptr("gate", "bfloat16", &format!("[rows,{heads}]"), "in"),
                        ptr("out", "bfloat16", &format!("[rows,{heads},128]"), "out"),
                        ptr("scratch", "uint8", "[attention_scratch_bytes]", "scratch"),
                    ],
                    "scalars": [
                        scalar("rows", "int32"),
                        scalar("table_stride", "int32"),
                        scalar("splits", "int32"),
                    ],
                    "geometry": {
                        "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                        "kv_format": layout.label(), "record_bytes": record_bytes,
                        "max_rows": cap, "page_rows": PAGE_ROWS, "window": 0,
                        "gated": true, "max_splits": 32, "split_row_capacity": split_cap,
                    },
                    "scratch_bytes_at_capacity": {
                        "scratch": cuteafd_ffi::lfm3::full_attention_scratch_bytes(split_cap, heads),
                    },
                }));
                if matches!(layout, GqaRowServingLayout::Bf16 | GqaRowServingLayout::Fp8 | GqaRowServingLayout::I8) {
                    programs.push(json!({
                        "name": format!("lfm3_tp{world}_qkvg_post_swa_{tag}"),
                        "capacity_rows": cap,
                        "pointers": [
                            ptr("qkvg", "bfloat16", &format!("[rows,{in_width}]"), "in"),
                            ptr("q_weight", "bfloat16", "[128]", "in"),
                            ptr("k_weight", "bfloat16", "[128]", "in"),
                            ptr("cos", "bfloat16", "[positions,64]", "in"),
                            ptr("sin", "bfloat16", "[positions,64]", "in"),
                            ptr("positions", "int64", "[rows]", "in"),
                            ptr("slots", "int64", "[rows]", "in"),
                            ptr("query", "bfloat16", &format!("[rows,{heads},128]"), "out"),
                            ptr("cache", cache_dtype, &format!("[slots,{cache_width}]"), "inout"),
                            ptr("gate", "bfloat16", &format!("[rows,{heads}]"), "out"),
                        ],
                        "scalars": [scalar("rows", "int32")],
                        "geometry": {
                            "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                            "in_width": in_width, "active_pairs": 64, "pair_stride": 64,
                            "eps": 1e-5, "round_normalized_before_weight": true,
                            "kv_format": layout.label(), "record_bytes": record_bytes,
                            "with_gate": true,
                        },
                        "scratch_bytes_at_capacity": {},
                    }));
                    programs.push(json!({
                        "name": format!("lfm3_tp{world}_swa_gated_{tag}"),
                        "capacity_rows": cap,
                        "pointers": [
                            ptr("q", "bfloat16", &format!("[rows,{heads},128]"), "in"),
                            ptr("step", cache_dtype, &format!("[rows,{cache_width}]"), "in"),
                            ptr("ring", cache_dtype, &format!("[slots*ring_rows,{cache_width}]"), "inout"),
                            ptr("positions", "int64", "[rows]", "in"),
                            ptr("ring_slots", "int64", "[rows]", "in"),
                            ptr("first", "int32", "[rows]", "in"),
                            ptr("gate", "bfloat16", &format!("[rows,{heads}]"), "in"),
                            ptr("out", "bfloat16", &format!("[rows,{heads},128]"), "out"),
                        ],
                        "scalars": [scalar("rows", "int32"), scalar("ring_rows", "int32")],
                        "geometry": {
                            "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                            "kv_format": layout.label(), "record_bytes": record_bytes,
                            "max_rows": cap, "page_rows": PAGE_ROWS, "window": 256,
                            "gated": true, "runtime_ring_stride": true,
                        },
                        "scratch_bytes_at_capacity": {},
                    }));
                }
            }
        }
        json!({
            "schema": 1,
            "capability": [12, 0],
            "sparkinfer_revision": "94d7f416c214404e0f1c80b82b7d19ffb0900c67",
            "capacities": {"decode_rows": decode_rows, "prefill_rows": prefill_rows, "max_context": 262144},
            "families": {"lfm3": {"decode_rows": decode_rows, "prefill_rows": prefill_rows}},
            "programs": programs,
        })
}

#[cfg(test)]
pub mod tests {
    pub use super::synthetic_fused_manifest;
    use super::*;
    use cuteafd_core::{GqaKvFormat, KvPrecision};
    use std::collections::HashSet;

    #[test]
    fn static_sidecar_requires_both_replay_programs_only_for_drafting() -> Result<()> {
        for name in ["lfm3_tp1_conv_spec", "lfm3_tp1_conv_commit"] {
            let mut manifest = synthetic_drafter_manifest(64, 4096);
            let entry = manifest["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == name).unwrap();
            entry["capacity_rows"] = json!(64);
            let price = |m: &Value, rows| serving_inventory(m, 1, KvFormats::default(), rows);
            assert!(price(&manifest, Some(64))?.programs.names.iter().any(|n| n == name));
            manifest["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == name).unwrap()["capacity_rows"] = json!(32);
            assert!(price(&manifest, Some(64)).is_err());
            manifest["programs"].as_array_mut().unwrap().retain(|p| p["name"] != name);
            assert!(price(&manifest, Some(64)).is_err());
            price(&manifest, None)?;
        }
        Ok(())
    }

    #[test]
    fn the_recording_convolution_and_its_commit_are_named_apart_from_the_rank_programs() -> Result<()> {
        let names = SpecPrograms::<String>::names()?;
        assert_eq!([names.record.as_str(), names.commit.as_str()], ["lfm3_tp1_conv_spec", "lfm3_tp1_conv_commit"]);
        Ok(())
    }

    fn ptr(name: &str, dtype: &str, shape: &str, role: &str) -> Value {
        json!({"name": name, "dtype": dtype, "shape": shape, "role": role})
    }

    #[test]
    fn full_split_row_capacity_and_scratch_contract_bind_and_fail_closed() -> Result<()> {
        for (decode_rows, prefill_rows, expected_split_cap) in [
            (16usize, 16usize, 32usize),
            (64, 512, 512),
            (64, 4096, 4096),
        ] {
            let manifest = synthetic_fused_manifest(decode_rows, prefill_rows);
            for world in [1usize, 2] {
                let heads = 16 / world;
                let expected_full_scratch =
                    cuteafd_ffi::lfm3::checked_full_attention_scratch_bytes(
                        expected_split_cap,
                        heads,
                    )?;
                let mut entries = std::collections::BTreeMap::new();
                for e in manifest["programs"].as_array().unwrap() {
                    let name = e["name"].as_str().unwrap();
                    if name.starts_with("lfm3_") {
                        entries.insert(
                            name,
                            cuteafd_loader_placement::placement::inventory::ProgramEntry::from_manifest(e)?,
                        );
                    }
                }
                let resolved = RankPrograms::resolve(
                    world,
                    KvFormats::default(),
                    prefill_rows.max(decode_rows),
                    |contract| {
                        let entry = entries.get(contract.name.as_str()).unwrap();
                        contract.validate(&entry.spec, decode_rows)?;
                        let scratch = contract.scratch(&entry.spec)?;
                        if contract.name.contains("full_gated") {
                            assert_eq!(scratch, expected_full_scratch);
                        }
                        Ok(())
                    },
                )?;
                assert_eq!(resolved.full_split_row_capacity, expected_split_cap);

                // Even when FFN scratch is larger than full-attention scratch, an undersized or
                // mismatched full-attention scratch entry must fail closed in Contract::scratch.
                let full_name = format!(
                    "lfm3_tp{world}_full_gated_{}",
                    KvFormats::default().full.program_tag()
                );
                for bad_scratch in [expected_full_scratch - 1, expected_full_scratch + 1024] {
                    let mut bad_manifest = manifest.clone();
                    bad_manifest["programs"]
                        .as_array_mut()
                        .unwrap()
                        .iter_mut()
                        .find(|e| e["name"] == full_name)
                        .unwrap()["scratch_bytes_at_capacity"]["scratch"] = json!(bad_scratch);
                    assert!(
                        inventory(&bad_manifest, world, KvFormats::default()).is_err(),
                        "world={world} cap={expected_split_cap} bad_scratch={bad_scratch}"
                    );
                }

                // Mismatched split_row_capacity or max_splits fails closed.
                let mut bad_split_cap = manifest.clone();
                bad_split_cap["programs"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|e| e["name"] == full_name)
                    .unwrap()["geometry"]["split_row_capacity"] = json!(expected_split_cap / 2);
                assert!(inventory(&bad_split_cap, world, KvFormats::default()).is_err());

                let mut bad_max_splits = manifest.clone();
                bad_max_splits["programs"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|e| e["name"] == full_name)
                    .unwrap()["geometry"]["max_splits"] = json!(16);
                assert!(inventory(&bad_max_splits, world, KvFormats::default()).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn fused_inventory_covers_all_50_programs_and_fails_closed_on_abi_drift() -> Result<()> {
        let manifest = synthetic_fused_manifest(64, 4096);
        assert_eq!(manifest["programs"].as_array().unwrap().len(), 50);
        validate_package(&manifest)?;

        let mut covered = HashSet::new();
        for world in [1, 2] {
            for full in ["bf16", "fp8", "i8", "i8:i4", "i4"] {
                for window in [KvPrecision::Bf16, KvPrecision::Fp8, KvPrecision::I8] {
                    let formats =
                        KvFormats::resolve(Some(full.parse::<GqaKvFormat>()?), Some(window))?;
                    let inv = inventory(&manifest, world, formats)?;
                    assert_eq!((inv.rows, inv.head_rows), (4096, 64));
                    assert_eq!(inv.programs.names.len(), 15);
                    assert_eq!(
                        inv.scratch_bytes,
                        if world == 1 { 39_924_736 } else { 30_800_896 }
                    );
                    let full_name = format!("lfm3_tp{world}_full_gated_{}", formats.full.program_tag());
                    assert_eq!(
                        inv.programs
                            .scratch
                            .iter()
                            .find(|(n, _)| n == &full_name)
                            .map(|&(_, bytes)| bytes),
                        Some(if world == 1 { 33_816_576 } else { 16_908_288 })
                    );
                    covered.extend(inv.programs.names);
                }
            }
        }
        assert_eq!(covered.len(), 50, "every fused LFM3 export must be reachable");

        // Wrong capability fails closed.
        let mut sm121 = manifest.clone();
        sm121["capability"] = json!([12, 1]);
        assert!(validate_package(&sm121).is_err());

        // Norm output dtype drift fails closed.
        let mut bad_norm = manifest.clone();
        bad_norm["programs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "lfm3_post_norm_residual_pre_norm")
            .unwrap()["pointers"][5]["dtype"] = json!("float32");
        assert!(validate_package(&bad_norm).is_err());

        // Pre-ModelOpt FFN scale convention fails closed.
        let mut bad_ffn = manifest.clone();
        bad_ffn["programs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "lfm3_tp1_ffn")
            .unwrap()["geometry"]["scale_convention"] = json!("multiplier");
        assert!(inventory(&bad_ffn, 1, KvFormats::default()).is_err());

        // Missing gated flag on attention fails closed.
        let mut bad_attn = manifest.clone();
        bad_attn["programs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "lfm3_tp1_full_gated_fp8")
            .unwrap()["geometry"]["gated"] = json!(false);
        assert!(inventory(&bad_attn, 1, KvFormats::default()).is_err());

        Ok(())
    }

    #[test]
    fn private_bms_forward_descriptor_matches_native_writer_reader_contract() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout as L;
        for (world, full, record, header, stride, channels) in [
            (1, L::I4m, 560, 544, 38016, 1024),
            (1, L::I8I4m, 816, 272, 53312, 512),
            (2, L::I4m, 288, 288, 19584, 512),
            (2, L::I8I4m, 416, 144, 27200, 256),
        ] {
            let mut formats = KvFormats::default();
            formats.full = full;
            let rank = RankPrograms::resolve_bms_candidate(world, formats, 512, Ok)?;
            let writer = &rank.global.qkvg_post;
            let reader = &rank.global.attend;
            assert_eq!(rank.bms_full.unwrap().page.stride(), stride);
            assert_eq!(
                &writer.pointers[10..],
                &["staging", "staging_slots", "launch_rows"]
            );
            assert_eq!(writer.scalars, b"ill");
            assert_eq!(reader.scalars, b"iii");
            assert_eq!(rank.sliding.qkvg_post.scalars, b"i");
            assert_eq!(rank.sliding.qkvg_post.pointers.len(), 10);
            assert_eq!(rank.sliding.attend.scalars, b"ii");
            let spec = |contract: &Contract| ProgramSpec {
                name: contract.name.clone(),
                capacity_rows: 512,
                pointers: contract.pointers.iter().map(|s| s.to_string()).collect(),
                scalar_kinds: contract.scalars.to_vec(),
                scratch: contract
                    .exact_scratch
                    .map(|n| ("scratch".to_owned(), n as u64))
                    .into_iter()
                    .collect(),
                geometry: contract.geometry.clone(),
            };
            for contract in [writer, reader] {
                let g = &contract.geometry;
                assert_eq!(g["record_bytes"], record);
                assert_eq!(g["header_bytes"], header);
                assert_eq!(g["page_stride_bytes"], stride);
                assert_eq!(g["bms_version"], 1);
                let mut entry = spec(contract);
                contract.validate(&entry, 512)?;
                contract.scratch(&entry)?;
                entry.geometry["page_stride_bytes"] = json!(record * 64);
                assert!(contract.validate(&entry, 512).is_err());
                let mut entry = spec(contract);
                entry.scalar_kinds.pop();
                assert!(contract.validate(&entry, 512).is_err());
            }
            assert_eq!(writer.geometry["staging_channels"], channels);
            assert_eq!(writer.geometry["staging_row_bytes"], channels * 2);
            assert_eq!(writer.geometry["kv_bms_page_version"], 1);
            let mut old = spec(writer);
            old.pointers.truncate(10);
            old.scalar_kinds = b"i".to_vec();
            assert!(writer.validate(&old, 512).is_err());
            let public_rank = RankPrograms::resolve(world, formats, 512, Ok)?;
            assert_eq!(public_rank.bms_full, rank.bms_full);
            assert_eq!(public_rank.global.qkvg_post.pointers, writer.pointers);
            assert_eq!(public_rank.global.qkvg_post.scalars, writer.scalars);
        }
        Ok(())
    }

    #[test]
    fn bms_pages_never_bind_the_headerless_writer_contract() {
        use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
        for &full in GqaRowServingLayout::BMS {
            let mut formats = KvFormats::default();
            formats.full = full;
            for ranks in [1, 2] {
                if full.bms_layout().is_some_and(|bms| bms.rotated()) {
                    assert!(RankPrograms::<()>::resolve(ranks, formats, 64, |_| {
                        panic!("attempted to bind a rotated BMS program")
                    }).is_err());
                } else {
                    let resolved = RankPrograms::resolve(ranks, formats, 64, Ok).unwrap();
                    assert!(resolved.bms_full.is_some());
                    assert_eq!(resolved.global.qkvg_post.pointers.len(), 13);
                    assert_eq!(resolved.global.qkvg_post.scalars, b"ill");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires the pinned LFM3 CPU AOT export"]
    fn generated_table_binds_all_rank_and_cache_layouts() -> Result<()> {
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(std::env::var("LFM3_TEST_PROGRAMS")?)?)?;
        ensure!(
            manifest["capability"] == json!([12, 0]),
            "invalid coordinator capability"
        );
        validate_package(&manifest)?;
        let mut bad = manifest.clone();
        let fused_norm = bad["programs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "lfm3_post_norm_residual")
            .unwrap();
        fused_norm["pointers"][3]["dtype"] = json!("float32");
        ensure!(
            validate_package(&bad).is_err(),
            "accepted F32 output into BF16 post_norm_residual arena"
        );
        let entries = manifest["programs"]
            .as_array()
            .context("missing program table")?;
        let mut covered = HashSet::new();
        for world in [1, 2] {
            for full in ["bf16", "fp8", "i8", "i8:i4", "i4", "i8:i4m", "i4m"] {
                for window in [KvPrecision::Bf16, KvPrecision::Fp8, KvPrecision::I8] {
                    let formats =
                        KvFormats::resolve(Some(full.parse::<GqaKvFormat>()?), Some(window))?;
                    let inv = inventory(&manifest, world, formats)?;
                    covered.extend(inv.programs.names);
                }
            }
        }
        // Zero-waste `*_live` twins (`--live-rows lfm3`) bind beside their exact programs.
        ensure!(
            covered.len()
                == entries
                    .iter()
                    .filter_map(|e| e["name"].as_str())
                    .filter(|name| name.starts_with("lfm3_") && !name.ends_with("_live"))
                    .count(),
            "unbound LFM3 exports"
        );
        Ok(())
    }

    /// `entries` plus the `*_live` twin of every program but the RoPE tables.
    pub fn with_live_twins(mut manifest: Value) -> Value {
        let twins: Vec<Value> = manifest["programs"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["name"] != ROPE_TABLES)
            .map(|e| {
                let mut live = e.clone();
                live["name"] = json!(format!("{}_live", e["name"].as_str().unwrap()));
                live["pointers"].as_array_mut().unwrap().push(ptr("live_rows_ptr", "int32", "[1]", "in"));
                live["geometry"]["live_rows"] = json!(true);
                live
            })
            .collect();
        manifest["programs"].as_array_mut().unwrap().extend(twins);
        manifest
    }

    #[test]
    fn live_twins_bind_only_on_request_and_fail_closed_when_missing() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        // One private fixture library per package: a library's table is the manifest's.
        let fixture = |manifest: &Value| -> Result<(Fixture, cuteafd_ffi::NativeLibrary)> {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.register_programs(&library, manifest["programs"].as_array().unwrap())?;
            Ok((fixture, library))
        };
        let exact = synthetic_fused_manifest(64, 4096);
        let live = with_live_twins(exact.clone());
        assert_eq!(live["programs"].as_array().unwrap().len(), 99);
        // Placement inventory accepts the twins and still selects only the exact programs.
        for world in [1, 2] {
            let inv = inventory(&live, world, KvFormats::default())?;
            assert_eq!(inv.programs.names, inventory(&exact, world, KvFormats::default())?.programs.names);
            assert!(inv.programs.names.iter().all(|name| !name.ends_with("_live")));
        }
        let entries = live["programs"].as_array().unwrap().clone();
        let (_bare_fixture, bare_library) = fixture(&exact)?;
        let (live_fixture, live_library) = fixture(&live)?;
        for world in [1, 2] {
            let formats = KvFormats::default();
            // A package without twins reports all 14 a decode step launches, RoPE excepted.
            let bare = bare_library.programs()?.with_manifest_value(exact.clone())?;
            let missing = missing_live(&bare, world, formats)?;
            assert_eq!(missing.len(), 14);
            assert!(missing.iter().all(|n| n.ends_with("_live")) && !missing.contains(&format!("{ROPE_TABLES}_live")));
            let (rank, _) = RankPrograms::load(&bare, world, formats, 4096, 32768)?;
            let error = rank.bind_live(&bare, world, formats).unwrap_err().to_string();
            assert!(error.contains("_live"), "{error}");

            // Exact-row loading never loads a twin; binding loads all 14.
            let programs = live_library.programs()?.with_manifest_value(live.clone())?;
            assert!(missing_live(&programs, world, formats)?.is_empty());
            live_fixture.record_program_loads(&live_library)?;
            let (rank, _) = RankPrograms::load(&programs, world, formats, 4096, 32768)?;
            let loaded = live_fixture.loaded_programs(&live_library, &entries)?;
            assert_eq!(loaded.len(), 15);
            assert!(loaded.iter().all(|name| !name.ends_with("_live")));
            assert!(rank.fields().iter().all(|twin| twin.live().is_none()));
            rank.bind_live(&programs, world, formats)?;
            let loaded = live_fixture.loaded_programs(&live_library, &entries)?;
            assert_eq!(loaded.iter().filter(|name| name.ends_with("_live")).count(), 14);
            let [tables, rest @ ..] = rank.fields();
            assert!(tables.live().is_none() && rest.iter().all(|twin| twin.live().is_some()));
            assert!(rank.bind_live(&programs, world, formats).is_err(), "twins bind once");

            // One absent twin: named by the probe, and binding fails closed.
            let names = RankPrograms::<Twin<'_>>::names(world, formats, 4096)?;
            let dropped = format!("{}_live", names.ffn);
            let mut partial = live.clone();
            partial["programs"].as_array_mut().unwrap().retain(|e| e["name"] != dropped.as_str());
            let (_partial_fixture, partial_library) = fixture(&partial)?;
            let partial = partial_library.programs()?.with_manifest_value(partial)?;
            assert_eq!(missing_live(&partial, world, formats)?, [dropped.clone()]);
            let (rank, _) = RankPrograms::load(&partial, world, formats, 4096, 32768)?;
            assert!(rank.bind_live(&partial, world, formats).unwrap_err().to_string().contains(&dropped));

            // A twin whose ABI drifts from its exact program is an error, not "missing".
            let mut drifted = live.clone();
            for e in drifted["programs"].as_array_mut().unwrap() {
                if e["name"] == dropped.as_str() {
                    e["capacity_rows"] = json!(64);
                }
            }
            let (_drifted_fixture, drifted_library) = fixture(&drifted)?;
            let drifted = drifted_library.programs()?.with_manifest_value(drifted)?;
            assert!(missing_live(&drifted, world, formats).is_err());

            // Declared scratch: the FFN twin's 16-row chunk layout may need fewer bytes than
            // its exact program and binds; more bytes fail closed, and a twin that declares no
            // scratch rule (full attention) fails closed on any difference.
            assert_eq!(live_scratch_rule(&names.ffn), cuteafd_ffi::LiveTwinScratch::WithinExact);
            assert_eq!(live_scratch_rule(&names.global.attend), cuteafd_ffi::LiveTwinScratch::Exact);
            let rescratched = |exact: &str, delta: i64| -> Value {
                let mut manifest = live.clone();
                let twin = format!("{exact}_live");
                for e in manifest["programs"].as_array_mut().unwrap() {
                    if e["name"] == twin.as_str() {
                        let bytes = e["scratch_bytes_at_capacity"]["scratch"].as_i64().unwrap();
                        e["scratch_bytes_at_capacity"]["scratch"] = json!(bytes + delta);
                    }
                }
                manifest
            };
            let smaller = rescratched(&names.ffn, -612_864);
            let (_smaller_fixture, smaller_library) = fixture(&smaller)?;
            let smaller = smaller_library.programs()?.with_manifest_value(smaller)?;
            assert!(missing_live(&smaller, world, formats)?.is_empty());
            let (rank, scratch) = RankPrograms::load(&smaller, world, formats, 4096, 32768)?;
            rank.bind_live(&smaller, world, formats)?;
            assert!(rank.ffn.live().is_some());
            let (_, exact_scratch) = RankPrograms::load(&programs, world, formats, 4096, 32768)?;
            assert_eq!(scratch, exact_scratch, "the twin runs in the exact programs' scratch plane");
            let bad = rescratched(&names.ffn, 1);
            let (_bad_fixture, bad_library) = fixture(&bad)?;
            let bad = bad_library.programs()?.with_manifest_value(bad)?;
            let error = format!("{:#}", missing_live(&bad, world, formats).unwrap_err());
            assert!(error.contains("outside the exact program"), "{error}");
            // Full attention declares no rule (and its record pins the split-capacity extent).
            let bad = rescratched(&names.global.attend, -1024);
            let (_bad_fixture, bad_library) = fixture(&bad)?;
            let bad = bad_library.programs()?.with_manifest_value(bad)?;
            assert!(missing_live(&bad, world, formats).is_err());
        }
        Ok(())
    }

    #[test]
    fn only_the_ffn_twins_declare_a_smaller_scratch_layout() {
        use cuteafd_ffi::LiveTwinScratch::{Exact, WithinExact};
        assert_eq!(live_scratch_rule("lfm3_tp1_ffn"), WithinExact);
        assert_eq!(live_scratch_rule("lfm3_tp2_ffn"), WithinExact);
        for name in ["lfm3_tp3_ffn", "lfm3_tp1_ffn_live", "lfm3_tp1_conv", "lfm3_tp1_full_gated_fp8", "ffn",
                     "lfm3_tp1_embed", "lfm3_rope_tables"] {
            assert_eq!(live_scratch_rule(name), Exact, "{name}");
        }
    }
}
