//! Exact context-only allocations shared by the Kimi planner and native owner.
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::placement::ContextBuffers;

/// Per-row runtime split choices share one captured executable and fixed grid.
pub const SPLIT_BUCKETS: [usize; 4] = [2, 4, 8, 16];

/// Context-only padding inventory. Native route edges come from the package,
/// which exports each dense trellis program's actual arithmetic boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeBuckets {
    thresholds: Vec<usize>,
    plain: Vec<usize>,
    max_rows: usize,
}

impl DecodeBuckets {
    pub fn from_manifest(manifest: &serde_json::Value) -> Result<Self> {
        Self::from_manifest_rows(manifest, ROWS)
    }

    pub fn from_manifest_rows(manifest: &serde_json::Value, max_rows: usize) -> Result<Self> {
        ensure!((1..=128).contains(&max_rows), "Kimi context decode row capacity");
        let programs = manifest["programs"].as_array().context("Kimi context program inventory missing")?;
        let mut foreign = cuteafd_ffi::v41_core::only_v41(&manifest["families"]["dense_trellis_k6"])?;
        foreign.extend(cuteafd_ffi::mul1_dense::only_mul1(&manifest["families"]["dense_trellis_k6"])?);
        let mut thresholds = Vec::new();
        for (name, geometry) in programs.iter().filter_map(|p| {
            let name = p["name"].as_str()?;
            (name.starts_with("dense_trellis_")
                && name.contains("_trellis_")
                && !foreign.contains(name)
                && matches!(p["geometry"]["bits"].as_u64(), Some(4 | 6 | 8)))
            .then_some((name, &p["geometry"]))
        }) {
            let routes = geometry["decode_route_thresholds"].as_array()
                .with_context(|| format!("Kimi context native decode route thresholds missing for {name}"))?;
            let routes = routes.iter().map(|v| -> Result<usize> {
                usize::try_from(
                    v.as_u64()
                        .with_context(|| format!("Kimi context invalid native decode route threshold for {name}"))?,
                )
                .with_context(|| format!("Kimi context decode route threshold overflow for {name}"))
            }).collect::<Result<Vec<_>>>()?;
            ensure!(routes.iter().all(|&edge| (1..64).contains(&edge))
                && routes.windows(2).all(|pair| pair[0] < pair[1]),
                "Kimi context native decode routes for {name} must be sorted unique edges below 64");
            thresholds.extend(routes);
        }
        thresholds.sort_unstable();
        thresholds.dedup();
        let mut plain = if thresholds.is_empty() { vec![1, 4, 16, 64] } else { vec![1, 4, 64] };
        if max_rows > 64 { plain.push(max_rows); }
        plain.retain(|&r| r <= max_rows);
        if !plain.contains(&max_rows) { plain.push(max_rows); }
        plain.extend(thresholds.iter().copied().filter(|&edge| edge <= max_rows));
        plain.sort_unstable();
        plain.dedup();
        let buckets = Self { thresholds, plain, max_rows };
        for rows in 1..=max_rows { buckets.bucket(rows)?; }
        Ok(buckets)
    }

    fn for_dsa(mut self) -> Self {
        // Index append/frontier metadata has no padded rows. Admission and
        // runtime use the same exact-shape graph inventory for this variant.
        self.plain = (1..=self.max_rows).collect();
        self
    }

    pub fn plain(&self) -> &[usize] { &self.plain }
    pub fn max_rows(&self) -> usize { self.max_rows }

    pub fn bucket(&self, rows: usize) -> Result<usize> {
        ensure!((1..=self.max_rows).contains(&rows), "Kimi context decode rows");
        let bucket = *self.plain.iter().find(|&&bucket| rows <= bucket)
            .context("Kimi context decode bucket absent")?;
        ensure!(self.thresholds.iter().all(|&edge| (rows <= edge) == (bucket <= edge)),
            "Kimi context padding crosses a native arithmetic boundary");
        Ok(bucket)
    }

    pub fn dispatch_rows(&self, rows: usize, speculative: bool) -> Result<usize> {
        let padded = self.bucket(rows)?;
        ensure!(!speculative || rows >= 2, "Kimi context speculative batch needs a draft row");
        Ok(if speculative { rows } else { padded })
    }

    pub fn graph_rows(&self, verify: usize, slots: usize, capacity: usize) -> Vec<usize> {
        let mut rows = self.plain.iter().copied()
            .chain(super::allocation::verify_graph_rows_limit(verify, slots, capacity, self.max_rows))
            .filter(|&rows| rows <= capacity).collect::<Vec<_>>();
        rows.sort_unstable();
        rows.dedup();
        rows
    }
}

/// The fork's scalar-decode tile is the normative invariant Context route.
/// Keep capacity only; row count is an extent check, not a tile selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilePolicy { capacity: usize }

impl TilePolicy {
    pub fn from_geometry(geometry: &serde_json::Value) -> Result<Self> {
        Self::from_geometry_rows(geometry, ROWS)
    }

    pub fn from_geometry_rows(geometry: &serde_json::Value, rows: usize) -> Result<Self> {
        let routes = geometry["context_heads_per_tile"].as_array()
            .context("Kimi context tile policy missing")?;
        ensure!(rows > 0 && routes.len() == rows, "Kimi context tile policy must cover rows 1..{rows}");
        ensure!(routes.iter().all(|value| value.as_u64() == Some(8)),
            "Kimi Context tile policy must be constant t8");
        Ok(Self { capacity: rows })
    }

    pub fn tile(&self, rows: usize) -> Result<usize> {
        ensure!((1..=self.capacity).contains(&rows), "Kimi context tile row outside policy");
        Ok(8)
    }

    pub fn index(&self, rows: usize) -> Result<usize> {
        self.tile(rows)?;
        Ok(0)
    }
}

const ROWS: usize = 64;
const HEADS: usize = 48;
const METADATA: [&str; 6] = ["context slots", "compact page tables", "shard lengths", "context offsets", "gather tables", "commit blocks"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextLayout {
    buffers: ContextBuffers,
    workspace: Vec<(&'static str, usize)>,
    metadata_banks: usize,
    metadata_rows: usize,
    decode: DecodeBuckets,
    tiles: Option<TilePolicy>,
    dsa: bool,
}

/// Gather copies complete pages, including the BMS headers following the token records.
/// The planner and linked program binder must accept the same physical stride.
pub fn gather_geometry_matches(format: MlaKvLayout, geometry: &serde_json::Value) -> bool {
    geometry["row_bytes"] == format.record_bytes() && geometry["page_rows"] == ROWS
        && geometry["page_bytes"] == format.page_bytes(64, ROWS)
}

/// Required names are format-specific: a BF16 package cannot admit FP8 context.
pub fn program_names(format: MlaKvLayout) -> Vec<String> {
    program_names_rows(format, ROWS)
}

pub fn program_names_rows(format: MlaKvLayout, decode_rows: usize) -> Vec<String> {
    let cap = super::decode_capacity(decode_rows);
    let tag = format.program_suffix();
    let mut names = vec!["kimik3_lse_combine2".into(), format!("kimik3_paged_staging_gather{tag}")];
    for head in [0, HEADS] { for tile in [8, 16] {
        names.push(format!("kimik3_mla_partial{tag}_h{head}_t{tile}_m{cap}"));
    }}
    names
}

pub fn program_names_for_config(format: MlaKvLayout, cfg: &super::config::KimiK3Config) -> Vec<String> {
    program_names_for_config_rows(format, cfg, ROWS)
}

pub fn program_names_for_config_rows(format: MlaKvLayout, cfg: &super::config::KimiK3Config, decode_rows: usize) -> Vec<String> {
    variant_program_names(format, cfg.dsa.is_some(), decode_rows)
}

fn variant_program_names(format: MlaKvLayout, dsa: bool, decode_rows: usize) -> Vec<String> {
    if !dsa { return program_names_rows(format, decode_rows); }
    let cap = super::decode_capacity(decode_rows);
    let tag = format.program_suffix();
    let mut names = vec!["kimik31_lse_combine2".into(), "kimik31_dsa_candidate_merge".into(),
        format!("kimik31_paged_staging_gather{tag}")];
    for begin in [0, HEADS] {
        names.push(format!("kimik31_sparse_mla_partial{tag}_h{begin}_m{cap}"));
    }
    names
}

impl ContextLayout {
    pub fn from_manifest(manifest: &serde_json::Value, format: MlaKvLayout,
        max_context: usize, unit_rows: usize, metadata_banks: usize) -> Result<Self> {
        Self::from_variant(manifest, format, max_context, unit_rows, metadata_banks, false, ROWS)
    }

    pub fn from_manifest_for_config(manifest: &serde_json::Value, format: MlaKvLayout,
        max_context: usize, unit_rows: usize, metadata_banks: usize,
        cfg: &super::config::KimiK3Config) -> Result<Self> {
        Self::from_manifest_for_config_rows(manifest, format, max_context, unit_rows, metadata_banks, cfg, ROWS)
    }

    pub fn from_manifest_for_config_rows(manifest: &serde_json::Value, format: MlaKvLayout,
        max_context: usize, unit_rows: usize, metadata_banks: usize,
        cfg: &super::config::KimiK3Config, decode_rows: usize) -> Result<Self> {
        Self::from_variant(manifest, format, max_context, unit_rows, metadata_banks, cfg.dsa.is_some(), decode_rows)
    }

    fn from_variant(manifest: &serde_json::Value, format: MlaKvLayout,
        max_context: usize, unit_rows: usize, metadata_banks: usize, dsa: bool, decode_rows: usize) -> Result<Self> {
        let decode_cap = super::decode_capacity(decode_rows);
        ensure!((1..=128).contains(&decode_rows)
            && (1..=super::COMPILED_CONTEXT).contains(&max_context)
            && (1..=super::allocation::UNIT_ROWS_MAX).contains(&unit_rows)
            && (1..=super::allocation::LANE_ROWS_MAX).contains(&metadata_banks),
            "Kimi context allocation capacity outside supported geometry");
        let programs = manifest["programs"].as_array().context("Kimi context program inventory missing")?;
        let descriptor_chunk = if dsa {
            let chunks = [decode_cap, 4096].into_iter().map(|rows| -> Result<usize> {
                let name = format!("kimik31_index_producer_m{rows}");
                let entries = programs.iter().filter(|p| p["name"] == name).collect::<Vec<_>>();
                ensure!(entries.len() == 1, "Kimi context requires one {name} descriptor");
                Ok(cuteafd_ffi::KimiSparseMla::descriptor_chunk_size(&entries[0]["geometry"])?)
            }).collect::<Result<Vec<_>>>()?;
            ensure!(chunks[0] == chunks[1], "Kimi context mixed descriptor chunks");
            Some(chunks[0])
        } else { None };
        let mut scratch = 0;
        let mut tiles = None;
        for name in variant_program_names(format, dsa, decode_rows) {
            let entries = programs.iter().filter(|p| p["name"].as_str() == Some(&name)).collect::<Vec<_>>();
            ensure!(entries.len() == 1, "Kimi context requires one {name} program");
            if dsa && name.ends_with("lse_combine2") {
                ensure!(entries[0]["geometry"]["heads"] == HEADS
                    && entries[0]["geometry"]["has_sink"] == false, "Kimi DSA context combine geometry differs");
            }
            if dsa && name.ends_with("dsa_candidate_merge") {
                ensure!(entries[0]["geometry"]["topk"] == 2048
                    && entries[0]["geometry"]["unit_rows"] == ROWS, "Kimi DSA context merge geometry differs");
            }
            if name.contains("paged_staging_gather") {
                ensure!(gather_geometry_matches(format, &entries[0]["geometry"]),
                    "Kimi context {name} gather geometry differs");
            }
            if name.contains("_partial") {
                let bytes = entries[0]["scratch_bytes_at_capacity"]["scratch"].as_u64()
                    .with_context(|| format!("Kimi context missing {name} scratch extent"))?;
                let bytes = usize::try_from(bytes).context("Kimi context scratch extent overflow")?;
                let geometry = &entries[0]["geometry"];
                if dsa {
                    let begin = if name.contains("_h0_") { 0 } else { HEADS };
                    ensure!(geometry["heads"] == 96 && geometry["head_begin"] == begin
                        && geometry["head_count"] == HEADS && geometry["max_rows"] == decode_cap
                        && geometry["row_chunk_size"].as_u64() == Some(decode_cap.min(descriptor_chunk.unwrap()) as u64)
                        && geometry["page_size"] == 1 && geometry["topk"] == 2048
                        && geometry["num_splits"] == 16 && geometry["lse_base"] == 2
                        && geometry["norm_eps"] == 1e-5 && geometry["kv_cache"] == format.kernel_kv_cache(true),
                        "Kimi DSA context {name} selected partial contract differs");
                } else {
                    let tile = if name.contains("_t8_") { 8 } else { 16 };
                    ensure!(geometry["heads_per_tile"] == tile, "Kimi context {name} tile geometry differs");
                    let split_contract = |g: &serde_json::Value| if format.is_bms() {
                        g.get("per_row_splits").is_none()
                    } else { g["per_row_splits"].as_bool() == Some(true) };
                    ensure!(split_contract(geometry), "Kimi context {name} split ABI differs");
                    let policy = TilePolicy::from_geometry_rows(geometry, decode_cap)?;
                    ensure!(tiles.as_ref().is_none_or(|expected| *expected == policy),
                        "Kimi context tile policies differ between programs");
                    // The canonical placement catalog may omit live twins. If
                    // present, they must carry the same normative route as base.
                    let live_name = format!("{name}_live");
                    let mut live = programs.iter().filter(|p| p["name"] == live_name);
                    if let Some(entry) = live.next() {
                        ensure!(live.next().is_none(), "duplicate Kimi Context {live_name}");
                        let live_geometry = &entry["geometry"];
                        ensure!(split_contract(live_geometry), "Kimi Context {live_name} split ABI differs");
                        ensure!(live_geometry["heads_per_tile"] == tile
                            && TilePolicy::from_geometry_rows(live_geometry, decode_cap)? == policy,
                            "Kimi Context {live_name} tile policy differs");
                    }
                    tiles = Some(policy);
                    ensure!(geometry["num_splits"] == 16 && geometry["runtime_splits"] == true
                        && geometry["device_splits"] == true && geometry["fixed_split_grid"] == 16
                        && geometry["lse_base"] == 2,
                        "Kimi context {name} requires runtime splits (capacity 16) and base-2 LSE");
                }
                let scratch_rows = descriptor_chunk.map_or(decode_cap, |chunk| decode_cap.min(chunk));
                let expected = (scratch_rows * HEADS * 16 * 512 * 2).next_multiple_of(1024)
                    + scratch_rows * HEADS * 16 * 4;
                ensure!(bytes == expected, "Kimi context {name} scratch extent {bytes} differs from native {expected}");
                scratch = scratch.max(bytes);
            }
        }
        let half_pages = max_context.div_ceil(ROWS).div_ceil(2);
        let partial = decode_rows * HEADS * (512 * 2 + 4);
        let mut workspace = vec![("own-head partial", partial), ("peer-head partial", partial), ("partial scratch", scratch)];
        if dsa {
            for name in ["DSA global scores", "DSA global indices", "DSA merged scores", "DSA merged indices"] {
                workspace.push((name, unit_rows.max(decode_rows) * 2048 * 4));
            }
            workspace.push(("DSA local slots", decode_rows * 2048 * 4));
            workspace.push(("DSA local lengths", decode_rows * 4));
            let stride = (unit_rows.max(decode_rows) * 4).next_multiple_of(256);
            workspace.push(("DSA merged lengths", stride * metadata_banks));
        } else {
            workspace.extend([("decode input", decode_rows * 7168 * 2), ("decode output", decode_rows * 7168 * 2),
                ("active splits", (if format.is_bms() { 256 } else { (decode_rows * 4).max(256).next_multiple_of(256) }) * metadata_banks)]);
        }
        let metadata_rows = if dsa { unit_rows.max(decode_rows) } else { decode_rows };
        for (name, bytes) in METADATA.into_iter().zip([unit_rows * 8,
            metadata_rows * half_pages * 4, metadata_rows * 4, (metadata_rows + 1) * 4, 2 * half_pages * 4,
            3 * (unit_rows.div_ceil(ROWS) + 1) * 8]) {
            let stride = bytes.max(256).next_multiple_of(256);
            workspace.push((name, stride.checked_mul(metadata_banks).context("Kimi context metadata banks overflow")?));
        }
        let workspace_bytes = workspace.iter().try_fold(0u64, |sum, (_, bytes)|
            sum.checked_add(*bytes as u64).context("Kimi context workspace overflow"))?;
        let buffers = ContextBuffers { staging_unit_bytes: format.page_bytes(64, ROWS) as u64,
            staging_unit_rows: ROWS as u64, compiled_extent: max_context as u64,
            query_row_bytes: (HEADS * 576 * 2) as u64, partial_row_bytes: (HEADS * (512 * 2 + 4)) as u64,
            candidate_row_bytes: if dsa { 2048 * 8 } else { 0 },
            decode_rows: decode_rows as u64, lanes: 1, workspace_bytes, ..Default::default() };
        buffers.demands()?;
        ensure!(dsa || tiles.is_some(), "Kimi context tile policy missing");
        let decode = DecodeBuckets::from_manifest_rows(manifest, decode_rows)?;
        let decode = if dsa { decode.for_dsa() } else { decode };
        Ok(Self { buffers, workspace, metadata_banks, metadata_rows, decode, tiles, dsa })
    }

    /// Private prefill retains the admitted projection/index workspace.
    /// Only the two gathered planes change. Candidate decode partials are
    /// never dispatched or accepted as production decode descriptors.
    pub fn with_bms_prefill(mut self, format: MlaKvLayout, gather: &cuteafd_ffi::programs::ProgramSpec) -> Result<Self> {
        let family = if self.dsa { "kimik31" } else { "kimik3" };
        ensure!(self.buffers.decode_rows == 64 && format.is_bms()
            && gather.name == format!("{family}_paged_staging_gather{}", format.program_suffix()),
            "Kimi BMS prefill requires a matching family gather and 64-row budget");
        cuteafd_ffi::KimiBmsDenseContract::validate_gather(gather, format)?;
        self.buffers.staging_unit_bytes = format.page_bytes(64, ROWS) as u64;
        self.buffers.demands()?;
        Ok(self)
    }

    pub fn decode(&self) -> &DecodeBuckets { &self.decode }
    pub fn tiles(&self) -> Option<&TilePolicy> { self.tiles.as_ref() }
    pub fn dsa(&self) -> bool { self.dsa }
    pub fn buffers(&self) -> ContextBuffers { self.buffers }
    pub fn workspace(&self) -> Vec<(&'static str, usize)> { self.workspace.clone() }

    /// Preserve validated programs and row banks, shrinking only history owners.
    pub fn with_served_context(&self, context: usize) -> Result<Self> {
        ensure!((1..=self.buffers.compiled_extent as usize).contains(&context),
            "Kimi context exceeds prepared extent");
        let mut layout = self.clone();
        let half_pages = context.div_ceil(ROWS).div_ceil(2);
        for (name, bytes) in &mut layout.workspace {
            let raw = match *name {
                "compact page tables" => self.metadata_rows * half_pages * 4,
                "gather tables" => 2 * half_pages * 4,
                _ => continue,
            };
            *bytes = raw.max(256).next_multiple_of(256) * self.metadata_banks;
        }
        layout.buffers.compiled_extent = context as u64;
        layout.buffers.workspace_bytes = layout.workspace.iter().map(|(_, bytes)| *bytes as u64).sum();
        Ok(layout)
    }

    pub fn metadata_names(&self) -> impl Iterator<Item = &'static str> {
        METADATA.into_iter().chain([if self.dsa { "DSA merged lengths" } else { "active splits" }])
    }

    /// Each unit keeps its compact/gather/commit metadata until the wave drains.
    pub fn metadata_extent(&self, name: &str, bank: usize) -> Result<(usize, usize)> {
        ensure!(self.metadata_names().any(|key| key == name)
            && bank < self.metadata_banks, "Kimi context metadata bank outside admission");
        let bytes = self.workspace.iter().find(|(key, _)| *key == name).context("Kimi context metadata absent")?.1;
        let stride = bytes / self.metadata_banks;
        Ok((bank * stride, stride))
    }
}

#[cfg(test)]
pub fn add_manifest_programs(manifest: &mut serde_json::Value) {
    for &format in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
        add_manifest_programs_for(manifest, format);
    }
}

#[cfg(test)]
fn add_manifest_programs_for(manifest: &mut serde_json::Value, format: MlaKvLayout) {
    for name in program_names(format) {
        let splits = 16;
        let bytes = if name.contains("_partial") {
            (ROWS * HEADS * splits * 512 * 2).next_multiple_of(1024) + ROWS * HEADS * splits * 4
        } else { 0 };
        // Combine is shared by the two record formats.
        let programs = manifest["programs"].as_array_mut().unwrap();
        if !programs.iter().any(|p| p["name"] == name) {
            let mut geometry = if name.contains("paged_staging_gather") {
                serde_json::json!({"row_bytes":format.record_bytes(),"page_rows":ROWS,"page_bytes":format.page_bytes(64, ROWS)})
            } else {
                serde_json::json!({"num_splits":16,"runtime_splits":true,"device_splits":true,"fixed_split_grid":16,"lse_base":2,
                    "heads_per_tile":if name.contains("_t8_") {8} else {16},
                    "context_heads_per_tile":vec![8; 64]})
            };
            if name.contains("_partial") && !format.is_bms() {
                geometry["per_row_splits"] = true.into();
            }
            programs.push(serde_json::json!({"name":name,"scratch_bytes_at_capacity":{"scratch":bytes},"geometry":geometry}));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn native_manifest(routes: serde_json::Value) -> serde_json::Value {
        serde_json::json!({"programs": [{"name":"dense_trellis_k6_trellis_mla_q_a_mcg",
            "geometry":{"bits":6,"decode_route_thresholds":routes}}]})
    }

    #[test]
    fn context_buckets_derive_from_native_routes_without_spanning_a_boundary() -> Result<()> {
        // Vary the dispatcher geometry: the engine must not know its edges.
        for routes in [vec![8, 16, 32, 48], vec![3, 9, 25, 51]] {
            let manifest = native_manifest(serde_json::json!(routes));
            let decode = DecodeBuckets::from_manifest(&manifest)?;
            for rows in 1..=64 {
                let bucket = decode.bucket(rows)?;
                assert!(bucket >= rows);
                assert!(routes.iter().all(|&edge| (rows <= edge) == (bucket <= edge)));
            }
            for &edge in &routes { assert!(decode.plain().contains(&edge)); }
            assert!(decode.bucket(0).is_err());
            assert!(decode.bucket(65).is_err());
        }
        let decode = DecodeBuckets::from_manifest(&native_manifest(serde_json::json!([8, 16, 32, 48])))?;
        assert_eq!(decode.plain(), [1, 4, 8, 16, 32, 48, 64]);
        assert_eq!(decode.graph_rows(8, 1, 64), [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 48, 64]);
        assert_eq!(decode.graph_rows(8, 16, 64), (1..=64).collect::<Vec<_>>());
        assert_eq!(decode.graph_rows(0, 16, 64), decode.plain());
        assert_eq!(decode.dispatch_rows(13, true)?, 13);
        assert_eq!(decode.dispatch_rows(13, false)?, 16);
        assert!(decode.dispatch_rows(1, true).is_err());
        for routes in [serde_json::Value::Null, serde_json::json!([8, 8]),
            serde_json::json!([16, 8]), serde_json::json!([0]), serde_json::json!([64]), serde_json::json!(["8"])] {
            assert!(DecodeBuckets::from_manifest(&native_manifest(routes)).is_err());
        }
        let empty = DecodeBuckets::from_manifest(&native_manifest(serde_json::json!([])))?;
        assert_eq!(empty.plain(), [1, 4, 16, 64]);
        Ok(())
    }

    #[test]
    fn context_buckets_union_each_native_width_and_group_without_crossing_edges() -> Result<()> {
        let baseline = DecodeBuckets::from_manifest(&native_manifest(serde_json::json!([8, 16, 32, 48])))?;
        let mut mixed = native_manifest(serde_json::json!([8, 16, 32, 48]));
        for (name, bits, edges) in [
            ("dense_trellis_k6_trellis_mla_q_b_mcg_k8", 8, vec![8, 32, 48]),
            ("dense_trellis_k6_trellis_kda_grouped_mcg_k8", 8, vec![16, 32, 48]),
            ("dense_trellis_k4_trellis_mtp_mcg", 4, vec![]),
        ] {
            mixed["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name":name,"geometry":{"bits":bits,"decode_route_thresholds":edges}}));
        }
        let union = DecodeBuckets::from_manifest(&mixed)?;
        assert_eq!(union, baseline);
        assert!(union.plain().contains(&8) && union.plain().contains(&16));
        assert_eq!(union.graph_rows(8, 16, 64), baseline.graph_rows(8, 16, 64));
        for rows in 1..=64 {
            let bucket = union.bucket(rows)?;
            for edges in [[8, 16, 32, 48].as_slice(), &[8, 32, 48], &[16, 32, 48]] {
                assert!(edges.iter().all(|&edge| (rows <= edge) == (bucket <= edge)));
            }
        }
        // A genuinely new edge changes ordinary padding, even when verify rows already include it.
        let old = DecodeBuckets::from_manifest(&native_manifest(serde_json::json!([16, 32, 48])))?;
        assert_eq!(old.bucket(5)?, 16);
        assert_eq!(union.bucket(5)?, 8);
        assert_eq!(union.bucket(9)?, 16);
        assert_eq!(union.graph_rows(8, 16, 64), old.graph_rows(8, 16, 64));
        Ok(())
    }

    #[test]
    fn context_tiles_reject_mixed_policy_and_pin_scalar_route() -> Result<()> {
        let mut manifest = native_manifest(serde_json::json!([8, 16, 32, 48]));
        add_manifest_programs(&mut manifest);
        let baseline = ContextLayout::from_manifest(&manifest, MlaKvLayout::Bf16, 8192, 128, 3)?;
        for rows in 1..=64 {
            assert_eq!(baseline.tiles().unwrap().tile(rows)?, 8);
            assert_eq!(baseline.tiles().unwrap().index(rows)?, 0);
        }
        assert!(baseline.tiles().unwrap().tile(0).is_err());
        assert!(baseline.tiles().unwrap().tile(65).is_err());
        let index = manifest["programs"].as_array().unwrap().iter()
            .position(|p| p["name"] == "kimik3_mla_partial_h0_t8_m64").unwrap();
        let mixed = (1..=64).map(|rows| if rows < 4 { 8 } else { 16 }).collect::<Vec<_>>();
        for bad in [serde_json::Value::Null, serde_json::json!([]), serde_json::json!(vec![8; 63]),
            serde_json::json!(vec![4; 64]), serde_json::json!(vec!["8"; 64]), serde_json::json!(vec![16; 64]),
            serde_json::json!(mixed)] {
            let mut broken = manifest.clone();
            broken["programs"][index]["geometry"]["context_heads_per_tile"] = bad;
            assert!(ContextLayout::from_manifest(&broken, MlaKvLayout::Bf16, 8192, 128, 3).is_err());
        }
        let mut broken = manifest;
        broken["programs"][index]["geometry"]["heads_per_tile"] = 16.into();
        assert!(ContextLayout::from_manifest(&broken, MlaKvLayout::Bf16, 8192, 128, 3).is_err());
        Ok(())
    }

    #[test]
    fn bms_gather_stages_native_pages_in_both_parity_slots() -> Result<()> {
        let native: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/kimi_bms_wave_d_sm120.json"))?;
        for format in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let mut manifest = native_manifest(serde_json::json!([8, 16, 32, 48]));
            add_manifest_programs_for(&mut manifest, format);
            for family in ["kimik3", "kimik31"] {
                let name = format!("{family}_paged_staging_gather{}", format.program_suffix());
                let gather = native["programs"].as_array().unwrap().iter().find(|p| p["name"] == name).unwrap();
                let geometry = &gather["geometry"];
                assert!(gather_geometry_matches(format, geometry));
                let mut truncated = geometry.clone();
                truncated["page_bytes"] = (ROWS * format.record_bytes()).into();
                assert!(!gather_geometry_matches(format, &truncated));
                if family == "kimik3" {
                    let index = manifest["programs"].as_array().unwrap().iter().position(|p| p["name"] == name).unwrap();
                    manifest["programs"][index] = gather.clone();
                    let layout = ContextLayout::from_manifest(&manifest, format, 8192, 128, 3)?;
                    let stride = geometry["page_bytes"].as_u64().unwrap();
                    assert_eq!(layout.buffers().staging_unit_bytes, stride);
                    let demands = layout.with_served_context(129)?.buffers().demands()?;
                    for gpu in 0..2 {
                        let staging = demands.iter().find(|d| d.gpu == gpu && d.group == "context staging").unwrap();
                        assert_eq!(staging.bytes, 2 * 3 * stride);
                    }
                    manifest["programs"][index]["geometry"] = truncated;
                    assert!(ContextLayout::from_manifest(&manifest, format, 8192, 128, 3).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn context_split_abi_rejects_old_and_mixed_live_markers() -> Result<()> {
        let mut manifest = native_manifest(serde_json::json!([8, 16, 32, 48]));
        add_manifest_programs(&mut manifest);
        // BMS is excluded from PhysicalKvLayout::ALL (public candidates).
        // Add an explicit private scalar descriptor only for this ABI unit test.
        add_manifest_programs_for(&mut manifest, MlaKvLayout::I4m);
        for format in [MlaKvLayout::Bf16, MlaKvLayout::I4m] {
            let name = format!("kimik3_mla_partial{}_h0_t8_m64", format.program_suffix());
            let programs = manifest["programs"].as_array().unwrap();
            let index = programs.iter().position(|p| p["name"] == name).unwrap();
            let mut with_live = manifest.clone();
            let mut live = programs[index].clone();
            live["name"] = format!("{name}_live").into();
            with_live["programs"].as_array_mut().unwrap().push(live);
            let load = |m: &serde_json::Value| ContextLayout::from_manifest(m, format, 8192, 128, 3);
            load(&with_live)?;
            let live_index = programs.len();
            for which in [index, live_index] {
                let mut mismatched = with_live.clone();
                mismatched["programs"][which]["geometry"]["per_row_splits"] = format.is_bms().into();
                assert!(load(&mismatched).is_err());
                let mut missing = with_live.clone();
                missing["programs"][which]["geometry"].as_object_mut().unwrap().remove("per_row_splits");
                assert_eq!(load(&missing).is_ok(), format.is_bms());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "CPU only: authentic scalar manifest and metadata-only per-row projection (not linked objects)"]
    fn context_per_row_splits_real_manifest_contract() -> Result<()> {
        let read = |env| -> Result<serde_json::Value> {
            Ok(serde_json::from_slice(&std::fs::read(std::env::var(env)?)?)?)
        };
        let old = read("CUTEAFD_KIMI_SPLITS_OLD_MANIFEST")?;
        let candidate = read("CUTEAFD_KIMI_SPLITS_PROJECTED_MANIFEST")?;
        for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8, MlaKvLayout::I8RopeI8,
            MlaKvLayout::I4, MlaKvLayout::I4RopeI8] {
            for cap in [64, 128] {
                let load = |manifest: &serde_json::Value| ContextLayout::from_variant(manifest, format, 8192, 128, 3, false, cap);
                assert!(load(&old).is_err(), "old scalar split ABI accepted: {format}/{cap}");
                let layout = load(&candidate)?;
                let policy = layout.tiles().context("missing Context tile policy")?;
                for rows in 1..=cap { assert_eq!(policy.tile(rows)?, 8); }
                let stride = cap * 4;
                assert_eq!(layout.metadata_extent("active splits", 2)?, (2 * stride, stride));
                for suffix in ["", "_live"] {
                    let mut mixed = candidate.clone();
                    let name = format!("kimik3_mla_partial{}_h0_t8_m{cap}{suffix}", format.program_suffix());
                    if let Some(entry) = mixed["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == name) {
                        entry["geometry"]["per_row_splits"] = false.into();
                        assert!(load(&mixed).is_err(), "mixed split ABI accepted: {name}");
                    } else { assert_eq!(suffix, "_live", "required base missing: {name}"); }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn named_runtime_allocations_equal_planner_context_charges() {
        let mut manifest = serde_json::json!({"programs":[]});
        add_manifest_programs(&mut manifest);
        for &format in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            for extent in [262_144, 524_288, 1_048_576] {
                let layout = ContextLayout::from_manifest(&manifest, format, extent, 2752, 3).unwrap();
                let buffers = layout.buffers();
                let demands = buffers.demands().unwrap();
                for gpu in 0..2 {
                    let charge = |name: &str| demands.iter().find(|d| d.gpu == gpu && d.group == name).unwrap().bytes;
                    assert_eq!(charge("context workspace"), layout.workspace().iter().map(|(_, n)| *n as u64).sum::<u64>());
                    assert_eq!(charge("context staging"), 2 * extent as u64 * format.record_bytes() as u64);
                    assert_eq!(charge("context exchange"), cuteafd_loader_placement::placement::ContextExchangeLayout::new(&buffers).bytes().unwrap());
                }
                for name in layout.metadata_names() {
                    let bytes = layout.workspace().into_iter().find(|(key, _)| *key == name).unwrap().1;
                    for bank in 0..3 {
                        let (offset, stride) = layout.metadata_extent(name, bank).unwrap();
                        assert_eq!(offset, bank * stride);
                        assert_eq!(stride % 256, 0);
                        assert_eq!(3 * stride, bytes);
                    }
                    assert!(layout.metadata_extent(name, 3).is_err());
                }
            }
        }
    }

    #[test]
    fn k31_context_admits_selected_partials_and_exact_candidate_owners() -> Result<()> {
        // Every record; sparkinfer's manifests spell the kernel kv_cache (`i8` is `i8:bf16`).
        for &format in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            let scratch = ROWS * HEADS * 16 * (512 * 2 + 4);
            let entries = |kv_cache: &str| variant_program_names(format, true, ROWS).into_iter().map(|name| {
                let begin = if name.contains("_h0_") { 0 } else { HEADS };
                serde_json::json!({"name":name,"scratch_bytes_at_capacity":{"scratch":scratch},
                    "geometry":{"heads":96,"head_begin":begin,"head_count":HEADS,"max_rows":ROWS,
                        "page_size":1,"topk":2048,"num_splits":16,"lse_base":2,"norm_eps":1e-5,
                        "kv_cache":kv_cache,"unit_rows":ROWS,"row_chunk_size":ROWS}})
            }).collect::<Vec<_>>();
            let manifest_for = |kv_cache: &str| {
                let mut manifest = serde_json::json!({"programs":entries(kv_cache)});
                for rows in [64, 4096] {
                    manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                        "name":format!("kimik31_index_producer_m{rows}"),
                        "geometry":{"sparse_mla_row_chunk_size":ROWS}}));
                }
                manifest["programs"][0]["geometry"] = serde_json::json!({"heads":HEADS,"has_sink":false});
                manifest["programs"][2]["geometry"] = serde_json::json!({"row_bytes":format.record_bytes(),
                    "page_rows":ROWS,"page_bytes":ROWS * format.record_bytes()});
                manifest
            };
            if format.kernel_kv_cache(true) != format.label() {
                // A launch spelling where the kernels record their canonical one names no export.
                assert!(ContextLayout::from_variant(&manifest_for(format.label()), format, 8192, 2752, 3, true, ROWS).is_err());
            }
            let mut manifest = serde_json::json!({"programs":entries(format.kernel_kv_cache(true))});
            for rows in [64, 4096] {
                manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                    "name":format!("kimik31_index_producer_m{rows}"),
                    "geometry":{"sparse_mla_row_chunk_size":ROWS}}));
            }
            manifest["programs"][0]["geometry"] = serde_json::json!({"heads":HEADS,"has_sink":false});
            manifest["programs"][2]["geometry"] = serde_json::json!({"row_bytes":format.record_bytes(),
                "page_rows":ROWS,"page_bytes":ROWS * format.record_bytes()});
            let layout = ContextLayout::from_variant(&manifest, format, 8192, 2752, 3, true, ROWS)?;
            assert!(layout.dsa() && layout.tiles().is_none());
            assert_eq!(layout.decode().plain(), (1..=ROWS).collect::<Vec<_>>());
            assert_eq!(layout.decode().graph_rows(0, 1, ROWS), (1..=ROWS).collect::<Vec<_>>());
            for rows in 1..=ROWS { assert_eq!(layout.decode().dispatch_rows(rows, false)?, rows); }
            assert_eq!(layout.buffers().candidate_row_bytes, 2048 * 8);
            let candidates = layout.workspace().iter().filter(|(name, _)| name.starts_with("DSA "))
                .map(|(_, bytes)| *bytes).sum::<usize>();
            assert_eq!(candidates, 2752 * 4 * 2048 * 4 + ROWS * (2048 * 4 + 4) + 2752 * 4 * 3);
            for unit in [64, 2752, 4096] {
                let layout = ContextLayout::from_variant(&manifest, format, 8192, unit, 3, true, ROWS)?;
                let owners = layout.workspace();
                for name in ["decode input", "decode output", "active splits"] {
                    assert!(!owners.iter().any(|(key, _)| *key == name));
                }
                for name in ["DSA global scores", "DSA global indices", "DSA merged scores", "DSA merged indices"] {
                    assert_eq!(owners.iter().filter(|(key, _)| *key == name).count(), 1);
                    assert_eq!(owners.iter().find(|(key, _)| *key == name).unwrap().1, unit * 2048 * 4);
                }
                assert_eq!(layout.metadata_extent("DSA merged lengths", 2)?, (2 * unit * 4, unit * 4));
                assert_eq!(layout.metadata_extent("compact page tables", 0)?.1, unit * 64 * 4);
            }
            let prepared = ContextLayout::from_variant(&manifest, format, 1_048_576, 2752, 3, true, ROWS)?;
            for extent in [1, 65, 8192, 131_201, 997_376, 1_048_576] {
                let resolved = prepared.with_served_context(extent)?;
                let fresh = ContextLayout::from_variant(&manifest, format, extent, 2752, 3, true, ROWS)?;
                assert_eq!(resolved, fresh, "resolved history must equal fresh layout at {extent}");
                assert_eq!(resolved.metadata_extent("compact page tables", 0)?.1,
                    (2752 * extent.div_ceil(64).div_ceil(2) * 4).max(256).next_multiple_of(256));
                assert_eq!(resolved.buffers().demands()?[0].bytes,
                    2 * extent.div_ceil(64) as u64 * 64 * format.record_bytes() as u64);
            }
            assert!(prepared.with_served_context(0).is_err());
            assert!(prepared.with_served_context(1_048_577).is_err());
            assert_eq!(layout.buffers().workspace_bytes,
                layout.workspace().iter().map(|(_, bytes)| *bytes as u64).sum::<u64>());
            assert!(ContextLayout::from_manifest(&manifest, format, 8192, 2752, 3).is_err());
            for field in ["norm_eps", "lse_base", "topk", "head_begin", "page_size", "kv_cache"] {
                let mut broken = manifest.clone();
                broken["programs"][3]["geometry"][field] = serde_json::Value::Null;
                assert!(ContextLayout::from_variant(&broken, format, 8192, 2752, 3, true, ROWS).is_err(), "{field}");
            }
            for name in variant_program_names(format, true, ROWS) {
                let mut broken = manifest.clone();
                broken["programs"].as_array_mut().unwrap().retain(|program| program["name"] != name);
                assert!(ContextLayout::from_variant(&broken, format, 8192, 2752, 3, true, ROWS).is_err(), "{name}");
            }
        }
        Ok(())
    }

    #[test]
    fn k3_context_checks_each_gather_extent_before_admission() -> Result<()> {
        let mut manifest = serde_json::json!({"programs":[]});
        add_manifest_programs(&mut manifest);
        for (format, name, row_bytes, page_bytes) in [
            (MlaKvLayout::Bf16, "kimik3_paged_staging_gather", 1152, 73728),
            (MlaKvLayout::Fp8, "kimik3_paged_staging_gather_fp8", 656, 41984),
        ] {
            let idx = manifest["programs"].as_array().unwrap().iter().position(|p| p["name"] == name).unwrap();
            let geometry = serde_json::json!({"row_bytes":row_bytes,"page_rows":64,"page_bytes":page_bytes});
            manifest["programs"][idx]["geometry"] = geometry;
            ContextLayout::from_manifest(&manifest, format, 1024, 64, 1)?;
            for (field, invalid) in [("row_bytes", row_bytes - 1), ("page_rows", 63), ("page_bytes", page_bytes + 1)] {
                let mut broken = manifest.clone();
                broken["programs"][idx]["geometry"][field] = invalid.into();
                let error = ContextLayout::from_manifest(&broken, format, 1024, 64, 1).unwrap_err();
                assert_eq!(error.to_string(), format!("Kimi context {name} gather geometry differs"), "{field}");
            }
        }
        Ok(())
    }

    #[test]
    fn context_manifest_is_format_specific_and_fails_closed() {
        let mut manifest = serde_json::json!({"programs":[]});
        add_manifest_programs(&mut manifest);
        for name in program_names(MlaKvLayout::Fp8) {
            let mut bad = manifest.clone();
            bad["programs"].as_array_mut().unwrap().retain(|p| p["name"] != name);
            assert!(ContextLayout::from_manifest(&bad, MlaKvLayout::Fp8, 1024, 64, 1)
                .unwrap_err().to_string().contains(&name));
        }
        let mut bad = manifest.clone();
        bad["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == "kimik3_mla_partial_fp8_h0_t8_m64")
            .unwrap()["scratch_bytes_at_capacity"]["scratch"] = 1.into();
        assert!(ContextLayout::from_manifest(&bad, MlaKvLayout::Fp8, 1024, 64, 1).is_err());
        assert!(ContextLayout::from_manifest(&manifest, MlaKvLayout::Fp8, usize::MAX, 64, 1).is_err());
    }
}
