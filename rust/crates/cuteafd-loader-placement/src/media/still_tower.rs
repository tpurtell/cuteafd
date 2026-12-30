//! Exact header-native arenas and phase scratch for independent still towers.
//! This inventory does not qualify native execution or choose a placement.
use crate::{plan::Checkpoint, serving_capacity::WeightArenaLayout};
use anyhow::{ensure, Context, Result};

/// Ledger identity for a packed tower backing, independent of its family or owner.
pub const fn vision_weight_arena_label() -> &'static str { "vision packed weight arena" }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StillTowerKind { Kimi, MiniMax, Inkling2, Step5, Hy4Flash, Hy4, Pixtral, Glm54 }

impl StillTowerKind {
    /// Whether this tower borrows the shared media cuBLAS GEMM handle in
    /// `native/shared/cuda/vision_runtime.cu` (`blas_bytes != 0`).
    /// Native generic (`s->tower`) and perception (`s->perception`) towers use
    /// zero cuBLAS workspace and never create a cuBLAS handle.
    pub const fn uses_blas(self) -> bool {
        matches!(self, Self::Glm54 | Self::Pixtral)
    }

    pub const fn worker_prefix(self) -> &'static str {
        match self {
            Self::Kimi => "kimi",
            Self::MiniMax => "minimax",
            Self::Inkling2 => "inkling2",
            Self::Step5 => "step5",
            Self::Hy4Flash => "hy4_flash",
            Self::Hy4 => "hy4",
            Self::Pixtral => "nemochonk",
            Self::Glm54 => "glm54",
        }
    }
}

#[derive(Clone, Debug)]
pub struct StillTowerInventory {
    pub kind: StillTowerKind,
    pub arena: WeightArenaLayout,
    pub scratch: u64,
    pub max_output_rows: usize,
    /// Peak host staging bytes required by `Bf16Rows` when FITQ `rot_out=1` vision matrices
    /// are decoded on host/Spark from a mounted snapshot (`0` for exact BF16 towers).
    pub decoded_host_bytes: u64,
}

impl StillTowerInventory {
    /// NemoChonk's Pixtral tower, resident as BF16. `decoded_host_bytes` is the workspace that a FITQ 2.0
    /// package needs to decode one of its matrices or marker rows.
    pub fn pixtral(contract: &cuteafd_loader_io::media::vision_contracts::pixtral::NemoChonkPixtralContract,
        max_output_rows: usize, decoded_host_bytes: u64) -> Result<Self> {
        let limit = contract.max_merged_tokens();
        ensure!((1..=limit).contains(&max_output_rows), "Pixtral still tower merged rows {max_output_rows} outside 1..={limit}");
        let arena = WeightArenaLayout::new("nemochonk/vision", contract.resident_regions())?;
        ensure!(arena.bytes() as u64 == contract.resident_weight_bytes(), "Pixtral packed vision arena differs from contract");
        let scratch = cuteafd_loader_io::media::vision_contracts::pixtral::scratch_bytes(max_output_rows as u64, contract.lm_hidden)?;
        Ok(Self { kind: StillTowerKind::Pixtral, arena, scratch, max_output_rows, decoded_host_bytes })
    }

    pub fn from_checkpoint(checkpoint: &Checkpoint, max_output_rows: usize) -> Result<Self> {
        if checkpoint.model_type().is_none() && checkpoint.config.get("vision_encoder").is_some() {
            use cuteafd_loader_io::media::vision_contracts::pixtral;
            let contract = pixtral::NemoChonkPixtralContract::from_params(&checkpoint.config)?;
            contract.validate_tensors(checkpoint.tensors.iter().map(|t| &t.meta))?;
            return Self::pixtral(&contract, max_output_rows, 0);
        }
        if matches!(checkpoint.model_type(), Some("inkling2" | "inkling2_loop" | "step5_vl")) {
            use cuteafd_loader_io::media::perception_vision::{PerceptionGeometry, PerceptionKind};
            let geometry = PerceptionGeometry::from_config(&checkpoint.config).map_err(anyhow::Error::msg)?;
            let physical = geometry.resident_weights(checkpoint.tensors.iter().map(|t| &t.meta))
                .map_err(anyhow::Error::msg)?;
            let kind = match geometry.kind { PerceptionKind::Inkling2 => StillTowerKind::Inkling2,
                PerceptionKind::Step5 => StillTowerKind::Step5 };
            let regions = geometry.tensor_shapes().into_iter().map(|(name, shape)|
                (name, shape.into_iter().product::<usize>() * 2));
            let arena = WeightArenaLayout::new(if kind == StillTowerKind::Inkling2 { "inkling2/vision" }
                else { "step5/vision" }, regions.chain([("rotary.inv_freq".into(), geometry.inv_freq().len()*4)]))?;
            ensure!(arena.bytes() as u64 == physical, "PE packed arena differs from native inventory");
            let scratch = geometry.scratch_bytes(u64::try_from(max_output_rows)?).map_err(anyhow::Error::msg)?;
            return Ok(Self { kind, arena, scratch, max_output_rows, decoded_host_bytes: 0 });
        }
        if checkpoint.model_type() == Some("glm_loop") {
            use cuteafd_loader_io::media::vision_contracts::glm::{glm54_scratch_bytes, GLM54, ROTARY_BYTES};
            GLM54.validate(&checkpoint.config)?;
            let (regions, decoded_host_bytes, has_native_fq6) = if let Some(manifest) = checkpoint.view.as_ref().and_then(|v| v.fitq2()) {
                use cuteafd_core::DType;
                use cuteafd_loader_io::formats::fitq2::{
                    fq6_vision_region_bytes, tile_needs_fq6_interleave, Bf16Rows, Kind,
                };
                let expected = GLM54.tensors();
                let vision_count = manifest.records.iter()
                    .filter(|(name, rec)| name.starts_with("model.visual.") && rec.kind != Kind::Signs)
                    .count();
                ensure!(vision_count == expected.len(),
                    "GLM resident tower needs {} tensors, found {}", expected.len(), vision_count);
                let mut regions = Vec::with_capacity(expected.len() + 1);
                let mut decode_peak = 0u64;
                let mut any_native_fq6 = false;
                for (leaf, shape) in expected {
                    let full = format!("model.visual.{leaf}");
                    let record = manifest.records.get(&full)
                        .with_context(|| format!("missing {full}"))?;
                    let bytes = shape.iter().product::<usize>() * 2;
                    ensure!(record.shape == shape, "{full}: expected shape {shape:?}, found {:?}", record.shape);
                    let resident_bytes = match &record.kind {
                        Kind::Exact => {
                            let data = record.parts.get("data")
                                .with_context(|| format!("{full}: missing exact vision data"))?;
                            ensure!(data.dtype == DType::Bf16 && data.byte_length == bytes as u64,
                                "{full} needs BF16 {shape:?}");
                            if shape.len() == 1 { 2 * bytes } else { bytes }
                        }
                        Kind::Decoded { marker, rot_out, sign_in, .. } => {
                            ensure!(GLM54.is_decoded_matrix(&full),
                                "{full}: unexpected decoded GLM-5.4 vision tensor");
                            ensure!(*rot_out == 1 && tile_needs_fq6_interleave(*marker),
                                "{full}: expected input-only fq6 vision");
                            let [rows, cols] = shape[..] else {
                                anyhow::bail!("{full}: decoded vision tensor is not 2D");
                            };
                            let signs = manifest.records.get(sign_in)
                                .with_context(|| format!("{full}: missing vision signs {sign_in}"))?;
                            ensure!(signs.kind == Kind::Signs && signs.shape == [cols],
                                "{full}: invalid vision input signs {sign_in}");
                            decode_peak = decode_peak.max(Bf16Rows::host_bytes(&record.kind, [rows, cols])? as u64);
                            bytes
                        }
                        Kind::NativeVisionFq6 { marker, rot_in, sign_in } => {
                            ensure!(GLM54.is_decoded_matrix(&full),
                                "{full}: unexpected native fq6 GLM-5.4 vision tensor");
                            ensure!(*rot_in == 128 && tile_needs_fq6_interleave(*marker),
                                "{full}: expected rot_in=128 fq6 vision");
                            let [rows, cols] = shape[..] else {
                                anyhow::bail!("{full}: native fq6 vision tensor is not 2D");
                            };
                            let signs = manifest.records.get(sign_in)
                                .with_context(|| format!("{full}: missing vision signs {sign_in}"))?;
                            ensure!(signs.kind == Kind::Signs && signs.shape == [cols],
                                "{full}: invalid vision input signs {sign_in}");
                            any_native_fq6 = true;
                            fq6_vision_region_bytes(cols, rows)?
                        }
                        other => anyhow::bail!("{full}: unsupported GLM-5.4 vision record kind {other:?}"),
                    };
                    regions.push((full, resident_bytes));
                }
                regions.push(("rotary.inv_freq".into(), ROTARY_BYTES));
                (regions, decode_peak, any_native_fq6)
            } else {
                (GLM54.resident_regions(checkpoint.tensors.iter().map(|tensor| (tensor.meta.name.as_str(), &tensor.meta)))?, 0, false)
            };
            let mut scratch = glm54_scratch_bytes(max_output_rows)?;
            if has_native_fq6 {
                let extra = cuteafd_loader_io::formats::fitq2::glm54_vision_fq6_scratch_bytes(
                    max_output_rows,
                    true,
                )?;
                scratch = scratch
                    .checked_add(extra.next_multiple_of(256) as u64)
                    .context("GLM-5.4 native fq6 vision scratch overflow")?;
            }
            return Ok(Self { kind: StillTowerKind::Glm54, arena: WeightArenaLayout::new("glm54/vision", regions)?,
                scratch, max_output_rows, decoded_host_bytes });
        }
        let tensors=checkpoint.tensors.iter().map(|tensor| &tensor.meta);
        let (kind,id,regions,constant_bytes,limit)=match checkpoint.model_type() {
            Some("kimi_k3"|"kimi_k31")=>{
                let contract=cuteafd_loader_io::media::vision_contracts::kimi::VisionContract::from_config(&checkpoint.config)?;
                let packed=contract.pack(tensors)?;
                let regions=packed.tensors.into_iter().map(|tensor| {
                    Ok((tensor.metadata.name,usize::try_from(tensor.metadata.byte_length)?))
                }).collect::<Result<Vec<_>>>()?;
                (StillTowerKind::Kimi,"kimi/vision",regions,128,
                    cuteafd_loader_io::media::vision_contracts::kimi::MAX_IMAGE_TOKENS as usize)
            },
            Some("minimax_m3_vl")=>{
                let contract=cuteafd_loader_io::media::vision_contracts::minimax::VisionContract::from_config(&checkpoint.config)?;
                let packed=contract.pack(tensors)?;
                let regions=packed.tensors.into_iter().map(|tensor| {
                    Ok((tensor.metadata.name,usize::try_from(tensor.resident_bytes)?))
                }).collect::<Result<Vec<_>>>()?;
                (StillTowerKind::MiniMax,"minimax/vision",regions,52,
                    cuteafd_loader_io::media::vision_contracts::minimax::MAX_IMAGE_TOKENS)
            },
            Some("hy_v4_flash")=>{
                use cuteafd_loader_io::media::vision_contracts::hy4_flash::{VisionContract, MAX_MERGED_ROWS};
                let contract=VisionContract::from_config(&checkpoint.config)?;
                ensure!((1..=MAX_MERGED_ROWS).contains(&max_output_rows),"still tower output rows outside 1..={MAX_MERGED_ROWS}");
                if let Some(manifest) = checkpoint.view.as_ref().and_then(|v| v.fitq2())
                    .filter(|m| m.records.iter().any(|(name, rec)| {
                        VisionContract::is_tensor(name)
                            && rec.kind != cuteafd_loader_io::formats::fitq2::Kind::Signs
                    }))
                {
                    use cuteafd_core::DType;
                    use cuteafd_loader_io::formats::fitq2::{
                        fq6_vision_region_bytes, hy4_flash_vision_fq6_scratch_bytes,
                        validate_fq6_vision_geometry, FITQ2_FQ6_MARKER, Kind,
                    };
                    let expected = contract.tensor_shapes();
                    let vision_count = manifest.records.iter()
                        .filter(|(name, rec)| VisionContract::is_tensor(name) && rec.kind != Kind::Signs)
                        .count();
                    ensure!(vision_count == expected.len(),
                        "Hy4-flash vision tower needs {} vit.* tensors, found {}", expected.len(), vision_count);
                    let mut regions = Vec::with_capacity(expected.len());
                    let mut any_native_fq6 = false;
                    for (name, shape) in expected {
                        let record = manifest.records.get(&name)
                            .with_context(|| format!("missing Hy4-flash vision tensor {name}"))?;
                        ensure!(record.shape == shape, "{name}: expected shape {shape:?}, found {:?}", record.shape);
                        let resident_bytes = match &record.kind {
                            Kind::Exact => {
                                let bytes = shape.iter().try_fold(2usize, |n, &d| n.checked_mul(d))
                                    .context("Hy4-flash vision extent overflow")?;
                                let data = record.parts.get("data")
                                    .with_context(|| format!("{name}: missing exact vision data"))?;
                                ensure!(data.dtype == DType::Bf16 && data.byte_length == bytes as u64,
                                    "{name} needs BF16 {shape:?}");
                                bytes
                            }
                            Kind::NativeVisionFq6 { marker, rot_in, sign_in } => {
                                let expected_rot = VisionContract::expected_native_fq6_rot_in(&name)
                                    .with_context(|| format!("{name}: not an eligible Hy4-flash native fq6 vision GEMM"))?;
                                ensure!(*marker == FITQ2_FQ6_MARKER,
                                    "{name}: unsupported native vision code marker {marker} (expected fq6)");
                                ensure!(*rot_in == expected_rot,
                                    "{name}: native fq6 vision rotation mismatch (expected rot_in={expected_rot}, got rot_in={rot_in})");
                                let &[rows, cols] = shape.as_slice() else {
                                    anyhow::bail!("{name}: native fq6 vision tensor is not 2D");
                                };
                                validate_fq6_vision_geometry(cols, rows, *rot_in)?;
                                let signs = manifest.records.get(sign_in)
                                    .with_context(|| format!("{name}: missing vision signs {sign_in}"))?;
                                ensure!(signs.kind == Kind::Signs && signs.shape == [cols],
                                    "{name}: invalid vision input signs {sign_in}");
                                any_native_fq6 = true;
                                fq6_vision_region_bytes(cols, rows)?
                            }
                            other => anyhow::bail!("{name}: unsupported Hy4-flash vision record kind {other:?}"),
                        };
                        regions.push((name, resident_bytes));
                    }
                    let arena = WeightArenaLayout::new("hy4_flash/vision", regions)?;
                    let mut scratch = scratch_bytes(StillTowerKind::Hy4Flash, max_output_rows)?;
                    if any_native_fq6 {
                        let extra = hy4_flash_vision_fq6_scratch_bytes(max_output_rows, true)?;
                        scratch = scratch
                            .checked_add(extra.next_multiple_of(256) as u64)
                            .context("Hy4-flash native fq6 vision scratch overflow")?;
                    }
                    return Ok(Self { kind: StillTowerKind::Hy4Flash, arena, scratch, max_output_rows, decoded_host_bytes: 0 });
                }
                let packed=contract.pack(tensors)?;
                let regions=packed.tensors.into_iter().map(|tensor| {
                    Ok((tensor.metadata.name,usize::try_from(tensor.metadata.byte_length)?))
                }).collect::<Result<Vec<_>>>()?;
                let arena=WeightArenaLayout::new("hy4_flash/vision",regions)?;
                ensure!(arena.bytes() as u64==packed.arena_bytes,"Hy4-flash packed vision arena differs from header pack");
                let scratch=scratch_bytes(StillTowerKind::Hy4Flash,max_output_rows)?;
                return Ok(Self {kind:StillTowerKind::Hy4Flash,arena,scratch,max_output_rows,decoded_host_bytes:0});
            },
            Some("hy_v4_vl")=>{
                let contract=cuteafd_loader_io::media::vision_contracts::hy4::vision_contract(&checkpoint.config)?;
                let packed=cuteafd_loader_io::media::vision_contracts::hy4::pack(&contract,tensors)?;
                let regions=packed.tensors.into_iter().map(|tensor| {
                    Ok((tensor.metadata.name,usize::try_from(tensor.metadata.byte_length)?))
                }).collect::<Result<Vec<_>>>()?;
                let limit=cuteafd_loader_io::media::vision_contracts::hy4::MAX_MERGED_ROWS;
                ensure!((1..=limit).contains(&max_output_rows),"still tower output rows outside 1..={limit}");
                let arena=WeightArenaLayout::new("hy4/vision",regions)?;
                ensure!(arena.bytes() as u64==packed.arena_bytes,"Hy4 packed vision arena differs from header pack");
                let scratch=scratch_bytes(StillTowerKind::Hy4,max_output_rows)?;
                return Ok(Self {kind:StillTowerKind::Hy4,arena,scratch,max_output_rows,decoded_host_bytes:0});
            },
            other=>anyhow::bail!("no independent still tower for {other:?}"),
        };
        ensure!((1..=limit).contains(&max_output_rows),"still tower output rows outside 1..={limit}");
        let arena=WeightArenaLayout::new(id,regions.into_iter().chain([
            ("rotary.inv_freq".into(),constant_bytes)]))?;
        let scratch=scratch_bytes(kind,max_output_rows)?;
        Ok(Self {kind,arena,scratch,max_output_rows,decoded_host_bytes:0})
    }
}

/// Mirror the production phase liveness in scratch_generic_tower, with every
/// individually aligned request and the same peak union (not a payload sum).
pub fn scratch_bytes(kind: StillTowerKind, rows: usize) -> Result<u64> {
    ensure!(!matches!(kind, StillTowerKind::Inkling2 | StillTowerKind::Step5 | StillTowerKind::Pixtral | StillTowerKind::Glm54),
        "PE, Pixtral and GLM-5.4 scratch come from their own contracts");
    if matches!(kind, StillTowerKind::Hy4Flash | StillTowerKind::Hy4) {
        return hy4_scratch_bytes(kind, rows);
    }
    let limit=match kind {StillTowerKind::Kimi=>16698,StillTowerKind::MiniMax=>576,_=>unreachable!()};
    ensure!((1..=limit).contains(&rows),"still tower scratch capacity outside native range");
    let (hidden,attention,heads,intermediate,rotated,temporal,output,projector_hidden)=match kind {
        StillTowerKind::Kimi=>(1024u64,1536u64,12u64,4096u64,128u64,1u64,7168u64,4096u64),
        StillTowerKind::MiniMax=>(1280,1280,16,5120,78,2,6144,6144),
        _=>unreachable!(),
    };
    let units=u64::try_from(rows)?;
    let n=units.checked_mul(4).context("tower patch extent overflow")?;
    let align=|bytes:u64|->Result<u64>{Ok(bytes.checked_add(255).context("tower scratch alignment overflow")?/256*256)};
    let phase=|requests:&[u64]|->Result<u64>{requests.iter().try_fold(0u64,|sum,&bytes|
        sum.checked_add(align(bytes)?).context("tower scratch phase overflow"))};
    let persistent=phase(&[n*hidden*2,n*hidden*2,n*rotated/2*4,n*rotated/2*4,8])?;
    let mut phases=vec![
        phase(&[n*14*14*3,768*4,n*3*temporal*14*14*2])?,
        phase(&[n*hidden*2])?,
        phase(&[n*3*attention*2,n*hidden*2])?,
        phase(&[n*3*attention*2,n*attention*2,n*attention*2,n*attention*2])?,
        phase(&[n*attention*2,n*heads*4])?,
        phase(&[n*hidden*2,n*intermediate*2])?,
    ];
    if kind==StillTowerKind::MiniMax {
        phases.push(phase(&[n*6144*2,n*6144*2])?);
        // Grouping is a view of the first projector result: it cannot be
        // charged a second time, nor overlap the final projector activation.
        phases.push(phase(&[units*output*2,units*projector_hidden*2])?);
    } else {
        phases.push(phase(&[units*output*2,units*4*hidden*2,units*projector_hidden*2])?);
    }
    phases.push(phase(&[units*output*2,units*output*2])?);
    persistent.checked_add(*phases.iter().max().unwrap()).context("tower scratch total overflow")
}

/// Mirror of native `scratch_hy4_tower`: persistent residual/next/segment table,
/// then the largest phase (patch input, positions, attention, MLP, merger).
fn hy4_scratch_bytes(kind: StillTowerKind, rows: usize) -> Result<u64> {
    ensure!((1..=cuteafd_loader_io::media::vision_contracts::hy4_flash::MAX_MERGED_ROWS).contains(&rows),
        "Hy4 tower scratch capacity outside native range");
    let (h,i,o,m,heads)=match kind {
        StillTowerKind::Hy4Flash=>(1152u64,4304u64,3072u64,4608u64,16u64),
        StillTowerKind::Hy4=>(1536u64,6144u64,6144u64,6144u64,16u64),
        _=>unreachable!(),
    };
    let units=u64::try_from(rows)?;
    let n=units*4;
    let align=|bytes:u64|->Result<u64>{Ok(bytes.checked_add(255).context("tower scratch alignment overflow")?/256*256)};
    let phase=|requests:&[u64]|->Result<u64>{requests.iter().try_fold(0u64,|sum,&bytes|
        sum.checked_add(align(bytes)?).context("tower scratch phase overflow"))};
    let persistent=phase(&[n*h*2,n*h*2,9*4])?;
    let output_rows=units+units.min(8*64);
    let phases=[
        phase(&[n*16*16*3,768*4,n*768*2])?,
        phase(&[n*h*2])?,
        phase(&[n*h*2,n*h*2,n*h*2,n*h*2,n*h*2,n*heads*4])?,
        phase(&[n*h*2,n*i*2])?,
        phase(&[units*4*h*2,units*m*2,units*o*2,output_rows*o*2])?,
    ];
    persistent.checked_add(*phases.iter().max().unwrap()).context("tower scratch total overflow")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pe_checkpoint_inventory_matches_native_arena_and_scratch() -> Result<()> {
        use cuteafd_loader_io::media::perception_vision::PerceptionGeometry;
        use crate::plan::testing::{t, write_snapshot};
        let inkling: serde_json::Value = serde_json::from_str(include_str!("../../../cuteafd-loader/src/families/inkling2/fixtures/config.json"))?;
        let step: serde_json::Value = serde_json::from_str(include_str!("../../../cuteafd-loader/src/plan/families/step5/fixtures/official-nvfp4-config.json"))?;
        for (config, kind, expected) in [(inkling, StillTowerKind::Inkling2, 655_386_688),
            (step, StillTowerKind::Step5, 3_962_029_664)] {
            let geometry = PerceptionGeometry::from_config(&config).map_err(anyhow::Error::msg)?;
            let tensors = geometry.tensor_shapes().into_iter().map(|(name, shape)| t(name, "BF16", &shape)).collect::<Vec<_>>();
            let root = tempfile::tempdir()?;
            write_snapshot(root.path(), &config, &tensors, None);
            let checkpoint = Checkpoint::open(root.path())?;
            let inventory = StillTowerInventory::from_checkpoint(&checkpoint, 4096)?;
            assert_eq!(inventory.kind, kind);
            assert_eq!(inventory.arena.bytes() as u64, expected);
            assert_eq!(inventory.scratch, geometry.scratch_bytes(4096).map_err(anyhow::Error::msg)?);
            assert_eq!(inventory.arena.views().len(), tensors.len()+1);
            for (name, offset) in inventory.arena.views() {
                assert_eq!(offset.offset() % 256, 0, "{name}");
            }
            assert!(StillTowerInventory::from_checkpoint(&checkpoint, 4097).is_err());
        }
        Ok(())
    }

    #[test]
    fn hy4_scratch_is_bounded_and_monotone() {
        let full=scratch_bytes(StillTowerKind::Hy4Flash,4096).unwrap();
        assert!(full>scratch_bytes(StillTowerKind::Hy4Flash,1024).unwrap());
        // Attention phase (5 x n x 1152 BF16 + LSE) dominates at full capacity.
        assert_eq!(full,(2*16384*1152*2+256)+(5*16384*1152*2+16384*16*4));
        assert!(scratch_bytes(StillTowerKind::Hy4Flash,4097).is_err());
        assert!(scratch_bytes(StillTowerKind::Hy4Flash,0).is_err());

        let hy4_full=scratch_bytes(StillTowerKind::Hy4,4096).unwrap();
        assert!(hy4_full>full);
        assert!(hy4_full>scratch_bytes(StillTowerKind::Hy4,1024).unwrap());
        // Attention phase (5 x n x 1536 BF16 + LSE) dominates at full capacity.
        assert_eq!(hy4_full,(2*16384*1536*2+256)+(5*16384*1536*2+16384*16*4));
        assert!(scratch_bytes(StillTowerKind::Hy4,4097).is_err());
        assert!(scratch_bytes(StillTowerKind::Hy4,0).is_err());
    }

    #[test]
    fn phase_scratch_matches_native_capacity_receipts() {
        assert_eq!(scratch_bytes(StillTowerKind::Kimi,16698).unwrap(),1_538_887_936);
        assert_eq!(scratch_bytes(StillTowerKind::Kimi,4096).unwrap(),377_487_616);
        assert_eq!(scratch_bytes(StillTowerKind::MiniMax,4).unwrap(),480_512);
        assert_eq!(scratch_bytes(StillTowerKind::MiniMax,144).unwrap(),17_284_864);
        for kind in [StillTowerKind::Kimi,StillTowerKind::MiniMax] {
            assert!(scratch_bytes(kind,0).is_err());
            assert!(scratch_bytes(kind,16699).is_err());
        }
    }
}
