//! Persistent rank-local target owners and the ordinary forward stage order.
//! Expert execution and multi-rank completion are supplied by the engine;
//! this module does not create either a backend or an alternative model path.
use super::{
    cache::{CacheRank, HcaBatch},
    forward::{self, FfnBuffers, Forward, OrdinaryRank, OrdinaryUnit},
    mla::{AttentionUnit, TargetPhases},
    native::{NativeTarget, TargetHead},
    projections::TargetProjections,
    request::{HeadRows, UnitInput},
};
use crate::shared::{
    dense_trellis::ProjectionScratch,
    memory::device::{Device, DeviceOwner, Stream},
    prefill_pipeline::FfnRoute,
    prefix::view,
    token_io::DeviceLogits,
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, programs::Programs};
use cuteafd_loader::{
    families::ernie55_flash::{
        Ernie55FlashConfig,
        execution::{self, TargetCacheGeometry},
        projections::TargetWeightPlan,
    },
    plan::checkpoint::Checkpoint,
};
use std::rc::Rc;

/// Separate static owner: borrowed by the executor for its entire lifetime,
/// including startup phase initialization and all ordinary requests.
pub(crate) struct RankWeights<'a> {
    projections: TargetProjections<'a>,
    native: NativeTarget<'a>,
    device: Device<'a>,
    rank: usize,
    ranks: usize,
    rows: usize,
}

impl<'a> RankWeights<'a> {
    pub fn load(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &Checkpoint,
        cfg: &Ernie55FlashConfig,
        rank: usize,
        ranks: usize,
        rows: usize,
        context: usize,
        admitted: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2)
                && rank < ranks
                && (1..=4096).contains(&rows)
                && context > 0
                && context as u64 <= cfg.max_position,
            "ERNIE target rank capacity"
        );
        let plan = TargetWeightPlan::read(cfg, checkpoint, rank, ranks)?;
        let native = device.run(|| NativeTarget::load(programs, ranks, rows, context))?;
        let projections =
            TargetProjections::load(device, programs, checkpoint, &plan, rows, admitted)?;
        Ok(Self {
            projections,
            native,
            device,
            rank,
            ranks,
            rows,
        })
    }

    /// Exact workspace demand for this bound rank and head-row capacity,
    /// including alignment in packed projection scratch. The caller reconciles
    /// these named demands with placement before constructing a live lane.
    pub fn workspace_requirements(
        &self,
        cfg: &Ernie55FlashConfig,
        head_rows: usize,
    ) -> Result<WorkspaceAdmission> {
        ensure!(
            (1..=self.rows).contains(&head_rows),
            "ERNIE selected head capacity"
        );
        let layer = cfg
            .mla_layers()
            .into_iter()
            .find(|&layer| cfg.mla_owner(layer, self.ranks) == Some(self.rank))
            .context("ERNIE rank has no MLA layer")?;
        let stride = self
            .projections
            .layout(&format!(
                "model.layers.{layer}.self_attn.kv_a_proj_with_mqa"
            ))?
            .shape[0];
        let context = self.native.context();
        Ok(WorkspaceAdmission {
            ordinary: execution::ordinary_unit_layout(self.rows, self.ranks)?.bytes(),
            attention: execution::mla_unit_layout(self.rows, context, stride)?.bytes(),
            projection: self.projections.scratch_bytes()?,
            phases: execution::target_phase_bytes(context),
            head: execution::target_head_layout(head_rows, self.rank, self.ranks)?.bytes(),
            vocabulary_workspace: cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE,
        })
    }
}

/// Required local byte owners from admission, excluding the separately owned
/// KV/state pool and static weights. Do not infer admission from free memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkspaceAdmission {
    pub ordinary: usize,
    pub attention: usize,
    pub projection: usize,
    pub phases: usize,
    pub head: usize,
    pub vocabulary_workspace: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Attention(usize),
    Dense(usize),
    Route(usize),
    Land(usize),
    Head,
}

pub(crate) fn stages(cfg: &Ernie55FlashConfig) -> Vec<Stage> {
    let mut out = Vec::new();
    for layer in 0..cfg.layers {
        out.push(Stage::Attention(layer));
        if layer < cfg.first_dense {
            out.push(Stage::Dense(layer));
        } else {
            out.extend([Stage::Route(layer), Stage::Land(layer)]);
        }
    }
    out.push(Stage::Head);
    out
}

/// The actual routed-layer placement supplies its existing shared-engine
/// route classification. Dense layers never require an expert ticket.
/// This is the route inventory for `PrefillHooks::route`, not a private
/// prefill scheduler or a decision about where experts should live.
pub(crate) fn prefill_routes(
    cfg: &Ernie55FlashConfig,
    routed: &[FfnRoute],
) -> Result<Vec<FfnRoute>> {
    ensure!(
        routed.len() == cfg.layers - cfg.first_dense,
        "ERNIE prefill route inventory"
    );
    Ok(std::iter::repeat_n(FfnRoute::Local, cfg.first_dense)
        .chain(routed.iter().copied())
        .collect())
}

/// A single serialized lane. All workspaces are stable for its lifetime, and
/// the cache registers this stream as a reader before allocating live state.
/// The caller may retain the cache Rc for the shared exact prefix owner.
pub(crate) struct RankExecutor<'w, 'a> {
    forward: Forward<'w, 'a>,
    cache: Rc<CacheRank<'a>>,
    phases: TargetPhases<'a>,
    section: AttentionUnit<'a>,
    ordinary: OrdinaryUnit<'a>,
    scratch: Option<ProjectionScratch<'a>>,
    head: DeviceOwner<'a, TargetHead<'a>>,
    head_unit: OrdinaryUnit<'a>,
    cfg: &'w Ernie55FlashConfig,
    rank: usize,
    ranks: usize,
    rows: usize,
    head_rows: usize,
    stream: Rc<Stream<'a>>,
    stages: Vec<Stage>,
}

impl<'w, 'a> RankExecutor<'w, 'a> {
    pub fn new(
        weights: &'w RankWeights<'a>,
        programs: &Programs<'a>,
        cfg: &'w Ernie55FlashConfig,
        geometry: TargetCacheGeometry,
        head_rows: usize,
        admitted: WorkspaceAdmission,
    ) -> Result<Self> {
        let RankWeights {
            projections,
            native,
            device,
            rank,
            ranks,
            rows,
        } = weights;
        let (device, rank, ranks, rows) = (*device, *rank, *ranks, *rows);
        let required = weights.workspace_requirements(cfg, head_rows)?;
        ensure!(
            admitted == required,
            "ERNIE local workspace admission differs from native geometry: admitted {admitted:?}, required {required:?}"
        );
        ensure!(
            geometry.kv
                == cuteafd_loader::families::ernie55_flash::KvAdmission::new(
                    cfg,
                    rank,
                    ranks,
                    false,
                    geometry.kv.formats
                ),
            "ERNIE rank cache ownership"
        );
        let forward = Forward::new(
            projections,
            native,
            device,
            rank,
            ranks,
            rows,
            programs,
            cfg,
            geometry.kv.formats.mla,
        )?;
        let stream = Rc::new(Stream::new(device)?);
        let ordinary_layout = execution::ordinary_unit_layout(rows, ranks)?;
        let head_layout = execution::target_head_layout(head_rows, rank, ranks)?;
        let ordinary = OrdinaryUnit::allocate(
            device,
            ordinary_layout,
            admitted.ordinary,
            "ernie55_flash/ordinary-unit",
        )?;
        let head_unit = OrdinaryUnit::allocate(
            device,
            head_layout,
            admitted.head,
            "ernie55_flash/head-unit",
        )?;
        let scratch = projections.scratch()?;
        let section = AttentionUnit::new(stream.clone(), forward.mla_native(), admitted.attention)?;
        let phases = TargetPhases::new(device, native, forward.mla_native(), &stream)?;
        let head = device.own(|| TargetHead::new(device, ranks, head_rows))?;
        let cache = Rc::new(CacheRank::new(vec![stream.clone()], geometry, rows)?);
        if rank == 0 {
            device.run(|| unsafe {
                // SAFETY: retained token staging on the exclusive lane stream.
                device
                    .library
                    .reserve_h2d_ordered(ordinary.buffer("tokens")?, stream.raw)
            })?;
        }
        Ok(Self {
            forward,
            cache,
            phases,
            section,
            ordinary,
            scratch,
            head,
            head_unit,
            cfg,
            rank,
            ranks,
            rows,
            head_rows,
            stream,
            stages: stages(cfg),
        })
    }

    pub fn cache(&self) -> Rc<CacheRank<'a>> {
        self.cache.clone()
    }

    pub fn stream(&self) -> &Stream<'a> {
        &self.stream
    }

    /// Rank-local retained operands for the already implemented ordinary
    /// attention and dense-FFN adapters. A multi-rank owner must finish the
    /// existing shared section before alternating residual views. This
    /// exposes local ownership only, not a peer or expert execution path.
    pub fn rank_view(&self, flipped: bool) -> Result<OrdinaryRank<'_, 'w, 'a>> {
        let current = if flipped { "residual_next" } else { "residual" };
        let next = if flipped { "residual" } else { "residual_next" };
        Ok(OrdinaryRank {
            forward: &self.forward,
            cache: &self.cache,
            phases: &self.phases,
            section: &self.section,
            ordinary: &self.ordinary,
            scratch: self.scratch.as_ref(),
            residual: self.ordinary.buffer(current)?,
            output: self.ordinary.buffer(next)?,
        })
    }

    /// TP1 local embedding and unit construction. TP2 entry coordination is
    /// deliberately left to the existing engine interface.
    pub fn begin<'r>(&'r mut self, input: &'r UnitInput) -> Result<ActiveUnit<'r, 'w, 'a>> {
        let UnitInput {
            tokens,
            batch,
            heads,
        } = input;
        let head_count: usize = heads.iter().map(|h| h.rows.len()).sum();
        ensure!(
            self.ranks == 1
                && self.rank == 0
                && !tokens.is_empty()
                && tokens.len() <= self.rows
                && tokens.len() == batch.positions.len()
                && tokens.iter().all(|&t| (t as usize) < self.cfg.vocab)
                && head_count <= self.head_rows
                && heads.iter().all(|h| h.rows.end <= tokens.len()),
            "ERNIE local ordinary unit geometry"
        );
        let unit = ActiveUnit {
            owner: self,
            batch,
            heads,
            at: 0,
            flipped: false,
            head_count: 0,
        };
        let b = unit.owner.ordinary.buffer("tokens")?;
        let stream = &unit.owner.stream;
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        stream.device.run(|| unsafe {
            // SAFETY: retained staging, valid ids and same lane stream.
            stream
                .device
                .library
                .copy_h2d_reserved(b, &bytes, stream.raw)?;
            unit.owner
                .forward
                .embed(b, unit.residual()?, tokens.len(), stream)
        })?;
        Ok(unit)
    }
}

impl Drop for RankExecutor<'_, '_> {
    fn drop(&mut self) {
        self.stream.drain_or_abort("ERNIE rank executor teardown");
    }
}

/// Live unit borrows the exclusive lane. A dropped or failed unit drains
/// queued local work before releasing scratch; dropping is not a commit of
/// prefix state. The caller must discard/restore an incomplete request.
/// Any separate expert owner must finish its uses before this unit is dropped;
/// the local stream drain does not complete work submitted by that owner.
pub(crate) struct ActiveUnit<'r, 'w, 'a> {
    owner: &'r mut RankExecutor<'w, 'a>,
    batch: &'r HcaBatch,
    heads: &'r [HeadRows],
    at: usize,
    flipped: bool,
    head_count: usize,
}

/// Native routing operands in their ordinary local workspace. The expert
/// owner supplies the complete F32 weighted sum into `sum`, on this stream
/// or ordered before returning control to the unit. No substitute is valid.
pub(crate) struct RouteViews {
    pub latent: Buffer,
    pub ids: Buffer,
    pub weights: Buffer,
    pub sum: Buffer,
}

impl ActiveUnit<'_, '_, '_> {
    pub fn next(&self) -> Option<Stage> {
        self.owner.stages.get(self.at).copied()
    }
    fn expect(&self, stage: Stage) -> Result<()> {
        ensure!(
            self.next() == Some(stage),
            "ERNIE forward stage order: expected {:?}, got {stage:?}",
            self.next()
        );
        Ok(())
    }
    fn b(&self, name: &str) -> Result<Buffer> {
        self.owner.ordinary.buffer(name)
    }
    fn residual(&self) -> Result<Buffer> {
        self.b(if self.flipped {
            "residual_next"
        } else {
            "residual"
        })
    }
    fn output(&self) -> Result<Buffer> {
        self.b(if self.flipped {
            "residual"
        } else {
            "residual_next"
        })
    }
    fn rank(&self) -> Result<OrdinaryRank<'_, '_, '_>> {
        self.owner.rank_view(self.flipped)
    }
    pub fn stream(&self) -> &Stream<'_> {
        &self.owner.stream
    }
    pub fn rows(&self) -> usize {
        self.batch.positions.len()
    }
    fn advance_residual(&mut self) {
        self.at += 1;
        self.flipped = !self.flipped;
    }

    /// # Safety
    /// The batch was admitted/COWed and every earlier visible layer record
    /// is initialized (including the live pending and SWA state).
    pub unsafe fn attention(&mut self, layer: usize) -> Result<()> {
        self.expect(Stage::Attention(layer))?;
        unsafe {
            forward::ordinary_attention(self.owner.cfg, layer, self.batch, &[self.rank()?], None)?;
        }
        self.advance_residual();
        Ok(())
    }

    pub fn dense(&mut self, layer: usize) -> Result<()> {
        self.expect(Stage::Dense(layer))?;
        // SAFETY: the stage cursor orders attention before dense; all views
        // belong to the exclusive lane and remain live until its drain.
        unsafe {
            forward::ordinary_local_ffn(self.owner.cfg, layer, self.rows(), &[self.rank()?], None)?;
        }
        self.advance_residual();
        Ok(())
    }

    pub fn route(&mut self, layer: usize) -> Result<RouteViews> {
        self.expect(Stage::Route(layer))?;
        let o = &self.owner;
        let views = RouteViews {
            latent: self.b("latent")?,
            ids: self.b("route_ids")?,
            weights: self.b("route_weights")?,
            sum: self.b("latent_sum")?,
        };
        let rows = self.rows();
        // SAFETY: these local producers share the lane stream and their owned
        // output views remain live until the corresponding routed landing.
        unsafe {
            o.forward.mhc_pre(
                layer,
                true,
                rows,
                self.residual()?,
                self.b("post")?,
                self.b("comb")?,
                self.b("normalized")?,
                self.b("mhc_scratch")?,
                &o.stream,
            )?;
            o.forward.latent_route(
                layer,
                rows,
                self.b("normalized")?,
                views.latent,
                views.ids,
                views.weights,
                self.b("router_scratch")?,
                o.scratch.as_ref(),
                &o.stream,
            )?;
            o.forward.ffn(
                layer,
                true,
                rows,
                self.b("normalized")?,
                &FfnBuffers {
                    gate: self.b("ffn_gate")?,
                    up: self.b("ffn_up")?,
                    activated: self.b("ffn_activated")?,
                    output: self.b("shared_output")?,
                },
                o.scratch.as_ref(),
                &o.stream,
            )?;
        }
        self.at += 1;
        Ok(views)
    }

    /// # Safety
    /// The real expert owner completed `RouteViews::sum` for this exact
    /// layer and batch, ordered before this lane consumes it. All route
    /// consumers are finished before their views are reused.
    pub unsafe fn land(&mut self, layer: usize) -> Result<()> {
        self.expect(Stage::Land(layer))?;
        let o = &self.owner;
        let rows = self.rows();
        unsafe {
            o.forward.latent_finish(
                layer,
                rows,
                self.b("latent_sum")?,
                self.b("latent_norm")?,
                self.b("latent_output")?,
                o.scratch.as_ref(),
                &o.stream,
            )?;
            o.forward.join_moe(
                rows,
                self.b("latent_output")?,
                self.b("shared_output")?,
                self.b("delta")?,
                &o.stream,
            )?;
            o.forward.mhc_post(
                rows,
                self.b("delta")?,
                self.residual()?,
                self.b("post")?,
                self.b("comb")?,
                self.output()?,
                &o.stream,
            )?;
        }
        self.advance_residual();
        Ok(())
    }

    /// Project only the requested final rows, in scheduler order. An empty
    /// selection is an ordinary nonterminal prefill unit, not a fake head.
    pub fn head(&mut self) -> Result<()> {
        self.expect(Stage::Head)?;
        let selected: Vec<_> = self.heads.iter().flat_map(|h| h.rows.clone()).collect();
        ensure!(
            selected.len() <= self.owner.head_rows && selected.iter().all(|&r| r < self.rows()),
            "ERNIE head selection"
        );
        let o = &self.owner;
        if !selected.is_empty() {
            let b = |name| o.head_unit.buffer(name);
            let stride = 4 * 4096 * 2;
            let residual = self.residual()?;
            let compact = b("residual")?;
            let stream = &o.stream;
            stream.device.run(|| unsafe {
                // SAFETY: the selected rows are live and both packed arenas
                // are retained. Copies precede feature extraction on the lane.
                for (dst, &src) in selected.iter().enumerate() {
                    stream.device.library.copy_d2d_async(
                        view(compact, dst * stride, stride)?,
                        view(residual, src * stride, stride)?,
                        stride,
                        stream.raw,
                    )?;
                }
                o.forward.head_features(
                    selected.len(),
                    compact,
                    b("collapsed")?,
                    b("features")?,
                    stream,
                )?;
                o.forward.head_project(
                    &o.head,
                    selected.len(),
                    b("features")?,
                    b("logits")?,
                    stream,
                )?;
                o.forward
                    .head_finish(selected.len(), b("logits")?, b("transformed")?, stream)
            })?;
        }
        self.head_count = selected.len();
        self.at += 1;
        Ok(())
    }

    /// Completion boundary for the scheduler; no frontier is advanced here.
    /// Read logits only after the same stream has completed.
    pub fn complete(&self) -> Result<Option<DeviceLogits>> {
        ensure!(self.next().is_none(), "ERNIE unit has incomplete stages");
        self.owner.stream.drain()?;
        if self.head_count == 0 {
            return Ok(None);
        }
        let logits = self.owner.head_unit.buffer("transformed")?;
        let vocab = self.owner.cfg.vocab;
        Ok(Some(DeviceLogits {
            ptr: logits.ptr.cast_const(),
            rows: self.head_count,
            vocab,
            stride: vocab,
            stream: self.owner.stream.raw,
            greedy: None,
        }))
    }

    /// Packed prefill callbacks consume these contiguous member rows before
    /// the next `begin` reuses the persistent head workspace.
    pub fn complete_members(&self) -> Result<Vec<(usize, DeviceLogits)>> {
        let Some(logits) = self.complete()? else {
            return Ok(Vec::new());
        };
        let mut offset = 0;
        Ok(self
            .heads
            .iter()
            .map(|head| {
                let rows = head.rows.len();
                let member = DeviceLogits {
                    ptr: logits.ptr.wrapping_byte_add(offset * logits.stride * 4),
                    rows,
                    ..logits
                };
                offset += rows;
                (head.sequence, member)
            })
            .collect())
    }
}

impl Drop for ActiveUnit<'_, '_, '_> {
    fn drop(&mut self) {
        self.owner
            .stream
            .drain_or_abort("ERNIE ordinary active unit teardown");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordinary_stage_order_requires_each_routed_landing_before_next_attention() -> Result<()> {
        let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"
        ))?)?;
        let plan = stages(&cfg);
        assert_eq!(plan[..2], [Stage::Attention(0), Stage::Dense(0)]);
        for layer in 1..cfg.layers {
            let at = 2 + (layer - 1) * 3;
            assert_eq!(
                plan[at..at + 3],
                [
                    Stage::Attention(layer),
                    Stage::Route(layer),
                    Stage::Land(layer)
                ]
            );
        }
        assert_eq!(plan.last(), Some(&Stage::Head));
        // Pure schedule fixture: no expert owner is created or exercised.
        use crate::shared::prefill_pipeline::{Step, prefill_schedule, sequence_units};
        let routes = prefill_routes(&cfg, &vec![FfnRoute::Local; cfg.layers - cfg.first_dense])?;
        let units = sequence_units(64, 64, 1, cfg.layers)?;
        let scheduled = prefill_schedule(&routes, &units, 1)?;
        let mut expected = vec![Step::Begin { unit: 0 }];
        for layer in 0..cfg.layers {
            expected.extend([
                Step::Attention { layer, unit: 0 },
                Step::Local { layer, unit: 0 },
            ]);
        }
        expected.extend([Step::End { unit: 0 }, Step::Commit { unit: 0 }]);
        assert_eq!(scheduled, expected);
        Ok(())
    }
}
