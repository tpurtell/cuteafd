//! Packed exact views land contiguous records in mounted order. Only views
//! needing widening or padding require a local readback before publication.
use super::*;
use cuteafd_core::DType;
use cuteafd_loader_placement::formats::fitq2::plan_exact_staging;

pub enum ExactOperand {
    Records {
        records: Vec<String>,
        f32: bool,
    },
    /// A local scalar default, with no wire payload.
    UnitF32,
}

pub(super) struct Fix {
    pub start: usize,
    pub raw: usize,
    pub extent: usize,
    widen: bool,
}

impl Fix {
    /// BF16 in the first half of a view, widened over the whole view.
    pub(super) fn widen(start: usize, extent: usize) -> Self {
        Self { start, raw: extent / 2, extent, widen: true }
    }

    pub(super) fn check(&self, coverage: &ExpectedCoverage) -> Result<()> {
        ensure!(
            !coverage.overlaps(
                (self.start + self.raw) as u64,
                (self.start + self.extent) as u64
            ),
            "unexpected payload in FITQ local expansion"
        );
        Ok(())
    }

    pub(super) fn expand(&self, dst: &mut [u8]) {
        let used = if self.raw == 0 {
            // Only UnitF32 can have no physical bytes.
            dst[..4].copy_from_slice(&1.0f32.to_le_bytes());
            4
        } else if self.widen {
            // Traverse backwards to expand in place without clobbering input.
            for i in (0..self.raw / 2).rev() {
                let bits = [0, 0, dst[i * 2], dst[i * 2 + 1]];
                dst[i * 4..][..4].copy_from_slice(&bits);
            }
            self.raw * 2
        } else {
            self.raw
        };
        dst[used..].fill(0);
    }
}

pub struct PackedPlan {
    fingerprint: String,
    layout: WeightArenaLayout,
    recipe: Recipe,
    staging: HostStaging,
}

impl PackedPlan {
    pub fn new(
        view: &CheckpointView,
        layout: WeightArenaLayout,
        minimum: usize,
        operand: impl Fn(&str) -> ExactOperand,
    ) -> Result<Self> {
        ensure!(
            !layout.views().is_empty() && layout.bytes() == layout.view_bytes(),
            "invalid FITQ packed layout"
        );
        let mut records = plan_exact_staging(view)?
            .into_iter()
            .map(|r| (r.record_name.clone(), r))
            .collect::<HashMap<_, _>>();
        let mut recipe = Recipe {
            local: Vec::new(),
            snapshot: view.snapshot().to_owned(),
            exact: Vec::new(),
            fixes: Vec::new(),
            matrices: Vec::new(),
            signs: Vec::new(),
            projections: Vec::new(),
            plain8_rot64: Vec::new(),
            decoder_bytes: 0,
            tail: 0,
            pinned: 0,
        };
        for (name, target) in layout.views() {
            let ExactOperand::Records { records: keys, f32 } = operand(name) else {
                let extent = target.bytes();
                ensure!(
                    extent == 4.max(minimum),
                    "invalid unit scalar extent {name}"
                );
                recipe.pinned = recipe.pinned.max(extent);
                recipe.fixes.push(Fix {
                    start: target.offset(),
                    raw: 0,
                    extent,
                    widen: false,
                });
                continue;
            };
            ensure!(
                !keys.is_empty() && (!f32 || keys.len() == 1),
                "invalid packed operand {name}"
            );
            let mut raw = 0usize;
            let mut widen = false;
            for key in keys {
                let r = records
                    .remove(&key)
                    .with_context(|| format!("missing or repeated exact record {key}"))?;
                ensure!(
                    r.dtype == DType::Bf16 || (f32 && r.dtype == DType::F32),
                    "wrong exact dtype {key}"
                );
                widen = f32 && r.dtype == DType::Bf16;
                let len = usize::try_from(r.part.byte_length)?;
                ensure!(
                    len > 0 && len % (if r.dtype == DType::Bf16 { 2 } else { 4 }) == 0,
                    "invalid exact length {key}"
                );
                let at = target
                    .offset()
                    .checked_add(raw)
                    .context("packed offset overflow")?;
                recipe.exact.push((
                    Rect {
                        name: r.record_name,
                        path: view.snapshot().join(r.part.shard),
                        base: r.part.byte_offset,
                        row_bytes: len,
                        rows: 0..1,
                        cols: 0..len,
                    },
                    at,
                ));
                raw = raw.checked_add(len).context("packed length overflow")?;
            }
            let extent = target.bytes();
            let used = raw
                .checked_mul(if widen { 2 } else { 1 })
                .context("exact expansion overflow")?;
            ensure!(used.max(minimum) == extent, "wrong packed extent {name}");
            if raw < extent {
                recipe.pinned = recipe.pinned.max(extent);
                recipe.fixes.push(Fix {
                    start: target.offset(),
                    raw,
                    extent,
                    widen,
                });
            }
        }
        let (_, _, staging) = recipe.price(&layout)?;
        staging.bytes()?;
        Ok(Self {
            fingerprint: view.fingerprint().to_owned(),
            layout,
            recipe,
            staging,
        })
    }

    pub(super) fn matches_snapshot(&self, view: &CheckpointView) -> bool {
        self.recipe.snapshot == view.snapshot()
            && self.fingerprint == view.fingerprint()
            && self.recipe.tail == 0
    }

    pub fn layout(&self) -> &WeightArenaLayout {
        &self.layout
    }
    pub fn staging(&self) -> HostStaging {
        self.staging
    }

    pub(crate) fn prepare<'a, 'd>(
        self,
        device: Device<'d>,
        out: &'a mut Option<ReadyArena<'d>>,
        budget: usize,
    ) -> Result<(DensePlan, Receiver<'a, 'd>)> {
        self.recipe.prepare(self.layout, device, out, budget)
    }
}

#[test]
#[ignore = "requires SparkNest Qwen4 FITQ checkpoint"]
fn real_spark_fitq2_packed() -> Result<()> {
    use cuteafd_loader_placement::{
        plan::checkpoint::CoreView, push_load::builder::test_helpers::land,
    };
    use std::os::unix::fs::FileExt;
    let snapshot = PathBuf::from(std::env::var_os("FITQ_QWEN4_SNAPSHOT").context("snapshot")?);
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let (root, _) = namespace(&snapshot)?;
    let records = plan_exact_staging(&view)?;
    let read = |leaf: &str| -> Result<Vec<u8>> {
        let key = format!("model.language_model.layers.0.linear_attn.{leaf}");
        let r = records
            .iter()
            .find(|r| r.record_name == key)
            .context("GDN record")?;
        let mut bytes = vec![0; r.part.byte_length as usize];
        std::fs::File::open(snapshot.join(&r.part.shard))?
            .read_exact_at(&mut bytes, r.part.byte_offset)?;
        Ok(bytes)
    };
    let mut ba = read("in_proj_b.weight")?;
    ba.extend(read("in_proj_a.weight")?);
    let mut log = read("A_log")?
        .chunks_exact(2)
        .flat_map(|x| [0, 0, x[0], x[1]])
        .collect::<Vec<_>>();
    assert!(log.len() < 256);
    log.resize(256, 0);
    let ple = records
        .iter()
        .find(|r| {
            r.record_name
                .ends_with(".ple.ple_embedding.ngram_embedding.weight_scale")
        })
        .context("physical PLE scale")?;
    let mut scalar = vec![0; ple.part.byte_length as usize];
    std::fs::File::open(snapshot.join(&ple.part.shard))?
        .read_exact_at(&mut scalar, ple.part.byte_offset)?;
    if ple.dtype == DType::Bf16 {
        scalar = (u32::from(u16::from_le_bytes(scalar.try_into().unwrap())) << 16)
            .to_le_bytes()
            .to_vec();
    }
    assert_eq!(scalar.len(), 4);
    scalar.resize(256, 0);
    let mut unit = 1.0f32.to_le_bytes().to_vec();
    unit.resize(256, 0);
    let layout = WeightArenaLayout::new(
        "packed",
        [
            ("ba".into(), ba.len()),
            ("log".into(), log.len()),
            ("scale".into(), 256),
            ("unit".into(), 256),
        ],
    )?;
    let plan = || {
        PackedPlan::new(&view, layout.clone(), 256, |name| match name {
            "unit" => ExactOperand::UnitF32,
            "scale" => ExactOperand::Records {
                records: vec![ple.record_name.clone()],
                f32: true,
            },
            "ba" => ExactOperand::Records {
                records: vec![
                    "model.language_model.layers.0.linear_attn.in_proj_b.weight".into(),
                    "model.language_model.layers.0.linear_attn.in_proj_a.weight".into(),
                ],
                f32: false,
            },
            _ => ExactOperand::Records {
                records: vec!["model.language_model.layers.0.linear_attn.A_log".into()],
                f32: true,
            },
        })
    };
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let mut output = None;
    let budget = plan()?.staging().bytes()?;
    assert!(plan()?.prepare(device, &mut output, budget - 1).is_err());
    let (wire, mut receiver) = plan()?.prepare(device, &mut output, budget)?;
    let mut builder = Builder::new(&root, vec![wire.base]);
    (wire.append)(&mut builder, 0, wire.base)?;
    let checked = builder.finish()?;
    let image = land(&checked, &root).pop().unwrap();
    device.run(|| {
        library.copy_h2d(
            receiver.destination(0, layout.bytes())?,
            &image[..layout.bytes()],
        )
    })?;
    for entry in checked.plan.entries.iter().rev() {
        let pattern = &checked.plan.patterns[entry.pattern as usize];
        for (_, dst) in pattern.runs().into_iter().rev() {
            receiver.copied(entry.dst_base + dst, pattern.run as u64)?;
        }
    }
    receiver.done()?;
    let arena = output
        .unwrap()
        .into_weights(ArenaTag::weights("fitq2/coordinator"))?;
    for (name, want) in [("ba", ba), ("log", log), ("scale", scalar), ("unit", unit)] {
        let mut got = vec![0; want.len()];
        library.copy_d2h_quiescent(&mut got, arena.view(name, want.len())?.buffer)?;
        ensure!(got == want, "packed {name} mismatch");
    }
    Ok(())
}

#[test]
fn expand_packed_exact_bytes() {
    // BF16 1.5, -2.25, and a NaN with a nonzero payload.
    let raw = [0xc0, 0x3f, 0x10, 0xc0, 0xd3, 0x7f];
    let widened = [0, 0, 0xc0, 0x3f, 0, 0, 0x10, 0xc0, 0, 0, 0xd3, 0x7f];
    for (widen, extent, expected) in [
        (true, 12, widened.as_slice()),
        (true, 16, widened.as_slice()),
        (false, 16, raw.as_slice()),
    ] {
        let mut dst = vec![0xa5; extent];
        dst[..raw.len()].copy_from_slice(&raw);
        Fix {
            start: 0,
            raw: raw.len(),
            extent,
            widen,
        }
        .expand(&mut dst);
        assert_eq!(&dst[..expected.len()], expected);
        assert!(dst[expected.len()..].iter().all(|&byte| byte == 0));
    }
}
