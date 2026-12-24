//! Runs a matrix of the launch list in the form the package stores it.
use super::{programs::Route, schedule::{Matrix, Op, Schedule}, weights::{matrix_shape, Loaded, Weights}};
use crate::shared::{dense_trellis::{codebook, Projection, ProjectionLayout, ProjectionScratch}, memory::{device::Device, Tag}};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{dense_trellis::TrellisDType, draft_projection::DraftProjections, programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_glm54::families::glm54::{dense::{DenseCard, DensePrecision}, GlmLoopConfig};
use std::{collections::{BTreeMap, BTreeSet}, ffi::c_void};

/// Inputs, outputs, width and codebook.
type Key = (usize, usize, usize, String);

pub struct Projections<'a> {
    bf16: DraftProjections<'a>,
    encoded: BTreeMap<Key, Projection<'a>>,
    /// Shared by all encoded matrices: they run one after the other on one stream.
    scratch: Option<ProjectionScratch<'a>>,
    precision: DensePrecision,
}

impl<'a> Projections<'a> {
    /// `rows` is the larger of the decode rows and a prefill unit. The programs are loaded on `device`.
    pub fn load(device: Device<'a>, programs: &'a Programs<'a>, cfg: &GlmLoopConfig, schedule: &Schedule, weights: &Weights<'a>,
        card: &DenseCard, precision: DensePrecision, rows: usize) -> Result<Self> {
        let mut exact = BTreeSet::new();
        let mut encoded = BTreeMap::new();
        let used = schedule.ops.iter().flat_map(|op| match *op {
            Op::Project { layer, matrix, .. } => vec![(layer, matrix)],
            Op::ProjectPair { layer, matrices, .. } => matrices.map(|matrix| (layer, matrix)).into(),
            _ => Vec::new(),
        }).collect::<BTreeSet<_>>();
        for (layer, matrix) in used {
            let [k, n] = matrix_shape(cfg, layer, matrix, 1);
            let weights = match weights.matrix(layer, matrix)? {
                Loaded::Bf16(_) => { exact.insert((k, n)); continue; }
                Loaded::Encoded(weights) => weights,
            };
            ensure!(weights.shape == [n, k], "layer {layer} {matrix:?} has {:?} instead of {:?}", weights.shape, [n, k]);
            let key = (k, n, weights.width(), codebook(weights).to_owned());
            if encoded.contains_key(&key) { continue; }
            let projection = device.run(|| {
                let mut projection = Projection::load_geometry_bits_base_only(programs, k, n, 1, key.2, &key.3, rows, TrellisDType::Bf16)?;
                if precision.prefill.dense() { projection.program.bind_a8(programs)?; }
                if precision.decode.dense() { projection.bind_a8_decode(programs)?; }
                Ok(projection)
            }).with_context(|| format!("GLM-5.4 matrix {matrix:?} of layer {layer}"))?;
            encoded.insert(key, projection);
        }
        let bf16 = device.run(|| Ok(DraftProjections::load_base_only(programs, &Vec::from_iter(exact), rows)?))?;
        let scratch = card.scratch.as_ref().map(|layout| ProjectionLayout { extents: layout.extents.clone(), rows: layout.rows }
            .allocate(device, Tag::workspace("glm54/dense"))).transpose()?;
        ensure!(scratch.is_some() || encoded.is_empty(), "GLM-5.4's plan has no scratch for its encoded matrices");
        Ok(Self { bf16, encoded, scratch, precision })
    }

    /// `output = input * matrix`, both BF16 rows without gaps.
    ///
    /// # Safety
    /// The buffers and the weights live on the device of `stream` until it has passed this launch, and nothing else
    /// uses `output` or the shared scratch meanwhile.
    pub unsafe fn launch(&self, weights: &Weights<'a>, shape: [usize; 2], layer: usize, matrix: Matrix, route: Route,
        rows: usize, input: Buffer, output: Buffer, stream: *mut c_void) -> Result<()> {
        let [k, n] = shape;
        ensure!(input.bytes >= rows * k * 2 && output.bytes >= rows * n * 2, "layer {layer} {matrix:?}: {rows} rows do not fit");
        let output = Buffer { bytes: rows * n * 2, ..output };
        match weights.matrix(layer, matrix)? {
            // SAFETY: the caller's contract; the extents were checked.
            Loaded::Bf16(weight) => unsafe { Ok(self.bf16.launch_checked(input.ptr, weight.ptr, output, rows, k, n, stream)?) },
            Loaded::Encoded(weight) => {
                let projection = self.encoded.get(&(k, n, weight.width(), codebook(weight).to_owned()))
                    .with_context(|| format!("layer {layer} {matrix:?} has no program"))?;
                let scratch = self.scratch.as_ref().context("no scratch")?;
                let input = Buffer { bytes: rows * k * 2, ..input };
                match route {
                    Route::Prefill if self.precision.prefill.dense() => projection.local_a8(rows, input, weight, scratch, output, stream),
                    Route::Prefill => projection.local_prefill(rows, input, weight, scratch, output, stream),
                    Route::Decode { .. } if self.precision.decode.dense() =>
                        projection.local_a8_decode(rows, input, weight, scratch, output, stream),
                    Route::Decode { .. } => projection.local(rows, input, weight, scratch, output, stream),
                }
            }
        }
    }
}
