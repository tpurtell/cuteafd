//! Native MLA-DSA package contracts from E2 and the approved E3 selector.
//! No runtime resolution by batch size or context width. The native package's
//! shared program table resolves the raw exported wrapper behind each name.
use crate::shared::memory::device::Stream;
use anyhow::{Context, Result, ensure};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    programs::{BoundProgram, ProgramSpec, Programs, Scalar},
};
use cuteafd_loader::families::ernie55_flash::{execution::SELECTOR_SCRATCH, kv::mla_program_names};
use std::collections::BTreeMap;

struct Contract {
    name: String,
    pointers: &'static [&'static str],
    geometry: serde_json::Value,
}

fn contracts(format: MlaKvLayout, stride: usize) -> Vec<Contract> {
    let [rank_pack, attention] = mla_program_names(format, stride);
    let record = format.kernel_kv_cache(true);
    let bytes = format.record_bytes();
    vec![
        Contract {
            name: rank_pack,
            pointers: &["q_a", "kv_a", "q_weight", "kv_weight", "positions", "slots", "phase", "q_c", "cache"],
            geometry: serde_json::json!({"q_rank":1024,"kv_rank":512,"eps":1e-06,"record_bytes":bytes,
                "kv_cache":record,"kv_a_stride":stride}),
        },
        Contract {
            name: attention,
            pointers: &["query","cache","selected","lengths","sink","latent","lse","scratch"],
            geometry: serde_json::json!({"heads":64,"latent":512,"rope":64,"union":2176,"scale":0.0625,
                "record_bytes":bytes,"kv_cache":record,"max_splits":8,"split_chunk":288,
                "partial_fmt":"fp16","runtime_sm_count":true}),
        },
        Contract {
            name: "ernie55_mla_phase".into(),
            pointers: &["phase"],
            geometry: serde_json::json!({"theta":8000000,"rope":64,"mode":"plain"}),
        },
        Contract {
            name: "ernie55_mla_q_absorb".into(),
            pointers: &["q", "w_uk", "positions", "phase", "query"],
            geometry: serde_json::json!({"heads":64,"nope":192,"rope":64,"latent":512}),
        },
        Contract {
            name: "ernie55_index_project".into(),
            pointers: &["x", "q_c", "w_iq", "w_ik", "w_iw", "iq", "ik", "iw"],
            geometry: serde_json::json!({"heads":64,"head_dim":128,"hidden":4096,"q_rank":1024}),
        },
        Contract {
            name: "ernie55_index_post".into(),
            pointers: &[
                "iq",
                "ik",
                "iw",
                "k_weight",
                "k_bias",
                "positions",
                "slots",
                "phase",
                "query",
                "weights",
                "cache",
            ],
            geometry: serde_json::json!({"heads":64,"head_dim":128,"rope":64,"eps":1e-06,"record_bytes":132,"page_rows":256}),
        },
        Contract {
            name: "ernie55_index_select".into(),
            pointers: &[
                "query",
                "weights",
                "cache",
                "positions",
                "sequence_ids",
                "pages",
                "logits",
                "prefix",
                "values",
                "indices",
                "values_alt",
                "indices_alt",
                "selected",
                "lengths",
            ],
            geometry: serde_json::json!({"heads":64,"page_rows":256,"topk":2048,"window":128,"union":2176,"smem_candidates":8192,"score_chunk":2048,"deterministic":true,"carry_banks":2}),
        },
        Contract {
            name: "ernie55_mla_uv".into(),
            pointers: &["latent", "w_uv", "out"],
            geometry: serde_json::json!({"heads":64,"latent":512,"value":256}),
        },
    ]
}

impl Contract {
    fn validate(&self, spec: &ProgramSpec, rows: usize, context: usize) -> Result<()> {
        let selector = self.name == "ernie55_index_select";
        let attention = self.name.starts_with("ernie55_mla_attention_");
        let phase = self.name == "ernie55_mla_phase";
        ensure!(
            spec.name == self.name
                && spec
                    .pointers
                    .iter()
                    .map(String::as_str)
                    .eq(self.pointers.iter().copied())
                && spec.scalar_kinds
                    == if selector {
                        b"iii".as_slice()
                    } else {
                        b"i".as_slice()
                    }
                && spec.capacity_rows as usize >= if phase { context } else { rows },
            "{}: MLA-DSA ABI/capacity mismatch",
            self.name
        );
        let geometry = &self.geometry;
        ensure!(
            geometry
                .as_object()
                .unwrap()
                .iter()
                .all(|(key, value)| spec.geometry.get(key) == Some(value)),
            "{}: MLA-DSA geometry mismatch",
            self.name
        );
        if selector {
            ensure!(
                spec.geometry["max_rows"] == spec.capacity_rows
                    && spec.geometry["max_context"]
                        .as_u64()
                        .is_some_and(|c| c >= context as u64)
                    && spec.scratch.len() == SELECTOR_SCRATCH.len()
                    && SELECTOR_SCRATCH.iter().all(|(n, b)| spec.scratch.get(*n)
                        == Some(&(*b as u64 * u64::from(spec.capacity_rows)))),
                "ERNIE E3 selector capacity/scratch mismatch"
            );
        } else if attention {
            let expected = cuteafd_loader::families::ernie55_flash::execution::MLA_ATTENTION_SCRATCH_PER_ROW as u64
                * u64::from(spec.capacity_rows);
            ensure!(
                spec.scratch.len() == 1 && spec.scratch.get("scratch") == Some(&expected),
                "{}: MLA-DSA attention scratch mismatch",
                self.name
            );
        } else {
            ensure!(spec.scratch.is_empty(), "{}: unexpected scratch", self.name);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn check_all_programs(programs: &Programs<'_>, rows: usize, context: usize) -> Result<()> {
    use cuteafd_core::PhysicalKvLayout;
    for contract in MlaKvLayout::ALL.iter().flat_map(|&format|
        [576, 640].into_iter().flat_map(move |stride| contracts(format, stride))) {
        contract.validate(programs.spec(&contract.name)?, rows, context)?;
    }
    Ok(())
}

pub(crate) struct MlaNative<'a> {
    programs: BTreeMap<String, BoundProgram<'a>>,
    rank_pack: String,
    attention: String,
    rows: usize,
    context: usize,
    format: MlaKvLayout,
    stride: usize,
}

impl<'a> MlaNative<'a> {
    /// Bind the selected checkpoint's physical KV-A stride and cache format once.
    /// Called on the owning device; no module lookup in an executed row.
    pub fn load(
        programs: &Programs<'a>,
        rows: usize,
        context: usize,
        format: MlaKvLayout,
        stride: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&rows)
                && (1..=1048576).contains(&context)
                && matches!(stride, 576 | 640),
            "ERNIE MLA binding geometry"
        );
        let mut loaded = BTreeMap::new();
        let [rank_pack, attention] = mla_program_names(format, stride);
        for c in contracts(format, stride) {
            c.validate(programs.spec(&c.name)?, rows, context)?;
            let program = programs.bound(&c.name, c.pointers)?;
            loaded.insert(c.name, program);
        }
        Ok(Self {
            programs: loaded,
            rank_pack,
            attention,
            rows,
            context,
            format,
            stride,
        })
    }

    pub fn stride(&self) -> usize {
        self.stride
    }
    pub fn format(&self) -> MlaKvLayout {
        self.format
    }
    pub fn context(&self) -> usize {
        self.context
    }

    /// # Safety
    /// Phase storage is the retained F32 [context,64] plain MLA table.
    pub unsafe fn phase(&self, phase: Buffer, stream: &Stream<'_>) -> Result<()> {
        ensure!(
            phase.bytes >= self.context * 64 * 4,
            "ERNIE MLA phase extent"
        );
        unsafe {
            self.launch(
                "ernie55_mla_phase",
                [phase],
                &[Scalar::I32(self.context as i32)],
                stream,
            )
        }
    }

    /// # Safety
    /// Views are the named native ABI operands with valid visible records,
    /// initialized positions, and retained nonaliasing workspaces on this stream.
    pub unsafe fn rank_pack(&self, b: [Buffer; 9], rows: usize, stream: &Stream<'_>) -> Result<()> {
        unsafe { self.row_launch(&self.rank_pack, b, rows, stream) }
    }

    /// # Safety
    /// Caller owns documented ABI views until drain, with all producer writes
    /// queued in causal order. Only the listed row-wise programs are called.
    pub unsafe fn row_launch<const N: usize>(
        &self,
        name: &str,
        b: [Buffer; N],
        rows: usize,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!((1..=self.rows).contains(&rows), "ERNIE MLA rows");
        unsafe { self.launch(name, b, &[Scalar::I32(rows as i32)], stream) }
    }

    /// # Safety
    /// Exact E3 fourteen-pointer ABI. Width covers every pruned prefix.
    /// All six scratch planes are disjoint and live at planned row capacity.
    pub unsafe fn select(
        &self,
        b: [Buffer; 14],
        rows: usize,
        width: usize,
        table_stride: usize,
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&rows)
                && (1..=self.context).contains(&width)
                && table_stride > 0,
            "ERNIE selector extent"
        );
        for (buffer, (_, bytes)) in b[6..12].iter().zip(SELECTOR_SCRATCH) {
            ensure!(
                buffer.bytes >= self.rows * bytes,
                "ERNIE selector scratch extent"
            );
        }
        unsafe {
            self.launch(
                "ernie55_index_select",
                b,
                &[
                    Scalar::I32(rows as i32),
                    Scalar::I32(width as i32),
                    Scalar::I32(i32::try_from(table_stride)?),
                ],
                stream,
            )
        }
    }

    /// # Safety
    /// Cache and selected records use the same page mapping; output is latent
    /// BF16 [rows,64,512], LSE F32 [rows,64], and `b[7]` holds nonaliasing
    /// split-K scratch of at least `rows * MLA_ATTENTION_SCRATCH_PER_ROW` bytes.
    pub unsafe fn attention(&self, b: [Buffer; 8], rows: usize, stream: &Stream<'_>) -> Result<()> {
        let scratch = b[7];
        ensure!(
            !scratch.ptr.is_null()
                && (scratch.ptr as usize).is_multiple_of(16)
                && scratch.bytes
                    >= rows
                        * cuteafd_loader::families::ernie55_flash::execution::MLA_ATTENTION_SCRATCH_PER_ROW,
            "ERNIE MLA attention scratch extent"
        );
        unsafe {
            // dsv4_programs.cc injects device_sm_count for the trailing 's' scalar slot.
            self.row_launch(
                &self.attention,
                b,
                rows,
                stream,
            )
        }
    }

    unsafe fn launch<const N: usize>(
        &self,
        name: &str,
        b: [Buffer; N],
        scalars: &[Scalar],
        stream: &Stream<'_>,
    ) -> Result<()> {
        ensure!(
            b.iter().all(|b| b.device_id == stream.device.id),
            "ERNIE MLA operand device"
        );
        // SAFETY: the caller retains the documented device operands through drain.
        unsafe {
            self.programs
                .get(name)
                .with_context(|| format!("missing MLA program {name}"))?
                .launch(&b.map(|b| b.ptr), scalars, stream.raw)
        }
    }
}

use super::{
    cache::{HcaBatch, MlaBatch},
    native::NativeTarget,
};
use crate::shared::memory::{
    Tag,
    device::{Allocation, Device},
};

/// Phase tables are immutable after startup, owned separately from row
/// workspaces. Both attention families share the same absolute positions.
pub(crate) struct TargetPhases<'a> {
    pub mla: Allocation<'a>,
    pub hca: Allocation<'a>,
}

impl<'a> TargetPhases<'a> {
    pub fn new(
        device: Device<'a>,
        native: &NativeTarget<'a>,
        mla: &MlaNative<'a>,
        stream: &Stream<'_>,
    ) -> Result<Self> {
        ensure!(
            native.context() == mla.context() && stream.device.id == device.id,
            "ERNIE phase geometry"
        );
        let bytes = mla.context() * 64 * 4;
        let out = Self {
            mla: Allocation::new(device, bytes, Tag::workspace("ernie55_flash/mla-phase"))?,
            hca: Allocation::new(device, bytes, Tag::workspace("ernie55_flash/hca-phase"))?,
        };
        let result = device.run(|| unsafe {
            // SAFETY: both retained tables are exactly sized and on this stream.
            mla.phase(out.mla.buffer, stream)?;
            native.phase(out.hca.buffer, stream)
        });
        // Drain even on error before releasing either written table.
        stream.drain_or_abort("ERNIE target phase initialization");
        result?;
        Ok(out)
    }
}

/// Plain 32-bit host metadata words. Sealed: only i32 and u32 (no padding,
/// every byte initialized) can ever reach the raw byte view below.
pub(super) trait Word: Copy + sealed::Word {}
impl Word for i32 {}
impl Word for u32 {}
mod sealed {
    pub trait Word {}
    impl Word for i32 {}
    impl Word for u32 {}
}

/// The native-endian bytes of host metadata, borrowed in place (the same
/// bytes as `to_ne_bytes` per word). Ordered staging copies them into its
/// retained pinned storage before returning, so an upload needs no heap
/// buffer of its own.
pub(super) fn word_bytes<T: Word>(words: &[T]) -> &[u8] {
    // SAFETY: the sealed `Word` is only implemented for 32-bit integers: no padding,
    // every byte initialized, and u8 has no alignment; the result borrows `words`.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

/// Reuse the existing packed workspace arena for one serialized attention section.
/// The owner is permanent for the stage, including reserved metadata staging.
pub(crate) struct AttentionUnit<'a> {
    arena: crate::shared::memory::weight_arena::DeviceArena<
        'a,
        cuteafd_core::memory_layout::arena_class::ReadWrite,
    >,
    layout: cuteafd_loader::families::ernie55_flash::execution::SectionLayout,
    compute: Buffer,
    rows: usize,
    context: usize,
    stream: std::rc::Rc<Stream<'a>>,
}

impl<'a> AttentionUnit<'a> {
    pub fn new(
        stream: std::rc::Rc<Stream<'a>>,
        native: &MlaNative<'_>,
        ranks: usize,
        admitted: usize,
    ) -> Result<Self> {
        let (rows, context) = (native.rows, native.context);
        let layout = cuteafd_loader::families::ernie55_flash::execution::SectionLayout::new(
            rows, context, native.stride, ranks,
        )?;
        ensure!(layout.backing.bytes() == admitted, "ERNIE section workspace admission");
        let arena = stream.device.run(|| {
            crate::shared::memory::weight_arena::workspace_arena(
                stream.device.library,
                layout.backing.clone(),
                cuteafd_core::memory_layout::ArenaTag::workspace("ernie55_flash/section"),
            )
        })?;
        let compute = arena.view("compute", layout.backing.view("compute").context("ERNIE compute backing")?.bytes())?.buffer;
        let out = Self {
            arena, layout, compute,
            rows,
            context,
            stream,
        };
        out.stream.device.run(|| {
            for &name in cuteafd_loader::families::ernie55_flash::execution::SECTION_H2D_PLANES {
                // SAFETY: stable owned arena view on its exclusive stage stream.
                unsafe {
                    out.stream
                        .device
                        .library
                        .reserve_h2d_ordered(out.buffer(name)?, out.stream.raw)?;
                }
            }
            Ok(())
        })?;
        Ok(out)
    }

    pub fn ordinary_compute(&self, name: &str) -> Option<Result<Buffer>> {
        let span = self.layout.hca.view(name).or_else(|| self.layout.ffn.view(name)
            .map(|v| v.offset()..v.offset() + v.bytes()))?;
        Some(crate::families::hy4_common::weights::slice_buf(self.compute, span.start, span.len()))
    }

    pub fn buffer(&self, name: &str) -> Result<Buffer> {
        if let Some(range) = self.layout.mla_operand(name) {
            return crate::families::hy4_common::weights::slice_buf(self.compute, range.start, range.len());
        }
        let bytes = self
            .arena
            .layout()
            .view(name)
            .with_context(|| format!("ERNIE MLA view {name}"))?
            .bytes();
        Ok(self.arena.view(name, bytes)?.buffer)
    }

    pub fn stream(&self) -> &Stream<'a> {
        &self.stream
    }
    pub fn context(&self) -> usize {
        self.context
    }

    /// Stage the ordinary HCA metadata before the section.
    pub fn upload_hca(&self, batch: &HcaBatch) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&batch.positions.len())
                && batch.table_stride <= self.context.div_ceil(256),
            "ERNIE HCA unit metadata extent"
        );
        self.stream.device.run(|| {
            let upload = |name, data: &[i32]| -> Result<()> {
                // SAFETY: reserved stream-ordered staging owned by this section.
                unsafe {
                    self.stream.device.library.copy_h2d_reserved(
                        self.buffer(name)?,
                        word_bytes(data),
                        self.stream.raw,
                    )
                }
            };
            upload("positions", &batch.positions)?;
            upload("sequence_ids", &batch.sequence_ids)?;
            upload("pages", &batch.compressed_pages)?;
            upload("compressor", batch.compressor.as_flattened())?;
            upload("swa_write_slots", &batch.swa_write_slots)?;
            upload("swa_read_slots", batch.swa_read_slots.as_flattened())
        })
    }

    /// Stage the ordinary MLA metadata before the section. Ordered copies
    /// follow the previous stage reads on this stream.
    pub fn upload(&self, batch: &MlaBatch) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&batch.positions.len())
                && batch.width <= self.context
                && batch.table_stride <= self.context.div_ceil(256),
            "ERNIE MLA unit extent"
        );
        self.stream.device.run(|| {
            for (name, data) in [
                ("positions", &batch.positions),
                ("slots", &batch.slots),
                ("sequence_ids", &batch.sequence_ids),
                ("pages", &batch.pages),
            ] {
                // SAFETY: reserved staging, stream ordered exclusive workspace,
                // copied into retained pinned storage before returning.
                unsafe {
                    self.stream.device.library.copy_h2d_reserved(
                        self.buffer(name)?,
                        word_bytes(data),
                        self.stream.raw,
                    )?;
                }
            }
            Ok(())
        })
    }
}

impl Drop for AttentionUnit<'_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.stream.drain(), "ERNIE MLA stage teardown");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_words_borrow_their_native_bytes() {
        let signed = [0, 1, -1, i32::MIN, i32::MAX, 0x0102_0304];
        assert_eq!(word_bytes(&signed), signed.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>());
        let unsigned = [0u32, 7, u32::MAX, 201215];
        assert_eq!(word_bytes(&unsigned), unsigned.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>());
        let pairs = [[1i32, 2], [-3, 4]];
        assert_eq!(word_bytes(pairs.as_flattened()).len(), 16);
        assert!(word_bytes::<i32>(&[]).is_empty());
    }

    #[test]
    #[ignore = "requires an offline ERNIE native export receipt"]
    fn exported_kv_programs_match_selected_record() -> Result<()> {
        use cuteafd_core::PhysicalKvLayout;
        let path = std::env::var("CUTEAFD_ERNIE_KV_RECEIPT")?;
        let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let programs = receipt["programs"].as_array().context("ERNIE native programs")?;
        let rows = receipt["rows"].as_u64().context("row capacity")? as usize;
        for &format in MlaKvLayout::ALL {
            for stride in [576, 640] {
                let names = mla_program_names(format, stride);
                for c in contracts(format, stride).into_iter().filter(|c| names.contains(&c.name)) {
                    let matches: Vec<_> = programs.iter().filter(|p| p["name"] == c.name).collect();
                    let [p] = matches[..] else { anyhow::bail!("expected one export for {}", c.name) };
                    let mut spec = ProgramSpec {
                        name: c.name.clone(),
                        pointers: p["abi"]["pointers"].as_array().context("pointers")?.iter()
                            .map(|v| v[0].as_str().map(String::from).context("pointer name"))
                            .collect::<Result<_>>()?,
                        scalar_kinds: b"i".to_vec(), scratch: serde_json::from_value(p["scratch_bytes_at_capacity"].clone())?,
                        capacity_rows: rows as u32, geometry: p["geometry"].clone(),
                    };
                    let is_attn = c.name.starts_with("ernie55_mla_attention_");
                    let expected_scalars = if is_attn {
                        serde_json::json!([["rows", "int32"], ["device_sm_count", "int32"]])
                    } else {
                        serde_json::json!([["rows", "int32"]])
                    };
                    assert_eq!(p["abi"]["scalars"], expected_scalars);
                    assert_eq!(p["argument_count"], spec.pointers.len() + expected_scalars.as_array().unwrap().len() + 1);
                    c.validate(&spec, rows, 1)?;
                    spec.geometry["record_bytes"] = serde_json::json!(format.record_bytes() + 1);
                    assert!(c.validate(&spec, rows, 1).is_err());
                    spec.geometry = p["geometry"].clone();
                    spec.geometry["kv_cache"] = serde_json::json!(if format == MlaKvLayout::Fp8 { "bf16" } else { "fp8" });
                    assert!(c.validate(&spec, rows, 1).is_err());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mla_attention_contracts_require_split_scratch_and_runtime_sm_count() {
        use cuteafd_core::PhysicalKvLayout;
        let capacity = 128u32;
        for &format in MlaKvLayout::ALL {
            let contract = contracts(format, 640)
                .into_iter()
                .find(|c| c.name.starts_with("ernie55_mla_attention_"))
                .unwrap();
            let mut spec = ProgramSpec {
                name: contract.name.clone(),
                pointers: contract.pointers.iter().map(|s| (*s).to_owned()).collect(),
                scalar_kinds: b"i".to_vec(),
                scratch: [("scratch".into(), 528_384 * u64::from(capacity))].into(),
                capacity_rows: capacity,
                geometry: serde_json::json!({
                    "heads": 64,
                    "latent": 512,
                    "rope": 64,
                    "union": 2176,
                    "scale": 0.0625,
                    "record_bytes": format.record_bytes(),
                    "kv_cache": format.kernel_kv_cache(true),
                    "max_splits": 8,
                    "split_chunk": 288,
                    "partial_fmt": "fp16",
                    "runtime_sm_count": true,
                }),
            };
            contract.validate(&spec, 64, 4096).unwrap();
            spec.scratch.clear();
            assert!(contract.validate(&spec, 64, 4096).is_err());
            spec.scratch.insert("scratch".into(), 528_384 * u64::from(capacity));
            spec.geometry["max_splits"] = serde_json::json!(4);
            assert!(contract.validate(&spec, 64, 4096).is_err());
        }
    }

    // Raw wrapper names are manifest-linker inputs, not dynamic launch names.
    // Verify the archived exports before the master's combined package exists.
    const RECEIPTS: &[(&str, &str, &str)] = &[
        (
            "ernie55_mla_rank_pack_bf16",
            "_mlir_ernie55_mla_rank_pack_bf16__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_RankPack_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q_a","bfloat16","[rows,1024]","in"],["kv_a","bfloat16","[rows,576]","in"],["q_weight","bfloat16","[1024]","in"],["kv_weight","bfloat16","[512]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["q_c","bfloat16","[rows,1024]","out"],["cache","bfloat16","[pool_tokens,576]","inout"]]"#,
        ),
        (
            "ernie55_mla_rank_pack_fp8",
            "_mlir_ernie55_mla_rank_pack_fp8__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_RankPack_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q_a","bfloat16","[rows,1024]","in"],["kv_a","bfloat16","[rows,576]","in"],["q_weight","bfloat16","[1024]","in"],["kv_weight","bfloat16","[512]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["q_c","bfloat16","[rows,1024]","out"],["cache","uint8","[pool_tokens,656]","inout"]]"#,
        ),
        (
            "ernie55_mla_rank_pack_bf16_s640",
            "_mlir_ernie55_mla_rank_pack_bf16_s640__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_RankPack_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q_a","bfloat16","[rows,1024]","in"],["kv_a","bfloat16","[rows,640]","in"],["q_weight","bfloat16","[1024]","in"],["kv_weight","bfloat16","[512]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["q_c","bfloat16","[rows,1024]","out"],["cache","bfloat16","[pool_tokens,576]","inout"]]"#,
        ),
        (
            "ernie55_mla_rank_pack_fp8_s640",
            "_mlir_ernie55_mla_rank_pack_fp8_s640__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_RankPack_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q_a","bfloat16","[rows,1024]","in"],["kv_a","bfloat16","[rows,640]","in"],["q_weight","bfloat16","[1024]","in"],["kv_weight","bfloat16","[512]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["q_c","bfloat16","[rows,1024]","out"],["cache","uint8","[pool_tokens,656]","inout"]]"#,
        ),
        (
            "ernie55_mla_phase",
            "_mlir_ernie55_mla_phase__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_output_Phase_object_at__Ptrgmem__CUstream0x0",
            r#"[["phase","float32","[positions,64]","out"]]"#,
        ),
        (
            "ernie55_mla_q_absorb",
            "_mlir_ernie55_mla_q_absorb__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_QAbsorb_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["q","bfloat16","[rows,64,256]","in"],["w_uk","bfloat16","[64,512,192]","in"],["positions","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["query","bfloat16","[rows,64,576]","out"]]"#,
        ),
        (
            "ernie55_index_project",
            "_mlir_ernie55_index_project__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_IndexProject_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["x","bfloat16","[rows,4096]","in"],["q_c","bfloat16","[rows,1024]","in"],["w_iq","bfloat16","[8192,1024]","in"],["w_ik","bfloat16","[128,4096]","in"],["w_iw","bfloat16","[64,4096]","in"],["iq","bfloat16","[rows,64,128]","out"],["ik","bfloat16","[rows,128]","out"],["iw","bfloat16","[rows,64]","out"]]"#,
        ),
        (
            "ernie55_index_post",
            "_mlir_ernie55_index_post__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_IndexPost_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["iq","bfloat16","[rows,64,128]","in"],["ik","bfloat16","[rows,128]","in"],["iw","bfloat16","[rows,64]","in"],["k_weight","bfloat16","[128]","in"],["k_bias","bfloat16","[128]","in"],["positions","int32","[rows]","in"],["slots","int32","[rows]","in"],["phase","float32","[positions,64]","in"],["query","bfloat16","[rows,64,128]","out"],["weights","float32","[rows,64]","out"],["cache","uint8","[pool_tokens,132]","inout"]]"#,
        ),
        (
            "ernie55_index_select",
            "_mlir_ernie55_index_select__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_Select_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptr",
            r#"[["query","bfloat16","[rows,64,128]","in"],["weights","float32","[rows,64]","in"],["cache","uint8","[pool_tokens,132]","in"],["positions","int32","[rows]","in"],["sequence_ids","int32","[rows]","in"],["pages","int32","[sequences,table_stride]","in"],["logits","float32","[rows,2048]","scratch"],["prefix","int32","[rows]","scratch"],["values","float32","[rows,2048]","scratch"],["indices","int32","[rows,2048]","scratch"],["values_alt","float32","[rows,2048]","scratch"],["indices_alt","int32","[rows,2048]","scratch"],["selected","int32","[rows,2176]","out"],["lengths","int32","[rows]","out"]]"#,
        ),
        (
            "ernie55_mla_attention_bf16",
            "_mlir_ernie55_mla_attention_bf16__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_Attention_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["query","bfloat16","[rows,64,576]","in"],["cache","bfloat16","[pool_tokens,576]","in"],["selected","int32","[rows,2176]","in"],["lengths","int32","[rows]","in"],["sink","bfloat16","[64]","in"],["latent","bfloat16","[rows,64,512]","out"],["lse","float32","[rows,64]","out"]]"#,
        ),
        (
            "ernie55_mla_attention_fp8",
            "_mlir_ernie55_mla_attention_fp8__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_Attention_object_at__Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["query","bfloat16","[rows,64,576]","in"],["cache","uint8","[pool_tokens,656]","in"],["selected","int32","[rows,2176]","in"],["lengths","int32","[rows]","in"],["sink","bfloat16","[64]","in"],["latent","bfloat16","[rows,64,512]","out"],["lse","float32","[rows,64]","out"]]"#,
        ),
        (
            "ernie55_mla_uv",
            "_mlir_ernie55_mla_uv__mlir_ciface_cutlass___call___b12xintegrationcuteafdernie55_mla_dsa_UV_object_at__Ptrgmem_Ptrgmem_Ptrgmem__CUstream0x0",
            r#"[["latent","bfloat16","[rows,64,512]","in"],["w_uv","bfloat16","[64,256,512]","in"],["out","bfloat16","[rows,64,256]","out"]]"#,
        ),
    ];

    #[test]
    #[ignore = "reads the archived E2 and E3 native receipts; no package or CUDA launch"]
    fn approved_mla_receipts_match_runtime_contracts() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_ERNIE_RECEIPTS")?);
        for arch in [120, 121] {
            for (rows, context) in [(1, 4096), (64, 8192)] {
                let case = format!("sm{arch}-r{rows}-c{context}/objects/receipt.json");
                let read = |task: &str| -> Result<serde_json::Value> {
                    let receipt: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(root.join(task).join(&case))?)?;
                    assert_eq!(receipt["arch"], arch);
                    assert_eq!(receipt["rows"], rows);
                    assert_eq!(receipt["context"], context);
                    Ok(receipt)
                };
                let e2 = read("ernie55-e2-dsa-fork")?;
                let e3 = read("ernie55-e3-selector-fork")?;
                let e2 = e2["programs"].as_array().context("E2 programs")?;
                let e3 = e3["programs"].as_array().context("E3 programs")?;
                let historical: BTreeMap<_, _> = [MlaKvLayout::Fp8, MlaKvLayout::Bf16]
                    .into_iter().flat_map(|format| [576, 640].into_iter().flat_map(move |stride| contracts(format, stride)))
                    .map(|c| (c.name.clone(), c)).collect();
                for c in historical.values() {
                    let is_select = c.name == "ernie55_index_select";
                    let p = (if is_select { e3 } else { e2 })
                        .iter()
                        .find(|p| p["name"] == c.name)
                        .with_context(|| c.name.clone())?;
                    let (_, symbol, pointers) =
                        RECEIPTS.iter().find(|r| r.0 == c.name).with_context(|| c.name.clone())?;
                    assert_eq!(p["symbol"], *symbol);
                    assert_eq!(
                        p["abi"]["pointers"],
                        serde_json::from_str::<serde_json::Value>(pointers)?
                    );
                    let scalars = if is_select {
                        serde_json::json!([
                            ["rows", "int32"],
                            ["width", "int32"],
                            ["table_stride", "int32"]
                        ])
                    } else if c.name == "ernie55_mla_phase" {
                        serde_json::json!([["positions", "int32"]])
                    } else {
                        serde_json::json!([["rows", "int32"]])
                    };
                    assert_eq!(p["abi"]["scalars"], scalars);
                    assert_eq!(p["abi"]["stream"], "stream");
                    assert_eq!(
                        p["argument_count"],
                        c.pointers.len() + scalars.as_array().unwrap().len() + 1
                    );
                    let spec = ProgramSpec {
                        name: c.name.clone(),
                        pointers: p["abi"]["pointers"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v[0].as_str().unwrap().to_owned())
                            .collect(),
                        scalar_kinds: vec![b'i'; scalars.as_array().unwrap().len()],
                        scratch: serde_json::from_value(p["scratch_bytes_at_capacity"].clone())?,
                        capacity_rows: if c.name == "ernie55_mla_phase" {
                            context as u32
                        } else {
                            rows as u32
                        },
                        geometry: p["geometry"].clone(),
                    };
                    c.validate(&spec, rows, context)?;
                }
            }
        }
        Ok(())
    }
}
