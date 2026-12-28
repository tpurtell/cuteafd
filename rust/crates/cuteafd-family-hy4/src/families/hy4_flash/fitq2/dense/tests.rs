use super::super::super::{native::allocate_native_scratch, weights::plain_parts};
use crate::families::hy4_common::StepPhase;
use super::*;
use crate::shared::{fitq2_staging::{stage_dense_projections, HostArenaSink}, token_io::EmbedSource};
use cuteafd_ffi::dense_trellis::{fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes, package_a8_stack};
use cuteafd_loader_placement::plan::fitq_prefill::Policy;
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_hy4::families::hy4_flash::{fitq2::fixture, weight_layout::{target_arenas, CoordinatorWeights}};
use cuteafd_loader_io::formats::fitq2::fixture::{open_package, payload_scale, payload_word, write_package, PartSpec, EVERY_FORM};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use serde_json::{json, Value};
use std::{collections::BTreeSet, os::unix::fs::FileExt};

const ROWS: DenseRows = DenseRows { prefill: 2048, decode: 64 };
/// fq6, outputs split over two cards.
const Q_B: &str = "model.layers.1.self_attn.q_b_proj";
/// fq6 and plain8, inputs split over two cards.
const O_PROJ: &str = "model.layers.1.self_attn.o_proj";
const SHARED_DOWN: &str = "model.layers.1.mlp.shared_experts.down_proj";
const KV_B: &str = "model.layers.1.self_attn.kv_b_proj";
const KEY_PROJ: &str = "model.layers.11.engram_layer.key_projs.3";
const KEY_PROJS: &str = "model.layers.11.engram_layer.key_projs.packed.weight";

/// The matrices the tests load: the code of each, and the end of its programs' names.
type Codes = [(&'static str, &'static str, &'static str); 5];
const USUAL: Codes = [(Q_B, "fq6", "fitq_q4k6"), (O_PROJ, "fq6", "fitq_q4k6"), (SHARED_DOWN, "plain8", "fitq_plain8_k8"),
    (KV_B, "fq6", "fitq_q4k6"), (KEY_PROJ, "plain8", "fitq_plain8_k8")];
/// Codes a build adds on request.
const EXTRA: Codes = [(Q_B, "fq5p5", "fitq_q3k5p5"), (O_PROJ, "fq4", "fitq_t4"), (SHARED_DOWN, "fq5", "fitq_q3k5"),
    (KV_B, "fq4p5", "fitq_q3k4p5"), (KEY_PROJ, "fq5p5", "fitq_q3k5p5")];

struct Package {
    dir: tempfile::TempDir,
    checkpoint: Checkpoint,
    cfg: Hy4FlashConfig,
}

/// The full-size package. The matrices the tests load have invented bytes, all others are holes.
fn package() -> Package {
    package_in(USUAL)
}

/// The full-size package with holes for all bytes.
fn package_with(code: impl Fn(&str) -> Option<&'static str>, edit: impl Fn(&mut Value)) -> Package {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_with(dir.path(), code, edit);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = Hy4FlashConfig::from_hf(&fixture::config()).unwrap();
    Package { dir, checkpoint, cfg }
}

fn package_in(codes: Codes) -> Package {
    let Package { dir, checkpoint, cfg } = package_with(|name| codes.iter()
        .find(|(stem, ..)| name.strip_suffix(".weight") == Some(*stem)).map(|code| code.1), |_| {});
    let manifest = checkpoint.view.as_ref().unwrap().fitq2().unwrap();
    for (seed, stem) in [Q_B, O_PROJ, SHARED_DOWN, KV_B, KEY_PROJ].into_iter().enumerate() {
        let record = &manifest.records[&format!("{stem}.weight")];
        let signs = &manifest.records[&fixture::sign_record(stem)];
        for (index, (record, field, part)) in record.parts.iter().map(|(field, part)| (record, field, part))
            .chain(signs.parts.iter().map(|(field, part)| (signs, field, part))).enumerate() {
            let words = part.byte_length as usize / 4;
            let bytes: Vec<u8> = if field == "s_row" { (0..words).flat_map(|i| payload_scale(i).to_le_bytes()).collect() }
                else { (0..words as u32).flat_map(|i| payload_word((8 * seed + index) as u32, i).to_le_bytes()).collect() };
            std::fs::OpenOptions::new().write(true).open(dir.path().join(&record.shard)).unwrap()
                .write_all_at(&bytes, part.byte_offset).unwrap();
        }
    }
    Package { dir, checkpoint, cfg }
}

impl Package {
    fn manifest(&self) -> &Manifest {
        self.checkpoint.view.as_ref().unwrap().fitq2().unwrap()
    }

    fn resolve(&self, programs: &Value, gpus: usize, prefill: &str) -> Result<DensePrograms> {
        self.resolve_modes(programs, gpus, prefill, "exact")
    }

    fn resolve_modes(&self, programs: &Value, gpus: usize, prefill: &str, decode: &str) -> Result<DensePrograms> {
        self.resolve_rows(programs, gpus, prefill, decode, ROWS)
    }

    fn resolve_rows(&self, programs: &Value, gpus: usize, prefill: &str, decode: &str, rows: DenseRows) -> Result<DensePrograms> {
        let path = self.dir.path().join("PROGRAMS.json");
        std::fs::write(&path, programs.to_string())?;
        let parsed = (prefill.parse().map_err(anyhow::Error::msg)?, decode.parse().map_err(anyhow::Error::msg)?);
        Ok(resolve(&self.checkpoint, &path, gpus, rows, parsed.0, parsed.1, Default::default())?.unwrap())
    }

    /// [`Self::resolve`] with `stems` alone.
    fn only(&self, programs: &Value, gpus: usize, prefill: &str, stems: &[&str]) -> DensePrograms {
        self.only_modes(programs, gpus, prefill, "exact", stems)
    }

    fn only_modes(&self, programs: &Value, gpus: usize, prefill: &str, decode: &str, stems: &[&str]) -> DensePrograms {
        self.only_rows(programs, gpus, prefill, decode, stems, ROWS)
    }

    fn only_rows(&self, programs: &Value, gpus: usize, prefill: &str, decode: &str, stems: &[&str], rows: DenseRows) -> DensePrograms {
        let mut dense = self.resolve_rows(programs, gpus, prefill, decode, rows).unwrap();
        let int8 = dense.modes.decode.dense();
        dense.host_rows.clear();
        for card in &mut dense.cards {
            card.staging.native.retain(|source| stems.contains(&source.stem.as_str()));
            card.staging.decoded.retain(|matrix| stems.contains(&matrix.source.stem.as_str()));
            card.scratch = None;
            for source in &card.staging.native {
                let key = ProgramKey::new(source);
                // The scratch the invented INT8 programs of the fixture state.
                let a8 = 4096 * key.input + 4096 * key.input / 128 * 4 + 4096 * 4
                    + 160 * if key.input >= 1024 { 4 } else { 2 } * 64 * 64 * 4;
                let a8_decode = int8.then(|| fitq_a8_decode_scratch_bytes(64, key.input, fixture::int8_input_owner(key.input)).unwrap());
                let one = key.scratch(rows, key.width == 8, (prefill != "exact").then_some(a8), a8_decode).unwrap();
                match &mut card.scratch {
                    Some(all) => all.merge(&one).unwrap(),
                    None => card.scratch = Some(one),
                }
            }
            card.pairs.retain(|pair| stems.contains(&pair.stems[0].as_str()));
            for pair in &card.pairs {
                let bytes = package_a8_stack(programs, &pair.key, rows.decode).unwrap().unwrap().scratch;
                card.scratch.as_mut().unwrap().cover_joined_a8_decode_stack(rows.decode, pair.key.output(), bytes).unwrap();
            }
        }
        dense
    }

    fn arenas(&self, dense: &DensePrograms) -> Vec<CoordinatorWeights> {
        let gpus = dense.cards.len();
        target_arenas(&self.checkpoint, &self.cfg, &dense.core, &layer_modes(&self.cfg, gpus, AttentionPlacement::Heads), gpus).unwrap()
    }

    fn source<'c>(&'c self, dense: &'c DensePrograms) -> DenseSource<'c> {
        DenseSource::of(&self.checkpoint, &self.cfg, Some(dense), dense.cards.len(), dense.rows.prefill, dense.rows.decode).unwrap().unwrap()
    }
}

/// The CPU stand-in for the card library, with `programs` installed.
fn installed(programs: &Value) -> (Fixture, NativeLibrary) {
    let fixture = Fixture::build_for_tests().unwrap();
    let library = fixture.load().unwrap();
    for device in 0..2 { fixture.configure_memory(&library, device, 8 << 30).unwrap(); }
    fixture.configure_device_flags(&library, 0).unwrap();
    fixture.immediate_copies(&library).unwrap();
    fixture.register_programs(&library, programs["programs"].as_array().unwrap()).unwrap();
    fixture.accept_program_launches(&library).unwrap();
    (fixture, library)
}

fn index(programs: &Value, name: &str) -> usize {
    programs["programs"].as_array().unwrap().iter().position(|entry| entry["name"] == name).unwrap_or_else(|| panic!("{name}"))
}

fn read(library: &NativeLibrary, buffer: Buffer) -> Vec<u8> {
    let mut bytes = vec![0; buffer.bytes];
    library.copy_d2h_quiescent(&mut bytes, buffer).unwrap();
    bytes
}

/// Value `[c, j]` of an invented transposed matrix; no two neighbours in either direction are equal.
fn transposed(c: usize, j: usize) -> u16 {
    (c * 40503 + j * 7 + 1) as u16
}

fn transposed_bytes(k: usize, n: usize) -> &'static [u8] {
    Vec::leak((0..k).flat_map(|c| (0..n).flat_map(move |j| transposed(c, j).to_le_bytes())).collect())
}

/// The core, kv_b and an Engram projection go to their own views on every card, and each step launches the program of
/// its own matrix, code and phase on that card.
#[test]
fn a_card_holds_and_launches_its_own_matrices() -> Result<()> {
    holds_and_launches(USUAL)
}

/// The same with each matrix in another of the codes a build adds on request.
#[test]
fn a_card_runs_every_dense_code() -> Result<()> {
    holds_and_launches(EXTRA)
}

fn holds_and_launches(codes: Codes) -> Result<()> {
    let package = package_in(codes);
    let manifest = fixture::programs_with(&fixture::EXTRA_CODES, |_| {});
    let book = |stem: &str| codes.iter().find(|code| code.0 == stem).unwrap().2;
    for gpus in [1, 2] {
        for prefill in ["auto", "exact"] {
            let (native, library) = installed(&manifest);
            let programs = library.programs()?.with_manifest_value(manifest.clone())?;
            let dense = package.only(&manifest, gpus, prefill, &[Q_B, O_PROJ, SHARED_DOWN, KV_B, KEY_PROJ]);
            let layouts = package.arenas(&dense);
            let source = package.source(&dense);
            for rank in 0..gpus {
                let device = Device { library: &library, id: rank as i32 };
                let case = format!("{gpus} cards, {prefill}, card {rank}");
                let mut names: BTreeSet<String> = [format!("{KV_B}.weight"), KEY_PROJS.to_owned()].into();
                names.extend([Q_B, O_PROJ, SHARED_DOWN].iter().flat_map(|stem| ["trellis", "suh", "svh"].map(|end| format!("{stem}.{end}"))));
                let views: Vec<_> = names.iter().map(|name| (name.clone(), layouts[rank].arena.view(name).unwrap().bytes())).collect();
                let arena = DeviceWeightArena::new(device, WeightArenaLayout::new("test", views)?, ArenaTag::weights("hy4_flash/target"))?;
                let whole = arena.allocation().buffer;
                device.run(|| library.copy_h2d(whole, &vec![0xA5; whole.bytes]))?;
                let kv_b_rows = 14336 / gpus;
                native.write_on_launch(&library, index(&manifest, &format!("dense_trellis_k6_trellis_output_n{kv_b_rows}_bf16")), 2,
                    transposed_bytes(512, kv_b_rows))?;
                native.write_on_launch(&library, index(&manifest, "dense_trellis_k6_trellis_output_n3072_bf16"), 2,
                    transposed_bytes(1536, 3072))?;
                native.record_program_launches(&library)?;
                let (core, embedding) = source.finish(device, rank, &arena, &programs, None, None)?;
                assert!(embedding.is_none());

                // Loading launched the 16-bit programs of the two decoded matrices only, one row per input.
                let shape = if gpus == 1 { "kv_b_dsa" } else { "kv_b_dsa_tp2" };
                let launched: Vec<_> = native.program_launches(&library)?.into_iter()
                    .map(|launch| (manifest["programs"][launch.index as usize]["name"].as_str().unwrap().replace("dense_trellis_k6_trellis_", ""),
                        launch.scalars[0], launch.device)).collect();
                let at = |name: &str, rows: u64| (name.to_owned(), rows, rank as i32);
                let mut want = vec![at("input_k512_bf16_fitq2", 512), at(&format!("hy4f_{shape}_{}", book(KV_B)), 512), at(&format!("output_n{kv_b_rows}_bf16"), 512),
                    at("input_k1536_bf16_fitq2", 1536), at(&format!("hy4f_shared_down_{}", book(KEY_PROJ)), 1536), at("output_n3072_bf16", 1536)];
                let mut got = launched.clone();
                (want.sort(), got.sort());
                assert_eq!(got, want, "{case}");

                // kv_b: 448 rows a head (192 of W_UK, 256 of W_UV), and 32 heads over the cards.
                let words = |name: &str| -> Vec<u16> {
                    read(&library, arena.view(name, arena.layout().view(name).unwrap().bytes()).unwrap().buffer)
                        .chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
                };
                let (heads, kv_b) = (32 / gpus, words(&format!("{KV_B}.weight")));
                assert_eq!((package.cfg.qk_nope_dim, package.cfg.v_head_dim, kv_b.len()), (192, 256, heads * 448 * 512));
                for (h, c, d) in [(0, 0, 0), (0, 0, 191), (0, 1, 0), (1, 0, 5), (heads - 1, 511, 191)] {
                    assert_eq!(kv_b[(h * 512 + c) * 192 + d], transposed(c, h * 448 + d), "{case}: W_UK {h} {c} {d}");
                }
                for (h, v, c) in [(0, 0, 0), (0, 0, 511), (0, 1, 0), (1, 7, 3), (heads - 1, 255, 511)] {
                    assert_eq!(kv_b[heads * 512 * 192 + (h * 256 + v) * 512 + c], transposed(c, h * 448 + 192 + v), "{case}: W_UV {h} {v} {c}");
                }
                // The fourth of the Engram projections, row by row; its neighbours are untouched.
                let (packed, one) = (words(KEY_PROJS), 3072 * 1536);
                assert_eq!(packed.len(), 4 * one);
                assert!(packed[..3 * one].iter().all(|word| *word == 0xA5A5), "{case}");
                assert!(packed[3 * one..].iter().enumerate().all(|(i, word)| *word == transposed(i % 1536, i / 1536)), "{case}");

                // The core: the bytes of the reference staging of this card's part.
                let catalog = Catalog::open(package.checkpoint.view.as_ref().unwrap())?;
                let modes = layer_modes(&package.cfg, gpus, AttentionPlacement::Heads);
                let mut plans = catalog.dense_rank(package.manifest(), &modes, gpus, rank)?.native;
                plans.retain(|plan| [Q_B, O_PROJ, SHARED_DOWN].contains(&plan.stem.as_str()));
                let mut host = HostArenaSink::new(dense_staging_arena_layout("reference", &plans)?);
                stage_dense_projections(package.dir.path(), &plans, &mut host)?;
                let pointer = |name: &str| arena.view(name, arena.layout().view(name).unwrap().bytes()).unwrap().buffer;
                for name in names.iter().filter(|name| !name.ends_with(".weight")) {
                    assert_eq!(read(&library, pointer(name)), host.view_bytes(name)?, "{case}: {name}");
                }

                launches(&native, &library, &manifest, device, &core, &pointer, &book, gpus, prefill == "auto", &case)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launches(native: &Fixture, library: &NativeLibrary, manifest: &Value, device: Device<'_>, core: &Hy4NativeCore<'_>,
    pointer: &dyn Fn(&str) -> Buffer, book: &dyn Fn(&str) -> &'static str, gpus: usize, int8: bool, case: &str) -> Result<()> {
    let layout = core.scratch_layout(2048)?.unwrap();
    assert!(core.scratch_layout(64).unwrap_err().to_string().contains("resolved for 2048 rows"));
    let scratch = allocate_native_scratch(device, Some(&layout), None)?;
    let scratch = scratch.scratch.as_ref().unwrap();
    let plane = |bytes| crate::shared::memory::device::Allocation::new(device, bytes,
        crate::shared::memory::Tag::workspace("hy4_flash/transient-eye"));
    let planes = (plane(2048 * 8192 * 2)?, plane(2048 * 8192 * 4)?);
    let (input, output) = (planes.0.buffer, planes.1.buffer);
    let run = |stem: &str, phase, rows: usize| -> Result<Vec<String>> {
        native.record_program_launches(library)?;
        let linear = &core.linears[stem];
        let split = gpus == 2 && stem != Q_B;
        device.run(|| if split { linear.partial(rows, phase, input, output, scratch, std::ptr::null_mut()) }
            else { linear.launch(rows, phase, input, output, scratch, std::ptr::null_mut()) })?;
        let launches = native.program_launches(library)?;
        let suffix = |name: &str| pointer(&format!("{stem}.{name}")).ptr as usize;
        let mut names = Vec::new();
        for launch in &launches {
            let program = &manifest["programs"][launch.index as usize];
            assert_eq!((launch.scalars[0], launch.device), (rows as u64, device.id), "{case}: {stem}");
            for (at, field) in program["pointers"].as_array().unwrap().iter().enumerate() {
                let want = match field["name"].as_str().unwrap() { "payload" => "trellis", "suh" => "suh", "svh" => "svh", _ => continue };
                assert_eq!(launch.ptrs[at], suffix(want), "{case}: {stem} {want}");
            }
            names.push(program["name"].as_str().unwrap().replace("dense_trellis_k6_trellis_", ""));
        }
        Ok(names)
    };
    let tp2 = if gpus == 2 { "_tp2" } else { "" };
    let (q_out, o_in, down_in) = (8192 / gpus, 8192 / gpus, 1536 / gpus);
    let (q_b, o, down) = (format!("hy4f_q_b_dsa{tp2}_{}", book(Q_B)), format!("hy4f_o_dsa{tp2}_{}", book(O_PROJ)),
        format!("hy4f_shared_down{tp2}_{}", book(SHARED_DOWN)));
    // Only plain8 has a fused decode program. With split inputs it also runs small 16-bit prefill units.
    let fused = down.ends_with("_k8");
    // Split inputs end in the F32 sum of this card; the output step follows the reduction.
    let end = |outputs: usize, split: bool| (!split).then(|| format!("output_n{outputs}_bf16"));
    let chain = |input: usize, name: &str, end: Option<String>|
        [format!("input_k{input}_bf16_fitq2"), name.to_owned()].into_iter().chain(end).collect::<Vec<_>>();
    let split = gpus == 2;
    for rows in [1, 64, 130, 2048] {
        // A prefill unit of few rows runs the prefill program too.
        let prefill = |input, name: &str, end: Option<String>| if int8 { std::iter::once(format!("{name}_a8")).chain(end).collect() }
            else { chain(input, name, end) };
        assert_eq!(run(Q_B, StepPhase::Prefill, rows)?, prefill(1024, &q_b, end(q_out, false)), "{case}: {rows}");
        assert_eq!(run(O_PROJ, StepPhase::Prefill, rows)?, prefill(o_in, &o, end(3072, split)), "{case}: {rows}");
        if int8 || !split || !fused {
            assert_eq!(run(SHARED_DOWN, StepPhase::Prefill, rows)?, prefill(down_in, &down, end(3072, split)), "{case}: {rows}");
        }
    }
    for rows in [1, 64] {
        assert_eq!(run(Q_B, StepPhase::Decode, rows)?, chain(1024, &q_b, end(q_out, false)), "{case}: {rows}");
        assert_eq!(run(O_PROJ, StepPhase::Decode, rows)?, chain(o_in, &o, end(3072, split)), "{case}: {rows}");
        let decode = if fused { vec![format!("{down}_fused")] } else { chain(down_in, &down, end(3072, split)) };
        assert_eq!(run(SHARED_DOWN, StepPhase::Decode, rows)?, decode, "{case}: {rows}");
    }
    // o_proj has the most partial sums, so its 64 decode rows fill their scratch: one more is an error, not a launch
    // past it. A core that prefills at 16 bits has the room.
    assert_eq!(run(O_PROJ, StepPhase::Decode, 65).is_err(), int8, "{case}");
    if split {
        native.record_program_launches(library)?;
        device.run(|| core.linears[O_PROJ].egress(64, output, input, std::ptr::null_mut()))?;
        let egress = &native.program_launches(library)?[0];
        assert_eq!(manifest["programs"][egress.index as usize]["name"], "dense_trellis_k6_trellis_output_n3072_bf16");
        assert_eq!(egress.ptrs[1], pointer(&format!("{O_PROJ}.svh")).ptr as usize, "{case}");
    }
    Ok(())
}

const LATENT: &str = "model.layers.1.mlp.routed_expert_down_proj";
const GATE: &str = "model.layers.1.mlp.shared_experts.gate_proj";
const UP: &str = "model.layers.1.mlp.shared_experts.up_proj";

/// One decode step's launches of a core in INT8, on both card counts: each matrix runs its INT8 program, and the three
/// matrices that read the shared expert's rows convert them once. A core at 16 bits binds none of these programs.
#[test]
fn int8_decode_converts_a_shared_input_once() -> Result<()> {
    let manifest = fixture::build(&[], true, |_| {});
    // Up in another code, and up with other input signs.
    for case in ["whole", "code", "signs"] {
        let package = package_with(|name| (case == "code" && name == format!("{UP}.weight")).then_some("fq6"), |root| if case == "signs" { root["tensors"][format!("{UP}.weight")]["sign_in"] = "in.model.layers.1.self_attn.linear_gate".into(); });
        for gpus in [1, 2] {
            for decode in ["core:int8", "exact"] {
                let int8 = decode != "exact";
                let (native, library) = installed(&manifest);
                let programs = library.programs()?.with_manifest_value(manifest.clone())?;
                let stems = [LATENT, GATE, UP, O_PROJ];
                let dense = package.only_modes(&manifest, gpus, "auto", decode, &stems);
                assert_eq!(dense.cards[0].pairs.len(), usize::from(int8 && case == "whole"));
                let device = Device { library: &library, id: 0 };
                let layout = WeightArenaLayout::new("test", dense.cards[0].staging.native.iter().flat_map(|plan| plan.arena_regions()).collect::<Vec<_>>())?;
                let arena = DeviceWeightArena::new(device, layout, ArenaTag::weights("hy4_flash/target"))?;
                let (core, _) = package.source(&dense).finish(device, 0, &arena, &programs, None, None)?;
                assert_eq!(core.int8_decode.is_some(), int8);
                for (stem, linear) in &core.linears {
                    let Hy4NativeLinear::Trellis { projection, .. } = linear else { panic!("{stem}") };
                    assert_eq!((projection.has_a8_decode(), projection.has_a8()), (int8, true), "{stem}");
                }
                let layout = core.scratch_layout(2048)?.unwrap();
                assert_eq!(Some(&layout), dense.cards[0].scratch.as_ref());
                let scratch = allocate_native_scratch(device, Some(&layout), None)?;
                let scratch = scratch.scratch.as_ref().unwrap();
                let plane = |bytes| crate::shared::memory::device::Allocation::new(device, bytes,
                    crate::shared::memory::Tag::workspace("hy4_flash/transient-eye"));
                let planes = [plane(128 * 16384 * 2)?, plane(128 * 3072 * 4)?, plane(128 * 1536 * 2)?, plane(128 * 1536 * 2)?];
                let [input, output, gate, up] = [0, 1, 2, 3].map(|at| planes[at].buffer);
                let names = |run: &dyn Fn() -> Result<()>| -> Result<Vec<(String, u64)>> {
                    native.record_program_launches(&library)?;
                    device.run(run)?;
                    Ok(native.program_launches(&library)?.iter().map(|launch| {
                        let program = &manifest["programs"][launch.index as usize];
                        // Every program reads its own matrices' records.
                        for (at, field) in program["pointers"].as_array().unwrap().iter().enumerate() {
                            let (stem, view) = match field["name"].as_str().unwrap() {
                                "payload_0" => (GATE, "trellis"), "payload_1" => (UP, "trellis"),
                                "svh_0" => (GATE, "svh"), "svh_1" => (UP, "svh"), _ => continue,
                            };
                            let view = format!("{stem}.{view}");
                            let bytes = arena.layout().view(&view).unwrap().bytes();
                            assert_eq!(launch.ptrs[at], arena.view(&view, bytes).unwrap().buffer.ptr as usize, "{view}");
                        }
                        (program["name"].as_str().unwrap().replace("dense_trellis_k6_trellis_", ""), launch.scalars[0])
                    }).collect())
                };
                let (tp2, n) = if gpus == 2 { ("_tp2", 768) } else { ("", 1536) };
                let latent = |rows| names(&|| core.linears[LATENT].launch(rows, StepPhase::Decode, input, output, scratch, std::ptr::null_mut()));
                let pair = |rows, held| names(&|| {
                    let done = core.launch_int8_pair([(GATE, gate), (UP, up)], rows, input, held, scratch, std::ptr::null_mut())?;
                    ensure!(done == int8, "launched {done}");
                    Ok(())
                });
                let label = format!("{case}, {gpus} cards, {decode}");
                if !int8 {
                    assert!(latent(64)?.iter().all(|(name, _)| !name.ends_with("_a8_decode")), "{label}");
                    assert_eq!(pair(64, false)?, []);
                    continue;
                }
                let steps = |names: &[&str], rows: u64| names.iter().map(|name| (name.to_string(), rows)).collect::<Vec<_>>();
                let convert = "input_k3072_fitq_plain8_a8_decode";
                let gate_core = format!("hy4f_shared_gate_up{tp2}_fitq_plain8_k8_a8_decode");
                let up_core = if case == "code" { format!("hy4f_shared_gate_up{tp2}_fitq_q4k6_a8_decode") } else { gate_core.clone() };
                let stack = (format!("hy4f_shared_gate_up_stack{tp2}_fitq_plain8_k8_a8_decode"), format!("output_hy4f_shared_gate_up_stack{tp2}"));
                let end = format!("output_n{n}_bf16");
                let up_convert = if case == "code" { "input_k3072_fitq_q4k6_a8_decode" } else { convert };
                for rows in [1, 16, 64] {
                    let at = rows as u64;
                    assert_eq!(latent(rows)?, steps(&[convert, "hy4f_shared_gate_up_fitq_plain8_k8_a8_decode", "output_n1536_bf16"], at), "{label}");
                    // After the latent projection only a matrix with other signs converts the rows again.
                    let want = match case {
                        "whole" => steps(&[&stack.0, &stack.1], at),
                        "code" => steps(&[&gate_core, &end, &up_core, &end], at),
                        _ => steps(&[&gate_core, &end, convert, &up_core, &end], at),
                    };
                    assert_eq!(pair(rows, true)?, want, "{label}, {rows} rows");
                    let alone = pair(rows, false)?;
                    assert_eq!((&alone[0], &alone[1..]), (&(convert.to_owned(), at), &want[..]), "{label}, {rows} rows");
                }
                // Two launches of 64 rows leave the second one's rows behind: nothing is shared.
                let want: Vec<_> = if case == "whole" { steps(&[convert, &stack.0, &stack.1, convert, &stack.0, &stack.1], 64) } else {
                    [(convert, &gate_core), (up_convert, &up_core)].into_iter().flat_map(|(convert, core)|
                        steps(&[convert, core, convert, core], 64).into_iter().chain([(end.clone(), 128)])).collect()
                };
                assert_eq!(pair(128, true)?, want, "{label}");
                // Split inputs end in this card's F32 sum.
                let o_proj = names(&|| if gpus == 2 { core.linears[O_PROJ].partial(16, StepPhase::Decode, input, output, scratch, std::ptr::null_mut()) }
                    else { core.linears[O_PROJ].launch(16, StepPhase::Decode, input, output, scratch, std::ptr::null_mut()) })?;
                let k = 8192 / gpus;
                let mut want = steps(&[&format!("input_k{k}_fitq_q4k6_a8_decode"), &format!("hy4f_o_dsa{tp2}_fitq_q4k6_a8_decode")], 16);
                if gpus == 1 { want.push(("output_n3072_bf16".into(), 16)); }
                assert_eq!(o_proj, want, "{label}");
                // Prefill keeps its own program, and no bucketed graph may contain an INT8 launch.
                assert_eq!(names(&|| core.linears[LATENT].launch(64, StepPhase::Prefill, input, output, scratch, std::ptr::null_mut()))?[0].0,
                    "hy4f_shared_gate_up_fitq_plain8_k8_a8");
                let header = cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(Buffer { bytes: 16, ..up })?;
                let live = core.linears[LATENT].launch_live(64, input, output, scratch, Some(header), std::ptr::null_mut()).unwrap_err();
                assert!(live.to_string().contains("exact rows"), "{live}");
            }
        }
    }
    Ok(())
}

/// The pair of the dense layer needs more scratch than its matrices alone. The loaded core asks for it as the plan does.
#[test]
fn the_wide_pair_needs_the_planned_scratch() -> Result<()> {
    let manifest = fixture::build(&[], true, |_| {});
    let package = package_with(|_| None, |_| {});
    for gpus in [1, 2] {
        let (_native, library) = installed(&manifest);
        let programs = library.programs()?.with_manifest_value(manifest.clone())?;
        let dense = package.only_modes(&manifest, gpus, "auto", "core:int8", &["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"]);
        let card = &dense.cards[0];
        assert_eq!((card.pairs.len(), card.staging.native.len()), (1, 2));
        let mut alone = None::<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout>;
        for source in &card.staging.native {
            let key = ProgramKey::new(source);
            let a8 = 4096 * key.input + 4096 * key.input / 128 * 4 + 4096 * 4 + 160 * 4 * 64 * 64 * 4;
            let one = key.scratch(ROWS, key.width == 8, Some(a8), Some(fitq_a8_decode_scratch_bytes(64, 3072, 16384)?))?;
            match &mut alone { Some(all) => all.merge(&one)?, None => alone = Some(one) }
        }
        assert_ne!(card.scratch, alone, "{gpus} cards");
        let device = Device { library: &library, id: 0 };
        let layout = WeightArenaLayout::new("test", card.staging.native.iter().flat_map(|plan| plan.arena_regions()).collect::<Vec<_>>())?;
        let arena = DeviceWeightArena::new(device, layout, ArenaTag::weights("hy4_flash/target"))?;
        let (core, _) = package.source(&dense).finish(device, 0, &arena, &programs, None, None)?;
        assert_eq!(core.scratch_layout(2048)?, card.scratch);
    }
    Ok(())
}

/// The converted rows lie where the program's compiled row capacity puts them. A pair compiled for another capacity than
/// the latent projection before it converts the rows again.
#[test]
fn a_pair_of_another_row_capacity_converts_the_rows_again() -> Result<()> {
    let stack_input = "dense_trellis_k6_trellis_input_hy4f_shared_gate_up_stack_a8_decode";
    for capacity in [64, 32] {
        // The shared expert's pairs get an input step of their own, for `capacity` rows. All other programs hold 64.
        let manifest = fixture::build(&[], true, |out| {
            let mut stacks = out["families"]["dense_trellis_k6"]["a8_decode_stacks"].take();
            let mut programs = out["programs"].as_array().unwrap().clone();
            let mut input = None;
            for stack in stacks.as_array_mut().unwrap().iter_mut()
                .filter(|stack| stack["stack"].as_str().unwrap().starts_with("shared_") && stack["codebook"] == "fitq_plain8") {
                let name = |field: &str| format!("dense_trellis_k6_{}", stack[field].as_str().unwrap());
                let (step, own) = (name("input_program"), [name("core_program"), name("output_program")]);
                input.get_or_insert_with(|| {
                    let mut copy = programs.iter().find(|program| program["name"] == step.as_str()).unwrap().clone();
                    copy["name"] = stack_input.into();
                    copy
                });
                stack["input_program"] = stack_input.strip_prefix("dense_trellis_k6_").unwrap().into();
                for program in programs.iter_mut().filter(|program| own.iter().any(|name| program["name"] == name.as_str())) {
                    limit(program, capacity);
                }
            }
            let mut input = input.unwrap();
            limit(&mut input, capacity);
            programs.push(input);
            out["programs"] = programs.into();
            out["families"]["dense_trellis_k6"]["a8_decode_stacks"] = stacks;
        });
        let package = package_with(|_| None, |_| {});
        for gpus in [1, 2] {
            let (native, library) = installed(&manifest);
            let programs = library.programs()?.with_manifest_value(manifest.clone())?;
            let rows = DenseRows { decode: 16, ..ROWS };
            let dense = package.only_rows(&manifest, gpus, "auto", "core:int8", &[LATENT, GATE, UP], rows);
            let device = Device { library: &library, id: 0 };
            let layout = WeightArenaLayout::new("test", dense.cards[0].staging.native.iter().flat_map(|plan| plan.arena_regions()).collect::<Vec<_>>())?;
            let arena = DeviceWeightArena::new(device, layout, ArenaTag::weights("hy4_flash/target"))?;
            let (core, _) = package.source(&dense).finish(device, 0, &arena, &programs, None, None)?;
            let layout = core.scratch_layout(2048)?.unwrap();
            assert_eq!(Some(&layout), dense.cards[0].scratch.as_ref());
            let scratch = allocate_native_scratch(device, Some(&layout), None)?;
            let scratch = scratch.scratch.as_ref().unwrap();
            let plane = |bytes| crate::shared::memory::device::Allocation::new(device, bytes,
                crate::shared::memory::Tag::workspace("hy4_flash/transient-eye"));
            let planes = [plane(16 * 3072 * 2)?, plane(16 * 1536 * 2)?, plane(16 * 1536 * 2)?];
            let [input, gate, up] = [0, 1, 2].map(|at| planes[at].buffer);
            native.record_program_launches(&library)?;
            device.run(|| {
                ensure!(core.launch_int8_pair([(GATE, gate), (UP, up)], 16, input, true, scratch, std::ptr::null_mut())?);
                Ok(())
            })?;
            let launched: Vec<_> = native.program_launches(&library)?.iter()
                .map(|launch| manifest["programs"][launch.index as usize]["name"].as_str().unwrap().to_owned()).collect();
            let converts = launched.iter().filter(|name| *name == stack_input).count();
            assert_eq!((launched.len(), converts), if capacity == 64 { (2, 0) } else { (3, 1) }, "{capacity} rows, {gpus} cards: {launched:?}");
        }
    }
    Ok(())
}

/// Restate an INT8 decode program of the fixture for up to `rows` rows.
fn limit(program: &mut Value, rows: usize) {
    let field = |name: &str| program["geometry"][name].as_u64().map(|value| value as usize);
    let bytes = field("input_features").map(|k| {
        let n = field("output_features").unwrap();
        match program["geometry"]["counter_owner"].as_bool() {
            Some(counters) => fitq_a8_decode_core_scratch_bytes(rows, k, n, counters),
            None => fitq_a8_decode_scratch_bytes(rows, k, n),
        }.unwrap()
    });
    if let Some(bytes) = bytes { program["scratch_bytes_at_capacity"] = json!({"scratch":bytes}); }
    program["capacity_rows"] = rows.into();
    for name in ["max_rows", "exact_row_cap"] { program["geometry"][name] = rows.into(); }
}

/// A small head and embedding with hand-computed rows: each card gets its half of the head, the first one the embedding.
#[test]
fn head_and_embedding_are_the_decoded_rows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    // Row r of the head is 1 at input 0 before the rotation, and its scale is 2^(r / 32), negative for odd rows. The
    // rotation spreads it to scale / sqrt(128) at every input.
    let head: Vec<u8> = (0..256 * 128).map(|i| if i % 128 == 0 { 129 } else { 128 }).collect();
    let scale: Vec<f32> = (0..256).map(|r| [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0][r / 32] * if r % 2 == 1 { -1.0 } else { 1.0 }).collect();
    let signs = (json!({"kind":"signs","role":"signs","n":128,"block":128,"shape":[128]}), vec![PartSpec("bits", "U32", vec![4], vec![0; 16])]);
    // Row r of the embedding is (r, -r, 127) * 2^-r.
    let table: Vec<u8> = (0..4u8).flat_map(|r| [128 + r, 128 - r, 255]).collect();
    let scales: Vec<u8> = [0x3c00u16, 0x3800, 0x3400, 0x3000].iter().flat_map(|s| s.to_le_bytes()).collect();
    write_package(dir.path(), json!({}), vec![
        ("HEAD.in", -1, signs),
        ("lm_head.weight", -1, (json!({"kind":"plain8","role":"head","shape":[256,128],"rot_in":128,"rot_out":1,"sign_in":"HEAD.in"}),
            vec![PartSpec("s_row", "F32", vec![256], bytes(&scale)), PartSpec("u8", "U8", vec![256, 128], head)])),
        (EMBEDDING, -1, (json!({"kind":"int8row","role":"embedding","shape":[4,3]}),
            vec![PartSpec("scale", "F16", vec![4], scales), PartSpec("u8", "U8", vec![4, 3], table)])),
    ], |_| {});
    let manifest = open_package(dir.path(), EVERY_FORM)?;
    let cfg = Hy4FlashConfig::from_hf(&fixture::config())?;
    let entries = fixture::programs(|_| {});
    let (_native, library) = installed(&entries);
    let programs = library.programs()?.with_manifest_value(entries.clone())?;
    let words = |values: &[u16]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    // 1 / sqrt(128) = 0.08838835, its multiples up to 11.3137, and the sign.
    let head_row = |r: usize| words(&[[0x3db5, 0x3e35, 0x3eb5, 0x3f35, 0x3fb5, 0x4035, 0x40b5, 0x4135][r / 32] | (r as u16 % 2) << 15; 128]);
    let table = [[0x0000, 0x0000, 0x42fe], [0x3f00, 0xbf00, 0x427e], [0x3f00, 0xbf00, 0x41fe], [0x3ec0, 0xbec0, 0x417e]];
    for gpus in [1, 2] {
        let card = DenseCard { staging: Default::default(), scratch: None, load_bytes: 0, decode_bytes: 0, pairs: Vec::new() };
        let dense = DensePrograms { core: BTreeMap::new(), host_rows: BTreeSet::from(["lm_head.weight".to_owned(), EMBEDDING.to_owned()]),
            cards: vec![card; gpus], rows: ROWS,
            modes: DenseModes { prefill: Policy::Int8, decode: Policy::Exact }, programs: BTreeSet::new() };
        let source = DenseSource { snapshot: dir.path(), manifest: &manifest, cfg: &cfg, dense: &dense };
        for rank in 0..gpus {
            let device = Device { library: &library, id: rank as i32 };
            let mut views = vec![("lm_head.weight".to_owned(), 256 / gpus * 256)];
            if rank == 0 { views.push((EMBEDDING.to_owned(), 24)); }
            let arena = DeviceWeightArena::new(device, WeightArenaLayout::new("test", views)?, ArenaTag::weights("hy4_flash/target"))?;
            let (_, embedding) = source.finish(device, rank, &arena, &programs, None, None)?;
            let rows = if gpus == 1 { 0..256 } else { 128 * rank..128 * rank + 128 };
            let want: Vec<u8> = rows.flat_map(head_row).collect();
            assert_eq!(read(&library, arena.view("lm_head.weight", want.len())?.buffer), want, "{gpus} cards, card {rank}");
            assert_eq!(embedding.is_some(), rank == 0);
            let Some(embedding) = embedding else { continue };
            assert_eq!(read(&library, arena.view(EMBEDDING, 24)?.buffer), words(table.as_flattened()));
            // The host also reads single rows, which are not in the checkpoint as BF16.
            let picked = words(&[table[3], table[0], table[3]].concat());
            assert_eq!(embedding.host_rows(&[3, 0, 3])?, picked);
            assert_eq!(embedding.checkpoint_rows(&[3, 0, 3])?, picked);
            assert!(embedding.host_rows(&[4]).is_err());
            assert_eq!((embedding.vocab(), embedding.hidden(), embedding.verify_resident()?), (4, 3, 24));
        }
    }
    Ok(())
}

/// A package can store the embedding as BF16. The plain loader fills it, and finishing the package keeps it.
#[test]
fn a_bf16_embedding_stays_loaded() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let table: Vec<u8> = (0..12u16).flat_map(|i| (0x3f80 + i).to_le_bytes()).collect();
    write_package(dir.path(), json!({}), vec![(EMBEDDING, -1, (json!({"kind":"exact","role":"native","dtype":"BF16","shape":[4,3]}),
        vec![PartSpec("data", "BF16", vec![4, 3], table.clone())]))], |_| {});
    let manifest = open_package(dir.path(), EVERY_FORM)?;
    let part = &manifest.records[EMBEDDING].parts["data"];
    let shard = dir.path().join(&manifest.records[EMBEDDING].shard);
    let cfg = Hy4FlashConfig::from_hf(&fixture::config())?;
    let entries = fixture::programs(|_| {});
    let (_native, library) = installed(&entries);
    let programs = library.programs()?.with_manifest_value(entries.clone())?;
    let card = DenseCard { staging: Default::default(), scratch: None, load_bytes: 0, decode_bytes: 0, pairs: Vec::new() };
    let dense = DensePrograms { core: BTreeMap::new(), host_rows: BTreeSet::new(), cards: vec![card; 2], rows: ROWS,
        modes: DenseModes { prefill: Policy::Int8, decode: Policy::Exact }, programs: BTreeSet::new() };
    let source = DenseSource { snapshot: dir.path(), manifest: &manifest, cfg: &cfg, dense: &dense };
    let cards = [0, 1].map(|id| Device { library: &library, id });
    let arena = |rank: usize, name: &str| DeviceWeightArena::new(cards[rank], WeightArenaLayout::new("test", vec![(name.to_owned(), 24)])?,
        ArenaTag::weights("hy4_flash/target"));

    let first = arena(0, EMBEDDING)?;
    let owner = first.view(EMBEDDING, 24)?;
    cards[0].run(|| library.copy_h2d(owner.buffer, &table))?;
    let loaded = TokenEmbedding::resident_shard(EmbedSource { path: shard, offset: part.byte_offset, vocab: 4, hidden: 3,
        snapshot: Some(dir.path().to_owned()), tensor_name: EMBEDDING.to_owned() }, owner)?;
    let (_, embedding) = source.finish(cards[0], 0, &first, &programs, Some(loaded), None)?;
    let embedding = embedding.expect("the loaded embedding was dropped");
    assert_eq!(read(&library, first.view(EMBEDDING, 24)?.buffer), table);
    assert_eq!(embedding.host_rows(&[3, 0])?, [&table[18..], &table[..6]].concat());
    assert_eq!((embedding.vocab(), embedding.hidden()), (4, 3));

    // Without it the first card has nothing to embed tokens with. The second card has no place for one.
    let error = source.finish(cards[0], 0, &first, &programs, None, None).err().unwrap().to_string();
    assert!(error.contains("card 0: model.embed_tokens.weight was neither loaded as BF16 nor decoded"), "{error}");
    let second = arena(1, "other")?;
    assert!(source.finish(cards[1], 1, &second, &programs, None, None)?.1.is_none());
    Ok(())
}

/// Every view of both cards has one source: staged core, decoded matrix, decoded vocabulary or plain tensors.
#[test]
fn every_view_is_filled_once() -> Result<()> {
    let package = package();
    let programs = fixture::programs(|_| {});
    for gpus in [1, 2] {
        let mut dense = package.resolve(&programs, gpus, "auto")?;
        for (rank, layout) in package.arenas(&dense).iter().enumerate() {
            let source = package.source(&dense);
            let staged: BTreeMap<String, usize> = dense.cards[rank].staging.native.iter().flat_map(|plan| plan.arena_regions()).collect();
            let (mut decoded_views, mut found) = (0, 0);
            for (name, view) in layout.arena.views() {
                if let Some(bytes) = staged.get(name) {
                    assert_eq!(*bytes, view.bytes(), "{name}");
                    found += 1;
                    continue;
                }
                if name.starts_with("rope") || name.contains("inv_freq") || dense.host_rows.contains(name) { continue; }
                let (lands, decoded) = plain_parts(&package.checkpoint, &package.cfg, name, rank, gpus, view.bytes(), Some(&source))?;
                assert_eq!(lands.is_empty(), decoded, "{name}");
                let mut end = 0;
                for (rect, start) in &lands {
                    assert_eq!(*start, end, "{name}");
                    end += rect.bytes();
                }
                decoded_views += usize::from(decoded);
            }
            assert_eq!(found, staged.len());
            // 42 kv_b, and for each of the four Engram layers the value projection and the packed key projections.
            assert_eq!(decoded_views, 42 + 8, "card {rank} of {gpus}");
        }
        // One of the packed projections that is neither decoded nor in the package is an error; a plain one lies
        // between the decoded ones.
        let name = "model.layers.11.engram_layer.key_projs.1.weight";
        for card in &mut dense.cards { card.staging.decoded.retain(|matrix| matrix.source.record_name != name); }
        let bytes = 4 * 3072 * 1536 * 2;
        let error = plain_parts(&package.checkpoint, &package.cfg, KEY_PROJS, 0, gpus, bytes, Some(&package.source(&dense))).unwrap_err();
        assert!(error.to_string().contains(name), "{error}");
        let mut mixed = Checkpoint::open(package.dir.path())?;
        let mut plain = mixed.tensors.iter().find(|tensor| tensor.meta.name.ends_with("engram_layer.norm_key.1.weight")).unwrap().clone();
        (plain.meta.name, plain.meta.shape, plain.meta.byte_length) = (name.to_owned(), vec![3072, 1536], 3072 * 1536 * 2);
        mixed.weight_map.insert(name.to_owned(), plain.shard.clone());
        mixed.tensors.push(plain);
        mixed.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        let (lands, decoded) = plain_parts(&mixed, &package.cfg, KEY_PROJS, 0, gpus, bytes, Some(&package.source(&dense)))?;
        assert_eq!((decoded, lands.len(), lands[0].1, lands[0].0.bytes()), (true, 1, 3072 * 1536 * 2, 3072 * 1536 * 2));
    }
    Ok(())
}

#[test]
fn dense_only_prefill_obeys_activation_blocks() -> Result<()> {
    let programs = fixture::programs(|_| {});
    for (block, expected) in [(128.into(), Policy::Int8), (64.into(), Policy::Exact), (Value::Null, Policy::Exact)] {
        let package = package_with(|_| None, |m| m["meta"]["a8_block_size"] = block.clone());
        assert_eq!(package.resolve(&programs, 1, "auto")?.modes.prefill, expected);
        for mode in ["int8", "core:int8"] {
            match package.resolve(&programs, 1, mode) {
                Ok(dense) => assert_eq!((expected, dense.modes.prefill), (Policy::Int8, Policy::Int8)),
                Err(error) => assert!(expected == Policy::Exact && error.to_string().contains("a8_block_size=128"), "{error:#}"),
            }
        }
    }
    Ok(())
}

#[test]
fn a_package_and_its_resolved_programs_belong_together() -> Result<()> {
    let package = package();
    let programs = fixture::programs(|_| {});
    assert_eq!(package.resolve(&programs, 1, "auto")?.modes.prefill, Policy::Int8);
    assert_eq!(package.resolve(&programs, 1, "core:int8")?.modes.prefill, Policy::Int8);
    assert_eq!(package.resolve(&programs, 1, "exact")?.modes.prefill, Policy::Exact);
    let dense = package.resolve(&programs, 2, "auto")?;
    let of = |checkpoint: &Checkpoint, dense: Option<&DensePrograms>, gpus, rows, decode|
        DenseSource::of(checkpoint, &package.cfg, dense, gpus, rows, decode).map(|source| source.is_some()).map_err(|error| error.to_string());
    assert_eq!(of(&package.checkpoint, Some(&dense), 2, 2048, 64), Ok(true));
    assert!(of(&package.checkpoint, None, 2, 2048, 64).unwrap_err().contains("must be resolved before"));
    for (gpus, rows, decode) in [(1, 2048, 64), (2, 1024, 64), (2, 2048, 128)] {
        assert!(of(&package.checkpoint, Some(&dense), gpus, rows, decode).unwrap_err().contains("were resolved for 2 cards"));
    }
    let mut other = Checkpoint::open(package.dir.path())?;
    other.view = None;
    assert_eq!(of(&other, None, 2, 2048, 64), Ok(false));
    assert!(of(&other, Some(&dense), 2, 2048, 64).unwrap_err().contains("no FITQ 2.0 package"));
    Ok(())
}

/// The engine allocates what was planned: programs that need other scratch are refused.
#[test]
fn loaded_programs_must_need_the_resolved_scratch() -> Result<()> {
    let package = package();
    let manifest = fixture::programs(|_| {});
    let (_native, library) = installed(&manifest);
    let programs = library.programs()?.with_manifest_value(manifest.clone())?;
    let mut dense = package.only(&manifest, 1, "auto", &[Q_B]);
    *dense.cards[0].scratch.as_mut().unwrap().extents.get_mut("a8").unwrap() -= 4;
    let layout = WeightArenaLayout::new("test", dense.cards[0].staging.native[0].arena_regions())?;
    let device = Device { library: &library, id: 0 };
    let arena = DeviceWeightArena::new(device, layout, ArenaTag::weights("hy4_flash/target"))?;
    let error = package.source(&dense).finish(device, 0, &arena, &programs, None, None).err().unwrap();
    assert!(format!("{error:#}").contains("need other scratch than was resolved"), "{error:#}");
    Ok(())
}

/// Every matrix of both cards arrives in one group with the bytes the mounted loader stages for it alone.
fn records_match_mounted(checkpoint: &Checkpoint, source: &DenseSource<'_>, pushed: &[PushedRecords<'_>], library: &NativeLibrary)
    -> Result<usize> {
    let mut matrices = 0;
    for (card, records) in source.dense.cards.iter().zip(pushed) {
        let arena = records.0.as_ref().context("no records")?;
        assert_eq!(arena.layout(), &card.pushed_records()?.context("no matrices")?.0);
        for matrix in &card.staging.decoded {
            let plans = std::slice::from_ref(&matrix.source);
            let mut mounted = HostArenaSink::new(dense_staging_arena_layout("reference", plans)?);
            stage_dense_projections(&checkpoint.snapshot, plans, &mut mounted)?;
            for (name, bytes) in matrix.source.arena_regions() {
                assert!(read(library, arena.view(&name, bytes)?.buffer) == mounted.view_bytes(&name)?, "{name} differs");
            }
            matrices += 1;
        }
    }
    Ok(matrices)
}

/// #1536: a pushed package brings all matrices that the cards decode in one group. Decoding them is what it was: the same
/// programs run once for each matrix, one card and one matrix after the other, and leave the same bytes as from a mounted
/// package. The records are freed with the last one.
#[test]
fn a_pushed_package_decodes_from_one_group() -> Result<()> {
    use crate::shared::{experts::rtx::push::tests::serve_group, placement::fitq2_fixture::mark_namespace};
    let package = package();
    mark_namespace(package.dir.path())?;
    let view = package.checkpoint.view.as_ref().unwrap();
    let manifest = fixture::programs(|_| {});
    for gpus in [1, 2] {
        let (native, library) = installed(&manifest);
        let programs = library.programs()?.with_manifest_value(manifest.clone())?;
        let devices: Vec<_> = (0..gpus).map(|id| Device { library: &library, id: id as i32 }).collect();
        // Every matrix: 42 kv_b, and five projections of each of the four Engram layers.
        let all = package.resolve(&manifest, gpus, "auto")?;
        let (socket, hub) = serve_group(package.dir.path(), gpus as u32, |_, _| Ok(()))?;
        let source = package.source(&all);
        let pushed = source.push_from(view, &devices, Some(socket))?;
        hub.join().unwrap()?;
        assert_eq!(records_match_mounted(&package.checkpoint, &source, &pushed, &library)?, 62 * gpus);
        drop(pushed);

        let some = package.only(&manifest, gpus, "auto", &[KV_B, KEY_PROJ]);
        let source = package.source(&some);
        let (socket, hub) = serve_group(package.dir.path(), gpus as u32, |_, _| Ok(()))?;
        let pushed = source.push_from(view, &devices, Some(socket))?;
        hub.join().unwrap()?;
        let layouts = package.arenas(&some);
        for (rank, records) in pushed.into_iter().enumerate() {
            let kv_b_rows = 14336 / gpus;
            let (kv_b, key) = (transposed_bytes(512, kv_b_rows), transposed_bytes(1536, 3072));
            let pointer = records.0.as_ref().unwrap().allocation().buffer.ptr as usize;
            assert!(native.device_extent(&library, pointer)?.is_some());
            let load = |pushed| -> Result<_> {
                let views = [format!("{KV_B}.weight"), KEY_PROJS.to_owned()].map(|name| {
                    let bytes = layouts[rank].arena.view(&name).unwrap().bytes();
                    (name, bytes)
                });
                let arena = DeviceWeightArena::new(devices[rank], WeightArenaLayout::new("test", views.to_vec())?,
                    ArenaTag::weights("hy4_flash/target"))?;
                let whole = arena.allocation().buffer;
                devices[rank].run(|| library.copy_h2d(whole, &vec![0xA5; whole.bytes]))?;
                native.write_on_launch(&library, index(&manifest, &format!("dense_trellis_k6_trellis_output_n{kv_b_rows}_bf16")), 2, kv_b)?;
                native.write_on_launch(&library, index(&manifest, "dense_trellis_k6_trellis_output_n3072_bf16"), 2, key)?;
                native.record_program_launches(&library)?;
                source.finish(devices[rank], rank, &arena, &programs, None, pushed)?;
                let launches: Vec<_> = native.program_launches(&library)?.into_iter()
                    .map(|launch| (launch.index, launch.scalars[0], launch.device)).collect();
                Ok((read(&library, whole), launches))
            };
            let mounted = load(None)?;
            assert_eq!(mounted.1.len(), 2 * 3);
            let got = load(Some(records))?;
            assert_eq!(got.1, mounted.1, "card {rank} of {gpus}");
            assert!(got.0 == mounted.0, "card {rank} of {gpus}: other decoded bytes");
            assert!(native.device_extent(&library, pointer)?.is_none(), "card {rank} of {gpus} keeps the records");
        }
    }
    Ok(())
}

/// SparkNest stops in the middle of the group, or a card fails when it finishes its records: the load ends with an error
/// for both cards, none keeps the records, and the next try succeeds.
#[test]
fn a_failed_group_leaves_nothing() -> Result<()> {
    use crate::shared::{experts::rtx::push::tests::serve_group, placement::fitq2_fixture::mark_namespace};
    let package = package();
    mark_namespace(package.dir.path())?;
    let view = package.checkpoint.view.as_ref().unwrap();
    let manifest = fixture::programs(|_| {});
    for gpus in [1, 2] {
        let (native, library) = installed(&manifest);
        let devices: Vec<_> = (0..gpus).map(|id| Device { library: &library, id: id as i32 }).collect();
        let dense = package.resolve(&manifest, gpus, "auto")?;
        let source = package.source(&dense);
        let last = gpus as u32 - 1;
        let used = || devices.iter().map(|device| native.device_bytes(&library, device.id)).collect::<Result<Vec<_>>>();
        let before = used()?;
        for fault in ["SparkNest", "card"] {
            let (seen, slots) = std::sync::mpsc::channel();
            let (socket, hub) = serve_group(package.dir.path(), gpus as u32, move |rank, slot| {
                seen.send((rank, slot)).ok();
                ensure!(fault != "SparkNest" || (rank, slot) != (last, 3), "SparkNest stopped");
                Ok(())
            })?;
            if fault == "card" { native.fail_h2d_after(&library, 5)?; }
            let started = std::time::Instant::now();
            let error = source.push_from(view, &devices, Some(socket)).err().with_context(|| format!("{fault}: loaded"))?;
            assert!(started.elapsed().as_secs() < 60, "{fault}: {error:#}");
            // The card fails at its first signs, after SparkNest has delivered everything.
            assert_eq!(hub.join().unwrap().is_err(), fault == "SparkNest", "{fault}: {error:#}");
            native.fail_h2d_after(&library, -1)?;
            let slots: Vec<_> = slots.iter().collect();
            assert!(slots.len() > 1, "{fault}: not in the middle, {slots:?}");
            assert_eq!(used()?, before, "{fault}: {error:#}");
        }
        let (socket, hub) = serve_group(package.dir.path(), gpus as u32, |_, _| Ok(()))?;
        let pushed = source.push_from(view, &devices, Some(socket))?;
        hub.join().unwrap()?;
        assert_eq!(records_match_mounted(&package.checkpoint, &source, &pushed, &library)?, 62 * gpus);
        let records = dense.cards.iter().map(|card| Ok(card.pushed_records()?.unwrap().0.bytes())).collect::<Result<Vec<_>>>()?;
        assert_eq!(used()?, before.iter().zip(&records).map(|(before, records)| before + records).collect::<Vec<_>>());
        drop(pushed);
        assert_eq!(used()?, before);
    }
    Ok(())
}

/// The same bytes for every matrix of a real package, served by a stand-in for SparkNest from the mounted files.
#[test]
#[ignore = "requires a Hy4-flash FITQ 2.0 package in CUTEAFD_TEST_HY4_FITQ2 and its PROGRAMS.json in CUTEAFD_TEST_HY4_PROGRAMS"]
fn a_real_package_arrives_in_one_group() -> Result<()> {
    use crate::shared::experts::rtx::push::tests::serve_group;
    let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_TEST_HY4_FITQ2")?);
    let programs = std::path::PathBuf::from(std::env::var("CUTEAFD_TEST_HY4_PROGRAMS")?);
    let checkpoint = Checkpoint::open(&snapshot)?;
    let view = checkpoint.view.as_ref().context("no view")?;
    let cfg = Hy4FlashConfig::from_hf(&serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?)?;
    for gpus in [1, 2] {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let devices: Vec<_> = (0..gpus).map(|id| Device { library: &library, id: id as i32 }).collect();
        let rows = DenseRows { prefill: 2048, decode: 64 };
        let dense = resolve(&checkpoint, &programs, gpus, rows, "auto".parse().map_err(anyhow::Error::msg)?,
            "exact".parse().map_err(anyhow::Error::msg)?, Default::default())?.context("no package")?;
        let source = DenseSource::of(&checkpoint, &cfg, Some(&dense), gpus, rows.prefill, rows.decode)?.context("no source")?;
        let (socket, hub) = serve_group(&snapshot, gpus as u32, |_, _| Ok(()))?;
        let pushed = source.push_from(view, &devices, Some(socket))?;
        hub.join().unwrap()?;
        println!("{gpus} cards: {} matrices, {:?} bytes a card", records_match_mounted(&checkpoint, &source, &pushed, &library)?,
            dense.cards.iter().map(|card| (card.pushed_records().unwrap().unwrap().0.bytes(), card.pushed_load_bytes().unwrap(), card.load_bytes)).collect::<Vec<_>>());
    }
    Ok(())
}
