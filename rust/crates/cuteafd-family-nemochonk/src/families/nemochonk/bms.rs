//! Target DSA BMS writers and sparse readers from the standalone NemoChonk exporter.
//! Native MTP uses a separate cache and is outside this package.
mod decode;
pub use decode::TargetDecode;

use super::state::DsaPageLayout;
use crate::shared::{
    bms_kernels::{bind_seals, SealOwner, SealPrograms},
    memory::device::Device,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    nemochonk::{
        bms::{bms_writer_names, bms_writer_suffix, BMS_OPEN_POINTERS},
        NemoChonkKvFormat, NemoChonkMqaDescriptor, NemoChonkMqaMode, NemoChonkSelectionMode,
        NemoChonkSparseMqa, DECODE_ROWS, FAMILY, INDEX_TOPK, MQA_HEAD_DIM, MQA_KV_HEADS,
        PAGE_SIZE, PREFILL_ROWS,
    },
    programs::{BoundProgram, Programs},
};

/// Private target package. Serving still refuses integer DSA layouts.
pub struct WriterPackage<'a> {
    pub open: BoundProgram<'a>,
    pub seals: SealPrograms<'a>,
}

impl<'a> WriterPackage<'a> {
    /// Startup failure is terminal. Discard Programs with the mount, since
    /// successfully loaded seal modules may survive a later open-writer failure.
    pub fn bind(device: Device<'a>, programs: &Programs<'a>, pages: &DsaPageLayout) -> Result<Self> {
        ensure!(
            std::ptr::eq(device.library, programs.library()),
            "NemoChonk BMS device library mismatch"
        );
        let layout = pages
            .kv_layout()
            .bms_layout()
            .context("NemoChonk BMS writer requires a BMS layout")?;
        ensure!(
            !layout.rotated(),
            "NemoChonk BMS writer requires unrotated projections"
        );
        let owner = SealOwner::Rows {
            layout,
            kv_heads: MQA_KV_HEADS,
            k_dim: MQA_HEAD_DIM,
            v_dim: MQA_HEAD_DIM,
        };
        ensure!(
            pages.kv_page_bytes() == owner.geometry().page.stride(),
            "NemoChonk BMS owner stride differs from writer"
        );
        let names = bms_writer_names(layout);
        // Check the entire package before the shared binder loads either seal.
        for name in &names {
            let spec = programs.spec(name)?;
            ensure!(
                spec.name == *name
                    && spec.capacity_rows as usize == PREFILL_ROWS
                    && spec.scratch.is_empty()
                    && !spec.geometry["live_rows"].as_bool().unwrap_or(false),
                "{name}: invalid NemoChonk BMS writer spec"
            );
        }
        let open = programs.spec(&names[0])?;
        ensure!(
            open.pointers
                .iter()
                .map(String::as_str)
                .eq(BMS_OPEN_POINTERS.iter().copied())
                && open.scalar_kinds == b"lli"
                && owner.geometry().matches(&open.geometry, "open_pack"),
            "{}: invalid NemoChonk BMS open writer ABI",
            open.name
        );
        let seals = bind_seals(device, programs, FAMILY, &bms_writer_suffix(layout), owner)?;
        let open = device.run(|| programs.bound(&names[0], BMS_OPEN_POINTERS))?;
        Ok(Self { open, seals })
    }
}

/// DSA owns whole blocks even under TP2. Target attention always reads the
/// full head count, unlike projection kernels and the optional draft stage.
pub fn bind_target_reader<'a>(
    device: Device<'a>,
    programs: &'a Programs<'a>,
    pages: &DsaPageLayout,
    mode: NemoChonkMqaMode,
    live: bool,
) -> Result<NemoChonkSparseMqa<'a>> {
    use cuteafd_core::GqaRowServingLayout;
    ensure!(
        std::ptr::eq(device.library, programs.library()),
        "NemoChonk BMS reader device library mismatch"
    );
    let format = match pages.kv_layout() {
        GqaRowServingLayout::I4m => NemoChonkKvFormat::I4m,
        GqaRowServingLayout::I8I4m => NemoChonkKvFormat::I8I4m,
        other => anyhow::bail!("unsupported NemoChonk BMS reader layout {other:?}"),
    };
    ensure!(
        pages.kv_page_bytes() == format.page_bytes(PAGE_SIZE)?,
        "NemoChonk BMS reader page stride differs from target"
    );
    let desc = NemoChonkMqaDescriptor::new(pages.target_q_heads, format, PAGE_SIZE, INDEX_TOPK)?;
    let rows = match mode {
        NemoChonkMqaMode::Decode => DECODE_ROWS,
        NemoChonkMqaMode::Prefill => PREFILL_ROWS,
    };
    device.run(|| Ok(NemoChonkSparseMqa::bind(
        programs, desc, mode, NemoChonkSelectionMode::Sparse, rows, live,
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::GqaRowServingLayout::{I4m, I8I4m};

    #[cfg(target_os = "linux")]
    #[test]
    fn bms_writer_package_checks_manifest_and_native_scalars() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use serde_json::{json, Value};

        let cfg = crate::families::nemochonk::options::tests::nano_config();
        // --bms-writers-only, SM120/SM121 program records excluding entry and object_sha256.
        let entries: Vec<Value> = serde_json::from_str(include_str!("bms/writers.json"))?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let attach = |entries: &[Value]| {
            library
                .programs()?
                .with_manifest_value(json!({"programs": entries}))
        };
        for format in [I4m, I8I4m] {
            let pages = DsaPageLayout::new(&cfg, 1, 2, format, 3)?;
            fixture.register_programs(&library, &entries)?;
            let names = bms_writer_names(format.bms_layout().unwrap());
            let programs = attach(&entries)?;
            fixture.record_program_loads(&library)?;
            let plain = DsaPageLayout::new(&cfg, 1, 2, cuteafd_core::GqaRowServingLayout::I8, 3)?;
            assert!(WriterPackage::bind(device, &programs, &plain).is_err());
            let package = WriterPackage::bind(device, &programs, &pages)?;
            assert_eq!(package.open.spec().name, names[0]);
            assert_eq!(package.seals.staging.spec().name, names[1]);
            assert_eq!(package.seals.from_rows.spec().name, names[2]);
            assert_eq!(
                fixture.loaded_programs(&library, &entries)?,
                names.iter().cloned().collect()
            );

            let plain_stride = package.seals.owner.geometry().page.record * cuteafd_core::KV_BMS_SEAL_ROWS;
            let reject = |native: &[Value], manifest: &[Value], name: &str, reason: &str| -> Result<()> {
                fixture.register_programs(&library, native)?;
                let programs = attach(manifest)?;
                fixture.record_program_loads(&library)?;
                assert!(
                    WriterPackage::bind(device, &programs, &pages).is_err(),
                    "{name} {reason}"
                );
                assert!(fixture.loaded_programs(&library, native)?.is_empty());
                Ok(())
            };
            for name in &names {
                let index = entries.iter().position(|e| e["name"] == *name).unwrap();
                let mut missing = entries.clone();
                missing.remove(index);
                reject(&missing, &missing, name, "missing export")?;
                // Scalar kinds on ProgramSpec come from the native table, independently
                // of the manifest's typed operands.
                let mut native = entries.clone();
                native[index]["scalars"][0]["type"] = json!("int32");
                reject(&native, &entries, name, "native scalar")?;
                for (path, value) in [
                    ("/geometry/page_stride_bytes", json!(plain_stride)),
                    ("/geometry/staging_channels", json!(0)),
                    ("/pointers/0/shape", json!("[rows,0]")),
                    ("/scalars/0/name", json!("rows")),
                    ("/capacity_rows", json!(PREFILL_ROWS - 1)),
                ] {
                    let mut bad = entries.clone();
                    *bad[index].pointer_mut(path).unwrap() = value;
                    reject(&entries, &bad, name, path)?;
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires NEMOCHONK_BMS_MANIFEST from --all --bms-only"]
    fn bms_target_sparse_readers_match_compiled_pages() -> Result<()> {
        use crate::families::nemochonk::options::tests::{flash_config, nano_config};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use super::super::{state::GdpStateLayout, workspace::Workspace};
        use crate::shared::memory::device::Stream;
        use cuteafd_loader_nemochonk::families::nemochonk::{
            cache::GdpLayout, config::BlockMixer, workspace::{Phase, RankStep},
        };
        use NemoChonkMqaMode::{Decode, Prefill};
        use serde_json::{json, Value};

        let path = std::env::var("NEMOCHONK_BMS_MANIFEST")?;
        let manifest: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let entries = manifest["programs"].as_array().context("missing program list")?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        fixture.register_programs(&library, entries)?;
        let attach = |records: &[Value]| {
            library.programs()?.with_manifest_value(json!({"programs": records}))
        };
        let programs = attach(entries)?;
        fixture.configure_device_flags(&library, 0)?;
        let stream = Stream::new(device)?;
        let mut check_failed_dispatch = true;
        for cfg in [nano_config(), flash_config()] {
            let gdp = GdpStateLayout::new(&cfg, 2, 2, 1, DECODE_ROWS, true)?;
            let step = RankStep {
                cfg: &cfg, gdp: GdpLayout::new(&cfg, 2)?, ranks: 2, has_dsa: true,
                context: 192, drafter: false,
            };
            let ws = Workspace::allocate(device, 1, "decode", &step, Phase::Decode, DECODE_ROWS)?;
            for format in [I4m, I8I4m] {
                let pages = DsaPageLayout::new(&cfg, 1, 2, format, 3)?;
                let writers = WriterPackage::bind(device, &programs, &pages)?;
                for (mode, live) in [(Decode, false), (Decode, true), (Prefill, false)] {
                    let reader = bind_target_reader(device, &programs, &pages, mode, live)?;
                    assert_eq!(reader.layout.num_q_heads, cfg.n_heads);
                    assert_eq!(reader.layout.kv_format.bms(), format.bms_layout());
                    assert_eq!(reader.layout.page_bytes, writers.seals.owner.geometry().page.stride());
                }
                assert!(bind_target_reader(device, &programs, &pages, Prefill, true).is_err());

                let bank = pages.allocate(1, device, &gdp)?;
                let decode = TargetDecode::bind(&bank, &stream, &cfg, &programs)?;
                let open = bank.open.as_ref().unwrap();
                let (ord, block) = pages.owned_kv_blocks().enumerate().last().unwrap();
                let BlockMixer::Dsa { indexer_source_block, .. } = cfg.blocks[block].mixer
                    else { unreachable!() };
                if check_failed_dispatch {
                    // Permit only the writer, with one actual store to its KV pool.
                    // The fixture rejects the reader until launches are enabled.
                    let writer = entries.iter().position(|e| e["name"] == writers.open.spec().name)
                        .context("missing open writer")?;
                    fixture.fill_on_launch(&library, writer, 2, 1)?;
                    fixture.record_program_launches(&library)?;
                    let damaged = pages.allocate(1, device, &gdp)?;
                    let failed = TargetDecode::bind(&damaged, &stream, &cfg, &programs)?;
                    ws.set_last_indexer_block(indexer_source_block);
                    // SAFETY: only the writer stores one float into an owned fixture
                    // allocation. All buffers remain live through both drains.
                    unsafe {
                        assert!(failed.launch(&ws, block, 2, 3).is_err());
                        stream.drain()?;
                        assert!(damaged.open.as_ref().unwrap().failed.get());
                        fixture.accept_program_launches(&library)?;
                        assert!(failed.launch(&ws, block, 2, 3).is_err());
                        stream.drain()?;
                    }
                    let calls = fixture.program_launches(&library)?;
                    assert_eq!(calls.len(), 1);
                    assert_eq!(calls[0].index as usize, writer);
                    assert!(TargetDecode::bind(&damaged, &stream, &cfg, &programs).is_err());
                    check_failed_dispatch = false;
                }
                let tail = bank.page_copy_views(2, 1)?;
                let base = tail[ord * 2].ptr as usize - 2 * pages.kv_page_bytes();
                fixture.record_program_launches(&library)?;
                ws.reset_step_state();
                // SAFETY: the recording fixture only retains launch arguments.
                // Bank, workspace and stream remain live through drain.
                unsafe {
                    assert!(decode.launch(&ws, block, 2, 3).is_err());
                    ws.set_last_indexer_block(indexer_source_block);
                    decode.launch(&ws, block, 2, 3)?;
                }
                stream.drain()?;
                let calls = fixture.program_launches(&library)?;
                assert_eq!(calls.len(), 2);
                assert_eq!(entries[calls[0].index as usize]["name"], writers.open.spec().name);
                assert_eq!(calls[0].ptrs[2], base);
                assert_eq!(calls[0].ptrs[3], open.slot(0)?.ptr as usize + ord * open.layout.layer_bytes()?);
                assert_eq!(calls[0].ptrs[4], ws.plane("dsa.slots")?.ptr as usize);
                assert_eq!(calls[0].ptrs[5], ws.plane("gdp.slots")?.ptr as usize);
                assert_eq!(calls[0].scalars, [(open.layout.slot_bytes()? / 2) as u64, 3, 2]);
                assert_eq!(calls[1].ptrs[1], base);
                assert_eq!(calls[1].scalars[..4], [2, 3, 2, 3]);
            }
        }
        let pages = DsaPageLayout::new(&nano_config(), 0, 1, I4m, 3)?;
        let index = entries.iter().position(|e| e["name"] == "nemochonk_sparse_mqa_i4m_decode_h16_m64")
            .context("missing Nano i4m decode")?;
        for (path, value) in [
            ("/geometry/page_bytes", json!(288 * PAGE_SIZE)),
            ("/pointers/1/shape", json!("[num_cache_pages,64,288]")),
            ("/scalars/1/type", json!("int32")),
        ] {
            let mut bad = entries.clone();
            *bad[index].pointer_mut(path).unwrap() = value;
            let invalid = attach(&bad)?;
            fixture.record_program_loads(&library)?;
            assert!(bind_target_reader(device, &invalid, &pages, Decode, false).is_err(), "{path}");
            assert!(fixture.loaded_programs(&library, entries)?.is_empty());
        }
        Ok(())
    }
}
