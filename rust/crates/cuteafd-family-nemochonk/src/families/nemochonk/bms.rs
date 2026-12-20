//! Target DSA BMS writer package from the standalone NemoChonk exporter.
//! The sparse reader and native MTP remain outside this package.
use super::state::DsaPageLayout;
use crate::shared::{
    bms_kernels::{bind_seals, SealOwner, SealPrograms},
    memory::device::Device,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    nemochonk::{
        bms::{bms_writer_names, bms_writer_suffix, BMS_OPEN_POINTERS},
        FAMILY, MQA_HEAD_DIM, MQA_KV_HEADS, PREFILL_ROWS,
    },
    programs::{BoundProgram, Programs},
};

/// Offline package binding only. Serving still refuses integer DSA layouts.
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
}
