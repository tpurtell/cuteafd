//! Inspect Qwen4-35B-A3B-FP8 without loading tensor payloads or opening any device.
use anyhow::{ensure, Context, Result};
use cuteafd_loader::families::qwen4::moe_fp8::Qwen4MoeFp8;
use cuteafd_loader::placement::families::qwen4::moe_experts::{
    programs::{OfflinePrograms, SlotWorkspace},
    ExpertHome, PACKAGE,
};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: qwen4_moe_headers SNAPSHOT [SPARK_WORLD SPARK_RANK [NATIVE_INDEX OBJECT_ROOT STATIC_CAPACITY]]";
    let path = args.next().context(usage)?;
    let inventory = Qwen4MoeFp8::inspect(path.as_ref())?;
    println!("{inventory:#?}");
    if let Some(world) = args.next() {
        let world = world.to_str().context(usage)?.parse()?;
        let rank = args.next().context(usage)?;
        let rank = rank.to_str().context(usage)?.parse()?;
        let arenas = inventory.expert_arenas(ExpertHome::Spark { world, rank }, 0..inventory.geometry.layers, true)?;
        if let Some(index) = args.next() {
            let root = args.next().context(usage)?;
            let capacity = args.next().context(usage)?;
            let capacity = capacity.to_str().context(usage)?.parse()?;
            let programs = OfflinePrograms::open(index.as_ref(), root.as_ref())?;
            let slot = SlotWorkspace::for_arenas(&programs, &arenas, 121, capacity)?;
            println!(
                "SM121 static_capacity={capacity} scratch_bytes={} output_bytes={}",
                slot.scratch_bytes, slot.output_bytes
            );
        }
        ensure!(args.next().is_none(), "{usage}");
        for arena in arenas {
            println!("{} arena={} bytes={}", PACKAGE, arena.layout.id(), arena.layout.bytes());
            for layer in arena.layers {
                println!(
                    "layer={} program={} units={} map={}",
                    layer.map().layer,
                    layer.program(),
                    layer.map().resident_units(),
                    layer.map().fingerprint()
                );
            }
        }
    }
    Ok(())
}
