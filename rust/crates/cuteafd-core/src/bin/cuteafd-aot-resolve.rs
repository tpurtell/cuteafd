//! Standalone local package resolution for preflight and CPU qualification.
use cuteafd_core::aot_package::PackageRequest;
use std::{env, fs, io, path::Path};

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [l1, group_key, tools, family, role, metadata, runtime, build_args @ ..] = &args[..] else {
        return Err(io::Error::other(
            "usage: cuteafd-aot-resolve L1 CURRENT_GROUP_SHA256 AOT_TOOLS exl3|fp8 coordinator|spark STAGE_A_JSON RUNTIME [package build options...]",
        ));
    };
    let package = PackageRequest {
        group_key,
        family,
        role,
        metadata: &fs::read(metadata)?,
        runtime: Path::new(runtime),
        tools: Path::new(tools),
        build_args,
    }
    .resolve(Path::new(l1))?;
    println!("{}", package.display());
    Ok(())
}
