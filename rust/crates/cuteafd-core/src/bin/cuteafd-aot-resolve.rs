//! Standalone local package resolution for preflight and CPU qualification.
#[cfg(not(target_os = "linux"))]
fn main() -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "local AOT resolution requires Linux",
    ))
}

#[cfg(target_os = "linux")]
fn main() -> std::io::Result<()> {
    use cuteafd_core::aot_package::{DenseObjectRequest, PackageRequest};
    use std::{env, fs, io, path::Path};
    let args: Vec<_> = env::args().skip(1).collect();
    let [l1, source_key, tools, family, role, metadata, input, build_args @ ..] = &args[..] else {
        return Err(io::Error::other(
            "usage: cuteafd-aot-resolve L1 CURRENT_SOURCE_TOOLCHAIN_SHA256 AOT_TOOLS exl3|fp8 coordinator|spark STAGE_A_JSON RUNTIME [package build options...]\n       cuteafd-aot-resolve L1 CURRENT_SOURCE_TOOLCHAIN_SHA256 AOT_TOOLS dense coordinator STAGE_A_JSON PROGRAM [worklist options...]",
        ));
    };
    let python = env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    if family == "dense" {
        if role != "coordinator" {
            return Err(io::Error::other("dense requires coordinator"));
        }
        let object = DenseObjectRequest {
            source_key,
            python: Path::new(&python),
            tools: Path::new(tools),
            metadata: &fs::read(metadata)?,
            program: input,
            build_args,
        }
        .resolve(Path::new(l1))?;
        println!("{}", object.directory().display());
        return Ok(());
    }
    let package = PackageRequest {
        source_key,
        python: Path::new(&python),
        family,
        role,
        metadata: &fs::read(metadata)?,
        runtime: Path::new(input),
        tools: Path::new(tools),
        build_args,
    }
    .resolve(Path::new(l1))?;
    println!("{}", package.package().display());
    Ok(())
}
