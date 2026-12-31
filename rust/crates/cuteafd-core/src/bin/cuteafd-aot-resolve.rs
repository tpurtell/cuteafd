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
    use cuteafd_core::aot_package::PackageRequest;
    use std::{env, fs, io, path::Path};
    let args: Vec<_> = env::args().skip(1).collect();
    let [l1, source_key, tools, family, role, metadata, runtime, build_args @ ..] = &args[..]
    else {
        return Err(io::Error::other(
            "usage: cuteafd-aot-resolve L1 CURRENT_SOURCE_TOOLCHAIN_SHA256 AOT_TOOLS exl3|fp8 coordinator|spark STAGE_A_JSON RUNTIME [package build options...]",
        ));
    };
    let package = PackageRequest {
        source_key,
        python: Path::new(&env::var_os("PYTHON").unwrap_or_else(|| "python3".into())),
        family,
        role,
        metadata: &fs::read(metadata)?,
        runtime: Path::new(runtime),
        tools: Path::new(tools),
        build_args,
    }
    .resolve(Path::new(l1))?;
    println!("{}", package.package().display());
    Ok(())
}
