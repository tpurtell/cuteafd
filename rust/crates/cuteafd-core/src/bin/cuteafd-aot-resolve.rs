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
    use cuteafd_core::aot_package::{
        DenseObjectRequest, InstalledDense, InstalledExperts, PackageRequest,
    };
    use std::{env, fs, io, path::Path};
    let args: Vec<_> = env::args().skip(1).collect();
    let [l1, source_key, tools, family, role, metadata, input, build_args @ ..] = &args[..] else {
        return Err(io::Error::other(
            "usage: cuteafd-aot-resolve L1 CURRENT_SOURCE_TOOLCHAIN_SHA256 AOT_TOOLS exl3|fp8 coordinator|spark STAGE_A_JSON RUNTIME [package build options...]\n       cuteafd-aot-resolve L1 installed IMAGE_ROOT exl3|fp8 coordinator|spark STAGE_A_JSON installed [package options...]\n       cuteafd-aot-resolve L1 CURRENT_SOURCE_TOOLCHAIN_SHA256 AOT_TOOLS dense coordinator STAGE_A_JSON PROGRAM [worklist options...]\n       cuteafd-aot-resolve L1 installed IMAGE_ROOT dense coordinator STAGE_A_JSON PROGRAM [worklist options...]\n       cuteafd-aot-resolve L1 installed IMAGE_ROOT dense-link coordinator STAGE_A_JSON UNIQUE_PIN_ID PROGRAM... [-- worklist options...]",
        ));
    };
    let python = env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    if matches!(family.as_str(), "exl3" | "fp8") && source_key == "installed" {
        let installed = InstalledExperts::load(Path::new(tools), family)?;
        if role != installed.role() || input != "installed" {
            return Err(io::Error::other(
                "expected installed expert role and runtime",
            ));
        }
        let package = installed.resolve(
            Path::new(l1),
            Path::new(&python),
            &fs::read(metadata)?,
            build_args,
        )?;
        println!("{}", package.package().display());
        return Ok(());
    }
    if family == "dense-link" {
        if role != "coordinator" || source_key != "installed" {
            return Err(io::Error::other(
                "dense-link requires installed coordinator",
            ));
        }
        let image = Path::new(tools);
        let metadata = fs::read(metadata)?;
        let installed = InstalledDense::load(image)?;
        let (programs, options) = match build_args.iter().position(|arg| arg == "--") {
            Some(i) => (&build_args[..i], &build_args[i + 1..]),
            None => (build_args, &[][..]),
        };
        let (group, pinned) = installed.resolve_group(
            Path::new(l1),
            Path::new(&python),
            &metadata,
            programs,
            options,
            input,
        )?;
        // Diagnostic receipt only. A successor must acquire its own pin.
        println!(
            "{}",
            serde_json::json!({
                "stage_a_sha256": group.stage_a_sha256(), "group_key": group.group_key(),
                "package_at_validation": pinned.package(),
            })
        );
        return Ok(());
    }
    if family == "dense" {
        if role != "coordinator" {
            return Err(io::Error::other("dense requires coordinator"));
        }
        let metadata = fs::read(metadata)?;
        let object = if source_key == "installed" {
            InstalledDense::load(Path::new(tools))?.resolve(
                Path::new(l1),
                Path::new(&python),
                &metadata,
                input,
                build_args,
            )?
        } else {
            DenseObjectRequest {
                source_key,
                python: Path::new(&python),
                tools: Path::new(tools),
                metadata: &metadata,
                program: input,
                build_args,
            }
            .resolve(Path::new(l1))?
        };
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
