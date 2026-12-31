use cuteafd_core::aot_sources::{Miss, SourceHashes};
use serde_json::{json, Value};
use std::process::Command;

#[test]
fn replay_exporter_checks() {
    // Use the same interpreter for both sides of the Python contract. ast.dump
    // changes across versions, including for ordinary top-level bindings.
    let output = Command::new("python3")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."))
        .env_remove("CUTEAFD_SPARKINFER_SOURCE_DIR")
        .env_remove("CUTEAFD_EXPORT_CACHE_OUTPUTS")
        .args(["-IB", "-c", include_str!("aot_sources.py")])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let [mut index, checks, updated]: [Value; 3] = serde_json::from_slice(&output.stdout).unwrap();
    let parse = |value: &Value| SourceHashes::parse(&serde_json::to_vec(value).unwrap());
    let sources = parse(&index).unwrap();
    sources.validate(&checks).unwrap();

    for (path, kind) in index["stat_only"].as_object().unwrap() {
        sources
            .validate(&json!({(format!("stat|{path}")): kind}))
            .unwrap();
        for key in [
            format!("file|{path}"),
            format!("list|{path}"),
            format!("dist|{path}"),
            format!("import|{path}|missing"),
            format!("stat|{path}/missing"),
        ] {
            assert_eq!(
                sources.validate(&json!({(key.clone()): null})),
                Err(Miss::Unsupported(key))
            );
        }
    }
    for key in checks.as_object().unwrap().keys() {
        assert_eq!(
            sources.validate(&json!({(key): 42})),
            Err(Miss::Changed(key.clone()))
        );
    }
    for key in [
        "unknown|src:python",
        "env",
        "env|",
        "file-user-magic|extra",
        "file|src:third_party/sparkinfer.lock.json",
        "file|build:generated.o",
        "stat|src:python/../native",
        "file|src:python/a.pyc",
        "import|src:python",
        "pydef|src:python/tools/aot/check_native_rdma_build.py|missing",
    ] {
        assert_eq!(
            sources.validate(&json!({(key): null})),
            Err(Miss::Unsupported(key.into()))
        );
    }
    assert_eq!(sources.validate(&json!({})), Err(Miss::InvalidChecks));
    assert_eq!(sources.validate(&Value::Null), Err(Miss::InvalidChecks));

    // Unrelated exporter edits must preserve the binding-level hit.
    let next = parse(&updated).unwrap();
    next.validate(&checks).unwrap();
    let driver = "src:python/tools/aot/check_native_rdma_build.py";
    assert_eq!(
        next.validate(&json!({(format!("file|{driver}")): index["files"][driver]})),
        Err(Miss::Changed(format!("file|{driver}")))
    );
    let mut incomplete = index.clone();
    incomplete["files"]
        .as_object_mut()
        .unwrap()
        .remove("src:scripts/build/mxfp4-layouts.json");
    assert!(parse(&incomplete).is_err());
    let mut forged = index.clone();
    forged["stat_only"]["src:native"] = json!("dir");
    let native = parse(&forged).unwrap();
    native.validate(&json!({"stat|src:native": "dir"})).unwrap();
    assert_eq!(
        native.validate(&checks),
        Err(Miss::Changed("stat|src:native".into()))
    );
    forged["stat_only"]["src:native"] = json!("file");
    assert!(parse(&forged).is_err());
    forged["stat_only"]["src:native"] = json!("absent");
    forged["stat_only"]["src:third_party/sparkinfer.lock.json"] = json!("absent");
    assert!(parse(&forged).is_err());
    forged["stat_only"]["src:third_party/sparkinfer.lock.json"] = json!("file");
    forged["stat_only"]["src:other"] = json!("dir");
    assert!(parse(&forged).is_err());
    index["files"].as_object_mut().unwrap().remove(driver);
    assert!(parse(&index).is_err());
}
