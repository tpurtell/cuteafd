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
    index["files"].as_object_mut().unwrap().remove(driver);
    assert!(parse(&index).is_err());
}
