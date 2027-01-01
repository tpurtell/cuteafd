//! Isolated integration test: what a process started from is kept once per process.
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use cuteafd_loader_placement::placement::saved_use::{started_from, SavedUseDir, StartOrder};
use std::collections::BTreeMap;

#[test]
fn the_process_says_which_file_it_started_from() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let (snapshot, usage) = (root.path().join("models--org--model/snapshots/abc"), root.path().join("usage"));
    std::fs::create_dir_all(&snapshot)?;
    std::fs::create_dir_all(&usage)?;
    std::fs::write(snapshot.join("config.json"), r#"{"model_type":"test"}"#)?;
    std::fs::write(snapshot.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":12},"weight_map":{}}"#)?;
    let view = CheckpointView::select(&snapshot, CoreView::Original)?;
    let start = |ranking: Option<&BTreeMap<usize, Vec<usize>>>| {
        StartOrder::new(ranking, Some(&SavedUseDir::new(&usage)), &view, &[3], 2);
        serde_json::to_string(&started_from()).unwrap()
    };
    assert_eq!(start(None), r#"{"from":"none"}"#);
    let file = |bytes: u64| format!(r#"{{"version":1,"unit":"waves","package":{{"name":"org/model","bytes":{bytes},"layers":1,"experts":2}},"saved_at":77,"layers":[{{"layer":3,"seen":9.0,"uses":[1.0,8.0]}}]}}"#);
    std::fs::write(usage.join("expert-use-org--model.json"), file(12))?;
    assert_eq!(start(None), r#"{"from":"saved_use","saved_at":77}"#);
    assert_eq!(start(Some(&BTreeMap::from([(3, vec![0, 1])]))), r#"{"from":"ranking"}"#);
    // Another build of the package: left out, and said so.
    std::fs::write(usage.join("expert-use-org--model.json"), file(13))?;
    assert_eq!(start(None), r#"{"from":"none"}"#);
    Ok(())
}
