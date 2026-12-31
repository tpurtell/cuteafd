use cuteafd_core::aot_gc::{
    collect,
    GcMode::{Apply, DryRun},
    DEFAULT_CAP_BYTES,
};
use cuteafd_core::aot_pin::pin_launch;
use cuteafd_core::aot_publish::{resolve_group, GroupValidity};
use std::fs::{self, File};
use std::io;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

fn publish(root: &Path, key: &str, age_hours: u64) -> io::Result<PathBuf> {
    let group = resolve_group(
        root,
        key,
        |stage| {
            fs::create_dir(stage.join("package"))?;
            fs::write(stage.join("package/library.so"), b"complete")
        },
        |_| Ok(GroupValidity::Valid),
    )?;
    let modified = SystemTime::now() - Duration::from_secs(age_hours * 3600);
    for path in [
        group.join("package/library.so"),
        group.join("package"),
        group.clone(),
    ] {
        File::open(path)?.set_modified(modified)?;
    }
    Ok(group)
}

#[test]
fn oldest_first_through_cap_and_preview_does_not_create_pins() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let old = "f".repeat(64);
    let first = publish(root, &old, 72)?;
    let second = publish(root, &"a".repeat(64), 48)?;
    assert_eq!(DEFAULT_CAP_BYTES, 20 << 30);
    let preview = collect(root, 8, DryRun)?;
    assert_eq!(preview.scanned_bytes, 16);
    assert_eq!(preview.selected_bytes, 8);
    assert_eq!(preview.selected_groups, [old]);
    assert!(first.exists() && second.exists() && !root.join("pins").exists());
    let applied = collect(root, 8, Apply)?;
    assert_eq!(applied.selected_groups, preview.selected_groups);
    assert!(!first.exists() && second.exists());
    assert!(collect(root, 8, Apply)?.selected_groups.is_empty());
    Ok(())
}

#[test]
fn protects_live_pins_writers_and_recent_descendants() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let pinned = "b".repeat(64);
    let busy = "c".repeat(64);
    let first = publish(root, &pinned, 48)?;
    let second = publish(root, &busy, 48)?;
    let third = publish(root, &"d".repeat(64), 48)?;
    File::open(third.join("package/library.so"))?.set_modified(SystemTime::now())?;
    let pin = pin_launch(root, "test", &[&pinned], &[], || Ok::<_, io::Error>(()))?;
    let writer = File::open(root.join(format!("locks/group/cc/{busy}.lock")))?;
    writer.lock()?;
    let report = collect(root, 0, Apply)?;
    assert_eq!(report.busy_groups, 1);
    assert_eq!(report.selected_bytes, 0);
    drop(pin);
    writer.unlock()?;
    assert_eq!(collect(root, 0, DryRun)?.selected_bytes, 16);
    assert!(root.join("pins/test.pin").exists());
    assert_eq!(collect(root, 0, Apply)?.selected_bytes, 16);
    assert!(!first.exists() && !second.exists() && third.exists());
    Ok(())
}

#[test]
fn rejects_redirects_aliases_and_missing_writer_lock() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let key = "e".repeat(64);
    let group = publish(root, &key, 48)?;
    let payload = group.join("package/library.so");
    let link = root.join("alias");
    symlink(root, &link)?;
    assert!(collect(&link, 0, Apply).is_err());
    fs::remove_file(&link)?;
    fs::hard_link(&payload, &link)?;
    assert!(collect(root, 0, Apply).is_err());
    fs::remove_file(&link)?;
    symlink(root, group.join("loop"))?;
    assert!(collect(root, 0, Apply).is_err());
    fs::remove_file(group.join("loop"))?;
    fs::remove_file(root.join(format!("locks/group/ee/{key}.lock")))?;
    assert!(collect(root, 0, Apply).is_err());
    assert_eq!(fs::read(payload)?, b"complete");
    Ok(())
}

#[test]
fn fails_closed_on_malformed_live_pin_and_detach_collision() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let key = "a".repeat(64);
    let group = publish(root, &key, 48)?;
    fs::create_dir(root.join("pins"))?;
    let pin = File::create(root.join("pins/broken.pin"))?;
    pin.lock_shared()?;
    assert!(collect(root, 0, Apply).is_err());
    pin.unlock()?;
    let orphan = root.join(format!(".tmp/gc-{key}"));
    fs::write(&orphan, b"preserve")?;
    assert!(collect(root, 0, DryRun).is_err());
    assert!(collect(root, 0, Apply).is_err());
    assert_eq!(fs::read(orphan)?, b"preserve");
    assert!(group.exists());
    Ok(())
}
