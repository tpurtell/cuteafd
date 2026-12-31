use cuteafd_core::aot_pin::{pin_launch, with_gc_exclusion, Candidate::*, LaunchPin};
use std::fs::{self, File, TryLockError};
use std::io::{self, Read};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const GROUP: &str = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
const ENTRY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const ROOT: &str = "CUTEAFD_TEST_PIN_ROOT";

fn pin(root: &Path, id: &str) -> io::Result<LaunchPin> {
    pin_launch(root, id, &[GROUP], &[ENTRY], || Ok(()))
}

#[test]
fn overlap_recheck_and_age_floor() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let first = pin(root, "one")?;
    let second = pin_launch(root, "two", &[], &[ENTRY], || {
        with_gc_exclusion(root, |gc| {
            assert!(!gc.may_evict(Group(GROUP), UNIX_EPOCH));
            assert!(!gc.may_evict(Entry(ENTRY), UNIX_EPOCH));
            assert!(gc.may_evict(Group(ENTRY), UNIX_EPOCH));
            assert!(gc.may_evict(Entry(GROUP), UNIX_EPOCH));
            Ok(())
        })
    })?;
    drop(first);
    with_gc_exclusion(root, |gc| {
        assert!(gc.may_evict(Group(GROUP), UNIX_EPOCH));
        assert!(!gc.may_evict(Entry(ENTRY), UNIX_EPOCH));
        let now = SystemTime::now();
        let hour = Duration::from_secs(3600);
        assert!(!gc.may_evict(Group(GROUP), now + hour));
        assert!(!gc.may_evict(Group(GROUP), now - hour * 23));
        assert!(gc.may_evict(Group(GROUP), now - hour * 25));
        Ok(())
    })?;
    drop(second);
    with_gc_exclusion(root, |gc| {
        assert!(gc.may_evict(Entry(ENTRY), UNIX_EPOCH));
        Ok(())
    })
}

#[test]
fn malformed_live_pin_aborts_gc_but_unlocked_partial_is_reusable() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    fs::create_dir(root.join("pins"))?;
    let path = root.join("pins/test.pin");
    fs::write(&path, b"{")?;
    let file = File::open(&path)?;
    file.lock_shared()?;
    assert!(with_gc_exclusion(root, |_| panic!("unreadable live set")).is_err());
    file.unlock()?;
    with_gc_exclusion(root, |_| Ok(()))?;
    assert!(!path.try_exists()?);
    let _guard = pin(root, "test")?;
    with_gc_exclusion(root, |gc| {
        assert!(!gc.may_evict(Entry(ENTRY), UNIX_EPOCH));
        Ok(())
    })
}

#[test]
fn reject_aliases_and_invalid_keys() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    for id in ["", "../escape", "foo/bar"] {
        assert!(pin(root, id).is_err());
    }
    assert!(pin_launch::<io::Error>(root, "test", &["bad"], &[], || panic!()).is_err());
    assert!(!root.join("pins").exists());
    let other = root.join("other");
    fs::write(&other, b"untouched")?;
    fs::create_dir(root.join("pins"))?;
    let leaf = root.join("pins/test.pin");
    std::os::unix::fs::symlink(&other, &leaf)?;
    assert!(pin(root, "test").is_err());
    assert!(with_gc_exclusion(root, |_| panic!()).is_err());
    fs::remove_file(&leaf)?;
    fs::hard_link(&other, &leaf)?;
    assert!(pin(root, "test").is_err());
    assert!(with_gc_exclusion(root, |_| panic!()).is_err());
    assert_eq!(fs::read(other)?, b"untouched");
    Ok(())
}

#[test]
fn pin_process() -> io::Result<()> {
    let Some(root) = std::env::var_os(ROOT) else {
        return Ok(());
    };
    let root = Path::new(&root);
    let _guard = pin(root, "child")?;
    File::create(root.join("ready"))?;
    io::stdin().read_exact(&mut [0])
}

#[test]
fn process_lock_survives_gc_until_sigkill() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let mut child = Command::new(std::env::current_exe()?)
        .args(["--exact", "aot_pin::pin_process"])
        .env(ROOT, root)
        .stdin(Stdio::piped())
        .spawn()?;
    let start = Instant::now();
    while !root.join("ready").try_exists()? {
        assert!(
            child.try_wait()?.is_none(),
            "child exited before publishing"
        );
        if start.elapsed() > Duration::from_secs(10) {
            child.kill()?;
            child.wait()?;
            panic!("pin process timed out");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let file = File::open(root.join("pins/child.pin"))?;
    file.try_lock_shared()?;
    file.unlock()?;
    assert_eq!(
        pin(root, "child").unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    with_gc_exclusion(root, |gc| {
        assert!(!gc.may_evict(Group(GROUP), UNIX_EPOCH));
        assert!(!gc.may_evict(Entry(ENTRY), UNIX_EPOCH));
        Ok(())
    })?;
    child.kill()?;
    assert!(!child.wait()?.success());
    with_gc_exclusion(root, |gc| {
        assert!(gc.may_evict(Group(GROUP), UNIX_EPOCH));
        assert!(gc.may_evict(Entry(ENTRY), UNIX_EPOCH));
        Ok(())
    })?;
    let _reused = pin(root, "child")?;
    Ok(())
}

#[test]
fn gc_wins_then_launch_rechecks_after_removal() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let path = root.join(ENTRY);
    fs::write(&path, b"present")?;
    std::thread::scope(|scope| {
        let mut launch = None;
        with_gc_exclusion(root, |gc| {
            assert!(gc.may_evict(Entry(ENTRY), UNIX_EPOCH));
            let (tx, rx) = std::sync::mpsc::channel();
            let path = &path;
            launch = Some(scope.spawn(move || {
                let dir = File::open(root.join("pins")).unwrap();
                assert!(matches!(dir.try_lock(), Err(TryLockError::WouldBlock)));
                tx.send(()).unwrap();
                pin_launch(root, "late", &[], &[ENTRY], || fs::metadata(path).map(drop))
            }));
            rx.recv_timeout(Duration::from_secs(10)).unwrap();
            fs::remove_file(path)
        })?;
        let result = launch.unwrap().join().unwrap();
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::NotFound);
        let _retry = pin(root, "late")?;
        Ok(())
    })
}
