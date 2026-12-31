use cuteafd_core::aot_lock::{resolve_miss, CompileKind};
use std::fs::{self, File, TryLockError};
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const KEY: &str = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
const ROOT: &str = "CUTEAFD_TEST_AOT_LOCK_ROOT";

fn lockfile(root: &Path) -> File {
    File::open(root.join(format!("locks/identity/ab/{KEY}.lock"))).unwrap()
}

#[test]
fn compile_process() -> io::Result<()> {
    let Some(root) = std::env::var_os(ROOT) else {
        return Ok(());
    };
    let root = Path::new(&root);
    let entry = root.join("published");
    let winner = std::env::var_os("CUTEAFD_TEST_AOT_WINNER").is_some();
    assert!(!entry.try_exists()?);
    let _log = if winner {
        None
    } else {
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(File::create(root.join("wait.log"))?)
            .finish();
        Some(cuteafd_core::test_tracing::set_default(subscriber))
    };
    resolve_miss::<_, io::Error>(
        root,
        CompileKind::Identity,
        KEY,
        || {
            assert!(matches!(
                lockfile(root).try_lock(),
                Err(TryLockError::WouldBlock)
            ));
            if !winner {
                File::create(root.join("second_check"))?;
            }
            match fs::read(&entry) {
                Ok(bytes) => {
                    assert_eq!(bytes, b"complete");
                    Ok(Some(()))
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e),
            }
        },
        || {
            let stage = root.join(if winner { "first.tmp" } else { "second.tmp" });
            fs::write(&stage, b"partial")?;
            if winner {
                File::create(root.join("staged"))?;
                io::stdin().read_exact(&mut [0])?;
            }
            fs::write(&stage, b"complete")?;
            fs::rename(stage, entry.as_path())?;
            File::create(root.join(if winner { "first_done" } else { "second_done" }))?;
            Ok(())
        },
    )
}

fn spawn(root: &Path, winner: bool) -> Child {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "aot_lock::compile_process", "--nocapture"])
        .env(ROOT, root)
        .env_remove("CUTEAFD_TEST_AOT_WINNER")
        .stdin(Stdio::piped());
    if winner {
        cmd.env("CUTEAFD_TEST_AOT_WINNER", "1");
    }
    cmd.spawn().unwrap()
}

fn wait_until(child: &mut Child, mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success() && ready(), "child exited early: {status}");
            break;
        }
        if start.elapsed() > Duration::from_secs(10) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child timed out");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn contention(kill: bool) {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let mut first = spawn(root, true);
    wait_until(&mut first, || root.join("staged").exists());
    let mut second = spawn(root, false);
    // The waiter emits this only after failing to acquire the same lock
    // for two seconds and reading the holder PID, just before blocking.
    let expected = format!(
        "waiting on peer compile lock for {KEY} (pid={})",
        first.id()
    );
    wait_until(&mut second, || {
        fs::read_to_string(root.join("wait.log")).is_ok_and(|log| log.contains(&expected))
    });
    assert!(!root.join("second_check").exists());
    if kill {
        first.kill().unwrap();
    } else {
        first.stdin.take().unwrap().write_all(&[1]).unwrap();
    }
    assert_eq!(first.wait().unwrap().success(), !kill);
    wait_until(&mut second, || root.join("second_check").exists());
    assert!(second.wait().unwrap().success());
    assert_eq!(fs::read(root.join("published")).unwrap(), b"complete");
    assert_eq!(root.join("first_done").exists(), !kill);
    assert_eq!(root.join("second_done").exists(), kill);
    if kill {
        assert_eq!(fs::read(root.join("first.tmp")).unwrap(), b"partial");
    }
}

#[test]
fn concurrent_miss_compiles_once() {
    contention(false);
}

#[test]
fn killed_winner_leaves_private_stage_and_releases_lock() {
    contention(true);
}

#[test]
fn recheck_error_releases_lock_without_compiling() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let result = resolve_miss::<(), io::Error>(
        root,
        CompileKind::Identity,
        KEY,
        || Err(io::Error::other("validation failed")),
        || panic!("unexpected compile"),
    );
    assert_eq!(result.unwrap_err().to_string(), "validation failed");
    let lock = lockfile(root);
    lock.try_lock().unwrap();
    resolve_miss::<_, io::Error>(
        root,
        CompileKind::Group,
        KEY,
        || Ok(Some(())),
        || panic!("unexpected compile"),
    )
    .unwrap();
}

#[test]
fn invalid_keys_and_redirected_locks_fail_closed() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let attempt = |key: &str| {
        resolve_miss::<(), io::Error>(
            root,
            CompileKind::Identity,
            key,
            || panic!("unexpected recheck"),
            || panic!("unexpected compile"),
        )
        .unwrap_err()
    };
    for key in ["..", &KEY[..63], &KEY.to_uppercase(), &format!("{KEY}0")] {
        assert_eq!(attempt(key).kind(), io::ErrorKind::InvalidInput);
    }
    assert!(!root.join("locks").exists());
    std::os::unix::fs::symlink(root, root.join("locks")).unwrap();
    attempt(KEY);
    assert!(!root.join("identity").exists());
    fs::remove_file(root.join("locks")).unwrap();

    let dir = root.join("locks/identity/ab");
    fs::create_dir_all(&dir).unwrap();
    let leaf = dir.join(format!("{KEY}.lock"));
    let other = root.join("other");
    fs::write(&other, b"untouched").unwrap();
    std::os::unix::fs::symlink(&other, &leaf).unwrap();
    attempt(KEY);
    fs::remove_file(&leaf).unwrap();
    fs::hard_link(&other, &leaf).unwrap();
    assert!(attempt(KEY)
        .to_string()
        .contains(&leaf.display().to_string()));
    assert_eq!(fs::read(other).unwrap(), b"untouched");
}

#[test]
fn procfs_is_rejected_before_lock_creation() {
    let error = resolve_miss::<(), io::Error>(
        Path::new("/proc"),
        CompileKind::Identity,
        KEY,
        || panic!("unexpected recheck"),
        || panic!("unexpected compile"),
    )
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::Unsupported);
}

#[test]
fn hit_leaves_diagnostic_pid_untouched() -> io::Result<()> {
    let temp = tempfile::tempdir()?;
    let dir = temp.path().join("locks/identity/ab");
    fs::create_dir_all(&dir)?;
    let leaf = dir.join(format!("{KEY}.lock"));
    fs::write(&leaf, b"\xff")?;
    resolve_miss::<_, io::Error>(
        temp.path(),
        CompileKind::Identity,
        KEY,
        || Ok(Some(())),
        || panic!("unexpected compile"),
    )?;
    assert_eq!(fs::read(leaf)?, b"\xff");
    Ok(())
}
