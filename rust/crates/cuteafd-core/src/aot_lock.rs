//! Same-host single-flight for the L1 kernel cache. Keep lockfiles permanently:
//! unlinking a file with waiters would let a new opener lock a different inode.

use rustix::fs::{fstatfs, mkdirat, openat, Mode, OFlags, CWD};
use std::fs::{File, TryLockError};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompileKind {
    Identity,
    Group,
}

impl CompileKind {
    pub(crate) fn lock_dir(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Group => "group",
        }
    }

    pub(crate) fn namespace(self) -> &'static str {
        match self {
            Self::Identity => "entries",
            Self::Group => "groups",
        }
    }
}

/// Resolve a preliminary miss in an existing, architecture-specific local L1.
/// Supply the lowercase SHA-256 identity or group key. The mandatory recheck
/// must validate the current source checks and return None only for a miss.
/// The winner must stage privately, verify and atomically publish before
/// returning. Never recursively acquire the same key from either callback.
pub fn resolve_miss<T, E: From<io::Error>>(
    l1: &Path,
    kind: CompileKind,
    key: &str,
    recheck: impl FnOnce() -> Result<Option<T>, E>,
    compile_and_publish: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    let lock = open_lock(l1, kind, key)?;
    acquire(&lock, key, Duration::from_secs(2))?;
    let lock = Locked(lock);
    match recheck()? {
        Some(hit) => Ok(hit),
        None => {
            if let Err(error) = record_pid(&lock.0) {
                tracing::debug!(%key, %error, "could not record AOT lock holder");
            }
            compile_and_publish()
        }
    }
}

fn fs_magic(file: &File) -> io::Result<u64> {
    u64::try_from(fstatfs(file)?.f_type)
        .map_err(|_| io::Error::new(io::ErrorKind::Unsupported, "invalid filesystem magic"))
}

// Linux XFS_SUPER_MAGIC, independent of target libc bindings.
const XFS: u64 = 0x5846_5342;
const OVERLAY: u64 = libc::OVERLAYFS_SUPER_MAGIC as u64;

fn is_local_fs_magic(magic: u64) -> bool {
    // Fail closed on unknown filesystems, including SparkNest/FUSE and NFS.
    [
        libc::EXT4_SUPER_MAGIC as u64,
        libc::BTRFS_SUPER_MAGIC as u64,
        XFS,
        libc::F2FS_SUPER_MAGIC as u64,
        libc::TMPFS_MAGIC as u64,
        OVERLAY,
    ]
    .contains(&magic)
}

pub(crate) fn validate_key(key: &str) -> io::Result<()> {
    if key.len() != 64 || !key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid AOT SHA-256 key",
        ));
    }
    Ok(())
}

fn open_lock(l1: &Path, kind: CompileKind, key: &str) -> io::Result<File> {
    validate_key(key)?;
    let kind = kind.lock_dir();
    let dir = local_directory(l1, &["locks", kind, &key[..2]])?;
    let name = format!("{key}.lock");
    private_file(&dir, &name, true).map_err(|e| {
        let path = l1.join("locks").join(kind).join(&key[..2]).join(name);
        io::Error::new(e.kind(), format!("{}: {e}", path.display()))
    })
}

pub(crate) fn check_local(l1: &Path, dir: &File) -> io::Result<()> {
    let magic = fs_magic(dir)?;
    if !is_local_fs_magic(magic) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "AOT L1 requires a local filesystem at {} (magic {magic:#x})",
                l1.display()
            ),
        ));
    }
    Ok(())
}

pub(crate) fn local_directory(l1: &Path, parts: &[&str]) -> io::Result<File> {
    let mut dir = File::from(openat(
        CWD,
        l1,
        OFlags::DIRECTORY | OFlags::RDONLY | OFlags::CLOEXEC,
        Mode::empty(),
    )?);
    check_local(l1, &dir)?;
    let device = dir.metadata()?.dev();
    let flags = OFlags::CLOEXEC | OFlags::NOFOLLOW;
    for &part in parts {
        match mkdirat(&dir, part, Mode::RWXU) {
            Ok(()) | Err(rustix::io::Errno::EXIST) => (),
            Err(e) => return Err(e.into()),
        }
        dir = openat(
            &dir,
            part,
            flags | OFlags::DIRECTORY | OFlags::RDONLY,
            Mode::empty(),
        )?
        .into();
        if dir.metadata()?.dev() != device {
            return Err(io::Error::other("AOT lock directory crosses L1 filesystem"));
        }
    }
    Ok(dir)
}

// Call only with a single, validated leaf name. Never truncate before checking
// the inode and acquiring its lock.
pub(crate) fn private_file(dir: &File, name: &str, create: bool) -> io::Result<File> {
    // Probes only read and flock existing files, including on read-only L1.
    let access = if create {
        OFlags::CREATE | OFlags::RDWR
    } else {
        OFlags::RDONLY
    };
    let flags = OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK | access;
    let lock = File::from(openat(dir, name, flags, Mode::RUSR | Mode::WUSR)?);
    let meta = lock.metadata()?;
    // OverlayFS without xino can report upperdir st_dev on regular files.
    // Still check the leaf itself to reject a network bind mount.
    let local = if fs_magic(dir)? == OVERLAY {
        is_local_fs_magic(fs_magic(&lock)?)
    } else {
        meta.dev() == dir.metadata()?.dev()
    };
    if !meta.is_file() || !local || meta.nlink() != 1 {
        return Err(io::Error::other(
            "expected a private regular AOT lockfile on L1",
        ));
    }
    Ok(lock)
}

fn record_pid(file: &File) -> io::Result<()> {
    let line = format!("{}\n", std::process::id());
    file.write_all_at(line.as_bytes(), 0)?;
    file.set_len(line.len() as u64)
}

fn holder_pid(file: &File) -> Option<u32> {
    let mut buf = [0; 16];
    let n = file.read_at(&mut buf, 0).ok()?;
    std::str::from_utf8(&buf[..n])
        .ok()?
        .lines()
        .next()?
        .parse()
        .ok()
}

// A concurrent fork can retain a duplicate until exec. Closing our descriptor
// alone would leave that open file description locked across a retry.
#[derive(Debug)]
pub(crate) struct Locked(pub(crate) File);
impl Drop for Locked {
    fn drop(&mut self) {
        if let Err(error) = retry_interrupted(|| self.0.unlock()) {
            tracing::warn!(%error, "failed to release AOT lock");
        }
    }
}

pub(crate) fn retry_interrupted<T>(mut f: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    loop {
        match f() {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            result => return result,
        }
    }
}

pub(crate) fn acquire(file: &File, key: &str, log_after: Duration) -> io::Result<()> {
    let start = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => break,
            Err(TryLockError::Error(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(TryLockError::Error(e)) => return Err(e),
            Err(TryLockError::WouldBlock) => (),
        }
        if let Some(left) = log_after.checked_sub(start.elapsed()) {
            std::thread::sleep(left.min(Duration::from_millis(25)));
            continue;
        }
        if file.metadata()?.is_dir() {
            tracing::info!("waiting on AOT pin directory lock");
        } else {
            // PID is diagnostic only. Never use it to decide a lock is stale.
            let holder = holder_pid(file);
            tracing::info!(
                "waiting on peer compile lock for {key} (pid={})",
                holder.map_or_else(|| "unknown".to_owned(), |p| p.to_string())
            );
        }
        retry_interrupted(|| file.lock())?;
        break;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filesystem_magic_requires_a_known_local_type() {
        for magic in [
            libc::NFS_SUPER_MAGIC,
            libc::FUSE_SUPER_MAGIC,
            libc::SMB_SUPER_MAGIC,
        ] {
            assert!(!is_local_fs_magic(magic as u64));
        }
        assert!(!is_local_fs_magic((1_u64 << 32) | XFS));
        assert!(is_local_fs_magic(OVERLAY));
        assert!(is_local_fs_magic(XFS));
    }

    #[test]
    fn stale_or_corrupt_pid_does_not_own_the_lock() -> io::Result<()> {
        let file = tempfile::tempfile()?;
        for bytes in [b"9999999999\n".as_slice(), b"\xff\xfe", b"1\n"] {
            file.set_len(0)?;
            file.write_all_at(bytes, 0)?;
            acquire(&file, "test", Duration::ZERO)?;
            record_pid(&file)?;
            assert_eq!(holder_pid(&file), Some(std::process::id()));
            file.unlock()?;
        }
        Ok(())
    }

    #[test]
    fn another_thread_blocks_even_with_corrupt_pid() -> io::Result<()> {
        let temp = tempfile::NamedTempFile::new()?;
        let holder = temp.as_file();
        holder.lock()?;
        holder.write_all_at(b"\xff", 0)?;
        assert_eq!(holder_pid(holder), None);
        let waiter = temp.reopen()?;
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let subscriber = tracing_subscriber::fmt()
                .with_writer(move || {
                    tx.send(()).unwrap();
                    io::sink()
                })
                .finish();
            let _log = crate::test_tracing::set_default(subscriber);
            acquire(&waiter, "test", Duration::ZERO)
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("waiter never reported contention");
        assert!(!worker.is_finished());
        holder.unlock()?;
        worker.join().unwrap()
    }
}
