//! Same-host single-flight for the L1 kernel cache. Keep lockfiles permanently:
//! unlinking a file with waiters would let a new opener lock a different inode.

use rustix::fs::{fstatfs, mkdirat, openat, Mode, OFlags};
use std::fs::{File, TryLockError};
use std::io::{self, Read, Seek, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub enum CompileKind {
    Identity,
    Group,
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
    let mut lock = open_lock(l1, kind, key)?;
    acquire(&mut lock, key)?;
    match recheck()? {
        Some(hit) => Ok(hit),
        None => compile_and_publish(),
    }
}

fn open_lock(l1: &Path, kind: CompileKind, key: &str) -> io::Result<File> {
    if key.len() != 64 || !key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid AOT SHA-256 key",
        ));
    }
    let kind = match kind {
        CompileKind::Identity => "identity",
        CompileKind::Group => "group",
    };
    let mut dir = File::open(l1)?;
    // Fail closed on unknown filesystems, including SparkNest/FUSE and NFS.
    let magic = fstatfs(&dir)?.f_type as u32;
    if ![
        libc::EXT4_SUPER_MAGIC,
        libc::BTRFS_SUPER_MAGIC,
        libc::XFS_SUPER_MAGIC,
        libc::F2FS_SUPER_MAGIC,
        libc::TMPFS_MAGIC,
        libc::OVERLAYFS_SUPER_MAGIC,
    ]
    .iter()
    .any(|&local| local as u32 == magic)
    {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "AOT L1 requires a local filesystem at {} (magic {magic:#x})",
                l1.display()
            ),
        ));
    }
    let device = dir.metadata()?.dev();
    let flags = OFlags::CLOEXEC | OFlags::NOFOLLOW;
    for part in ["locks", kind, &key[..2]] {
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
    let lock = File::from(openat(
        &dir,
        format!("{key}.lock"),
        flags | OFlags::CREATE | OFlags::RDWR | OFlags::NONBLOCK,
        Mode::RUSR | Mode::WUSR,
    )?);
    let meta = lock.metadata()?;
    if !meta.is_file() || meta.dev() != device || meta.nlink() != 1 {
        return Err(io::Error::other(
            "expected a private regular AOT lockfile on L1",
        ));
    }
    Ok(lock)
}

fn acquire(file: &mut File, key: &str) -> io::Result<()> {
    let start = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => break,
            Err(TryLockError::Error(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(TryLockError::Error(e)) => return Err(e),
            Err(TryLockError::WouldBlock) => (),
        }
        if let Some(left) = Duration::from_secs(2).checked_sub(start.elapsed()) {
            std::thread::sleep(left.min(Duration::from_millis(25)));
            continue;
        }
        // PID is diagnostic only. Never use it to decide a lock is stale.
        let mut pid = String::new();
        let _ = (&*file).take(16).read_to_string(&mut pid);
        let holder = pid.trim().parse::<u32>().ok();
        tracing::info!(
            "waiting on peer compile lock for {key} (pid={})",
            holder.map_or_else(|| "unknown".to_owned(), |p| p.to_string())
        );
        while let Err(e) = file.lock() {
            if e.kind() != io::ErrorKind::Interrupted {
                return Err(e);
            }
        }
        break;
    }
    file.rewind()?;
    file.set_len(0)?;
    writeln!(file, "{}", std::process::id())
}
