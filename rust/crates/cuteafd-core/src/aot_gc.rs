//! Explicit L1 maintenance. Count logical regular-file bytes of published
//! groups only. No policy for entries, blobs, staging, quarantine or L2.
//! Like publication, requires a trusted host-owned root and cooperating writers.
use crate::aot_lock::{
    acquire, check_local, private_file, retry_interrupted, validate_key, Locked,
};
use crate::aot_pin::{inspect_pins, Candidate};
use crate::aot_publish::{open_member, remove_stage_dir, walk_tree};
use rustix::fs::{
    mkdirat, openat2, renameat_with, statat, AtFlags, Dir, Mode, OFlags, RenameFlags, ResolveFlags,
    CWD,
};
use std::cell::Cell;
use std::fs::File;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path};
use std::time::{Duration, SystemTime};

pub const DEFAULT_CAP_BYTES: u64 = 20 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GcMode {
    DryRun,
    Apply,
}

#[derive(Default, Debug, serde::Serialize)]
pub struct Report {
    pub scanned_bytes: u64,
    pub selected_bytes: u64,
    pub selected_groups: Vec<String>,
    pub busy_groups: usize,
}

#[derive(PartialEq, Eq)]
struct Group {
    key: String,
    device: u64,
    inode: u64,
    bytes: u64,
    newest: SystemTime,
}

fn directory(parent: &File, name: &str) -> io::Result<File> {
    open_member(parent, Path::new(name), OFlags::DIRECTORY)
}

fn names(dir: &File) -> io::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in Dir::read_from(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_str().map_err(io::Error::other)?;
        if !matches!(name, "." | "..") {
            names.push(name.to_owned());
        }
    }
    Ok(names)
}

fn measure(dir: &File, key: &str) -> io::Result<Group> {
    let meta = dir.metadata()?;
    let newest = Cell::new(meta.modified()?);
    let mut bytes = 0u64;
    walk_tree(
        dir,
        Path::new(key),
        0,
        &mut |_, _, file| {
            if file.nlink() != 1 {
                return Err(io::Error::other("shared AOT payload"));
            }
            bytes = bytes
                .checked_add(file.len())
                .ok_or_else(|| io::Error::other("group size overflow"))?;
            newest.set(newest.get().max(file.modified()?));
            Ok(())
        },
        &mut |child, _| {
            newest.set(newest.get().max(child.metadata()?.modified()?));
            Ok(())
        },
    )?;
    Ok(Group {
        key: key.to_owned(),
        device: meta.dev(),
        inode: meta.ino(),
        bytes,
        newest: newest.get(),
    })
}

fn pin_directory(root: &File, mode: GcMode) -> io::Result<Option<Locked>> {
    if mode == GcMode::Apply {
        match mkdirat(root, "pins", Mode::RWXU) {
            Ok(()) | Err(rustix::io::Errno::EXIST) => (),
            Err(e) => return Err(e.into()),
        }
    }
    let dir = match directory(root, "pins") {
        Err(e) if mode == GcMode::DryRun && e.kind() == io::ErrorKind::NotFound => return Ok(None),
        result => result?,
    };
    acquire(&dir, "pins", Duration::from_secs(2))?;
    Ok(Some(Locked(dir)))
}

/// Oldest first, ties by key. The cap is best effort (young, active and busy
/// groups count toward it). A concurrent publication can await the next pass.
/// Errors can follow successful evictions. Never call while holding a pin mutex.
pub fn collect(l1: &Path, cap: u64, mode: GcMode) -> io::Result<Report> {
    if l1.components().any(|c| c == Component::ParentDir) {
        return Err(io::Error::other("ambiguous L1 path"));
    }
    let root = File::from(openat2(
        CWD,
        l1,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::NO_SYMLINKS,
    )?);
    check_local(l1, &root)?;
    let mut report = Report::default();
    let groups = match directory(&root, "groups") {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(report),
        result => result?,
    };
    // Serialize collectors without blocking unrelated publishers or launches.
    groups.try_lock().map_err(io::Error::from)?;
    let groups = Locked(groups);
    let mut inventory = Vec::new();
    for prefix in names(&groups.0)? {
        if prefix.len() != 2
            || !prefix
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(io::Error::other("invalid AOT shard"));
        }
        let shard = directory(&groups.0, &prefix)?;
        for key in names(&shard)? {
            validate_key(&key)?;
            if !key.starts_with(&prefix) {
                return Err(io::Error::other("misplaced AOT group"));
            }
            let group = measure(&directory(&shard, &key)?, &key)?;
            report.scanned_bytes = report
                .scanned_bytes
                .checked_add(group.bytes)
                .ok_or_else(|| io::Error::other("L1 size overflow"))?;
            inventory.push(group);
        }
    }
    inventory.sort_unstable_by(|a, b| (a.newest, &a.key).cmp(&(b.newest, &b.key)));
    for group in inventory {
        if report.scanned_bytes - report.selected_bytes <= cap {
            break;
        }
        if group.bytes == 0 {
            continue;
        }
        let key = &group.key;
        let prefix = &key[..2];
        // Publication always creates this permanent lock. Missing is ambiguous.
        let locks = directory(&directory(&directory(&root, "locks")?, "group")?, prefix)?;
        let writer = private_file(&locks, &format!("{key}.lock"), false)?;
        match retry_interrupted(|| writer.try_lock().map_err(io::Error::from)) {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                report.busy_groups += 1;
                continue;
            }
            result => result?,
        }
        let _writer = Locked(writer);
        let shard = directory(&groups.0, prefix)?;
        let checked = directory(&shard, key)?;
        if measure(&checked, key)? != group {
            return Err(io::Error::other("AOT group changed during collection"));
        }
        let mut selected = false;
        let tmp = directory(&root, ".tmp")?;
        let target = format!("gc-{key}");
        inspect_pins(pin_directory(&root, mode)?, false, |pins| {
            if !pins.may_evict(Candidate::Group(key), group.newest) {
                return Ok(());
            }
            match statat(&tmp, target.as_str(), AtFlags::SYMLINK_NOFOLLOW) {
                Err(rustix::io::Errno::NOENT) => (),
                Err(e) => return Err(e.into()),
                Ok(_) => return Err(io::Error::other("prior AOT GC orphan at detach path")),
            }
            if mode == GcMode::Apply {
                let current = directory(&shard, key)?.metadata()?;
                if (current.dev(), current.ino()) != (group.device, group.inode) {
                    return Err(io::Error::other("AOT group changed before detach"));
                }
                // Detach atomically while pin publication is excluded. A crash
                // leaves a private orphan, never a partially deleted hit.
                renameat_with(
                    &shard,
                    key.as_str(),
                    &tmp,
                    target.as_str(),
                    RenameFlags::NOREPLACE,
                )?;
            }
            selected = true;
            Ok(())
        })?;
        if selected {
            if mode == GcMode::Apply {
                let detached = directory(&tmp, &target)?.metadata()?;
                if (detached.dev(), detached.ino()) != (group.device, group.inode) {
                    return Err(io::Error::other("detached AOT group changed"));
                }
                shard.sync_all()?;
                tmp.sync_all()?;
                remove_stage_dir(&tmp, Path::new(&target), 0)?;
            }
            report.selected_bytes += group.bytes;
            report.selected_groups.push(group.key);
        }
    }
    Ok(report)
}
