//! Local launch pins for one architecture-specific L1. The permanent pins/
//! directory is the publication/GC mutex. All access to its namespace must
//! honor that flock, including stale-pin cleanup. Lock order is
//! directory then nonblocking pin probe, never the reverse.

use crate::aot_lock::{
    acquire, local_directory, private_file, retry_interrupted, validate_key, Locked,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use std::io::{self, BufReader, Write};
use std::path::Path;
use std::time::{Duration, SystemTime};

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Keys {
    group_keys: BTreeSet<String>,
    entry_keys: BTreeSet<String>,
}

impl Keys {
    fn validate(&self) -> io::Result<()> {
        for key in self.group_keys.iter().chain(&self.entry_keys) {
            validate_key(key)?;
        }
        Ok(())
    }
}

/// Keep alive through the last use of the launch's files. Like the compile
/// locks, this is close-on-exec. A successor process needs its own pin before
/// the previous owner releases its guard.
#[must_use = "dropping the launch pin immediately releases GC protection"]
#[derive(Debug)]
pub struct LaunchPin {
    _file: Locked,
}

fn lock_directory(l1: &Path) -> io::Result<Locked> {
    let dir = local_directory(l1, &["pins"])?;
    acquire(&dir, "pins", Duration::from_secs(2))?;
    Ok(Locked(dir))
}

/// Publish the full immutable demand (include all dependent entries), then
/// revalidate while pinned. GC may have won the directory lock since an
/// earlier cache lookup. A failed recheck releases the pin automatically.
/// Use a unique launch ID per simultaneous owner on this host.
pub fn pin_launch<E: From<io::Error>>(
    l1: &Path,
    launch_id: &str,
    group_keys: &[&str],
    entry_keys: &[&str],
    revalidate: impl FnOnce() -> Result<(), E>,
) -> Result<LaunchPin, E> {
    if launch_id.is_empty()
        || !launch_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid AOT launch ID").into());
    }
    let keys = Keys {
        group_keys: group_keys.iter().map(|k| (*k).to_owned()).collect(),
        entry_keys: entry_keys.iter().map(|k| (*k).to_owned()).collect(),
    };
    keys.validate()?;
    let bytes = serde_json::to_vec(&keys).map_err(io::Error::from)?;
    let dir = lock_directory(l1)?;
    let file = private_file(&dir.0, &format!("{launch_id}.pin"), true)?;
    // An unlocked file is stale, including a partial write left by SIGKILL.
    retry_interrupted(|| file.try_lock().map_err(io::Error::from))?;
    let mut file = Locked(file);
    file.0.set_len(0)?;
    file.0.write_all(&bytes)?;
    // flock conversion need not be atomic. Keep the directory locked through
    // conversion so GC cannot mistake this file for an abandoned publication.
    retry_interrupted(|| file.0.lock_shared())?;
    drop(dir);
    revalidate()?;
    Ok(LaunchPin { _file: file })
}

#[derive(Clone, Copy)]
pub enum Candidate<'a> {
    Group(&'a str),
    Entry(&'a str),
}

/// Valid only inside the synchronous GC critical section.
pub struct GcProtection {
    active: Keys,
    now: SystemTime,
}

impl GcProtection {
    /// Quarantine preserves damaged files for later GC regardless of age.
    pub(crate) fn pinned(&self, candidate: Candidate<'_>) -> bool {
        match candidate {
            Candidate::Group(key) => self.active.group_keys.contains(key),
            Candidate::Entry(key) => self.active.entry_keys.contains(key),
        }
    }

    /// Pass the candidate's last modification time. Future timestamps and
    /// unknown key formats fail closed. Blob reachability is separate.
    pub fn may_evict(&self, candidate: Candidate<'_>, modified: SystemTime) -> bool {
        let key = match candidate {
            Candidate::Group(key) | Candidate::Entry(key) => key,
        };
        validate_key(key).is_ok()
            && !self.pinned(candidate)
            && self
                .now
                .duration_since(modified)
                .is_ok_and(|age| age >= Duration::from_secs(86400))
    }
}

/// Select AND finish any removals inside the callback. Do not return a list
/// for later deletion, acquire compile locks or recursively publish pins here.
/// An unreadable or malformed live pin aborts the entire pass.
pub fn with_gc_exclusion(
    l1: &Path,
    collect: impl FnOnce(&GcProtection) -> io::Result<()>,
) -> io::Result<()> {
    inspect_pins(Some(lock_directory(l1)?), true, collect)
}

// A missing directory is allowed only for a non-mutating preview.
pub(crate) fn inspect_pins(
    dir: Option<Locked>,
    reap: bool,
    collect: impl FnOnce(&GcProtection) -> io::Result<()>,
) -> io::Result<()> {
    let Some(dir) = dir else {
        return collect(&GcProtection {
            active: Keys::default(),
            now: SystemTime::now(),
        });
    };
    let mut active = Keys::default();
    // Snapshot names before unlinking so directory mutation cannot skip a live pin.
    let entries = rustix::fs::Dir::read_from(&dir.0)?.collect::<Result<Vec<_>, _>>()?;
    for entry in entries {
        let name = entry.file_name();
        if !name.to_bytes().ends_with(b".pin") {
            continue;
        }
        let name = name.to_str().map_err(io::Error::other)?;
        let file = private_file(&dir.0, name, false)?;
        match retry_interrupted(|| file.try_lock().map_err(io::Error::from)) {
            Ok(()) => {
                let _stale = Locked(file);
                if reap {
                    rustix::fs::unlinkat(&dir.0, name, rustix::fs::AtFlags::empty())?;
                }
                continue;
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => (),
            Err(e) => return Err(e),
        }
        // If the holder exits now, the directory mutex still excludes reuse.
        let keys: Keys = serde_json::from_reader(BufReader::new(file))?;
        keys.validate()?;
        active.group_keys.extend(keys.group_keys);
        active.entry_keys.extend(keys.entry_keys);
    }
    collect(&GcProtection {
        active,
        now: SystemTime::now(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_with_inherited_descriptor() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let launch = || pin_launch(root.path(), "retry", &[], &[], || Ok::<_, io::Error>(()));
        let pin = launch()?;
        let inherited = pin._file.0.try_clone()?;
        drop(pin);
        let _next = launch()?;
        drop(inherited);
        Ok(())
    }
}
