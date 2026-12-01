//! Child processes of tests. Standard library only: `scripts/tests/test_cpu_gate_privacy.py`
//! builds this file alone.
use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

/// Settings that name a live cache, build, state or swarm root. A process that a test starts
/// never inherits one: a launcher writes, and deletes, under the folder it is given (#122).
/// The test program itself keeps `CUTEAFD_BUILD_ROOT`, which its fixtures need. A test that
/// means to pass one on sets it on the command it gets here.
pub const LIVE_ROOT_SETTINGS: [&str; 6] = ["CUTEAFD_BUILD_ROOT", "CUTEAFD_CACHE_ROOT", "PEERSWARM_CACHES",
    "PEERSWARM_ROOT", "PEERSWARM_STATE_DIR", "PEERSWARM_BIN"];

/// `binary` as a test's child process, without [`LIVE_ROOT_SETTINGS`].
pub fn test_process(binary: impl AsRef<OsStr>) -> Command {
    let mut command = Command::new(binary);
    for name in LIVE_ROOT_SETTINGS {
        command.env_remove(name);
    }
    command
}

/// [`test_process`] for a process that starts a launcher: its `HOME` and `TMPDIR` are new
/// owner-only folders inside `private`, which the caller made for this one process.
pub fn launcher_process(binary: impl AsRef<OsStr>, private: &Path) -> std::io::Result<Command> {
    use std::os::unix::fs::DirBuilderExt;
    let mut command = test_process(binary);
    for (name, folder) in [("HOME", "home"), ("TMPDIR", "tmp")] {
        let path = private.join(folder);
        std::fs::DirBuilder::new().mode(0o700).create(&path)?;
        command.env(name, path);
    }
    Ok(command)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const PROBE: &str = "CUTEAFD_LIVE_ROOT_PROBE";
    // What a launcher does with a root it is given, and what it hands to its own children.
    const SCRIPT: &str = r#"
for name in CUTEAFD_BUILD_ROOT CUTEAFD_CACHE_ROOT PEERSWARM_CACHES PEERSWARM_ROOT PEERSWARM_STATE_DIR PEERSWARM_BIN; do
  eval "root=\${$name:-}"
  if [ -n "$root" ]; then echo changed >"$root/marker"; fi
done
env >"$1.env"
sh -c 'env >"$1.child.env"' sh "$1"
"#;

    /// The parent in `a_started_process_inherits_no_live_root`: it holds all six settings.
    #[test]
    #[ignore = "started by a_started_process_inherits_no_live_root, with made-up settings"]
    fn live_root_probe_parent() {
        let Some(folder) = std::env::var_os(PROBE).map(PathBuf::from) else { return };
        let held: Vec<_> = LIVE_ROOT_SETTINGS.iter().filter(|name| std::env::var_os(name).is_some()).collect();
        std::fs::write(folder.join("parent.txt"), format!("{held:?}")).unwrap();
        let private = folder.join("private");
        std::fs::create_dir(&private).unwrap();
        for (label, mut command) in [("plain", test_process("sh")),
            ("launcher", launcher_process("sh", &private).unwrap())] {
            assert!(command.args(["-c", SCRIPT, "sh"]).arg(folder.join(label)).status().unwrap().success());
        }
        // A setting that a test sets on purpose still arrives.
        let mut meant = test_process("sh");
        meant.env("PEERSWARM_STATE_DIR", folder.join("meant"));
        assert!(meant.args(["-c", "printf %s \"$PEERSWARM_STATE_DIR\" >\"$1\"", "sh"]).arg(folder.join("meant.txt"))
            .status().unwrap().success());
    }

    #[test]
    fn a_started_process_inherits_no_live_root() {
        use std::os::unix::fs::PermissionsExt;
        let folder = std::env::temp_dir().join(format!("live-root-probe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let outside = folder.join("outside");
        let name = format!("{}::live_root_probe_parent", module_path!().split_once("::").unwrap().1);
        let mut parent = Command::new(std::env::current_exe().unwrap());
        parent.args([name.as_str(), "--exact", "--ignored", "--test-threads", "1"]).env(PROBE, &folder);
        for setting in LIVE_ROOT_SETTINGS {
            std::fs::create_dir_all(outside.join(setting)).unwrap();
            std::fs::write(outside.join(setting).join("marker"), "kept").unwrap();
            parent.env(setting, outside.join(setting));
        }
        assert!(parent.output().unwrap().status.success(), "the parent probe failed");
        let read = |name: &str| std::fs::read_to_string(folder.join(name)).unwrap_or_default();
        for setting in LIVE_ROOT_SETTINGS {
            assert!(read("parent.txt").contains(setting), "the parent did not hold {setting}, so this proves nothing");
            for file in ["plain.env", "plain.child.env", "launcher.env", "launcher.child.env"] {
                assert!(!read(file).is_empty(), "{file} was not written");
                assert!(!read(file).lines().any(|line| line.starts_with(&format!("{setting}="))),
                    "{file}: inherited {setting}");
            }
            assert_eq!(std::fs::read_to_string(outside.join(setting).join("marker")).unwrap(), "kept",
                "the outside folder of {setting} changed");
        }
        for (setting, private) in [("HOME", "home"), ("TMPDIR", "tmp")] {
            let path = folder.join("private").join(private);
            for file in ["launcher.env", "launcher.child.env"] {
                assert!(read(file).lines().any(|line| line == format!("{setting}={}", path.display())),
                    "{file}: {setting} is not the private folder");
            }
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o700, "{setting} is not 0700");
        }
        assert_eq!(read("meant.txt"), folder.join("meant").display().to_string(), "a setting set on purpose was lost");
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
