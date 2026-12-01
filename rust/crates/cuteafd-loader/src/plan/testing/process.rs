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
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
    use std::path::PathBuf;

    const PROBE: &str = "CUTEAFD_LIVE_ROOT_PROBE";
    // What a launcher does with a root it is given, and what it hands to its own children.
    // It records answers only (`NAME=held`, `HOME=private`), never a value. It appends to
    // files that the test made 0600 beforehand, inside its 0700 folder; no umask is relied on.
    const SCRIPT: &str = r#"
for name in CUTEAFD_BUILD_ROOT CUTEAFD_CACHE_ROOT PEERSWARM_CACHES PEERSWARM_ROOT PEERSWARM_STATE_DIR PEERSWARM_BIN; do
  eval "root=\${$name:-}"
  if [ -n "$root" ]; then echo "$name=held"; echo changed >"$root/marker"; else echo "$name=absent"; fi
done >>"$1"
if [ "${HOME:-}" = "$2" ]; then echo HOME=private; else echo HOME=other; fi >>"$1"
if [ "${TMPDIR:-}" = "$3" ]; then echo TMPDIR=private; else echo TMPDIR=other; fi >>"$1"
if [ -n "${4:-}" ]; then sh -c "$4" sh "$1.child" "$2" "$3"; fi
"#;

    /// An owner-only folder that is removed when the test ends, also when it fails.
    struct Private(PathBuf);
    impl Drop for Private {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }

    fn write_private(path: &Path, text: &str) {
        use std::io::Write;
        std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(path).unwrap()
            .write_all(text.as_bytes()).unwrap();
    }

    /// The parent in `a_started_process_inherits_no_live_root`: it holds all six settings.
    #[test]
    #[ignore = "started by a_started_process_inherits_no_live_root, with made-up settings"]
    fn live_root_probe_parent() {
        let Some(folder) = std::env::var_os(PROBE).map(PathBuf::from) else { return };
        let held = LIVE_ROOT_SETTINGS.iter().filter(|name| std::env::var_os(name).is_some()).count();
        write_private(&folder.join("parent.txt"), &format!("held={held}"));
        let private = folder.join("private");
        std::fs::DirBuilder::new().mode(0o700).create(&private).unwrap();
        let (home, tmp) = (private.join("home"), private.join("tmp"));
        for file in ["plain", "plain.child", "launcher", "launcher.child", "meant.txt"] {
            write_private(&folder.join(file), "");
        }
        for (label, mut command) in [("plain", test_process("sh")),
            ("launcher", launcher_process("sh", &private).unwrap())] {
            assert!(command.args(["-c", SCRIPT, "sh"]).arg(folder.join(label)).arg(&home).arg(&tmp).arg(SCRIPT)
                .status().unwrap().success());
        }
        // A setting that a test sets on purpose still arrives.
        let mut meant = test_process("sh");
        meant.env("PEERSWARM_STATE_DIR", folder.join("meant"));
        assert!(meant.args(["-c", "if [ \"$PEERSWARM_STATE_DIR\" = \"$2\" ]; then echo kept; else echo lost; fi >>\"$1\"",
            "sh"]).arg(folder.join("meant.txt")).arg(folder.join("meant")).status().unwrap().success());
    }

    #[test]
    fn a_started_process_inherits_no_live_root() {
        let folder = Private(std::env::temp_dir().join(format!("live-root-probe-{}", std::process::id())));
        std::fs::DirBuilder::new().mode(0o700).create(&folder.0).expect("a new private folder");
        let folder = &folder.0;
        assert_eq!(std::fs::metadata(folder).unwrap().permissions().mode() & 0o777, 0o700, "the probe folder is open to others");
        let outside = folder.join("outside");
        let name = format!("{}::live_root_probe_parent", module_path!().split_once("::").unwrap().1);
        let mut parent = Command::new(std::env::current_exe().unwrap());
        parent.args([name.as_str(), "--exact", "--ignored", "--test-threads", "1"]).env(PROBE, folder);
        for setting in LIVE_ROOT_SETTINGS {
            std::fs::create_dir_all(outside.join(setting)).unwrap();
            std::fs::write(outside.join(setting).join("marker"), "kept").unwrap();
            parent.env(setting, outside.join(setting));
        }
        assert!(parent.output().unwrap().status.success(), "the parent probe failed");
        let read = |name: &str| std::fs::read_to_string(folder.join(name)).unwrap_or_default();
        assert_eq!(read("parent.txt"), "held=6", "the parent did not hold every setting, so this proves nothing");
        let files = ["plain", "plain.child", "launcher", "launcher.child"];
        for setting in LIVE_ROOT_SETTINGS {
            for file in files {
                assert!(read(file).lines().any(|line| line == format!("{setting}=absent")), "{file}: inherited {setting}");
            }
            assert_eq!(std::fs::read_to_string(outside.join(setting).join("marker")).unwrap(), "kept",
                "the outside folder of {setting} changed");
        }
        for setting in ["HOME", "TMPDIR"] {
            for file in ["launcher", "launcher.child"] {
                assert!(read(file).lines().any(|line| line == format!("{setting}=private")),
                    "{file}: {setting} is not the private folder");
            }
            assert!(read("plain").lines().any(|line| line == format!("{setting}=other")), "plain: {setting} was replaced");
        }
        for private in ["private/home", "private/tmp"] {
            assert_eq!(std::fs::metadata(folder.join(private)).unwrap().permissions().mode() & 0o777, 0o700,
                "{private} is not 0700");
        }
        for file in files.into_iter().chain(["parent.txt", "meant.txt"]) {
            assert_eq!(std::fs::metadata(folder.join(file)).unwrap().permissions().mode() & 0o777, 0o600,
                "{file} is not 0600");
            assert!(read(file).len() < 400 && !read(file).contains('/'), "{file} holds more than fixed answers");
        }
        assert_eq!(read("meant.txt").trim(), "kept", "a setting set on purpose was lost");
    }
}
