"""CPU contracts for optional keyed API and benchmark launcher wiring."""
from pathlib import Path
import os
import stat
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "scripts/lib/release-common.sh"


def test_api_policy_keys_are_recognized_and_bench_defaults_on():
    script = f'''set -euo pipefail
source "{COMMON}"
release_known_key API_KEY_FILE
release_known_key ENABLE_BENCH
release_load_config "{ROOT / 'cuteafd.config'}" stop
printf 'KEY=%s BENCH=%s' "$API_KEY_FILE" "$ENABLE_BENCH"
'''
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith("KEY= BENCH=on")


def prepare_key(home, enabled="off", instance="test", supplied=""):
    script = f'''set -euo pipefail
source "{COMMON}"
API_KEY_FILE="$3"
release_prepare_api_key "$1" "$2"
printf '%s' "${{API_KEY_FILE:-}}"
'''
    return subprocess.run(
        ["bash", "-c", script, "test", enabled, instance, str(supplied)],
        env={**minimal_env(), "HOME": str(home)}, capture_output=True, text=True)


def test_disabled_benchmark_does_not_create_key_or_cache(tmp_path):
    result = prepare_key(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
    assert not (tmp_path / ".cache").exists()


def test_supplied_key_is_preserved_without_provisioning(tmp_path):
    key = tmp_path / "supplied"
    key.write_text("my-own-key\n")
    key.chmod(0o640)
    result = prepare_key(tmp_path, "on", supplied=key)
    assert result.returncode == 0, result.stderr
    assert result.stdout == str(key)
    assert result.stderr == ""
    assert key.read_text() == "my-own-key\n"
    assert stat.S_IMODE(key.stat().st_mode) == 0o640
    assert not (tmp_path / ".cache").exists()


def test_enabled_benchmark_provisions_no_key(tmp_path):
    # The benchmark runs on the console cookie; inference stays keyless unless
    # the operator sets API_KEY_FILE.
    result = prepare_key(tmp_path, "on")
    assert result.returncode == 0, result.stderr
    assert result.stdout == result.stderr == ""
    assert not (tmp_path / ".cache").exists()


def test_console_link_command_names_the_file_never_the_secret(tmp_path):
    script = f'''set -euo pipefail
source "{COMMON}"
release_prepare_console test
release_console_link_command http://host:8391
'''
    result = subprocess.run(["bash", "-c", script], env={**minimal_env(), "HOME": str(tmp_path)}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    secret = (tmp_path / ".cache/cuteafd/console/secret").read_text().strip()
    assert result.stdout == 'echo "http://host:8391/console/unlock?token=$(cat ~/.cache/cuteafd/console/secret)"'
    assert secret not in result.stdout
    printed = subprocess.run(["bash", "-c", result.stdout], env={**minimal_env(), "HOME": str(tmp_path)}, capture_output=True, text=True)
    assert printed.stdout == f"http://host:8391/console/unlock?token={secret}\n"


def test_the_usage_folder_is_the_instances_unless_a_run_names_its_own(tmp_path):
    def prepare(**env):
        return subprocess.run(["bash", "-c", f'set -euo pipefail; source "{COMMON}"; release_prepare_console test; printf "%s" "$USAGE_DIR"'],
                              env={**minimal_env(), "HOME": str(tmp_path), **env}, capture_output=True, text=True)
    own = tmp_path / "run/usage"
    for env, folder in (({}, tmp_path / ".cache/cuteafd/instances/test/usage"), ({"CUTEAFD_USAGE_DIR": str(own)}, own)):
        result = prepare(**env)
        assert result.returncode == 0 and result.stdout == str(folder), result.stderr
        assert folder.stat().st_mode & 0o777 == 0o700
    for wrong in ("relative/usage", f"{own}:/etc"):
        result = prepare(CUTEAFD_USAGE_DIR=wrong)
        assert result.returncode == 2 and "CUTEAFD_USAGE_DIR must be" in result.stderr


def test_probe_credentials_use_stdin_not_curl_argv(tmp_path):
    key = tmp_path / "key"
    key.write_text("test-private-key\n")
    script = f'''set -euo pipefail
source "{COMMON}"
API_KEY_FILE="{key}"
curl() {{ printf 'ARGV=%s\\n' "$*"; if [[ $1 == --header ]]; then while IFS= read -r line; do printf 'STDIN=%s\\n' "$line"; done; fi; }}
release_api_curl -fsS http://localhost/v1/models
'''
    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "ARGV=--header @- -fsS http://localhost/v1/models"
    assert lines[1] == "STDIN=Authorization: Bearer test-private-key"


def test_console_secret_reuse_rotation_and_bind_mount_inode(tmp_path):
    script = f'''set -euo pipefail
source "{COMMON}"
release_prepare_console test
printf '%s' "$CONSOLE_SECRET_FILE"
'''
    env = {**minimal_env(), "HOME": str(tmp_path)}
    first = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    path = Path(first.stdout)
    old = path.read_text()
    inode = path.stat().st_ino
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    second = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    assert path.read_text() == old
    rotate = subprocess.run(["bash", str(ROOT / "scripts/launch/console-secret.sh"), "rotate"],
                            env=env, capture_output=True, text=True)
    assert rotate.returncode == 0, rotate.stderr
    assert path.stat().st_ino == inode
    assert path.read_text() != old
    assert old.strip() not in first.stdout + first.stderr + rotate.stdout + rotate.stderr
    # run.sh dispatches; run-family.sh serves every family (V4.1 in its own section).
    family = (ROOT / "scripts/launch/run-family.sh").read_text()
    v41 = family[family.index("launch_deepseek_v41() {"):family.index("# Validate the name before it is used")]
    generic = family[family.index("# Validate the name before it is used"):]
    for source in [v41, generic]:
        assert source.count("release_print_console_link") == 1
    assert "release_print_console_link" not in (ROOT / "run.sh").read_text()
    for source in [family]:
        assert "--console-secret-file /run/cuteafd-console-secret" in source
        assert "dst=/run/cuteafd-console-secret,readonly" in source
        assert "/run/cuteafd/usage" in source


def test_console_capability_label_and_wip_probe(tmp_path):
    script = f'''set -euo pipefail
source "{COMMON}"
docker() {{ if [[ "$*" == *console-gate* ]]; then printf '%s' "$1" >/dev/null; printf '%s' "$LABEL"; else printf '%s' "$HELP"; fi; }}
if release_console_supported test-image "${{BINARY:-}}"; then printf supported; else printf unsupported; fi
'''
    for label, help_text, binary, expected in [
        ("", "", "", "unsupported"), ("1", "", "", "supported"),
        ("1", "old help", "/wip/cuteafd", "unsupported"),
        ("", "--console-secret-file", "/wip/cuteafd", "supported"),
    ]:
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                                env={**minimal_env(), "HOME": str(tmp_path), "LABEL": label,
                                     "HELP": help_text, "BINARY": binary})
        assert result.returncode == 0, result.stderr
        assert result.stdout == expected
    family = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert family.count('if release_console_supported') == 1  # the shared API helper
    v41 = family[family.index("launch_deepseek_v41() {"):family.index("# Validate the name before it is used")]
    generic = family[family.index("# Validate the name before it is used"):]
    for source in [v41, generic]:
        assert 'if ((console_supported)); then release_print_console_link' in source
    assert 'LABEL org.cuteafd.console-gate="1"' in (ROOT / "docker/Dockerfile.release").read_text()


def test_every_serve_path_uses_explicit_keyed_policy():
    from daemon_sources import family_dir
    paths = [family_dir(ROOT, family) / "serve.rs" for family in
             ("glm5", "glm5_flash", "mimo_v2", "qwen4", "deepseek_v4")]
    paths.append(family_dir(ROOT, "deepseek_v41") / "v41_native_serve.rs")
    for path in paths:
        source = path.read_text()
        assert "args.api.load()?" in source, path
        assert "api.app(router," in source, path
        assert "api.serve(profile" in source, path  # shared health + gateway mount
        assert "cuteafd_bench::app(" not in source, path
    family = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert "--api-key-file /run/cuteafd-api-key" in family
    assert "--enable-bench" in family
    assert "dst=/run/cuteafd-api-key,readonly" in family
    assert family.count("release_prepare_api_key") == 1  # the shared API helper
    native_launcher = family[family.index("launch_deepseek_v41() {"):family.index("# Validate the name before it is used")]
    # V4.1 provisions keys only after a dry run has returned, before its coordinator.
    assert native_launcher.index("if ((dry_run)); then") < native_launcher.index("shared_api_state")
    assert native_launcher.index("shared_api_state") < native_launcher.index("start_coordinator()")


def test_shared_stores_must_be_owned_by_the_launching_user(tmp_path):
    """bench/ and fidelity/ recreated root-owned by Docker fail the launch with a clear message."""
    bench, fidelity = tmp_path / "bench", tmp_path / "fidelity"
    bench.mkdir()
    script = f'source "{COMMON}"; release_require_owned_state "$@"; echo ok'
    run = lambda *paths, env=None: subprocess.run(["bash", "-c", script, "test", *map(str, paths)],
                                                  capture_output=True, text=True, env=env)
    result = run(bench, fidelity)  # ours, and missing (created afterwards)
    assert result.returncode == 0 and result.stdout == "ok\n", result.stderr
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "stat").write_text("#!/bin/sh\necho 0\n")  # what a root-owned directory reports
    (shim / "stat").chmod(0o755)
    result = run(bench, env={**minimal_env(), "PATH": f"{shim}:{os.environ['PATH']}"})
    assert result.returncode == 2 and "ok" not in result.stdout
    assert f"{bench} is owned by uid 0" in result.stderr and "chown" in result.stderr
    fidelity.symlink_to(bench)
    assert run(fidelity).returncode == 2
    family = (ROOT / "scripts/launch/run-family.sh").read_text()
    shared = family[family.index("shared_api_state() {"):]
    assert shared.index('release_require_owned_state "$bench_dir" "$fidelity_cache"') < shared.index('mkdir -p "$fidelity_cache"')


def writable_state(*args, env=None):
    """Run the check exactly as worker shells receive it (declare -f), without the repo."""
    script = (f'source "{COMMON}"; '
              """exec bash -c "$(declare -f release_require_writable_state)"'; release_require_writable_state "$@"' check "$@" """)
    return subprocess.run(["bash", "-c", script, "test", *map(str, args)], capture_output=True, text=True, env=env)


def as_other_owner(tmp_path):
    """An environment whose python3 reports another uid, so our files look like someone else's."""
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "python3").write_text(
        f"#!/bin/sh\nexec {sys.executable} -c 'import os, sys; os.getuid = lambda: 4242; exec(sys.stdin.read())' \"$@\"\n")
    (shim / "python3").chmod(0o755)
    return {**minimal_env(), "PATH": f"{shim}:{os.environ['PATH']}"}


ANY_STATE = pytest.mark.parametrize("flags", [(), ("--allow-read-only-files",)], ids=["in-place", "read-only-ok"])


def test_read_only_file_we_own_passes_only_where_files_are_not_updated_in_place(tmp_path):
    store = tmp_path / "store dir"
    (store / "config").mkdir(parents=True)
    reference = store / "config" / "reference.safetensors"
    reference.write_text("reference")
    reference.chmod(0o444)
    assert writable_state("--allow-read-only-files", store).returncode == 0
    result = writable_state(store)  # SQLite databases, appended logs
    assert result.returncode == 1
    assert str(reference) in result.stderr and f"chmod -R u+rwX '{reference}'" in result.stderr
    assert writable_state("--file", reference).returncode == 1
    assert stat.S_IMODE(reference.stat().st_mode) == 0o444  # never repaired here
    reference.chmod(0o000)
    assert writable_state("--allow-read-only-files", store).returncode == 1


def test_read_only_file_of_another_owner_is_refused(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    reference = store / "reference.json"
    reference.write_text("{}")
    env = as_other_owner(tmp_path)
    assert writable_state("--allow-read-only-files", store, env=env).returncode == 0  # writable: fine as before
    reference.chmod(0o444)
    result = writable_state("--allow-read-only-files", store, env=env)
    assert result.returncode == 1
    assert str(reference) in result.stderr and "sudo chown -R 4242:" in result.stderr


@ANY_STATE
@pytest.mark.parametrize("mode", [0o555, 0o600, 0o000])
def test_directory_we_cannot_write_or_enter_is_refused(tmp_path, flags, mode):
    locked = tmp_path / "store" / "locked"
    (locked / "child").mkdir(parents=True)
    locked.chmod(mode)
    try:
        result = writable_state(*flags, tmp_path / "store")
    finally:
        locked.chmod(0o755)
    assert result.returncode == 1
    assert f"{locked} is not usable" in result.stderr and "chmod -R u+rwX" in result.stderr


@ANY_STATE
def test_dangling_and_read_only_symlinks_are_refused(tmp_path, flags):
    store, target = tmp_path / "store", tmp_path / "target"
    store.mkdir()
    link = store / "link"
    link.symlink_to(target)
    result = writable_state(*flags, store)
    assert result.returncode == 1 and f"{link} is a symlink to {target}" in result.stderr
    target.write_text("")
    assert writable_state(*flags, store).returncode == 0
    target.chmod(0o444)
    result = writable_state(*flags, store)
    assert result.returncode == 1 and f"rm {link}" in result.stderr


def shared_api_state(home):
    """The real shared_api_state up to the point where it has accepted both shared stores."""
    family = (ROOT / "scripts/launch/run-family.sh").read_text()
    body = family[family.index("shared_api_state() {"):family.index("\napi_args=() api_mount_args=()")]
    script = f'set -euo pipefail; source "{COMMON}"\n{body}\n}}\nshared_api_state image test; echo accepted'
    return subprocess.run(["bash", "-c", script], env={**minimal_env(), "HOME": str(home)}, capture_output=True, text=True)


def test_shared_stores_accept_finished_references_and_refuse_with_exit_78(tmp_path):
    bench, fidelity = tmp_path / ".cache/cuteafd/bench", tmp_path / ".cache/cuteafd/fidelity"
    result = shared_api_state(tmp_path)
    assert result.returncode == 0 and result.stdout == "accepted\n", result.stderr
    reference, database = fidelity / "reference.json", bench / "bench.sqlite"
    reference.write_text("{}")
    reference.chmod(0o444)
    database.write_text("")
    assert shared_api_state(tmp_path).returncode == 0
    database.chmod(0o444)  # the server updates it in place
    result = shared_api_state(tmp_path)
    assert result.returncode == 78 and "accepted" not in result.stdout and str(database) in result.stderr
    database.chmod(0o644)
    fidelity.chmod(0o555)
    assert shared_api_state(tmp_path).returncode == 78
    fidelity.chmod(0o755)
    reference.unlink()
    fidelity.rmdir()
    fidelity.parent.chmod(0o555)  # a missing store cannot be created
    assert shared_api_state(tmp_path).returncode == 78
    fidelity.parent.chmod(0o755)
    fidelity.symlink_to(bench)  # refused by release_require_owned_state
    assert shared_api_state(tmp_path).returncode == 78
