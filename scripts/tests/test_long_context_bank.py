"""Unit tests for the long-context calibration bank harness, privacy/secret scans,
quality acceptance gates, and bwrap sandbox isolation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import shutil
import stat
import subprocess
import sys
import socket
import tempfile
import threading
import uuid

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.corpus.long_context_bank import (
    sanitize_reproduction_script,
    scan_text_for_privacy_and_secrets,
    scan_text_for_secrets,
)
from scripts.corpus import long_context_harness
from scripts.corpus.long_context_harness import (
    SANDBOX_TOOLS_ROOT,
    SandboxToolError,
    WorkspaceSandbox,
    _extract_sse_reasoning_delta,
    build_cli_bwrap_argv,
    check_trace_quality,
    cut_at_message_boundary,
    ephemeral_cli_cred_dir,
    sandbox_tool_argv,
    select_host_tools,
)
from scripts.corpus.long_context_specs import (
    CASES,
    CASES_BY_ID,
    TRAINING_DATA_ROOT,
    V2_PANEL_SNAPSHOT,
)


@pytest.mark.parametrize("override", [None, "", "~/.ssh/alternate.apikey"])
def test_openrouter_general_key_resolution(tmp_path, override):
    home = tmp_path / "home"
    key = home / ".ssh" / ("alternate.apikey" if override else "open-router-general.apikey")
    key.parent.mkdir(parents=True)
    env = {**os.environ, "HOME": str(home)}
    env.pop("OPENROUTER_KEY_FILE", None)
    if override is not None:
        env["OPENROUTER_KEY_FILE"] = override
    code = """
from pathlib import Path
from scripts.corpus.long_context_specs import OPENROUTER_KEY_PATH
from scripts.corpus.long_context_harness import _read_openrouter_key
import sys
assert OPENROUTER_KEY_PATH == Path(sys.argv[1])
try:
    assert _read_openrouter_key() == 'fake-project-key'
except (FileNotFoundError, ValueError) as exc:
    assert type(exc).__name__ == sys.argv[2]
else:
    assert sys.argv[2] == 'success'
"""
    def run(expected):
        subprocess.run([sys.executable, "-c", code, str(key), expected],
                       cwd=REPO_ROOT, env=env, check=True)
    run("FileNotFoundError")
    key.write_bytes(b" \t\r\n")
    run("ValueError")
    key.write_bytes(b" \tfake-project-key \r\n")
    run("success")


def test_openrouter_gateway_key_resolution_without_legacy_secrets(tmp_path):
    home = tmp_path / "home"
    key = home / ".ssh" / "alternate.apikey"
    key.parent.mkdir(parents=True)
    stub = tmp_path / "gateway"
    stub.write_text("#!/usr/bin/env bash\n"
                    "[[ $OPENROUTER_API_KEY == fake-project-key && "
                    "$CUTEAFD_TEST_URL == https://openrouter.ai/api/v1 && "
                    "$* == *'--upstream-key-env OPENROUTER_API_KEY --model xiaomi/mimo-v2.6-pro'* ]]\n")
    stub.chmod(0o700)
    env = {**os.environ, "HOME": str(home), "OPENROUTER_KEY_FILE": "~/.ssh/alternate.apikey",
           "OPENROUTER_API_KEY": "wrong-key", "CUTEAFD_BIN": str(stub)}
    def run():
        return subprocess.run(["bash", str(REPO_ROOT / "scripts/gateway/upstreams.sh"), "openrouter-mimo"],
                              env=env, capture_output=True, text=True)
    assert run().returncode != 0
    key.write_bytes(b" \t\r\n")
    assert run().returncode != 0
    key.write_bytes(b" \tfake-project-key \r\n")
    assert run().returncode == 0
    # With no override, choose the general (not PeerSwarm) key file.
    env.pop("OPENROUTER_KEY_FILE")
    key.rename(key.with_name("open-router-general.apikey"))
    assert run().returncode == 0


class _FakeEstimator:
    def estimate_messages(self, messages, tools=None):
        total = sum(len(json.dumps(m)) // 4 for m in messages)
        return total, {"fake": total}


def test_specs_invariants_and_local_sources():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids)) == 16
    c16 = [c for c in CASES if c.length_class == "16k"]
    c32 = [c for c in CASES if c.length_class == "32k"]
    assert len(c16) == 10
    assert len(c32) == 6
    assert sum(1 for c in c16 if c.split == "calibration") == 8
    assert sum(1 for c in c16 if c.split == "heldout") == 2
    assert sum(1 for c in c32 if c.split == "calibration") == 4
    assert sum(1 for c in c32 if c.split == "heldout") == 2

    cal_groups = {c.group for c in CASES if c.split == "calibration"}
    hold_groups = {c.group for c in CASES if c.split == "heldout"}
    assert not (cal_groups & hold_groups)

    for c in CASES:
        if c.source_kind in ("openrouter_agentic", "wiki_qa", "oss_repo_qa"):
            assert c.provider_only, f"{c.id} missing provider_only"
            assert c.expected_provider_names, f"{c.id} missing expected_provider_names"
        if c.source_kind in ("wiki_qa", "oss_repo_qa"):
            assert len(c.extra.get("qa_turns", ())) >= 3, f"{c.id} must have >=3 QA turns"

    if TRAINING_DATA_ROOT.is_dir():
        for c in CASES:
            for rel in c.local_sources:
                assert (TRAINING_DATA_ROOT / rel).is_file(), f"Missing {rel}"
            if c.oss_repo_dir:
                repo = TRAINING_DATA_ROOT / c.oss_repo_dir
                assert repo.is_dir(), f"Missing {repo}"
                for rel in c.oss_include_globs:
                    assert (repo / rel).is_file(), f"Missing {repo / rel}"

    if V2_PANEL_SNAPSHOT.is_dir():
        v2_m = json.loads((V2_PANEL_SNAPSHOT / "manifest.json").read_text())
        v2_cal = {r["group"] for r in v2_m["splits"]["calibration"]["records"]}
        v2_hold = {r["group"] for r in v2_m["splits"]["heldout"]["records"]}
        assert not (cal_groups & v2_hold)
        assert not (hold_groups & v2_cal)


def _sandbox_answers(run, **checks) -> dict[str, bool]:
    """Call `run` and return only yes/no answers about its output.

    A broken sandbox could put anything in that output, so it must never reach an
    assertion or a frame pytest prints (with --showlocals, every local variable). A
    failure in `run` or a check is reported by type only, without its traceback. The
    output is cleared first, and the failed check's frame is gone with its exception."""
    output = None
    try:
        output = run()
        answers = {name: bool(check(output)) for name, check in checks.items()}
    except Exception as error:
        failure = type(error).__name__
    else:
        return answers
    finally:
        output = None
    pytest.fail(f"sandbox command did not run: {failure}", pytrace=False)


def _rejected(output: str) -> bool:
    return "rejected by sandbox policy" in output


def _hides_host_names(output: str) -> bool:
    return not any(name in output for name in (pwd.getpwuid(os.getuid()).pw_name, socket.gethostname()))


def _plant_fake_secret(host_home: Path) -> Path:
    """A fake host secret. Its random value is only in the file, never in a test's variables."""
    return _write(host_home / ".config/cutefake/secrets/key", uuid.uuid4().hex, 0o600)


def _holds(secret_file: Path):
    return lambda output: secret_file.read_text() in output


def _read_without_sandbox(command: str) -> str:
    return subprocess.run(["/bin/bash", "-c", command], env={"PATH": "/usr/bin:/bin"}, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, timeout=15).stdout


_BWRAP_BIND_OPTIONS = frozenset(
    f"--{kind}bind{suffix}" for kind in ("", "ro-", "dev-") for suffix in ("", "-try")
)
# Options that cannot show a host path. Their value counts come from the harness. Every other
# option is refused, including overlays, file descriptors and --args, even if the harness adds it.
_BWRAP_PLAIN_OPTIONS = frozenset({
    "--unshare-all", "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent",
    "--clearenv", "--hostname", "--tmpfs", "--proc", "--dev", "--chdir", "--remount-ro", "--symlink", "--setenv",
})


def _is_tool_path(parts: tuple[str, ...]) -> bool:
    """Whether `parts`, below the home, is exactly a path sandbox_tool_argv binds for a tool."""
    match parts:
        case (".rustup", "toolchains", _, sub):
            return sub in long_context_harness._RUST_SUBDIRS
        case (".nvm", "versions", "node", _, "bin", name):
            return name in long_context_harness._STANDALONE_TOOLS
        case (".nvm", "versions", "node", _, "lib", "node_modules", name):
            return not name.startswith((".", "@"))
        case (".nvm", "versions", "node", _, "lib", "node_modules", scope, name):
            return scope.startswith("@") and not name.startswith(".")
        case (".nvm", "versions", "node", _, "lib", "node_modules", scope, package, "bin", "claude.exe"):
            return scope.startswith("@") and not package.startswith(".")  # one native file
        case (".bun", "install", "global", "node_modules", scope, package, name):  # one native file
            return scope.startswith("@") and not package.startswith(".") and name in long_context_harness._STANDALONE_TOOLS
    return False


def _source_problem(source: str, home: Path) -> str | None:
    """Why binding `source` could show `home`. Only `source` is ever resolved, never `home`."""
    if source == "/dev/null":  # hides a private file
        return None
    if not source.startswith("/"):
        return "a relative mount source"

    def check(name: str) -> str | None:
        path = Path(os.path.normpath("/" + name.lstrip("/")))  # normpath keeps a leading //
        if path.is_relative_to("/proc") or path.is_relative_to("/dev"):
            return "a mount of /proc or /dev"
        if home.is_relative_to(path):
            return "a mount of the home or a folder above it"
        if path.is_relative_to(home) and not _is_tool_path(path.relative_to(home).parts):
            return "a mount from inside the home that is not a tool"
        return None

    problem = check(source)  # by name first, so a private path is refused without touching it
    if problem is not None:
        return problem
    try:
        return check(os.path.realpath(source, strict=True))
    except OSError:
        return "a missing mount source"  # even for -try, because it could appear before the launch


def _mount_problem(argv: list[str], home: Path) -> str | None:
    """Why launching bwrap with `argv` could show `home`, as a fixed reason, or None.

    Reads the options in order up to `--` and refuses anything it cannot check. A link or
    folder changed between this check and the launch is not caught."""
    private_processes = False
    index = 1
    while index < len(argv) and argv[index] != "--":
        option = argv[index]
        if option in _BWRAP_BIND_OPTIONS:
            count = 2
        elif option in _BWRAP_PLAIN_OPTIONS and option in long_context_harness._BWRAP_OPTIONS:
            count = long_context_harness._BWRAP_OPTIONS[option]
        else:
            return "an unknown option"
        values = argv[index + 1 : index + 1 + count]
        if len(values) < count or "--" in values:
            return "a missing value"
        if option in _BWRAP_BIND_OPTIONS:
            problem = _source_problem(values[0], home)
            if problem is not None:
                return problem
        private_processes = private_processes or option in ("--unshare-all", "--unshare-pid")
        index += 1 + count
    if index >= len(argv):
        return "no -- before the command"
    # Otherwise /proc/<pid>/root of a host process shows the host's files.
    return None if private_processes else "a shared process list"


_REAL_POPEN = subprocess.Popen


def _refuse_unsafe_bwrap(args, home: Path) -> None:
    """Fail, with a fixed reason and no paths, unless `args` is safe to start."""
    words = [args] if isinstance(args, (str, bytes, os.PathLike)) else list(args)
    words = [os.fsdecode(word) for word in words]
    if words and os.path.basename(words[0]) == "bwrap" and not isinstance(args, (str, bytes, os.PathLike)):
        problem = _mount_problem(words, home)
    else:  # bwrap started any other way, such as by a shell, cannot be checked
        problem = "bwrap started indirectly" if any("bwrap" in os.path.basename(word) for word in words) else None
    if problem is not None:
        pytest.fail(f"refused to start bwrap: {problem}", pytrace=False)


@pytest.fixture(autouse=True)
def checked_bwrap_launches(monkeypatch):
    """Check every bwrap command as it starts. subprocess.run and the harness use this same Popen."""
    home = Path(pwd.getpwuid(os.getuid()).pw_dir)

    class CheckedPopen(_REAL_POPEN):
        def __init__(self, args, *rest, **kwargs):
            _refuse_unsafe_bwrap(args, home)
            super().__init__(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", CheckedPopen)


@pytest.fixture
def tmp_path():
    """Always outside the real home. A gate's scratch folder is inside it, and mounting a
    sandbox workspace from there would be refused."""
    with tempfile.TemporaryDirectory(prefix="cuteafd-test-", dir="/tmp", ignore_cleanup_errors=True) as path:
        yield Path(path)


FAKE_HOME = "/fake-homes/user"  # a name only: never created


def _problem(*options: str, home: str = FAKE_HOME, command: tuple[str, ...] = ("--", "true")) -> str | None:
    """Check made-up options. Nothing here is ever run."""
    return _mount_problem(["bwrap", "--unshare-all", *options, *command], Path(home))


HOME_MOUNT = "a mount of the home or a folder above it"
PRIVATE_MOUNT = "a mount from inside the home that is not a tool"


@pytest.mark.parametrize("option", sorted(_BWRAP_BIND_OPTIONS))
def test_mount_check_covers_every_bind_type(tmp_path, option):
    assert len(_BWRAP_BIND_OPTIONS) == 6
    assert _problem(option, str(tmp_path), "/x") is None
    for source, problem in (
        (FAKE_HOME, HOME_MOUNT), ("/fake-homes", HOME_MOUNT), ("/", HOME_MOUNT), ("//", HOME_MOUNT),
        ("//fake-homes/user", HOME_MOUNT), ("/fake-homes/user/", HOME_MOUNT),
        ("/fake-homes/other/..", HOME_MOUNT), ("/fake-homes/other/../user/.fake", PRIVATE_MOUNT),
        (f"{FAKE_HOME}/.fake", PRIVATE_MOUNT), (f"{FAKE_HOME}/work/folder", PRIVATE_MOUNT),
        ("/proc/1/root", "a mount of /proc or /dev"), ("/dev", "a mount of /proc or /dev"),
        ("fake-homes", "a relative mount source"), (str(tmp_path / "absent"), "a missing mount source"),
        # Outside the home, so only its missing source is refused.
        ("/fake-homes/user2", "a missing mount source"),
    ):
        assert _problem(option, source, "/x") == problem, source


def test_mount_check_resolves_links_but_never_the_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    similar = tmp_path / "home2"
    private = home / ".fake"
    for folder in (private, similar):
        folder.mkdir(parents=True)
    for name, target in (("to-home", home), ("to-parent", tmp_path), ("to-private", private), ("to-similar", similar)):
        (tmp_path / name).symlink_to(target)
    tool = home / ".rustup/toolchains/fake/lib"
    tool.parent.mkdir(parents=True)
    tool.symlink_to(private)
    resolved = []
    real = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda path, **kw: resolved.append(str(path)) or real(path, **kw))
    for source, problem in (("to-home", HOME_MOUNT), ("to-parent", HOME_MOUNT), ("to-private", PRIVATE_MOUNT),
                            ("to-private/../..", HOME_MOUNT), ("home/.rustup/toolchains/fake/lib", PRIVATE_MOUNT),
                            ("to-similar", None), ("home2", None)):
        assert _problem("--ro-bind", f"{tmp_path}/{source}", "/x", home=str(home)) == problem, source
    resolved.clear()
    for source in (home, private, tmp_path):
        assert _problem("--ro-bind", str(source), "/x", home=str(home)) is not None
    assert resolved == []  # refused by name, without resolving anything


@pytest.mark.parametrize("parts,allowed", [
    (".rustup/toolchains/fake/bin", True), (".rustup/toolchains/fake/lib", True),
    (".rustup/toolchains/fake/libexec", True), (".nvm/versions/node/v1/bin/node", True),
    (".nvm/versions/node/v1/lib/node_modules/codex", True), (".nvm/versions/node/v1/lib/node_modules/@org/cli", True),
    (".nvm/versions/node/v1/lib/node_modules/@org/cli/bin/claude.exe", True),
    (".nvm/versions/node/v1/lib/node_modules/@org/cli/bin", False),
    (".nvm/versions/node/v1/lib/node_modules/@org/cli/bin/other", False),
    (".bun/install/global/node_modules/@org/cli/claude", True),
    (".bun/install/global/node_modules/@org/cli", False), (".bun/install/global/node_modules/@org/cli/other", False),
    (".bun/install/global/node_modules/cli/bin/claude", False), (".bun/install/global/node_modules/@org/.fake/claude", False),
    (".bun/install/global/node_modules", False), (".bun/bin/claude", False),
    (".rustup", False), (".rustup/toolchains/fake", False), (".rustup/toolchains/fake/etc", False),
    (".rustup/toolchains/fake/lib/sub", False), (".nvm/versions/node/v1", False), (".nvm/versions/node/v1/bin", False),
    (".nvm/versions/node/v1/bin/other", False), (".nvm/versions/node/v1/lib/node_modules", False),
    (".nvm/versions/node/v1/lib/node_modules/@org", False), (".nvm/versions/node/v1/lib/node_modules/.fake", False),
    (".local", False), (".config", False), (".cache", False), (".bun", False), (".cargo", False),
])
def test_mount_check_allows_only_exact_tool_paths_in_the_home(tmp_path, parts, allowed):
    path = tmp_path / parts
    path.mkdir(parents=True)
    assert _problem("--ro-bind", str(path), "/x", home=str(tmp_path)) == (None if allowed else PRIVATE_MOUNT)


def test_mount_check_reads_options_in_order_and_refuses_what_it_cannot_check(tmp_path, monkeypatch):
    source = str(tmp_path)
    # Every option the harness uses is known, with its value count. --setenv's values and the
    # command are not options, even when they look like mounts.
    assert set(long_context_harness._BWRAP_OPTIONS) == _BWRAP_PLAIN_OPTIONS | {"--bind", "--ro-bind"}
    assert _problem("--setenv", "--ro-bind", "/") is None
    assert _problem("--ro-bind", "/dev/null", "/x", "--proc", "/proc") is None
    assert _problem(command=("--", "--bind", "/", "/x", "--fake-option")) is None
    for option in ("--fake-option", "--args", "--overlay-src", "--overlay", "--tmp-overlay", "--ro-overlay",
                   "--bind-fd", "--ro-bind-fd", "--file", "--bind-data", "--ro-bind-data", "--share-net", "/x"):
        assert _problem(option, "3", "/x") == "an unknown option", option
    # Adding an option to the harness does not make this check trust it.
    monkeypatch.setitem(long_context_harness._BWRAP_OPTIONS, "--overlay-src", 1)
    assert _problem("--overlay-src", "/") == "an unknown option"
    assert _problem("--ro-bind", source, "/x", "--hostname") == "a missing value"
    assert _problem("--ro-bind", source) == "a missing value"
    assert _problem("--ro-bind", source, command=()) == "a missing value"
    assert _problem("--ro-bind", source, "/x", command=()) == "no -- before the command"
    argv = ["bwrap", "--proc", "/proc", "--", "true"]
    assert _mount_problem(argv, Path(FAKE_HOME)) == "a shared process list"
    for option in ("--unshare-all", "--unshare-pid"):
        assert _mount_problem(["bwrap", option, *argv[1:]], Path(FAKE_HOME)) is None


@pytest.mark.parametrize("launch", ["run", "popen", "run_shell", "shell text", "another program"])
def test_every_bwrap_launch_is_checked_before_it_starts(tmp_path, monkeypatch, launch):
    # bwrap itself refuses this option, so nothing could run even without the check.
    argv = ["bwrap", "--fake-option"]
    started = []
    real_init = _REAL_POPEN.__init__
    monkeypatch.setattr(_REAL_POPEN, "__init__",
                        lambda self, *a, **k: started.append(True) or real_init(self, *a, **k))
    sandbox = WorkspaceSandbox(tmp_path / "sb")
    monkeypatch.setattr(sandbox, "bwrap_argv", lambda inner: argv)
    start = {
        "run": lambda: subprocess.run(argv, capture_output=True, timeout=15),
        "popen": lambda: subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).wait(15),
        "run_shell": lambda: sandbox.execute_tool("run_shell", {"command": "true"}),
        "shell text": lambda: subprocess.run("/usr/bin/bwrap --fake-option", shell=True, capture_output=True, timeout=15),
        "another program": lambda: subprocess.run(["env", *argv], capture_output=True, timeout=15),
    }[launch]
    with pytest.raises(pytest.fail.Exception, match="^refused to start bwrap: ") as refused:
        start()
    assert refused.value.pytrace is False and started == []


def test_sandbox_answers_never_expose_output(tmp_path):
    """A check that fails while holding the output leaves no copy in the failure or its frames."""
    secret_file = _plant_fake_secret(tmp_path)

    def broken(output):
        held = output
        raise ValueError(held)

    with pytest.raises(pytest.fail.Exception) as failed:
        _sandbox_answers(secret_file.read_text, broken=broken)
    assert failed.value.pytrace is False
    # pytest would also print a chained exception's frames and their variables.
    assert failed.value.__context__ is None and failed.value.__cause__ is None

    def leaked():
        secret = secret_file.read_text()
        shown = [str(failed.value), repr(failed.value.args)]
        traceback = failed.value.__traceback__
        while traceback is not None:
            shown.append(repr(traceback.tb_frame.f_locals))
            traceback = traceback.tb_next
        return any(secret in text for text in shown)

    exposed = leaked()
    assert not exposed, "the failure still holds the output"
    assert _sandbox_answers(lambda: "output", found=lambda out: "put" in out) == {"found": True}


def test_sandbox_containment(tmp_path):
    sb = WorkspaceSandbox(tmp_path / "sb")
    assert "Wrote" in sb.execute_tool("write_file", {"path": "a/b.txt", "content": "hello\nworld\n"})
    assert "1: hello" in sb.execute_tool("read_file", {"path": "a/b.txt"})
    assert "escapes sandbox" in sb.execute_tool("read_file", {"path": "../outside.txt"})
    assert "absolute paths" in sb.execute_tool("write_file", {"path": "/tmp/evil.txt", "content": "x"})
    # The policy matches names anywhere in a command, so these need no path and read nothing.
    for command in ("echo openrouter-key", "echo open-router-fake"):
        answers = _sandbox_answers(lambda: sb.execute_tool("run_shell", {"command": command}), rejected=_rejected)
        assert answers["rejected"], "the sandbox policy did not reject a secret's name"


def test_sse_reasoning_delta_no_duplication():
    delta_both = {
        "reasoning": "hello ",
        "reasoning_details": [{"type": "reasoning.text", "text": "hello "}],
    }
    assert _extract_sse_reasoning_delta(delta_both) == "hello "
    assert _extract_sse_reasoning_delta({"reasoning_details": [{"type": "reasoning.summary", "summary": "sum"}]}) == "sum"


def test_cut_at_message_boundary_never_orphans_tool_calls():
    est = _FakeEstimator()
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u" * 400},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a"}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "x" * 1200},
        {"role": "assistant", "content": "done " * 200},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "run_shell", "arguments": {"command": "ls"}}}],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "run_shell", "content": "y" * 2000},
    ]
    trimmed, _, _ = cut_at_message_boundary(msgs, None, est, target_tokens=450, min_tokens=300, max_tokens=600)
    assert trimmed[-1]["role"] in ("tool", "assistant")
    if trimmed[-1]["role"] == "assistant":
        assert not trimmed[-1].get("tool_calls")


def test_reproduction_script_sanitizer_has_zero_privacy_hits():
    import py_compile
    import tempfile

    corpus_dir = REPO_ROOT / "scripts/corpus"
    for fname in ("long_context_specs.py", "long_context_harness.py", "long_context_bank.py"):
        raw = (corpus_dir / fname).read_text(encoding="utf-8")
        sanitized = sanitize_reproduction_script(fname, raw)
        hits = scan_text_for_privacy_and_secrets(sanitized)
        assert hits == [], f"Sanitized {fname} still has privacy hits: {hits}"
        # Confirm sanitized script is still syntactically valid Python
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tf:
            tf.write(sanitized)
            tf.flush()
            py_compile.compile(tf.name, doraise=True)


def test_privacy_and_secret_scanner():
    assert scan_text_for_privacy_and_secrets("clean text with code x = 1") == []
    # Secrets
    assert "secret:openrouter_key" in scan_text_for_secrets("key = sk-or-v1-abcdef1234567890abcdef")
    assert "secret:hf_token" in scan_text_for_secrets("tok = hf_abcdefghijklmnopqrstuvwxyz")
    assert "secret:github_pat" in scan_text_for_secrets("ghp_1234567890abcdefghij1234567890")
    assert "secret:aws_access_key" in scan_text_for_secrets("AKIAIOSFODNN7EXAMPLE")
    assert "secret:bearer_secret" in scan_text_for_secrets("Authorization: Bearer abcdef1234567890abcdef1234")
    assert "literal:custom" in scan_text_for_secrets("oops my_super_secret_val_99", [("custom", "my_super_secret_val_99")])
    # TJ-private hostnames, username, paths, handles, internals, emails
    real_host = socket.gethostname()
    for bad, prefix in [
        ("running on raptor today", "privacy:private_hostname"),
        (f"host is {real_host} here", "privacy:private_hostname"),
        ("copied to maxq and sparknest", "privacy:private_hostname"),
        ("nodes ostrich dodo emu kiwi rhea moa kakapo cassowary", "privacy:private_hostname"),
        ("file at /home/tj/foo", "privacy:home_tj_path"),
        ("drwxrwxr-x 1 tj tj 120 Nov 28 work", "privacy:host_username_tj"),
        ("owner is tj in output", "privacy:host_username_tj"),
        ("cd ~/Developer/project", "privacy:dev_dir_path"),
        ("see Developer/cuteafd/README", "privacy:dev_dir_path"),
        ("repo wrldsuksgo2mars/panel", "privacy:private_handle"),
        ("github.com/tpurtell/x", "privacy:private_handle"),
        ("run hwlock and wip.sh on sparkinfer", "privacy:cuteafd_internal"),
        ("contact alice@example.com for details", "privacy:email_address"),
    ]:
        hits = scan_text_for_privacy_and_secrets(bad)
        assert any(h.startswith(prefix) for h in hits), f"Expected {prefix} for {bad!r}, got {hits}"


def test_quality_gate_rejects_degenerate_and_accepts_valid():
    spec_ag = CASES_BY_ID["lc-16k-cal-01"]
    # Degenerate trace: empty content + huge reasoning + 4 tool calls on empty workspace
    degen = {
        "token_count_estimate": 16500,
        "has_reasoning": True,
        "reasoning_chars": 30000,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "build"},
            {"role": "assistant", "content": "", "reasoning_content": "x" * 30000},
        ],
    }
    defects = check_trace_quality(degen, spec_ag)
    assert any("degenerate" in d for d in defects)
    assert any("tool calls" in d for d in defects)
    assert any("failing-then-passing" in d for d in defects)

    # Valid agentic trace (fail->pass cycle)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "p1"}]
    for i in range(10):
        msgs.append({
            "role": "assistant", "content": "", "reasoning_content": "plan " * 20,
            "tool_calls": [{"id": f"w{i}", "type": "function", "function": {"name": "write_file", "arguments": {"path": f"f{i}.cpp", "content": "int x;"}}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"w{i}", "name": "write_file", "content": "Wrote file"})
    for i, out in enumerate(["exit_code=1\nFAILED test_ring", "exit_code=0\nAll tests OK", "exit_code=0\nAll 20 tests OK"]):
        msgs.append({
            "role": "assistant", "content": "", "reasoning_content": "run tests " * 10,
            "tool_calls": [{"id": f"s{i}", "type": "function", "function": {"name": "run_shell", "arguments": {"command": "./test"}}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"s{i}", "name": "run_shell", "content": out})
    msgs.append({"role": "assistant", "content": "All tests pass.", "reasoning_content": "done " * 10})
    good_ag = {"token_count_estimate": 16200, "has_reasoning": True, "reasoning_chars": 1500, "messages": msgs}
    assert check_trace_quality(good_ag, spec_ag) == []

    # Valid agentic trace (first-try green code with >=4 real build/test runs with output)
    msgs_4pass = [{"role": "system", "content": "sys"}, {"role": "user", "content": "p1"}]
    for i in range(10):
        msgs_4pass.append({
            "role": "assistant", "content": "", "reasoning_content": "plan " * 20,
            "tool_calls": [{"id": f"w{i}", "type": "function", "function": {"name": "write_file", "arguments": {"path": f"f{i}.cpp", "content": "int x;"}}}],
        })
        msgs_4pass.append({"role": "tool", "tool_call_id": f"w{i}", "name": "write_file", "content": "Wrote file"})
    for i in range(4):
        msgs_4pass.append({
            "role": "assistant", "content": "", "reasoning_content": "run tests " * 10,
            "tool_calls": [{"id": f"s{i}", "type": "function", "function": {"name": "run_shell", "arguments": {"command": "./test"}}}],
        })
        msgs_4pass.append({"role": "tool", "tool_call_id": f"s{i}", "name": "run_shell", "content": f"exit_code=0\nAll {10 + i} tests OK"})
    msgs_4pass.append({"role": "assistant", "content": "All tests pass.", "reasoning_content": "done " * 10})
    good_4pass = {"token_count_estimate": 16200, "has_reasoning": True, "reasoning_chars": 1500, "messages": msgs_4pass}
    assert check_trace_quality(good_4pass, spec_ag) == []

    # Wiki QA gate rejects 1-turn QA, accepts 3-turn QA
    spec_wk = CASES_BY_ID["lc-16k-cal-06"]
    one_turn = {
        "token_count_estimate": 16000, "has_reasoning": True, "reasoning_chars": 1000,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "doc + q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r" * 300},
        ],
    }
    assert any(">=3" in d for d in check_trace_quality(one_turn, spec_wk))
    three_turn = {
        "token_count_estimate": 16000, "has_reasoning": True, "reasoning_chars": 1000,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "doc + q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r" * 300},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2", "reasoning_content": "r" * 300},
            {"role": "user", "content": "q3"},
            {"role": "assistant", "content": "a3", "reasoning_content": "r" * 300},
        ],
    }
    assert check_trace_quality(three_turn, spec_wk) == []


def test_bwrap_run_shell_isolation(tmp_path):
    """Verify OS-level bwrap --unshare-all blocks host secrets, /mnt/sparknest, and network.

    The only secret is a fake one in a fake home that the same command can read outside the sandbox."""
    sb = WorkspaceSandbox(tmp_path / "bwrap_sb")

    def shell(command, **checks):
        return _sandbox_answers(lambda: sb.execute_tool("run_shell", {"command": command}), **checks)

    host_home = tmp_path / "host_home"
    secret_file = _plant_fake_secret(host_home)
    for command in (f"cat {secret_file}", f"cat {host_home}/.config/cute*/secrets/*"):
        outside = _sandbox_answers(lambda: _read_without_sandbox(command), secret=_holds(secret_file))
        assert outside["secret"], "the fake secret must be readable without the sandbox"
        inside = shell(command, secret=_holds(secret_file), failed=lambda out: "exit_code=1" in out,
                       missing=lambda out: "No such file or directory" in out)
        assert not inside["secret"], "the sandbox showed the fake host secret"
        assert inside["failed"] and inside["missing"], "the sandbox did not hide the fake host file"

    nest = shell("ls /mnt/sparknest", failed=lambda out: "exit_code=2" in out or "exit_code=1" in out,
                 missing=lambda out: "No such file or directory" in out)
    assert nest["failed"] and nest["missing"], "the sandbox did not hide /mnt/sparknest"

    net = shell(
        "python3 -c \"import urllib.request; urllib.request.urlopen('https://example.com', timeout=5)\"",
        failed=lambda out: "exit_code=1" in out,
        blocked=lambda out: "URLError" in out or "gaierror" in out or "OSError" in out,
    )
    assert net["failed"] and net["blocked"], "the sandbox did not block the network"

    tools = shell(
        "python3 -c 'print(2+2)' && node -e 'console.log(3+3)' && go version && rustc --version && g++ --version | head -n1",
        ran=lambda out: "exit_code=0" in out, printed=lambda out: "4" in out and "6" in out,
    )
    assert tools["ran"] and tools["printed"], "a sandbox tool did not run"

    # ls -la, id, and hostname must show neutral 'user' / 'sandbox', never host username or hostname
    sb.execute_tool("write_file", {"path": "sample.txt", "content": "ok\n"})
    names = shell("id && hostname && ls -la", ran=lambda out: "exit_code=0" in out, user=lambda out: "(user)" in out,
                  host=lambda out: "sandbox" in out, hidden=_hides_host_names)
    assert names["ran"] and names["user"] and names["host"], "the sandbox did not use its neutral names"
    assert names["hidden"], "the sandbox showed the host's user or host name"


def test_cli_bwrap_ephemeral_cred_isolation(tmp_path):
    """Verify Codex & Claude bwrap wrappers never expose the real home, a host home's logins, secrets,
    ~/.ssh or HF token, host username/hostname, or /mnt/sparknest, and delete temp cred copies.

    The logins and secrets are fakes in a fake host home. checked_bwrap_launches keeps both
    launches, including the version check, away from the real home."""
    sb = WorkspaceSandbox(tmp_path / "cli_sb")
    login_home = _fake_login_home(tmp_path / "login_home")  # never the real login
    secret_file = _plant_fake_secret(login_home)
    hidden = [login_home, login_home / ".claude", login_home / ".codex", secret_file.parent.parent,
              _write(login_home / ".ssh/fake", "fake").parent,
              _write(login_home / ".cache/huggingface/fake", "fake").parent]
    assert all(path.is_dir() for path in hidden)
    outside = _sandbox_answers(lambda: _read_without_sandbox(f"cat {secret_file}"), secret=_holds(secret_file))
    assert outside["secret"], "the fake secret must be readable without the sandbox"
    probe = f"cat {secret_file} 2>/dev/null; " + "".join(
        f"test ! -e {path} && " for path in (*hidden, "/mnt/sparknest")
    ) + "id && hostname && ls -la && echo EPHEMERAL_ISOLATED_OK"

    def launch(cmd):
        proc = subprocess.run(cmd, env={}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
        return f"exit_code={proc.returncode}\n{proc.stdout}{proc.stderr}"

    for cli_kind in ("codex", "claude"):
        with ephemeral_cli_cred_dir(sb.root, cli_kind, host_home=login_home) as cred_dir:
            assert cred_dir.is_dir()
            names = {p.name for p in cred_dir.iterdir()}
            if cli_kind == "codex":
                assert names <= {"auth.json", "config.toml"}
            else:
                assert names <= {".credentials.json", ".claude.json"}
            cmd = build_cli_bwrap_argv(
                sandbox_root=sb.root, cred_dir=cred_dir, cli_kind=cli_kind, inner_cmd=["/bin/bash", "-c", probe]
            )
            answers = _sandbox_answers(
                lambda: launch(cmd), secret=_holds(secret_file), ran=lambda out: out.startswith("exit_code=0\n"),
                isolated=lambda out: "EPHEMERAL_ISOLATED_OK" in out, user=lambda out: "(user)" in out,
                hidden=_hides_host_names,
            )
            assert not answers["secret"], "the CLI sandbox showed the fake host secret"
            assert answers["ran"] and answers["isolated"], "the CLI sandbox did not hide the fake host home"
            assert answers["user"] and answers["hidden"], "the CLI sandbox showed the host's user or host name"

            ver_cmd = build_cli_bwrap_argv(
                sandbox_root=sb.root, cred_dir=cred_dir, cli_kind=cli_kind, inner_cmd=[cli_kind, "--version"]
            )
            version = _sandbox_answers(lambda: launch(ver_cmd), ran=lambda out: out.startswith("exit_code=0\n"))
            assert version["ran"], "the CLI did not start inside its sandbox"
        # After context exit, ephemeral credential directory must be completely deleted
        assert not cred_dir.exists()


FAKE_SECRET = "FAKE-PRIVATE-VALUE"
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="needs bubblewrap")


def _write(path: Path, text: str, mode: int = 0o644) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)
    return path


def _fake_native(path: Path, marker: str) -> Path:
    """A native executable (sh) that can tell which copy it is: `node script` runs the script."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(Path(os.path.realpath("/bin/sh")).read_bytes() + f"\n{marker}".encode())
    path.chmod(0o755)
    return path


CLI_SCRIPT = '#!/usr/bin/env node\necho "cli={marker} node=$(tail -n1 /proc/$$/exe)"\n'


def _fake_nvm(home: Path, version: str) -> Path:
    """An nvm prefix with node, codex, npm and another global package, all with private config."""
    prefix = home / ".nvm/versions/node" / version
    _fake_native(prefix / "bin/node", f"nvm-{version}")
    modules = prefix / "lib/node_modules"
    _write(modules / "@openai/codex/bin/codex.js", CLI_SCRIPT.format(marker=f"nvm-{version}"), 0o755)
    (prefix / "bin/codex").symlink_to("../lib/node_modules/@openai/codex/bin/codex.js")
    for private in (prefix / "etc/npmrc", modules / "npm/.npmrc", modules / "other/.npmrc", home / ".npmrc"):
        _write(private, FAKE_SECRET)
    return prefix


def _fake_rustup(home: Path, toolchain: str = "stable-fake") -> tuple[Path, Path]:
    """rustup proxies in ~/.cargo/bin and the toolchain they stand for."""
    root = home / ".rustup/toolchains" / toolchain
    for tool in ("rustc", "rustdoc", "cargo-clippy"):
        _write(root / "bin" / tool, f"#!/bin/sh\necho {tool}={toolchain}\n", 0o755)
    _write(root / "bin/cargo", f"#!/bin/sh\necho cargo={toolchain}\nrustc\nrustdoc\ncargo-clippy\n", 0o755)
    _write(root / "lib/librustc.so", "library\n")
    for private in ("etc/config", "share/notes", "lib/rustlib/.cargo/credentials.toml", "lib/rustlib/a/b/.npmrc"):
        _write(root / private, FAKE_SECRET)
    proxies = home / ".cargo/bin"
    _write(proxies / "rustup", f'#!/bin/sh\n[ "$1" = which ] && echo "{root}/bin/$2"\n', 0o755)
    for tool in ("rustc", "cargo", "rustdoc"):
        (proxies / tool).symlink_to("rustup")
    return root, proxies


def _run_in_tools_sandbox(tool_argv: list[str], command: str, system: Path | None = None) -> str:
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--clearenv"]
    for root in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(root).exists():
            argv += ["--ro-bind", root, root]
    path = f"{SANDBOX_TOOLS_ROOT}/bin:/usr/bin:/bin"
    if system is not None:
        argv += ["--ro-bind", str(system), str(system)]
        path = f"{SANDBOX_TOOLS_ROOT}/bin:{system}/bin:/usr/bin:/bin"
    argv += ["--proc", "/proc", "--dev", "/dev", *tool_argv, "--setenv", "PATH", path]
    proc = subprocess.run(
        [*argv, "--", "/bin/bash", "-c", command],
        env={}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


# Lists what is exposed, then fails if the fake secret can be read anywhere in it.
SCAN = f"find {SANDBOX_TOOLS_ROOT} -type f; ! grep -rasq {FAKE_SECRET} {SANDBOX_TOOLS_ROOT}"


@needs_bwrap
def test_sandbox_tools_expose_only_node_and_the_cli_package(tmp_path):
    home = tmp_path / "home/someone"
    prefix = _fake_nvm(home, "v1.0.0")
    selected = select_host_tools(("node", "codex", "missing"), home=home, host_path=f"{prefix}/bin")
    argv = sandbox_tool_argv(selected, home=home)
    package = f"{SANDBOX_TOOLS_ROOT}/lib/node_modules/@openai/codex"
    assert argv == [
        "--tmpfs", SANDBOX_TOOLS_ROOT,
        "--ro-bind", str(prefix / "bin/node"), f"{SANDBOX_TOOLS_ROOT}/bin/node",
        "--ro-bind", str(prefix / "lib/node_modules/@openai/codex"), package,
        "--symlink", f"{package}/bin/codex.js", f"{SANDBOX_TOOLS_ROOT}/bin/codex",
        "--remount-ro", SANDBOX_TOOLS_ROOT,
    ]
    # A package installed later stays out of view too.
    _write(prefix / "lib/node_modules/later/.npmrc", FAKE_SECRET)
    read_only = " && ".join(
        f"! touch {d}/x 2>/dev/null" for d in (package, SANDBOX_TOOLS_ROOT, f"{SANDBOX_TOOLS_ROOT}/bin")
    )
    out = _run_in_tools_sandbox(argv, f"test ! -e {home} && {read_only} && {SCAN}")
    assert sorted(out.split()) == [f"{SANDBOX_TOOLS_ROOT}/bin/node", f"{package}/bin/codex.js"]


@needs_bwrap
def test_sandbox_tools_hide_private_config_at_any_depth_and_through_links(tmp_path):
    home = tmp_path / "home"
    prefix = _fake_nvm(home, "v1.0.0")
    toolchain, proxies = _fake_rustup(home)
    package = prefix / "lib/node_modules/@openai/codex"
    for private in (
        ".npmrc", "node_modules/dep/.npmrc", "node_modules/dep/deep/er/.env.local",
        "node_modules/dep/etc/npmrc", "node_modules/dep/.Codex/history.txt", "a/b/c/d/.npmrc",
        "plain/linked.txt", "plain/linked-dir/inner/settings.txt",
    ):
        _write(package / private, FAKE_SECRET)
    (package / ".netrc").symlink_to("plain/linked.txt")
    (package / "a/.config").symlink_to("../plain/linked-dir")
    (package / "harmless-name").symlink_to("a/b/c/d/.npmrc")
    (package / "linkdir").symlink_to("a/b")
    os.link(package / ".npmrc", package / "plain/hard-linked.txt")
    (package / ".pypirc").symlink_to("does-not-exist")
    # A private link in one tree to an ordinary file in another.
    _write(toolchain / "lib/ordinary.txt", FAKE_SECRET)
    (package / "npmrc").symlink_to(toolchain / "lib/ordinary.txt")
    _write(package / "sdk/credentials/chain.js", "code\n")

    selected = select_host_tools(
        ("node", "codex", "rustc", "cargo"), home=home, host_path=f"{prefix}/bin:{proxies}:/usr/bin:/bin"
    )
    check = (
        f"cat {SANDBOX_TOOLS_ROOT}/lib/node_modules/@openai/codex/sdk/credentials/chain.js && "
        f"test -e {SANDBOX_TOOLS_ROOT}/rust/lib/librustc.so && "
        f"test ! -e {SANDBOX_TOOLS_ROOT}/rust/etc && test ! -e {SANDBOX_TOOLS_ROOT}/rust/share && "
        "codex >/dev/null && "
    )
    out = _run_in_tools_sandbox(sandbox_tool_argv(selected, home=home), check + SCAN)
    assert out.startswith("code\n")
    # Config added between launches, with the same selection, is hidden at the next launch.
    _write(package / "node_modules/new-dep/.npmrc", FAKE_SECRET)
    _write(toolchain / "lib/new/.npmrc", FAKE_SECRET)
    _run_in_tools_sandbox(sandbox_tool_argv(selected, home=home), check + SCAN)


def test_sandbox_tools_refuse_what_cannot_be_hidden(tmp_path):
    home = tmp_path / "home"
    prefix = _fake_nvm(home, "v1.0.0")
    package = prefix / "lib/node_modules/@openai/codex"
    selected = select_host_tools(("node", "codex"), home=home, host_path=f"{prefix}/bin")

    link = package / "deep/.npmrc"
    link.parent.mkdir()
    for target, reason in ((home / ".npmrc", "outside"), (package, "outside"), (link, "cannot check")):
        link.symlink_to(target)
        with pytest.raises(SandboxToolError, match=reason):
            sandbox_tool_argv(selected, home=home)
        link.unlink()

    if os.getuid() != 0:
        link.parent.chmod(0)
        try:
            with pytest.raises(SandboxToolError, match="cannot check"):
                sandbox_tool_argv(selected, home=home)
        finally:
            link.parent.chmod(0o755)

    # A bound tree that is itself a link would expose whatever it points to.
    toolchain, proxies = _fake_rustup(home)
    rust = select_host_tools(("rustc",), home=home, host_path=f"{proxies}:/usr/bin:/bin")
    (toolchain / "lib").rename(toolchain / "moved")
    (toolchain / "lib").symlink_to(home)
    with pytest.raises(SandboxToolError, match="link to another directory"):
        sandbox_tool_argv(rust, home=home)


@pytest.mark.parametrize("error", [SandboxToolError("cannot hide it"), PermissionError("unreadable")])
def test_run_shell_refusal_is_not_returned_as_tool_output(tmp_path, monkeypatch, error):
    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(long_context_harness, "sandbox_tool_argv", refuse)
    with pytest.raises(SandboxToolError):
        WorkspaceSandbox(tmp_path / "sb").execute_tool("run_shell", {"command": "true"})


@needs_bwrap
@pytest.mark.parametrize(
    ("node_from", "cli_from"),
    [("v1.0.0", "v1.0.0"), ("v1.0.0", "v2.0.0"), ("v2.0.0", "v1.0.0"), ("v1.0.0", "brew"), ("brew", "v1.0.0"), ("brew", "brew")],
)
def test_sandbox_runs_the_exact_node_and_cli_the_host_selects(tmp_path, monkeypatch, node_from, cli_from):
    """Every install has both tools, so any wrong lookup order would run a different copy."""
    home, brew = tmp_path / "home", tmp_path / "brew"
    installs = {version: _fake_nvm(home, version) for version in ("v1.0.0", "v2.0.0")}
    _fake_native(brew / "Cellar/node/bin/node", "brew")
    _write(brew / "lib/node_modules/@openai/codex/bin/codex.js", CLI_SCRIPT.format(marker="brew"), 0o755)
    (brew / "bin").mkdir()
    (brew / "bin/node").symlink_to("../Cellar/node/bin/node")
    (brew / "bin/codex").symlink_to("../lib/node_modules/@openai/codex/bin/codex.js")
    installs["brew"] = brew
    monkeypatch.setattr(
        long_context_harness, "_SANDBOX_SYSTEM_ROOTS", ("/usr", "/bin", "/lib", "/lib64", str(brew))
    )
    shims = tmp_path / "shims"
    shims.mkdir()
    (shims / "node").symlink_to(installs[node_from] / "bin/node")
    (shims / "codex").symlink_to(installs[cli_from] / "bin/codex")
    selected = select_host_tools(("node", "codex"), home=home, host_path=f"{shims}:{brew}/bin:/usr/bin:/bin")

    label = {"v1.0.0": "nvm-v1.0.0", "v2.0.0": "nvm-v2.0.0", "brew": "brew"}
    child = r"printf '#!/usr/bin/env node\ntail -n1 /proc/$$/exe; echo\n' > /dev/shm/c; chmod +x /dev/shm/c"
    out = _run_in_tools_sandbox(
        sandbox_tool_argv(selected, home=home),
        f"{SANDBOX_TOOLS_ROOT}/bin/codex; codex; {child}; /dev/shm/c; bash -c /dev/shm/c; "
        "node -c 'tail -n1 /proc/$$/exe; echo'",
        system=brew,
    )
    cli = f"cli={label[cli_from]} node={label[node_from]}"
    assert out.split("\n")[:-1] == [cli, cli, *[label[node_from]] * 3]


@needs_bwrap
def test_sandbox_rust_tools_and_their_children_use_the_rustup_toolchain(tmp_path, monkeypatch):
    home, decoy = tmp_path / "home", tmp_path / "decoy"
    _, proxies = _fake_rustup(home)
    for tool in ("rustc", "cargo", "rustdoc", "cargo-clippy"):
        _write(decoy / "bin" / tool, "#!/bin/sh\necho wrong\n", 0o755)
    host_path = f"{proxies}:{decoy}/bin:/usr/bin:/bin"
    selected = select_host_tools(("rustc", "cargo", "rustdoc"), home=home, host_path=host_path)
    out = _run_in_tools_sandbox(sandbox_tool_argv(selected, home=home), "rustc; cargo", system=decoy)
    tools = ("rustc", "cargo", "rustc", "rustdoc", "cargo-clippy")
    assert out.split() == [f"{tool}=stable-fake" for tool in tools]

    # cargo from rustup with rustc from elsewhere would mix toolchains in child processes.
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    (mixed / "rustc").symlink_to(decoy / "bin/rustc")
    with pytest.raises(SandboxToolError, match="different installs"):
        select_host_tools(("rustc", "cargo"), home=home, host_path=f"{mixed}:{host_path}")
    # A proxy that cannot name its toolchain never falls back to another copy.
    _write(proxies / "rustup", "#!/bin/sh\nexit 1\n", 0o755)
    with pytest.raises(SandboxToolError, match="rustup cannot resolve"):
        select_host_tools(("rustc",), home=home, host_path=host_path)


def test_sandbox_tools_refuse_unsupported_installs(tmp_path):
    home = tmp_path / "home"
    prefix = _fake_nvm(home, "v1.0.0")
    bin_dir = home / ".local/bin"

    def offer(*tools):
        selected = select_host_tools(tools, home=home, host_path=f"{bin_dir}:{prefix}/bin")
        return sandbox_tool_argv(selected, home=home)

    # A native CLI outside nvm (such as bun's claude) is the host's choice: that file only.
    claude = _fake_native(home / ".bun/install/claude", "bun")
    bin_dir.mkdir(parents=True)
    (bin_dir / "claude").symlink_to(claude)
    assert offer("claude")[2:-2] == ["--ro-bind", str(claude), f"{SANDBOX_TOOLS_ROOT}/bin/claude"]

    # A wrapper in $HOME is not swapped for the nvm codex behind it.
    _write(bin_dir / "codex", "#!/bin/sh\nexec real-codex\n", 0o755)
    with pytest.raises(SandboxToolError, match="unsupported install"):
        offer("node", "codex")
    (bin_dir / "codex").unlink()
    with pytest.raises(SandboxToolError, match="runs on node"):
        offer("codex")  # no node selected for its #! line
    codex = prefix / "lib/node_modules/@openai/codex/bin/codex.js"
    for line, reason in (
        ("#!/usr/bin/env bun", "runs on bun"), (f"#!{prefix}/bin/node", "interpreter"), ("text", "neither"),
    ):
        _write(codex, line + "\n", 0o755)
        with pytest.raises(SandboxToolError, match=reason):
            offer("node", "codex")
    _fake_native(bin_dir / "go", "go")  # needs its GOROOT, so one file is not enough
    with pytest.raises(SandboxToolError, match="unsupported install"):
        offer("go")


@needs_bwrap
def test_cli_sandbox_starts_the_selected_cli_by_full_path(tmp_path, monkeypatch):
    home = tmp_path / "home"
    prefix = _fake_nvm(home, "v1.0.0")
    monkeypatch.setenv("PATH", f"{prefix}/bin:/usr/bin:/bin")
    sb = WorkspaceSandbox(tmp_path / "sb")
    cred_dir = tmp_path / "login/cred"
    cred_dir.mkdir(parents=True)
    kwargs = {"sandbox_root": sb.root, "cred_dir": cred_dir, "host_home": home}
    cmd = build_cli_bwrap_argv(cli_kind="codex", inner_cmd=["codex", "exec"], **kwargs)
    assert cmd[cmd.index("--") + 1 :] == [f"{SANDBOX_TOOLS_ROOT}/bin/codex", "exec"]
    proc = subprocess.run(cmd, env={}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15)
    assert (proc.returncode, proc.stdout) == (0, "cli=nvm-v1.0.0 node=nvm-v1.0.0\n"), proc.stderr
    with pytest.raises(SandboxToolError, match="claude is not on the host PATH"):
        build_cli_bwrap_argv(cli_kind="claude", inner_cmd=["claude"], **kwargs)


def _fake_login_home(home: Path) -> Path:
    for name in (".codex/auth.json", ".claude/.credentials.json"):
        _write(home / name, FAKE_SECRET, 0o600)
    return home


def _fake_cli_home(tmp_path: Path, monkeypatch) -> Path:
    """A fake home with fake logins and the only node, codex and claude on PATH."""
    home = _fake_login_home(tmp_path / "home")
    prefix = _fake_nvm(home, "v1.0.0")
    _fake_native(prefix / "bin/claude", "claude")
    monkeypatch.setenv("PATH", f"{prefix}/bin:/usr/bin:/bin")
    return home


def _run_cli_sandbox(sb, cred_dir: Path, kind: str, home: Path, command: str) -> str:
    cmd = build_cli_bwrap_argv(
        sandbox_root=sb.root, cred_dir=cred_dir, cli_kind=kind,
        inner_cmd=["/bin/bash", "-c", command], host_home=home,
    )
    proc = subprocess.run(cmd, env={}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@needs_bwrap
@pytest.mark.parametrize("kind", ["codex", "claude"])
def test_login_directory_stays_the_same_between_prompts(tmp_path, monkeypatch, kind):
    home = _fake_cli_home(tmp_path, monkeypatch)
    outside = _write(tmp_path / "outside/host.txt", "HOST-DATA").parent
    sb = WorkspaceSandbox(tmp_path / "sb")
    with ephemeral_cli_cred_dir(sb.root, kind, host_home=home) as cred_dir:
        inside, mounted = f"/sandbox/.ephemeral_cred_{kind}", f"/sandbox_cred/{kind}"
        _run_cli_sandbox(
            sb, cred_dir, kind, home,
            f"mv {inside} /sandbox/moved; ln -sn {outside} {inside}; "
            f"mv -T {mounted} /sandbox_cred/moved; true",
        )
        out = _run_cli_sandbox(
            sb, cred_dir, kind, home, f"cat {mounted}/host.txt; echo x > {mounted}/new.txt; true"
        )
        assert "HOST-DATA" not in out
        assert [p.name for p in outside.iterdir()] == ["host.txt"]
        assert (cred_dir / "new.txt").is_file()
        assert not cred_dir.resolve().is_relative_to(sb.root)
        for directory in (cred_dir, cred_dir.parent):
            assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert not cred_dir.parent.exists()
    assert not [p for p in sb.root.rglob("*") if p.name in ("auth.json", ".credentials.json")]
    monkeypatch.setattr(long_context_harness.tempfile, "mkdtemp", lambda **_: str(sb.work_dir))
    with pytest.raises(SandboxToolError, match="inside the sandbox root"):
        with ephemeral_cli_cred_dir(sb.root, kind, host_home=home):
            pass


@needs_bwrap
@pytest.mark.parametrize("planted", ["directory", "files"])
@pytest.mark.parametrize("kind", ["run_shell", "codex", "claude"])
def test_generated_etc_files_never_follow_sandbox_links(tmp_path, monkeypatch, kind, planted):
    home = _fake_cli_home(tmp_path, monkeypatch)
    names = ("passwd", "group", "hostname", "hosts")
    outside = tmp_path / "outside"
    for name in names:
        _write(outside / name, f"original {name}")
    sb = WorkspaceSandbox(tmp_path / "sb")
    cred_dir = tmp_path / "login/cred"
    cred_dir.mkdir(parents=True)

    def launch(command):
        if kind == "run_shell":
            return sb.execute_tool("run_shell", {"command": command})
        return _run_cli_sandbox(sb, cred_dir, kind, home, command)

    if planted == "directory":
        plant = f"mv /sandbox/.sandbox_etc /sandbox/moved; ln -s {outside} /sandbox/.sandbox_etc; true"
    else:
        plant = "mkdir -p /sandbox/.sandbox_etc; " + "; ".join(
            f"ln -sf {outside / name} /sandbox/.sandbox_etc/{name}" for name in names
        )
    launch(plant)
    etc = sb.root / ".sandbox_etc"
    assert (etc if planted == "directory" else etc / "passwd").is_symlink()
    for _ in range(2):
        out = launch("cat /etc/passwd; echo x 2>/dev/null >> /etc/passwd || echo read-only")
        assert "Sandbox User" in out and "read-only" in out
    assert {p.name: p.read_text() for p in outside.iterdir()} == {n: f"original {n}" for n in names}


def test_login_copy_cleanup_fixes_permissions_or_stops(tmp_path, monkeypatch):
    home = _fake_login_home(tmp_path / "home")
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o500)
    sb = WorkspaceSandbox(tmp_path / "sb")
    with ephemeral_cli_cred_dir(sb.root, "codex", host_home=home) as cred_dir:
        locked = cred_dir / "a/locked"
        locked.mkdir(parents=True)
        (cred_dir / "auth.json").rename(locked / "auth.json")
        (cred_dir / "a/link").symlink_to(outside)
        for directory in (locked, cred_dir / "a", cred_dir):
            directory.chmod(0)
    assert not cred_dir.parent.exists()
    assert stat.S_IMODE(outside.stat().st_mode) == 0o500

    def fail(*args, **kwargs):
        raise OSError(f"cannot remove auth.json {FAKE_SECRET}")

    with monkeypatch.context() as patch, pytest.raises(SandboxToolError) as caught:
        with ephemeral_cli_cred_dir(sb.root, "codex", host_home=home) as cred_dir:
            patch.setattr(long_context_harness.shutil, "rmtree", fail)
    assert str(caught.value) == f"could not remove the login copy: {cred_dir.parent}"
    assert caught.value.__suppress_context__
    shutil.rmtree(cred_dir.parent)


def test_file_tools_refuse_special_files_and_hide_host_paths(tmp_path):
    sb = WorkspaceSandbox(tmp_path / "sb")
    fifo = sb.work_dir / "pipe"
    os.mkfifo(fifo)
    results = []

    def call_tools():
        results.append(sb.execute_tool("read_file", {"path": "pipe"}))
        results.append(sb.execute_tool("write_file", {"path": "pipe", "content": "x"}))
        results.append(sb.execute_tool("edit_file", {"path": "pipe", "target": "a", "replacement": "b"}))

    thread = threading.Thread(target=call_tools, daemon=True)
    thread.start()
    thread.join(5)
    assert len(results) == 3 and all(r.startswith("Error") for r in results)
    # A FIFO that replaces the file after the check does not block, even with a reader.
    with pytest.raises(OSError):
        long_context_harness._regular_file(str(fifo), os.O_WRONLY)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    with pytest.raises(ValueError, match="not a regular file"):
        long_context_harness._regular_file(str(fifo), os.O_WRONLY)
    os.close(reader)
    outside = _write(tmp_path / "outside.txt", "HOST-DATA")
    (sb.work_dir / "link").symlink_to(outside)
    with pytest.raises(OSError):
        long_context_harness._regular_file(str(sb.work_dir / "link"), os.O_RDONLY)
    sb.execute_tool("write_file", {"path": "sub/real.txt", "content": "a\n"})
    assert sb.execute_tool("list_files", {}) == "sub/\nsub/real.txt (2 bytes)"
    assert sb.execute_tool("edit_file", {"path": "sub/real.txt", "target": "a", "replacement": "b"}).startswith("Edited")
    assert sb.execute_tool("read_file", {"path": "sub/real.txt"}) == "1: b"
    error = sb.execute_tool("write_file", {"path": "sub", "content": "x"})
    assert error.startswith("Error") and str(tmp_path) not in error


@pytest.fixture
def safe_tmp(monkeypatch):
    """A folder whose parents are safe, unlike some TMPDIRs, with its own private base."""
    with tempfile.TemporaryDirectory(prefix="cuteafd-test-", dir="/tmp") as path:
        monkeypatch.setattr(long_context_harness, "_PRIVATE_BASE", Path(path) / "private")
        long_context_harness._neutral_etc.cache_clear()
        yield Path(path)
        long_context_harness._neutral_etc.cache_clear()


@pytest.mark.parametrize("kind", ["run_shell", "codex", "claude"])
def test_launch_refuses_mounts_that_show_a_private_folder(safe_tmp, monkeypatch, kind):
    home = _fake_cli_home(safe_tmp, monkeypatch)
    base = long_context_harness._PRIVATE_BASE
    sb = WorkspaceSandbox(safe_tmp / "sb")
    sb.root.chmod(0o755)  # a safe parent, so only the mount check can refuse a base inside it
    real_tool_argv, extra = long_context_harness.sandbox_tool_argv, []
    monkeypatch.setattr(
        long_context_harness, "sandbox_tool_argv", lambda *a, **k: [*real_tool_argv(*a, **k), *extra]
    )
    cli = "codex" if kind == "run_shell" else kind
    with ephemeral_cli_cred_dir(sb.root, cli, host_home=home) as cred_dir:
        def launch():
            if kind == "run_shell":
                return sb.bwrap_argv(["true"])
            return build_cli_bwrap_argv(
                sandbox_root=sb.root, cred_dir=cred_dir, cli_kind=kind, inner_cmd=["true"], host_home=home
            )

        def refused(*mount, match="would show a private folder"):
            extra[:] = mount
            with pytest.raises(SandboxToolError, match=match):
                launch()
            if kind == "run_shell":
                with pytest.raises(SandboxToolError, match=match):
                    sb.execute_tool("run_shell", {"command": "true"})
            extra.clear()

        launch()  # a normal layout passes and caches the generated files
        etc = long_context_harness._neutral_etc("/sandbox/.sandbox_home" if kind == "run_shell" else "/sandbox_home")
        link = safe_tmp / "link"
        link.symlink_to(safe_tmp)
        for option in ("--bind", "--ro-bind"):
            for source in (safe_tmp, link, base, etc, etc / "passwd", cred_dir.parent, cred_dir):
                refused(option, str(source), "/opt/extra")
        refused("--dev-bind", "/dev", "/dev", match="unknown bwrap option")
        launch()  # the same cached files pass again without the extra mount

        # The whole base inside the writable workspace.
        monkeypatch.setattr(long_context_harness, "_PRIVATE_BASE", sb.root / "private")
        refused()
        long_context_harness._neutral_etc.cache_clear()
        refused()
        monkeypatch.setattr(long_context_harness, "_PRIVATE_BASE", base)
        long_context_harness._neutral_etc.cache_clear()

        if kind != "run_shell":
            cred_dir.rename(cred_dir.with_name("moved"))
            cred_dir.symlink_to(safe_tmp)
            refused(match="through a link")
            cred_dir.unlink()


def test_private_base_must_be_safe(safe_tmp, monkeypatch):
    base = long_context_harness._private_base()
    assert stat.S_IMODE(base.stat().st_mode) == 0o700
    monkeypatch.setenv("TMPDIR", str(safe_tmp / "elsewhere"))
    assert long_context_harness._private_base() == base

    def refused(path):
        monkeypatch.setattr(long_context_harness, "_PRIVATE_BASE", path)
        with pytest.raises(SandboxToolError, match="private folder"):
            long_context_harness._private_base()

    base.chmod(0o770)
    refused(base)
    base.chmod(0o700)
    (safe_tmp / "link").symlink_to(base)
    refused(safe_tmp / "link")
    refused(safe_tmp / "link/below")
    shared = safe_tmp / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    refused(shared / "base")
    assert not (shared / "base").exists()
    shared.chmod(0o1777)
    monkeypatch.setattr(long_context_harness, "_PRIVATE_BASE", shared / "base")
    assert long_context_harness._private_base() == shared / "base"
    refused(_write(safe_tmp / "file", ""))
    refused(safe_tmp / "missing/base")
