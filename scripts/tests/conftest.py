"""Fixtures shared by every script test."""
from __future__ import annotations

import builtins
import fcntl
import os
import pwd
import sys
from pathlib import Path

import pytest

# First, before any fixture changes the environment: hermetic_env records which
# values came from the job that started pytest (#846).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

# The real hardware lock directory: flock files next to it (gpu1.lock, build.lock*)
# and its fair-queue tickets (hwq/) exclude the cluster's jobs. No test may touch
# them (#1048: a script-test run held the real gpu1.lock while a hardware job
# waited). Resolved at import, before any test can point HOME elsewhere.
def _canonical_user_home() -> Path:
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except (KeyError, OSError):
        return Path.home().resolve()


REAL_LOCK_DIR = Path.home() / "Developer/cuteafd/peerswarm.state/caches"
REAL_POWER_LOCK_DIR = Path(os.path.realpath(_canonical_user_home() / ".local" / "state" / "cuteafd" / "rtx-power-lock"))
LOCK_DIR_ATTRIBUTES = ("LOCK_DIR", "LOCKS_DIR", "LOCK_ROOT")

# Startup files a shell runs before its first command: every non-interactive bash runs
# $BASH_ENV, an interactive POSIX shell $ENV. NGC-based images export
# BASH_ENV=/etc/bash.bashrc and ENV=/etc/shinit_v2, and that startup code calls
# `nvidia-smi -q -d COMPUTE`. The launcher tests put a bash-script `nvidia-smi` stub first
# on PATH, so inside such an image every stub call ran the startup code again and called
# itself, without end. No script test needs a startup file, so none gets one.
SHELL_STARTUP_VARIABLES = ("BASH_ENV", "ENV")

# Explicit cache/build root overrides (an operator's, or the ones PeerSwarm jobs and
# sessions export) point at the shared peerswarm.state tree; tests derive theirs from HOME.
CACHE_OVERRIDE_VARIABLES = ("CUTEAFD_KERNEL_CACHE_DIR", "CUTEAFD_CACHE_ROOT", "CUTEAFD_BUILD_ROOT", "PEERSWARM_CACHES", "PEERSWARM_ROOT")
# Where cache defaults land under a HOME the checkout is not in (cuteafd_paths.REMOTE_CACHE_ROOT).
HOME_CACHES = "Developer/cuteafd/peerswarm.state/caches"
SCRIPTS = Path(__file__).resolve().parents[1]
# What `peerswarm resource exec/hold` exports to the command it runs.
LEASE_VARIABLES = ("CUTEAFD_HW_LOCKS_HELD", "PEERSWARM_LOCKS_HELD", "PEERSWARM_RESOURCE_TICKET",
                   "PEERSWARM_LEASE_TICKET", "PEERSWARM_GATE_TICKETS", "CUTEAFD_HW_GATE_TICKETS",
                   "PEERSWARM_SPARK_HOSTS", "PEERSWARM_GPU_DEVICES", "PEERSWARM_GPU_LOCKS")


def _bind_repo_scripts_package() -> None:
    """Bind the top-level name `scripts` to this checkout's scripts/ namespace package.

    Quantization modules imported at collection (kimi_k31.k2_core_k6.pilot via
    test_kimi_k31_corpus_pilot) put third_party/gptqmodel first on sys.path, and its
    regular `scripts` package then shadows this namespace package, so
    `scripts.corpus` stops resolving for every module collected after it."""
    import importlib.machinery
    import importlib.util
    spec = importlib.machinery.ModuleSpec("scripts", None, is_package=True)
    spec.submodule_search_locations = [str(SCRIPTS)]
    sys.modules["scripts"] = importlib.util.module_from_spec(spec)


_bind_repo_scripts_package()


def _is_real_lock_path(path) -> bool:
    """Whether `path` is a real hardware lock file or fair-queue entry."""
    try:
        name = os.fspath(path)
    except TypeError:
        return False  # an integer fd or some other object `open` accepts
    if isinstance(name, bytes):
        name = os.fsdecode(name)
    real = os.path.realpath(name)
    power_root = str(REAL_POWER_LOCK_DIR)
    if real == power_root or real.startswith(power_root + os.sep):
        return True
    root = str(REAL_LOCK_DIR)
    queue = os.path.join(root, "hwq")
    if real == queue or real.startswith(queue + os.sep):
        return True
    # gpu1.lock, gpu1.lock.1, build.lock.3, ...
    return os.path.dirname(real) == root and ".lock" in os.path.basename(real)


def _fd_path(fd) -> str | None:
    """The path an open descriptor refers to, when the OS exposes it."""
    try:
        return os.readlink(f"/proc/self/fd/{fd}")
    except (OSError, TypeError, ValueError):
        return None


def _refuse(action: str, path) -> None:
    # pytest.fail raises BaseException, so code under test cannot swallow it.
    pytest.fail(f"script test {action} the real hardware lock path {os.fsdecode(os.fspath(path))!r}; "
                f"hardware locks are private to the run (CUTEAFD_LOCK_DIR="
                f"{os.environ.get('CUTEAFD_LOCK_DIR')!r})")


def _make_isolated_peerswarm_root(ws_root: Path) -> Path:
    """Create a private test PeerSwarm root without coordinator_host pinning.

    Production checkouts pin `coordinator_host = "raptor"` so non-coordinator
    hosts (e.g. maxq, Sparks) refuse to open the real workspace DB. Private
    pytest lock fixtures run on worker hosts too and need their own isolated
    throwaway workspace root rather than weakening the live role guard.
    """
    ws_root.mkdir(parents=True, exist_ok=True)
    raw = (SCRIPTS.parent / "peerswarm.toml").read_text(encoding="utf-8")
    stripped = "\n".join(
        line for line in raw.splitlines()
        if not line.lstrip().startswith("coordinator_host")
    ) + "\n"
    (ws_root / "peerswarm.toml").write_text(stripped, encoding="utf-8")
    return ws_root


def _resolve_real_peerswarm_bin() -> str | None:
    import shutil
    env_bin = os.environ.get("PEERSWARM_BIN")
    if env_bin and os.access(env_bin, os.X_OK):
        return env_bin
    candidate = SCRIPTS.parent / "peerswarm" / "target" / "release" / "peerswarm"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which("peerswarm")


def _is_unsupported_pool_mode_error(res) -> bool:
    detail = f"{res.stderr or ''}\n{res.stdout or ''}".lower()
    return (
        res.returncode == 2
        and "pool-mode" in detail
        and ("unrecognized subcommand" in detail or "unknown subcommand" in detail)
    )


def _enable_isolated_pool_mode(ps_bin: str, ws_root: Path, lock_dir: Path) -> bool:
    """Enable unified pool mode in an isolated test root; fail loudly on unexpected errors."""
    import subprocess
    init_env = dict(os.environ)
    init_env["PEERSWARM_ROOT"] = str(ws_root)
    init_env["PEERSWARM_STATE_DIR"] = str(lock_dir)
    init_env.pop("PEERSWARM_HOST_ROLE", None)
    res = subprocess.run(
        [ps_bin, "--root", str(ws_root), "resource", "pool-mode", "enable", "--by", "pytest"],
        env=init_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0:
        return True
    if _is_unsupported_pool_mode_error(res):
        return False
    detail = (res.stderr or res.stdout or "").strip()
    raise RuntimeError(
        f"peerswarm resource pool-mode enable failed (rc={res.returncode}) in {ws_root}: {detail}"
    )


@pytest.fixture(scope="session", autouse=True)
def isolated_lock_dir(tmp_path_factory, no_live_cache):
    """Point every lock user at a private directory for the whole session.

    `CUTEAFD_LOCK_DIR` reaches code that resolves the lock directory at call time
    (hwlock.lock_dir, build-resource) and every subprocess that
    inherits the environment; modules already imported that cached a lock-dir
    attribute get it overwritten too. xdist gives each worker its own directory."""
    lock_dir = tmp_path_factory.mktemp("hardware-locks")
    ws_root = _make_isolated_peerswarm_root(no_live_cache / "Developer" / "cuteafd")
    ps_bin = _resolve_real_peerswarm_bin()
    patch = pytest.MonkeyPatch()
    if ps_bin:
        patch.setenv("PEERSWARM_BIN", ps_bin)
    patch.setenv("PEERSWARM_ROOT", str(ws_root))
    patch.setenv("CUTEAFD_LOCK_DIR", str(lock_dir))
    patch.setenv("CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR", str(lock_dir / "rtx-power-lock"))
    patch.setenv("PEERSWARM_STATE_DIR", str(lock_dir))
    patch.delenv("PEERSWARM_HOST_ROLE", raising=False)
    if ps_bin and "allocatable = true" in (ws_root / "peerswarm.toml").read_text(encoding="utf-8"):
        _enable_isolated_pool_mode(ps_bin, ws_root, lock_dir)
    # A run launched under a held lease (cpu-gate holds `cpu-gate`) must not hand that
    # grant, or tickets from the real scheduler, to the code under test.
    for name in LEASE_VARIABLES:
        patch.delenv(name, raising=False)
    scripts_dir = Path(__file__).resolve().parents[1]
    for module in list(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if not source:
            continue
        try:
            Path(source).resolve().relative_to(scripts_dir)
        except (OSError, ValueError):
            continue  # not a script module
        for name in LOCK_DIR_ATTRIBUTES:
            if hasattr(module, name):
                patch.setattr(module, name, lock_dir)
    yield lock_dir
    patch.undo()


@pytest.fixture(autouse=True)
def no_real_hardware_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test that opens or flocks the real hardware locks anyway.

    The session fixture isolates the paths every script resolves; this catches
    code that reaches the real directory by another route (a hard-coded HOME, an
    import that asked for the default before the session fixture ran)."""
    real_open, real_os_open, real_flock = builtins.open, os.open, fcntl.flock

    def guarded_open(file, *args, **kwargs):
        if _is_real_lock_path(file):
            _refuse("opened", file)
        return real_open(file, *args, **kwargs)

    def guarded_os_open(path, *args, **kwargs):
        if _is_real_lock_path(path):
            _refuse("opened", path)
        return real_os_open(path, *args, **kwargs)

    def guarded_flock(fd, operation):
        path = _fd_path(fd)
        if path is not None and _is_real_lock_path(path.removesuffix(" (deleted)")):
            _refuse("flocked", path)
        return real_flock(fd, operation)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(os, "open", guarded_os_open)
    monkeypatch.setattr(fcntl, "flock", guarded_flock)


@pytest.fixture(autouse=True)
def no_shell_startup_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the shell startup variables for the duration of every test.

    Helpers that pass `{**os.environ, ...}`, `dict(os.environ)`, `os.environ.copy()` or
    no `env` at all read the environment when they launch, so their shells start without
    them; helpers that build their environment from scratch never carried them."""
    for name in SHELL_STARTUP_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_real_cdi_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Launcher tests mock docker and name fake GPUs; the machine's CDI spec is not theirs to check."""
    monkeypatch.setenv("CUTEAFD_CDI_CHECK", "off")


@pytest.fixture(scope="session", autouse=True)
def hermetic_launcher_host(tmp_path_factory):
    """Fix the two host probes a launcher makes, so a launch line is the same on every host.

    run-family.sh mounts a host power governor's state directory when it exists,
    and the CDI helpers read the host's spec to decide whether a single per-GPU
    request may collapse to `all` (WSL2's all-only spec). Script tests mock
    Docker and name fake GPUs, so both inputs are fixtures here: a seeded
    governor directory and a per-GPU spec shaped like raptor's."""
    import launcher_sandbox
    powerd = tmp_path_factory.mktemp("gpu-powerd")
    spec = tmp_path_factory.mktemp("cdi") / "nvidia.yaml"
    names = (*launcher_sandbox.FAKE_GPU_UUIDS, "0", "1", "all")
    spec.write_text("devices:\n" + "".join(f"  - name: {name}\n" for name in names))
    patch = pytest.MonkeyPatch()
    patch.setenv("CUTEAFD_GPU_POWERD_DIR", str(powerd))
    patch.setenv("CUTEAFD_CDI_SPECS", str(spec))
    fuse = tmp_path_factory.mktemp("fuse-connections")
    nest = tmp_path_factory.mktemp("sparknest-run")
    patch.setenv("CUTEAFD_FUSE_SYSFS_ROOT", str(fuse))
    patch.setenv("CUTEAFD_SPARKNEST_RUN_DIR", str(nest))
    tools = tmp_path_factory.mktemp("host-tools")
    hostname = tools / "hostname"
    hostname.write_text("#!/bin/sh\nprintf 'coordinator-test\\n'\n")
    hostname.chmod(0o755)
    # Hermetic gpu-powerd stub for PATH/shell callers; rtx_power_lock resolves
    # SYSTEM_POWERD_PATHS directly, so agent-sudo is also stubbed to refuse writes.
    gpu_powerd = tools / "gpu-powerd"
    gpu_powerd.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "status" ] && [ "$2" = "--json" ]; then\n'
        '  printf \'{"running":true,"config_error":null,"budget_w":850.0,"gpus":'
        '[{"index":0,"max_w":600.0,"limit_w":425.0,"reading":{"limit_w":425.0},"plan":{"bound":"budget","reason":"ok"}},'
        '{"index":1,"max_w":600.0,"limit_w":425.0,"reading":{"limit_w":425.0},"plan":{"bound":"budget","reason":"ok"}}]}\'\n'
        '  printf \'\\n\'\n'
        '  exit 0\n'
        'fi\n'
        'echo "conftest: refusing real gpu-powerd invocation: $*" >&2\n'
        'exit 99\n'
    )
    gpu_powerd.chmod(0o755)
    agent_sudo = tools / "agent-sudo"
    agent_sudo.write_text(
        '#!/bin/sh\n'
        'echo "conftest: refusing real agent-sudo invocation: $*" >&2\n'
        'exit 99\n'
    )
    agent_sudo.chmod(0o755)
    # What peerswarm runs when a ticket is stopped or runs too long, also with a private state
    # folder: it looks for the ticket's containers and for work on its cards, and stops what it
    # finds (#1802). Here it
    # finds two idle cards and no container. cpu-gate's peerswarm guard needs docker and ssh.
    for name, answers in {
        "docker": '"--host unix:///var/run/docker.sock ps "*) exit 0 ;;',
        "ssh": "",
        "nvidia-smi": '"--query-gpu=index,uuid "*) printf "0, GPU-test-0\\n1, GPU-test-1\\n"; exit 0 ;;\n'
                      '"--query-compute-apps=gpu_uuid,pid,used_gpu_memory "*) exit 0 ;;',
    }.items():
        tool = tools / name
        tool.write_text(f'#!/bin/sh\ncase "$*" in\n{answers}\nesac\n'
                        f'echo "conftest: refusing real {name} invocation: $*" >&2\nexit 99\n')
        tool.chmod(0o755)
    patch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    # These stubs stay on PATH until the session ends, so also for tests of other
    # directories that run after the script tests, where no_shell_startup_files does not
    # apply. NGC startup code calls `hostname`, and NGC's /bin/sh runs that code too: there
    # any `sh -c` of a later test called the stub without end (#1250).
    for name in SHELL_STARTUP_VARIABLES:
        patch.delenv(name, raising=False)
    yield
    patch.undo()


@pytest.fixture(scope="session", autouse=True)
def launcher_inputs(tmp_path_factory):
    """One private template per xdist worker; sandbox directory entries stay test-local."""
    import launcher_sandbox
    launcher_sandbox.configure(tmp_path_factory.mktemp("launcher-inputs"))
    yield
    launcher_sandbox.configure(None)


def pytest_addoption(parser):
    parser.addoption("--container-torch", action="store_true",
                     help="collect container-only reference and offline DSL tests")


def pytest_configure(config):
    config.addinivalue_line("markers", "container_torch: needs the matching dev container's reference/DSL dependencies")
    config.addinivalue_line("markers", "installed_checkpoint: explicit real-checkpoint qualification")
    config.addinivalue_line(
        "markers",
        "dev: opt-in dev/diagnostic tier tests (excluded from standard/full gates; run via scripts/dev/cpu-gate --dev <target>)",
    )


def _explicitly_targeted(collection_path: Path, config) -> bool:
    target = collection_path.resolve()
    base = Path(config.invocation_params.dir)
    for raw in config.args:
        file_part = raw.split("::", 1)[0]
        if not file_part:
            continue
        candidate = Path(file_part)
        if not candidate.is_absolute():
            candidate = base / candidate
        try:
            if candidate.resolve() == target:
                return True
        except OSError:
            continue
    return False


def pytest_ignore_collect(collection_path, config):
    if collection_path.name.endswith("_dev.py") and not _explicitly_targeted(collection_path, config):
        return True
    return (not config.getoption("--container-torch") and collection_path.name in {
        "test_muse_mistral_reference.py", "test_inkling2_reference.py", "test_minimax_m3_reference.py"})


def pytest_collection_modifyitems(config, items):
    for item in items:
        if str(item.path).endswith("_dev.py") and not item.get_closest_marker("dev"):
            item.add_marker(pytest.mark.dev)
    if config.getoption("--container-torch"):
        return
    removed = [item for item in items if item.get_closest_marker("container_torch")]
    if removed:
        config.hook.pytest_deselected(items=removed)
        items[:] = [item for item in items if not item.get_closest_marker("container_torch")]


@pytest.fixture(scope="session", autouse=True)
def no_live_cache(tmp_path_factory):
    """One worker-private HOME for all script subprocesses and cache defaults.

    Cache and build roots derive from HOME (scripts/lib/cuteafd_paths.py): the
    checkout under test is outside the simulated HOME, so it never resolves into its
    repository's shared peerswarm.state/caches, and a test that moves HOME moves
    every derived path with it. The overrides PeerSwarm jobs and sessions export
    would bypass that, so no test inherits them."""
    root = tmp_path_factory.mktemp("simulated-home")
    patch = pytest.MonkeyPatch()
    patch.setenv("HOME", str(root))
    patch.setenv("XDG_CACHE_HOME", str(root / ".cache"))
    for name in CACHE_OVERRIDE_VARIABLES:
        patch.delenv(name, raising=False)
    patch.setenv("CUTEAFD_TEST_BUILD_ROOT", str(root / HOME_CACHES / "builds"))
    from launcher_sandbox import SimCluster, seed_checkpoint_metadata
    patch.setenv("CUTEAFD_TEST_HOST", SimCluster().env()["CUTEAFD_TEST_HOST"])
    hub = root / ".cache/huggingface"
    seed_checkpoint_metadata(hub)
    patch.setenv("HF_HOME", str(hub))
    patch.setenv("HF_HUB_OFFLINE", "1")
    _assert_private_cache_root(root)
    yield root
    patch.undo()


def _assert_private_cache_root(home: Path) -> None:
    """Both resolvers (Python and shell) must land in the simulated HOME."""
    import importlib.util
    import subprocess
    spec = importlib.util.spec_from_file_location("cuteafd_paths_guard", SCRIPTS / "lib/cuteafd_paths.py")
    cuteafd_paths = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cuteafd_paths)
    expected = home.resolve() / HOME_CACHES
    helper = SCRIPTS / "lib/peerswarm.sh"
    # Session fixtures run before no_shell_startup_files: this shell gets no startup file.
    env = {name: value for name, value in minimal_env().items() if name not in SHELL_STARTUP_VARIABLES}
    shell = subprocess.run(["bash", "--noprofile", "--norc", "-c", f'source "{helper}"; cuteafd_cache_root'],
                           env=env, capture_output=True, text=True, check=True).stdout.strip()
    resolved = {"cuteafd_paths.cache_root": cuteafd_paths.cache_root(),
                "cuteafd_paths.builds_root": cuteafd_paths.builds_root().parent,
                "peerswarm.sh cuteafd_cache_root": Path(shell).resolve()}
    escaped = {name: str(path) for name, path in resolved.items() if path != expected}
    if escaped:
        pytest.exit(f"script tests would use a shared cache root instead of {expected}: {escaped}", returncode=3)


@pytest.fixture
def export_source_root():
    """Record both mounts of this checkout, as the placement worker does."""
    source = os.environ.get("CUTEAFD_SPARKINFER_SOURCE_DIR")
    if source:
        root = Path(source).resolve().parent.parent
        if root.samefile(SCRIPTS.parent):
            # Roots recognizes /workspace/cuteafd as an alias of the real path.
            return root
    return SCRIPTS.parent


@pytest.fixture
def tmp_build_root(tmp_path, monkeypatch):
    root = tmp_path / "builds"
    root.mkdir()
    monkeypatch.setenv("CUTEAFD_BUILD_ROOT", str(root))
    monkeypatch.setenv("CUTEAFD_TEST_BUILD_ROOT", str(root))
    return root


@pytest.fixture
def fake_repo(tmp_path):
    """Mutable Git history for ref-pinning and release tests, never the checkout."""
    import subprocess
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for key, value in [("user.name", "test"), ("user.email", "test@example.invalid")]:
        subprocess.run(["git", "-C", str(root), "config", key, value], check=True)
    for name in ["run.sh", "wip.sh"]:
        path = root / name
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "fixture"], check=True)
    return root


@pytest.fixture
def sim_cluster():
    from launcher_sandbox import SimCluster
    return SimCluster()


@pytest.fixture(scope="session")
def host_tools():
    import shutil
    return {name: shutil.which(name) for name in ("c++", "cc", "cmake", "tmux", "node", "curl", "jq")}


@pytest.fixture(scope="session")
def launcher_capture():
    """Memoize immutable subprocess results by complete caller-supplied config."""
    import hashlib
    import json
    cache = {}
    def capture(config, run):
        key = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
        if key not in cache:
            result = run()
            # Captures outlive a function's tmp_path on xdist workers. Normalize
            # their private roots so later assertions never reference deleted dirs.
            import re
            root = re.search(r"(/[^\s:'\"]+/test_[^/\s:'\"]+[0-9]+(?:/example)?)/hf/", result.stderr)
            if root:
                result = type(result)(result.args, result.returncode,
                    result.stdout.replace(root[1], "<root>"), result.stderr.replace(root[1], "<root>"))
            cache[key] = result
        return cache[key]
    return capture


@pytest.fixture
def ling33_programs():
    """Ling-3.3 coordinator programs with both SM120 card plans, excluding dense programs."""
    base_names = [
        "ling33_add_rmsnorm_h4096", "ling33_add_rmsnorm_h4096_live",
        "ling33_index_expand", "ling33_index_expand_live",
        "ling33_index_producer_c_m4096", "ling33_index_producer_c_m64_live", "ling33_index_producer_c_m128_live",
        "ling33_index_topk_decode_m64_live", "ling33_index_topk_decode_m128_live", "ling33_index_topk_prefill_m4096",
        "ling33_kda_commit_c_m64", "ling33_kda_commit_c_m128", "ling33_kda_core_m4096",
        "ling33_kda_core_m64_live", "ling33_kda_core_m128_live",
        "ling332_kda_commit_c_m64", "ling332_kda_commit_c_m128", "ling332_kda_core_m4096",
        "ling332_kda_core_m64_live", "ling332_kda_core_m128_live",
        "ling33_mla_gate_uv_bf16_h64_decode_live", "ling33_mla_gate_uv_bf16_h64_prefill",
        "ling33_mla_q_absorb_bf16_h64_decode_live", "ling33_mla_q_absorb_bf16_h64_prefill",
        "ling33_mla_rank_norm_pack_fp8", "ling33_mla_rank_norm_pack_fp8_live",
        "ling33_sparse_mla_prefill_h64_fp8_m4096",
        "ling3_bf16_projection_k4096_n512_f32_comp", "ling3_bf16_projection_k4096_n512_f32_comp_live",
        "ling3_expert_input_quant",
        "ling3_post_silu_split_w1280_c10", "ling3_post_silu_split_w1280_c10_live",
        "ling3_swiglu_split_i10240", "ling3_swiglu_split_i10240_live",
        "ling3_swiglu_split_i1280", "ling3_swiglu_split_i1280_live",
        "ling32_bf16_projection_k4096_n512_f32_comp", "ling32_bf16_projection_k4096_n512_f32_comp_live",
        "ling32_expert_input_quant",
        "ling32_post_silu_split_w640_c10", "ling32_post_silu_split_w640_c10_live",
        "ling32_swiglu_split_i5120", "ling32_swiglu_split_i5120_live",
        "ling32_swiglu_split_i640", "ling32_swiglu_split_i640_live",
    ]
    programs = [{"family": "ling33", "name": n} for n in base_names]
    for cap in (64, 128):
        programs.append({
            "family": "ling33",
            "name": f"ling33_sparse_mla_decode_h64_fp8_m{cap}_live",
            "card_plans": [
                {"sm_count": 170, "label": f"ling33_sparse_mla_decode_h64_fp8_m{cap}_live_sm170"},
                {"sm_count": 188, "label": f"ling33_sparse_mla_decode_h64_fp8_m{cap}_live_sm188"},
            ],
        })
    return programs
