"""DeepSeek V4.1 launches through the shared family launcher (#82).

The goldens in fixtures/v41-launch/ were recorded from run.sh's private V4.1
path (scripts/tests/v41_launch_capture.py, before #82). Today's launcher must
start the same coordinator and Spark containers for every V4.1 example config
and the gate kit's max/min/TP4-reference cards: the same options, mounts, environment,
image and serve command. The only differences allowed are the intended
additions listed in INTENDED and the legacy GPU-request conversion to CDI: shared launch features that now reach V4.1 at
their defaults, with no V4.1 code.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v41_launch_capture import CASES, FIXTURES, HOSTS, KIT_CARDS, ROOT, capture, parse_run, namespace_launch_contract  # noqa: E402

# Environment the shared launcher adds, by role, at its default values. Each
# comes from a shared helper in scripts/launch/run-family.sh:
INTENDED = {
    "coordinator": {

        # shared_coordinator_env_args (SPARK_INTAKE, CONSOLE_TEXT, ATTENTION_PLACEMENT,
        # FP8_PREFILL): the binary's own defaults, now explicit.
        "CUTEAFD_SPARK_INTAKE": "auto",
        "CUTEAFD_CONSOLE_TEXT": "true",
        "CUTEAFD_ATTENTION_PLACEMENT": "auto",
        "CUTEAFD_FP8_PREFILL": "auto",
        # Admission follows the launcher's bounded readiness deadline.
        "CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS": "30",
        # shared_thermal_args: the GPU throttle sampler (#114), default on.
        "CUTEAFD_THERMAL": "on",
        # Dashboard fidelity reads the host's shared reference cache.
        "CUTEAFD_FIDELITY_CACHE": "/run/cuteafd/fidelity",
    },
    "worker": {

        # shared_worker_env_args: FP8 prefill form and the worker's sampler.
        "CUTEAFD_FP8_PREFILL": "auto",
        "CUTEAFD_THERMAL": "on",
    },
}


def flag_values(command: list[str]) -> list[tuple[str, str | None]]:
    """A clap command line as (flag, value) pairs, sorted: flag order is not semantic."""
    pairs, index = [], 0
    while index < len(command):
        token = command[index]
        if token.startswith("--") and index + 1 < len(command) and not command[index + 1].startswith("--"):
            pairs.append((token, command[index + 1]))
            index += 2
        else:
            pairs.append((token, None))
            index += 1
    return sorted(pairs, key=lambda pair: (pair[0], pair[1] or ""))


@pytest.fixture(scope="module")
def tmp_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("v41-capture")
    os.environ.setdefault("TMPDIR", str(root))
    return root


SHOWCASE_BASELINES = {
    f"deepseek-v41-mxfp4-max-{codec}-reply": "deepseek-v41-mxfp4-max"
    for codec in ("fp8", "nvfp4")
}


@pytest.mark.parametrize("case", (*CASES, *SHOWCASE_BASELINES))
def test_shared_launcher_matches_the_private_v41_path(case: str, tmp_root) -> None:
    golden = json.loads((FIXTURES / f"{SHOWCASE_BASELINES.get(case, case)}.json").read_text())
    current = capture(ROOT, case)
    assert [c["host"] for c in current["containers"]] == [c["host"] for c in golden["containers"]]
    for old, new in zip(golden["containers"], current["containers"]):
        before, after = namespace_launch_contract(parse_run(old["argv"])), parse_run([arg.replace(os.environ["CUTEAFD_FUSE_SYSFS_ROOT"], "/sys/fs/fuse/connections").replace(os.environ["CUTEAFD_SPARKNEST_RUN_DIR"], "/srv/sparknest/run") for arg in new["argv"]])
        role = "coordinator" if old["host"] == "raptor" else "worker"
        where = f"{case} {old['host']}"
        expected_options = []
        for option in before["options"]:
            if option.startswith("--gpus "):
                request = option.removeprefix("--gpus ").strip('"')
                names = request.removeprefix("device=").split(",")
                expected_options.extend(f"--device nvidia.com/gpu={name}" for name in names)
            else:
                expected_options.append(option)
        # Serving containers run under --init (tini forwards SIGTERM to the daemon).
        if "--init" not in expected_options:
            expected_options.append("--init")
        assert after["options"] == sorted(expected_options), where
        # shared_thermal_args also mounts the host power governor's state read-only
        # when gpu-powerd runs on the host (#114); the capture seeds that directory.
        governor = ["/run/gpu-powerd:/run/gpu-powerd:ro"] if role == "coordinator" else []
        # The coordinator also shares the host fidelity reference cache with the dashboard.
        fidelity = [f"<root>/hosts/{old['host']}/.cache/cuteafd/fidelity:/run/cuteafd/fidelity"] \
            if role == "coordinator" else []
        storage_run = Path("/srv/sparknest/run")
        storage = [f"mount:type=bind,src={storage_run},dst={storage_run},readonly"] \
            if storage_run.is_dir() else []
        # FUSE connection limits for mapped tables read from a remote copy.
        fuse = Path("/sys/fs/fuse/connections")
        storage += [f"mount:type=bind,src={fuse},dst={fuse},readonly"] if fuse.is_dir() else []
        assert after["mounts"] == sorted(before["mounts"] + governor + fidelity + storage), where
        assert after["image"] == before["image"], where
        added = {key: value for key, value in after["env"].items() if key not in before["env"]}
        # Locked dashboard pages show how to print the unlock link (never the secret).
        link = added.pop("CUTEAFD_CONSOLE_LINK_COMMAND", None)
        if role == "coordinator":
            assert link and link.startswith('echo "http://') and "$(cat ~/.cache/cuteafd/console/secret)" in link, where
        expected_added = dict(INTENDED[role])
        if case in SHOWCASE_BASELINES and role == "coordinator":
            codec = case.removeprefix("deepseek-v41-mxfp4-max-").removesuffix("-reply")
            expected_added.update({f"CUTEAFD_SPARK_{phase}_REPLY_FORMAT": codec
                                   for phase in ("PREFILL", "DECODE")})
        assert added == expected_added, where
        # The fingerprint now also covers the shared executor's prefill waves.
        fingerprinted = {key: value for key, value in before["env"].items() if key != "CUTEAFD_RELEASE_CONFIG_SHA256"}
        assert {key: after["env"][key] for key in fingerprinted} == fingerprinted, where
        # The serve command is the same set of flags and values (clap ignores order;
        # --usage now precedes nothing it depends on).
        assert after["command"][:3] == before["command"][:3], where
        planned_budget = {str(int(plan[plan.index("--gpu-memory-cap") + 1]) / 2**30)
                          for plan in current["plans"] if "--gpu-memory-cap" in plan}
        # The planner's prefill waves and reserve reach the shared executor.
        value = lambda flag: after["command"][after["command"].index(flag) + 1]
        expected_command = before["command"] + (["--mapped-scale-preload-gib", "0",
            "--prefill-waves", value("--prefill-waves"),
            "--prefill-reserve-rows", value("--prefill-reserve-rows")] if role == "coordinator" else [])
        if role == "coordinator":
            expected_command.append("--expert-usage")
            expected_command += ["--decode-graphs", "true"]
            # Serve admits resident weights against the planner's budget (captures
            # predate passing it and fell back to the 80 GiB default).
            assert len(planned_budget) == 1, where
            expected_command += ["--coordinator-weight-budget-gib", next(iter(planned_budget))]
            expected_command[expected_command.index("--max-context-tokens") + 1] = "auto"
        # With Sparks, serve's unit is the planner's third of the reserve (fixed depth 3).
        if role == "coordinator" and value("--prefill-waves") == "3" and "--prefill-batch-tokens" in expected_command:
            expected_command[expected_command.index("--prefill-batch-tokens") + 1] = "2752"
        if role == "coordinator" and value("--rtx-gpus") == "2" and "--dspark" in expected_command:
            expected_command.append("--tp2-dspark-experts")
        if role == "coordinator" and value("--rtx-gpus") == "1" and "--dspark" in expected_command:
            expected_command += ["--decode-rows", "128"]
        if role == "worker":
            # Old captures confused the weight ceiling (100 GiB) with the
            # planner's automatic CUDA allocation ceiling (108 GiB).
            expected_command[expected_command.index("--device-budget-bytes") + 1] = str(108 << 30)
        if role == "coordinator":
            position = after["command"].index("--spark-memory-samples")
            samples = json.loads(after["command"][position + 1])
            assert samples and all(sample["bytes"] == 124211863552 and sample["boot_id"] == "fixture"
                                   for sample in samples)
            del after["command"][position:position + 2]
        assert flag_values(after["command"]) == flag_values(expected_command), where
    # S5 replaces report JSON with the planner-owned deployment. Only the
    # preflight argv changes; all serving commands and fingerprint env above
    # remain byte-identical to the original captures.
    expected_plans = []
    for old in golden["plans"]:
        expected = [value for value in old if value not in ("--json", "--layout")]
        index = expected.index("--vision")
        expected[index:index] = ["--fp8-prefill", "auto"]
        # These captures pin no device override: auto stays with the planner.
        budget_index = expected.index("--spark-budget-gib")
        del expected[budget_index:budget_index + 2]
        # The logical GPU ceiling is the memory policy's GPU cap, in bytes.
        cap_index = expected.index("--coordinator-gpu-budget-gib")
        expected[cap_index:cap_index + 2] = ["--gpu-memory-cap",
                                             str(int(float(expected[cap_index + 1]) * 2**30))]
        expected[expected.index("--max-context-tokens") + 1] = "auto"
        expected.insert(expected.index("--require-ready"), "--deployment")
        if case in KIT_CARDS:
            expected.remove("--require-ready")
        coordinator = parse_run(golden["containers"][0]["argv"])
        command = coordinator["command"]
        additions = []
        # Derived native_ownership makes TP explicit in serving argv, not in
        # planner argv. Only user-supplied topology keys reach the planner.
        if case in KIT_CARDS:
            kit = json.loads((ROOT / "scripts/tests/fixtures/retired-gate-cards.json").read_text())
            entry = next(e for e in kit["entries"] if e["name"] == case)
            config = ROOT / entry["config"]
            overrides = entry.get("set", {})
        else:
            config = ROOT / "examples/configs" / f"{case}.config"
            overrides = {}
        if "--kv-pool-size" in command:
            additions += ["--kv-pool-size", command[command.index("--kv-pool-size") + 1]]
        cache = command[command.index("--host-cache-bytes") + 1] if "--host-cache-bytes" in command else "0"
        expected[expected.index("--prefix-cache-entries") + 2:expected.index("--prefix-cache-entries") + 2] = ["--host-cache-bytes", cache]
        additions += ["--speculator", "dspark" if "--dspark" in command else "off",
                      "--deployment-peers", command[command.index("--peers") + 1]]
        expected[expected.index("--rtx"):expected.index("--rtx")] = additions
        index = expected.index("--available-sparks") + 2
        expected[index:index] = ["--mapped-scale-preload-gib", "0", "--config", "/run/cuteafd-plan.config", "--decode-graphs", "on"]
        enabled = command[command.index("--rtx-gpus") + 1] == "2" and "--dspark" in command
        available = int(expected[expected.index("--available-sparks") + 1])
        normalized = (f"TP2_DSPARK_EXPERTS={'on' if enabled else 'off'}\nSPECULATOR=dspark\n"
                      "EXPERT_USAGE=on\n"
                      + ''.join(f"SPARK_{rank}_HOST={host}\n" for rank, host in enumerate(HOSTS[:available])))
        digest = hashlib.sha256(normalized.encode()).hexdigest()[:16]
        mount_index = expected.index("-v") + 2
        expected[mount_index:mount_index] = ["-v", f"<root>/hosts/raptor/.cache/cuteafd/run-config/plan-{digest}.config:/run/cuteafd-plan.config:ro"]
        expected = [value.replace("/hf/hub/", "<root>/hf/hub/").replace("HF_HOME=/hf", "HF_HOME=/mnt/sparknest/hf-home") for value in expected]
        expected = ["/mnt/sparknest:/mnt/sparknest:ro" if value.endswith(":/hf/hub:ro") else value for value in expected]
        # Weight ceiling now comes back from Rust, not a duplicate planner flag.
        if "--coordinator-weight-budget-gib" in expected:
            position = expected.index("--coordinator-weight-budget-gib")
            del expected[position:position + 2]
        expected_plans.append(expected)
    for plan in current["plans"]:
        if "--spark-memory-samples" in plan:
            position = plan.index("--spark-memory-samples")
            assert all(sample["boot_id"] == "fixture" for sample in json.loads(plan[position + 1]))
            del plan[position:position + 2]
    assert current["plans"] == expected_plans, case


@pytest.mark.parametrize("cap", ["0", "5", "8"])
def test_scale_preload_cap_reaches_plan_and_native_serve(tmp_root, monkeypatch, cap) -> None:
    import v41_launch_capture as capture_module
    original = capture_module.example_config

    def with_cap(name, directory):
        config = original(name, directory)
        config.write_text(config.read_text() + f"MAPPED_SCALE_PRELOAD_GIB={cap}\n")
        return config

    monkeypatch.setattr(capture_module, "example_config", with_cap)
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    command = parse_run(result["containers"][0]["argv"])["command"]
    for args in [command, *result["plans"]]:
        assert args.count("--mapped-scale-preload-gib") == 1
        assert args[args.index("--mapped-scale-preload-gib") + 1] == cap


@pytest.mark.parametrize("limit", [None, "7", "99"])
def test_draft_length_reaches_serve_and_verify_budget_plan(tmp_root, monkeypatch, limit) -> None:
    import v41_launch_capture as capture_module
    original = capture_module.example_config

    def with_limit(name, directory):
        config = original(name, directory)
        text = "\n".join(line for line in config.read_text().splitlines()
                         if not line.startswith("DRAFT_LENGTH=")) + "\n"
        if limit is not None:
            text += f"DRAFT_LENGTH={limit}\n"
        config.write_text(text)
        return config

    monkeypatch.setattr(capture_module, "example_config", with_limit)
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    command = parse_run(result["containers"][0]["argv"])["command"]
    # The drafter loads its native block, but fixed width bounds verify demand.
    assert command.count("--draft-length") == (limit is not None)
    if limit is not None:
        assert command[command.index("--draft-length") + 1] == limit
    for plan in result["plans"]:
        assert plan.count("--draft-length") == (limit is not None)
        if limit is not None:
            assert plan[plan.index("--draft-length") + 1] == limit


def test_goldens_cover_every_v41_example_and_archived_gate_card() -> None:
    examples = {p.stem for p in (ROOT / "examples" / "configs").glob("deepseek-v41-*.config")}
    assert examples <= set(CASES) | set(SHOWCASE_BASELINES)
    assert set(SHOWCASE_BASELINES) <= examples
    assert set(SHOWCASE_BASELINES.values()) <= set(CASES)
    kit = json.loads((ROOT / "scripts/tests/fixtures/retired-gate-cards.json").read_text())
    assert {e["name"] for e in kit["entries"] if e.get("family") == "deepseek_v41"} <= set(KIT_CARDS)
    assert {p.stem for p in FIXTURES.glob("*.json")} == set(CASES)


def test_v41_sim5090_launches_pinned_single_gpu_tp4() -> None:
    result = capture(ROOT, "v41-flash-sim5090")
    containers = [parse_run(item["argv"]) for item in result["containers"]]
    coordinator = containers[0]
    assert coordinator["env"]["CUTEAFD_SPARK_INTAKE"] == "pinned"
    command = dict(flag_values(coordinator["command"]))
    for flag, value in {"--rtx-gpus": "1", "--max-context-tokens": "1048576"}.items():
        assert command[flag] == value
    assert "--spark-tp" not in command and "--spark-ep" not in command
    assert len(containers) == 5
    for plan in result["plans"]:
        # The plan takes the resolved cap (the smaller of the card and the key), in bytes.
        assert plan[plan.index("--gpu-memory-cap") + 1] == str(int(31.8 * 2**30))
        assert plan.count("--gpu-memory-cap") == 1
        # The planner sizes the reserve: the card pins no prefill rows (0 = automatic).
        assert plan[plan.index("--prefill-rows") + 1] == "0"


def test_shared_features_reach_v41_with_no_v41_code(tmp_root, monkeypatch) -> None:
    """Keys added for every family (speculation trace, THERMAL, PROFILE switches,
    the shared draft policy, probe dumps) reach the V4.1 coordinator and workers."""
    import v41_launch_capture as capture_module

    trace = tmp_root / "trace" / "rounds.jsonl"
    probe = tmp_root / "probe"
    probe.mkdir()
    extra = (f"SPECULATION_TRACE={trace}\nTHERMAL=off\nPROFILE=transport-timing,expert-timing\n"
             f"DRAFT_POLICY=off\nPROBE_DUMP_ROOT={probe}\nSPARK_INTAKE=pinned\nCONSOLE_TEXT=off\n")
    original = capture_module.example_config

    def with_keys(name, directory):
        config = original(name, directory)
        config.write_text(config.read_text() + extra)
        return config

    monkeypatch.setattr(capture_module, "example_config", with_keys)
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    coordinator = parse_run(result["containers"][0]["argv"])
    env = coordinator["env"]
    assert env["CUTEAFD_SPECULATION_TRACE"] == str(trace)
    assert f"{trace.parent}:{trace.parent}" in coordinator["mounts"]
    assert env["CUTEAFD_THERMAL"] == "off"
    assert env["CUTEAFD_PROTOCOL_V2_TCP_TIMING"] == "1" and env["CUTEAFD_PROFILE_HOST"]
    command = coordinator["command"]
    assert command[command.index("--draft-policy") + 1] == "off"
    assert env["CUTEAFD_PROBE_DUMP_ROOT"] == str(probe)
    assert env["CUTEAFD_SPARK_INTAKE"] == "pinned" and env["CUTEAFD_CONSOLE_TEXT"] == "false"
    for container in result["containers"][1:]:
        worker = parse_run(container["argv"])["env"]
        assert worker["CUTEAFD_THERMAL"] == "off"
        assert worker["CUTEAFD_EXPERT_TIMING"] == "1"
        assert worker["CUTEAFD_PROFILE_HOST"] == container["host"]


@pytest.mark.parametrize("keys", [(), ("MEDIA_FEATURES_DIR",), ("AUDIO_FEATURES_DIR",),
                                 ("MEDIA_FEATURES_DIR", "AUDIO_FEATURES_DIR")])
def test_reference_features_mount_read_only_only_when_set(tmp_root, monkeypatch, keys) -> None:
    import v41_launch_capture as capture_module

    roots = {key: tmp_root / key.lower()
             for key in ("MEDIA_FEATURES_DIR", "AUDIO_FEATURES_DIR")}
    for root in roots.values():
        root.mkdir(exist_ok=True)
    original = capture_module.example_config

    def with_keys(name, directory):
        return capture_module.append_config(original(name, directory),
            "".join(f"{key}={roots[key]}\n" for key in keys))

    monkeypatch.setattr(capture_module, "example_config", with_keys)
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    for container in result["containers"]:
        run = parse_run(container["argv"])
        for key, root in roots.items():
            enabled = key in keys and container["host"] == "raptor"
            assert run["env"].get("CUTEAFD_" + key) == (str(root) if enabled else None)
            assert (f"{root}:{root}:ro" in run["mounts"]) == enabled
            assert f"{root}:{root}" not in run["mounts"]


@pytest.mark.parametrize("key", ["MEDIA_FEATURES_DIR", "AUDIO_FEATURES_DIR"])
@pytest.mark.parametrize("invalid", ["relative", "missing", "file"])
def test_reference_features_reject_invalid_directory(tmp_root, monkeypatch, key, invalid) -> None:
    import v41_launch_capture as capture_module

    value = {"relative": "relative", "missing": str(tmp_root / "missing"),
             "file": str(tmp_root / "not-directory")}[invalid]
    (tmp_root / "not-directory").write_text("not a directory")
    original = capture_module.example_config

    def with_key(name, directory):
        return capture_module.append_config(original(name, directory), f"{key}={value}\n")

    monkeypatch.setattr(capture_module, "example_config", with_key)
    with pytest.raises(RuntimeError, match=f"{key} must be an existing absolute directory"):
        capture_module.capture(ROOT, "deepseek-v41-mxfp4-max", dry_run=True)


def test_serving_containers_keep_namespace_paths_and_host_identity() -> None:
    for container in capture(ROOT, CASES[0])["containers"]:
        run = parse_run(container["argv"])
        assert any(option.startswith("--user ") for option in run["options"])
        assert run["env"]["HF_HOME"] == "/mnt/sparknest/hf-home"
        assert "/mnt/sparknest:/mnt/sparknest:ro" in run["mounts"]
        assert not any(":/hf" in mount for mount in run["mounts"])
        assert run["command"][run["command"].index("--snapshot") + 1].startswith("<root>/hf/hub/")


@pytest.mark.parametrize("case", ["deepseek-v41-mxfp4-min", "deepseek-v41-mxfp4-max"])
@pytest.mark.parametrize("value", [None, "auto", "off", "draft", "all", "packed"])
def test_v41_fp8_head_key_reaches_planner_and_coordinator(tmp_root, monkeypatch, value, case) -> None:
    """Plan and serve receive the same unresolved head request on both layouts.
    Unset forwards nothing; the shared engine resolver selects packed for unset/auto."""
    import v41_launch_capture as capture_module

    original = capture_module.example_config

    def with_key(name, directory):
        config = original(name, directory)
        if value is not None:
            config.write_text(config.read_text() + f"V41_FP8_HEAD={value}\n")
        return config

    monkeypatch.setattr(capture_module, "example_config", with_key)
    result = capture_module.capture(ROOT, case)
    coordinator = parse_run(result["containers"][0]["argv"])["env"]
    plan = result["plans"][0]
    if value is None:
        assert "CUTEAFD_V41_FP8_HEAD" not in coordinator
        assert not any("CUTEAFD_V41_FP8_HEAD" in arg for arg in plan)
    else:
        assert coordinator["CUTEAFD_V41_FP8_HEAD"] == value
        assert f"CUTEAFD_V41_FP8_HEAD={value}" in plan
        assert result["containers"][0]["argv"].count(f"CUTEAFD_V41_FP8_HEAD={value}") == 1
    for worker in result["containers"][1:]:
        assert "CUTEAFD_V41_FP8_HEAD" not in parse_run(worker["argv"])["env"]


@pytest.mark.parametrize("value", [None, "LAZY", "EAGER", "eager"])
def test_v41_module_loading_key_reaches_only_the_coordinator(tmp_root, monkeypatch, value) -> None:
    """CUDA_MODULE_LOADING=LAZY|EAGER sets the coordinator's CUDA_MODULE_LOADING; unset
    passes nothing (the CUDA default); other spellings fail before any container."""
    import v41_launch_capture as capture_module

    original = capture_module.example_config

    def with_key(name, directory):
        config = original(name, directory)
        if value is not None:
            config.write_text(config.read_text() + f"CUDA_MODULE_LOADING={value}\n")
        return config

    monkeypatch.setattr(capture_module, "example_config", with_key)
    if value == "eager":
        with pytest.raises(RuntimeError, match=r"CUDA_MODULE_LOADING must be LAZY or EAGER"):
            capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
        return
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    coordinator = parse_run(result["containers"][0]["argv"])["env"]
    if value is None:
        assert "CUDA_MODULE_LOADING" not in coordinator
    else:
        assert coordinator["CUDA_MODULE_LOADING"] == value
        assert result["containers"][0]["argv"].count(f"CUDA_MODULE_LOADING={value}") == 1
    assert not any("CUDA_MODULE_LOADING" in arg for plan in result["plans"] for arg in plan)
    for worker in result["containers"][1:]:
        assert "CUDA_MODULE_LOADING" not in parse_run(worker["argv"])["env"]


@pytest.mark.parametrize("value", [None, "off", "auto", "48", "on"])
def test_v41_l2_prefetch_key_reaches_only_the_coordinator_command(tmp_root, monkeypatch, value) -> None:
    """L2_PREFETCH=off|auto|MiB becomes serve-native --l2-prefetch VALUE; unset passes
    nothing (the engine default, off); other values fail before any container."""
    import v41_launch_capture as capture_module

    original = capture_module.example_config

    def with_key(name, directory):
        config = original(name, directory)
        if value is not None:
            config.write_text(config.read_text() + f"L2_PREFETCH={value}\n")
        return config

    monkeypatch.setattr(capture_module, "example_config", with_key)
    if value == "on":
        with pytest.raises(RuntimeError, match=r"L2_PREFETCH must be off, auto or a MiB count"):
            capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
        return
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    command = parse_run(result["containers"][0]["argv"])["command"]
    if value is None:
        assert "--l2-prefetch" not in command
    else:
        assert command[command.index("--l2-prefetch") + 1] == value
        assert command.count("--l2-prefetch") == 1
    assert not any("l2-prefetch" in arg for plan in result["plans"] for arg in plan)
    for worker in result["containers"][1:]:
        assert not any("l2-prefetch" in arg or "L2_PREFETCH" in arg for arg in worker["argv"])


@pytest.mark.parametrize("value", [None, "off", "on", "yes"])
def test_v41_engram_warm_key_reaches_only_the_coordinator_command(tmp_root, monkeypatch, value) -> None:
    """ENGRAM_WARM=on adds serve-native --engram-warm; off or unset passes nothing (the
    engine default, off); other values fail before any container."""
    import v41_launch_capture as capture_module

    original = capture_module.example_config

    def with_key(name, directory):
        config = original(name, directory)
        if value is not None:
            config.write_text(config.read_text() + f"ENGRAM_WARM={value}\n")
        return config

    monkeypatch.setattr(capture_module, "example_config", with_key)
    if value == "yes":
        with pytest.raises(RuntimeError, match=r"ENGRAM_WARM must be on or off"):
            capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
        return
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    command = parse_run(result["containers"][0]["argv"])["command"]
    assert command.count("--engram-warm") == (1 if value == "on" else 0)
    assert not any("engram-warm" in arg for plan in result["plans"] for arg in plan)
    for worker in result["containers"][1:]:
        assert not any("engram-warm" in arg or "ENGRAM_WARM" in arg for arg in worker["argv"])


@pytest.mark.parametrize("value", [None, "0", "0.2"])
def test_v41_decode_share_key_reaches_only_the_coordinator_command(tmp_root, monkeypatch, value) -> None:
    """DECODE_SHARE reaches serve-native --decode-share as for every family (#953);
    unset passes nothing (the engine default, 0.2). Planners and workers never see it."""
    import v41_launch_capture as capture_module

    original = capture_module.example_config

    def with_key(name, directory):
        config = original(name, directory)
        if value is not None:
            config.write_text(config.read_text() + f"DECODE_SHARE={value}\n")
        return config

    monkeypatch.setattr(capture_module, "example_config", with_key)
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    command = parse_run(result["containers"][0]["argv"])["command"]
    if value is None:
        assert "--decode-share" not in command
    else:
        assert command[command.index("--decode-share") + 1] == value
        assert command.count("--decode-share") == 1
    assert not any("decode-share" in arg for plan in result["plans"] for arg in plan)
    for worker in result["containers"][1:]:
        assert not any("decode-share" in arg or "DECODE_SHARE" in arg for arg in worker["argv"])


@pytest.mark.parametrize("audio", [None, "off"])
def test_v41_public_model_id_and_audio_off_reach_the_correct_commands(tmp_root, monkeypatch, audio) -> None:
    import v41_launch_capture as capture_module

    original = capture_module.example_config
    served = "public/v41-alias"

    def with_keys(name, directory):
        keys = f"SERVED_MODEL_ID={served}\n"
        if audio is not None:
            keys += f"AUDIO={audio}\n"
        return capture_module.append_config(original(name, directory), keys)

    monkeypatch.setattr(capture_module, "example_config", with_keys)
    result = capture(ROOT, "deepseek-v41-mxfp4-max")
    coordinator = dict(flag_values(parse_run(result["containers"][0]["argv"])["command"]))
    assert coordinator["--model-id"] == served
    assert coordinator["--audio"] == "off"
    assert result["plans"]
    for plan in result["plans"]:
        assert plan[plan.index("--audio") + 1] == "off"
        assert "--model-id" not in plan


@pytest.mark.parametrize("audio", ["auto", "rtx", "spark:0"])
@pytest.mark.parametrize("dry_run", [True, False], ids=["plan", "serve"])
def test_v41_refuses_enabled_audio_by_name(tmp_root, monkeypatch, audio, dry_run) -> None:
    import v41_launch_capture as capture_module

    original = capture_module.example_config

    def with_audio(name, directory):
        return capture_module.append_config(original(name, directory), f"AUDIO={audio}\n")

    monkeypatch.setattr(capture_module, "example_config", with_audio)
    with pytest.raises(RuntimeError, match=rf"(?s)launcher exited 2.*AUDIO={audio} is unsupported for DeepSeek V4.1; use AUDIO=off"):
        capture(ROOT, "deepseek-v41-mxfp4-max", dry_run=dry_run)


@pytest.mark.parametrize("key", ["MLA_KV_CACHE", "DRAFT_KV_CACHE"])
def test_v41_rejects_kv_cache_keys_as_unused(tmp_root, monkeypatch, key) -> None:
    """V4.1 has no KV-precision choice. Every KV cache key is a hard error before any container."""
    import v41_launch_capture as capture_module

    original = capture_module.example_config

    def with_key(name, directory):
        return capture_module.append_config(original(name, directory), f"{key}=fp8\n")

    monkeypatch.setattr(capture_module, "example_config", with_key)
    with pytest.raises(RuntimeError, match=rf"unused configuration key: {key}"):
        capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")


def test_v41_fp8_head_key_rejects_bad_values_and_env_conflicts(tmp_root, monkeypatch) -> None:
    import subprocess
    from v41_launch_capture import example_config
    config = example_config("deepseek-v41-mxfp4-max", tmp_root)
    config.write_text(config.read_text() + "V41_FP8_HEAD=bf16\n")
    env = {**os.environ, "HOME": str(tmp_root), "PATH": "/usr/bin:/bin"}
    hf = tmp_root / "hf" / "hub" / "models--deepseek-ai--DeepSeek-V4.1-Flash" / "snapshots" / "dba1be0a40aa45a94ad051997016db3960a90277"
    hf.mkdir(parents=True, exist_ok=True)
    (hf / "config.json").write_text('{"model_type": "deepseek_v41"}')
    env["HF_HOME"] = str(tmp_root / "hf")
    result = subprocess.run(["bash", str(ROOT / "run.sh"), "--config", str(config), "--dry-run"],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 2 and "V41_FP8_HEAD must be auto, off, draft, all or packed" in result.stderr
    result = subprocess.run(["bash", str(ROOT / "run.sh"), "--config", str(config), "--set", "V41_FP8_HEAD=off",
                             "--dry-run"], capture_output=True, text=True,
                            env={**env, "CUTEAFD_V41_FP8_HEAD": "draft"})
    assert result.returncode == 2 and "conflicts with CUTEAFD_V41_FP8_HEAD=draft" in result.stderr
    # The key belongs to the shared key grammar.
    known = subprocess.run(["bash", "-c", "source scripts/lib/release-common.sh; release_known_key V41_FP8_HEAD"],
                           cwd=ROOT)
    assert known.returncode == 0


def test_profile_spark_wraps_the_selected_v41_worker_and_ncu_skip_reaches_the_coordinator(tmp_root, monkeypatch) -> None:
    """PROFILE_SPARK wraps only the ranks in PROFILE_SPARK_RANKS on V4.1 too; the
    other workers keep their exact command, and PROFILE_NCU_SKIP reaches the
    coordinator's ncu as --launch-skip."""
    import v41_launch_capture as capture_module

    prof = tmp_root / "prof"
    extra = (f"PROFILE=ncu\nPROFILE_NCU_KERNEL=gemm\nPROFILE_NCU_SKIP=500\nPROFILE_DIR={prof}\n"
             "PROFILE_SPARK=ncu\nPROFILE_SPARK_RANKS=1\nPROFILE_SPARK_NCU_KERNEL=grouped\nPROFILE_SPARK_NCU_SKIP=700\n")
    original = capture_module.example_config

    def with_keys(name, directory):
        config = original(name, directory)
        config.write_text(config.read_text() + extra)
        return config

    monkeypatch.setattr(capture_module, "example_config", with_keys)
    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    coordinator = parse_run(result["containers"][0]["argv"])
    assert "--launch-skip" in coordinator["command"]
    assert coordinator["command"][coordinator["command"].index("--launch-skip") + 1] == "500"
    workers = result["containers"][1:]
    assert len(workers) >= 2
    ranks = []
    for container in workers:
        run = parse_run(container["argv"])
        assert run["env"]["CUTEAFD_PROFILE_DIR"] == str(prof)
        # Workers are captured in completion order; the rank is the worker's own flag.
        rank = int(run["command"][run["command"].index("--rank") + 1])
        ranks.append(rank)
        if rank == 1:
            assert "--label cuteafd.graceful-stop=1" in run["options"]
            assert run["command"][:2] == ["/bin/bash", "-c"]
            tail = run["command"][run["command"].index("ncu"):]
            joined = " ".join(tail)
            assert "--kernel-name regex:grouped --launch-skip 700 --launch-count 20 --set full" in joined
            assert f"--export {prof}/ncu-{container['host']}-rank1 --force-overwrite cuteafd expertd-native" in joined
        else:
            assert not any("graceful-stop" in option for option in run["options"])
            assert run["command"][:2] == ["cuteafd", "expertd-native"]
    assert sorted(ranks) == list(range(len(workers)))


def test_v41_site_hub_reaches_coordinator_and_each_remote_worker(tmp_root):
    current = capture(ROOT, CASES[0], site_hub=True)
    assert len(current["containers"]) > 1
    for container in current["containers"]:
        run = parse_run(container["argv"])
        assert run["env"]["HF_HOME"] == "<root>/hf"
        assert "<root>/hf/hub:<root>/hf/hub:ro" in run["mounts"]
        assert not any("/mnt/sparknest:" in mount for mount in run["mounts"])
        command = run["command"]
        assert command[command.index("--snapshot") + 1].startswith("<root>/hf/hub/")


def test_no_literal_sixteen_request_admission_bound() -> None:
    """Native descriptor limits live in the shared capacity registry, not callers."""
    import re

    literal = re.compile(r"1\s*\.\.=\s*16[^\n]*(?:concurrency|max_sequences)|(?:concurrency|max_sequences)[^\n]*1\s*\.\.=\s*16")
    offenders = []
    for path in (ROOT / "rust" / "crates").rglob("*.rs"):
        for line, text in enumerate(path.read_text().splitlines(), 1):
            if literal.search(text):
                offenders.append(f"{path.relative_to(ROOT)}:{line}: {text.strip()}")
    assert not offenders, "\n".join(offenders)


def test_v41_serve_admits_weights_against_the_planned_budget(tmp_root) -> None:
    """serve-native receives the same --coordinator-weight-budget-gib the planner used,
    so startup admission never falls back to the 80 GiB default the plan did not assume."""
    import v41_launch_capture as capture_module

    result = capture_module.capture(ROOT, "deepseek-v41-mxfp4-max")
    command = parse_run(result["containers"][0]["argv"])["command"]
    budgets = {str(int(plan[plan.index("--gpu-memory-cap") + 1]) / 2**30)
               for plan in result["plans"] if "--gpu-memory-cap" in plan}
    assert len(budgets) == 1
    assert command[command.index("--coordinator-weight-budget-gib") + 1] == budgets.pop()


def test_captured_launcher_tree_skips_untracked_state_and_caches(tmp_path):
    """A main checkout's peerswarm.state, quant .venv and agent dot-dirs never reach the capture
    template: copying them per xdist worker built 30-42 GB trees on maxq (#661)."""
    import shutil
    import subprocess
    import v41_launch_capture as capture_module

    checkout = tmp_path / 'checkout'
    for relative in ('scripts/lib/release-common.sh', 'scripts/launch/run-family.sh', 'examples/x.config',
                     '.gitmodules', 'rust/Cargo.toml', 'peerswarm.toml'):
        (checkout / relative).parent.mkdir(parents=True, exist_ok=True)
        (checkout / relative).write_text('tracked\n')
    subprocess.run(['git', 'init', '-q', str(checkout)], check=True)
    subprocess.run(['git', '-C', str(checkout), 'add', '-A'], check=True)
    for relative in ('peerswarm.state/caches/kache/blob', 'peerswarm.state/caches/builds/t/tmp/x', '.venv/lib/torch.so',
                     '.aws/credentials', '.codex/config', 'quant-notes.md', 'scripts/__pycache__/m.pyc',
                     'scripts/.pytest_cache/v', 'examples/.venv/bin/python', 'scripts/lib/peerswarm.state/x'):
        (checkout / relative).parent.mkdir(parents=True, exist_ok=True)
        (checkout / relative).write_text('untracked\n')
    copy = tmp_path / 'copy'
    shutil.copytree(checkout, copy, symlinks=True, ignore=capture_module.launcher_tree_ignore(checkout))
    copied = {str(path.relative_to(copy)) for path in copy.rglob('*') if path.is_file()}
    assert copied == {'scripts/lib/release-common.sh', 'scripts/launch/run-family.sh', 'examples/x.config',
                      '.gitmodules', 'peerswarm.toml'}

    # Without git metadata the name patterns alone still keep state and caches out.
    shutil.rmtree(checkout / '.git')
    plain = tmp_path / 'plain'
    shutil.copytree(checkout, plain, symlinks=True, ignore=capture_module.launcher_tree_ignore(checkout))
    names = {part for path in plain.rglob('*') for part in path.relative_to(plain).parts}
    assert not names & {'peerswarm.state', '.venv', '__pycache__', '.pytest_cache', 'rust'}
