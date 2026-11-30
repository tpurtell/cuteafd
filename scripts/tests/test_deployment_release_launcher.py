"""S5 preserves final serving commands for every release-smoke configuration."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from v41_launch_capture import ROOT, capture, parse_run, namespace_launch_contract

MATRIX = json.loads((ROOT / "scripts/bench/release-smoke.example.json").read_text())
# Keep testing the retired layouts' launch contracts without making them live smoke cards.
ARCHIVED = json.loads((ROOT / "scripts/tests/fixtures/retired-release-example-cards.json").read_text())
ENTRIES = MATRIX["entries"] + ARCHIVED["entries"]
FIXTURES = Path(__file__).parent / "fixtures/deployment-launch"
BASELINE_CAPTURES = {
    "glm53-exl3-k6core-min": "glm53-exl3-min",
    "glm53-exl3-k6core-max": "glm53-exl3-max",
    "v41-flash-max-fp8-reply": "v41-flash-max",
    "v41-flash-max-nvfp4-reply": "v41-flash-max",
}



DECODE_GRAPH_FAMILIES = {"glm5", "glm5_flash", "qwen4", "qwen3_5", "mimo_v2", "step5", "muse_spark",
                         "inkling2", "inkling2_mini", "deepseek_v4", "deepseek_v41", "kimi_k3",
                         "minimax_m3", "hy4", "hy4_flash"}

def release_entry(entry: dict) -> dict:
    """Apply all smoke overrides while keeping process fixtures portable."""
    entry = {**entry, "set": {**MATRIX["defaults"]["set"], **entry.get("set", {})}}
    cfg_path = ROOT / entry["config"]
    for line in cfg_path.read_text().splitlines():
        if line.startswith("SPARK_") and "_HOST=" in line:
            key, val = line.split("=", 1)
            if "replace-me" in val.lower() and key not in entry["set"]:
                entry["set"][key] = f"worker-{key.split('_')[1]}"
    for key in entry["set"]:
        if key.startswith("SPARK_") and key.endswith("_HOST"):
            entry["set"][key] = f"worker-{key.split('_')[1]}"
        elif key.startswith("SPARK_") and "_LANE_" in key:
            rank = int(key.split("_")[1])
            entry["set"][key] = f"192.0.{2 if key.endswith('_A') else 3}.{rank + 1}"
    return entry


@pytest.mark.parametrize("entry,swa_kv,decode_graphs", [
    pytest.param(entry, swa_kv, decode_graphs,
                 id=entry["name"] + (f"-{swa_kv}" if swa_kv else "")
                 + ("-graphs-off" if decode_graphs == "off" else ""))
    for entry in ENTRIES
    for swa_kv in ([None, "bf16", "i8", "fp8"] if entry["family"] == "mimo_v2" else [None])
    for decode_graphs in ([None, "off"] if entry["family"] == "mimo_v2" else [None])
])
@pytest.mark.parametrize("draft_kv", ["bf16", "fp8"])
def test_deployment_preserves_release_container_commands(
    entry: dict, swa_kv: str | None, draft_kv: str, decode_graphs: str | None,
) -> None:
    golden_name = BASELINE_CAPTURES.get(entry['name'], entry['name'])
    golden_text = (FIXTURES / f"{golden_name}.json").read_text()
    if entry['name'].startswith('glm53-exl3-k6core-'):
        # Core storage changes inside the loader, not the launch ABI. Compare
        # against K4-v1's full capture, changing only checkpoint and endpoints.
        golden_text = golden_text.replace('models--wrldsuksgo2mars--GLM-5.3-EXL3-K4-v1',
                                           'models--wrldsuksgo2mars--GLM-5.3-EXL3-K4-Core-K6')
        golden_text = golden_text.replace('47af23347db743b4666d952e2eb48f2b01c3fede',
                                           '5a4e83a09a11f3145332ed632d28a9894ea88225')
    if entry['name'] in BASELINE_CAPTURES:
        baseline = next(e for e in ENTRIES if e['name'] == golden_name)
        for key in ('ADDR', 'EXPERT_PORT'):
            old = baseline['set'][key].rsplit(':', 1)[-1]
            new = entry['set'][key].rsplit(':', 1)[-1]
            golden_text = golden_text.replace(':' + old, ':' + new)
            if key == 'EXPERT_PORT':
                golden_text = golden_text.replace(':' + str(int(old) + 100), ':' + str(int(new) + 100))
                for rank in range(len(entry['sparks'])):
                    golden_text = golden_text.replace(
                        f'cuteafd-spark-expert-worker-{rank}-{old}',
                        f'cuteafd-spark-expert-worker-{rank}-{new}')
    golden = json.loads(golden_text)
    if entry["name"] == "v4-flash-max":
        # The RTX pair now owns all 43 expert layers; retain the historical
        # coordinator contract, deliberately retiring its four Spark workers.
        assert [run["host"] for run in golden] == ["coordinator", *[f"worker-{i}" for i in range(4)]]
        golden = golden[:1]
    selected = release_entry(entry)
    compact_draft = entry["family"] in {"glm5", "glm5_flash", "mimo_v2"}
    if compact_draft:
        selected["set"]["DRAFT_KV_CACHE"] = draft_kv
    if swa_kv is not None:
        selected["set"]["SWA_KV_CACHE"] = swa_kv
    if decode_graphs is not None:
        selected["set"]["DECODE_GRAPHS"] = decode_graphs
    current = capture(ROOT, entry["name"], release_entry=selected)
    assert [run["host"] for run in current["containers"]] == [run["host"] for run in golden]
    for old, new in zip(golden, current["containers"]):
        before, after = namespace_launch_contract(parse_run(old["argv"])), parse_run([arg.replace(os.environ["CUTEAFD_FUSE_SYSFS_ROOT"], "/sys/fs/fuse/connections").replace(os.environ["CUTEAFD_SPARKNEST_RUN_DIR"], "/srv/sparknest/run") for arg in new["argv"]])
        if entry["name"].endswith(("-fp8-reply", "-nvfp4-reply")):
            # The historical max capture used a WIP slot. These showcases use
            # release images: remove only that slot's exact mounts/env/entrypoint.
            before["options"].remove("--entrypoint /opt/cuteafd/share/release-entrypoint.sh")
            for name, value in {
                "PYTHONPATH": "/source/third_party/sparkinfer",
                "PATH": "/opt/cuteafd/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "CUTEAFD_NATIVE_LIB": "/opt/cuteafd/lib/libcuteafd_native.so",
            }.items():
                assert before["env"].pop(name) == value
            root = f"<root>/hosts/{old['host']}/.cache/cuteafd/wip-run/gate/serve-default"
            for source, destination in (("bin", "/opt/cuteafd/bin"), ("lib", "/opt/cuteafd/lib"),
                                        ("share", "/opt/cuteafd/share"), ("source", "/source")):
                before["mounts"].remove(f"{root}/{source}:{destination}:ro")
            role_key = ("COORDINATOR_DOCKER_INFERENCE" if old["host"] == "coordinator"
                        else "SPARK_EXPERT_DOCKER_INFERENCE")
            before["image"] = selected["set"][role_key]
            if old["host"] == "coordinator":
                before["env"]["CUTEAFD_IMAGE"] = before["image"]
                for phase in ("PREFILL", "DECODE"):
                    key = f"CUTEAFD_SPARK_{phase}_REPLY_FORMAT"
                    before["env"][key] = entry["set"][f"SPARK_{phase}_REPLY_FORMAT"]
        # Serving containers now run under --init (tini forwards SIGTERM to the daemon).
        if "--init" not in before["options"]:
            before["options"] = sorted([*before["options"], "--init"])
        if old["host"] == "coordinator":
            # capture() bounds readiness to 30s; admission now shares that deadline.
            before["env"]["CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS"] = "30"
            if entry["family"] in {"deepseek_v4", "mimo_v2", "kimi_k3", "glm5"}:
                # Telemetry defaults on in adapted families; historical captures
                # predate it. This is the first family-specific serve argument.
                position = before["command"].index("--embedding-placement") + 2
                before["command"][position:position] = ["--expert-usage"]
            if entry["family"] == "mimo_v2":
                # MiMo defaults to the qualified TP2 drafter on split pairs.
                tp2_dflash = ("true" if "--split-device" in before["command"]
                              and "--draft" in before["command"] else "false")
                # The launcher emits it after the telemetry switch.
                position = before["command"].index("--embedding-placement") + 3
                before["command"][position:position] = ["--tp2-dflash", tp2_dflash]
                anchor = "--gqa-kv-cache" if "--gqa-kv-cache" in before["command"] else "--prefix-partial"
                position = before["command"].index(anchor) + 2
                before["command"][position:position] = ["--swa-kv-cache", swa_kv or "i8"]
                for flag, value in [("--prefill-rows", "2752"), ("--prefill-waves", "3")]:
                    before["command"][before["command"].index(flag) + 1] = value
                position = before["command"].index("--prefill-waves") + 2
                before["command"][position:position] = ["--prefill-span-rows", "16384"]
            ranks = int(selected["set"]["SPARK_COUNT"])
            # The planner's fixed depth (TJ 2026-10-28): three units of the
            # reserve with Sparks, one 4096-row unit without.
            waves = 3 if ranks else 1
            unit = 2752 if waves == 3 else 4096
            if entry["family"] == "qwen4":
                if "--rtx-expert-layers" in before["command"]:
                    position = before["command"].index("--rtx-expert-layers")
                    assert before["command"][position + 1] == "all"
                    assert "--rtx-expert-layers" not in after["command"]
                    # Auto now solves the same all-local endpoint when no
                    # Spark fallback exists; it is not an implicit `all` pin.
                    del before["command"][position:position + 2]
                position = before["command"].index("--console-secret-file")
                before["command"][position:position] = ["--prefill-rows", str(unit), "--prefill-waves", str(waves)]
            if entry["family"] == "glm5":
                for flag, value in [("--prefill-rows", unit), ("--prefill-waves", waves),
                                    ("--prefill-span-rows", unit * waves)]:
                    before["command"][before["command"].index(flag) + 1] = str(value)
            if entry["family"] == "deepseek_v4":
                if entry["name"] == "v4-flash-max":
                    position = before["command"].index("--peers")
                    assert before["command"][position + 1] == ",".join(
                        f"192.0.2.{i + 1}:19905" for i in range(4))
                    del before["command"][position:position + 2]
                    assert "--peers" not in after["command"]
                # V4 forwards the planner's resolved unit and wave defaults.
                anchor = "--split-device" if "--split-device" in before["command"] else "--pool-tokens"
                position = before["command"].index(anchor) + 2
                before["command"][position:position] = ["--prefill-rows", str(unit), "--prefill-waves", str(waves)]
                if "--split-device" in before["command"] and "--dspark" in before["command"]:
                    before["command"].insert(before["command"].index("--dspark") + 1, "--tp2-dspark-experts")
            if entry["family"] == "glm5":
                position = after["command"].index("--tp2-dflash")
                assert after["command"].count("--tp2-dflash") == 1
                tp2_dflash = ("true" if "--split-device" in before["command"]
                              and ("--draft" in before["command"] or "--dspark" in before["command"]) else "false")
                assert after["command"][position + 1] == tp2_dflash
                del after["command"][position:position + 2]
            if entry["family"] == "glm5_flash":
                # Plan and serve defer auto to the shared checkpoint/topology resolver.
                # The server publishes the resolved head in report settings and its load log.
                head = after["command"].index("--fp8-head")
                assert after["command"].count("--fp8-head") == 1
                assert after["command"][head + 1] == "auto"
                before["command"][before["command"].index("--fp8-head") + 1] = "auto"
                # The new default splits on active two-RTX DFlash2 layouts.
                position = after["command"].index("--tp2-dflash")
                assert after["command"].count("--tp2-dflash") == 1
                tp2_dflash = ("true" if "--split-device" in before["command"]
                              and "--draft" in before["command"] else "false")
                assert after["command"][position + 1] == tp2_dflash
                del after["command"][position:position + 2]
                if "--vision-peers" in before["command"]:
                    endpoints = before["command"][before["command"].index("--vision-peers") + 1].split(",")
                    # Historical endpoint lanes encode the physical rank, not expert-world order.
                    physical = ",".join(str(int(peer.split(":")[0].rsplit(".", 1)[1]) - 1)
                                        for peer in endpoints)
                    position = before["command"].index("--encoder-revision") + 2
                    before["command"][position:position] = ["--vision-peer-ranks", physical]
                # Resolved enum flags can move later in argv; retain the exact
                # values and uniqueness checks, not an irrelevant ordering.
                for flag in ("--index-cache", "--replay-records", "--draft-linear"):
                    if flag in before["command"]:
                        position = before["command"].index(flag)
                        expected_value = before["command"][position + 1]
                        actual = after["command"].index(flag)
                        assert after["command"].count(flag) == 1
                        assert after["command"][actual + 1] == expected_value
                        del before["command"][position:position + 2]
                        del after["command"][actual:actual + 2]
                # The span is exactly the live rows (no old 16384 span).
                position = before["command"].index("--console-secret-file")
                before["command"][position:position] = ["--prefill-rows", str(unit), "--prefill-waves", str(waves),
                    "--prefill-span-rows", str(unit * waves)]
            if compact_draft:
                anchor = {"glm5": "--pool-tokens", "glm5_flash": "--host-cache-bytes",
                          "mimo_v2": "--swa-kv-cache"}[entry["family"]]
                position = before["command"].index(anchor) + 2
                before["command"][position:position] = ["--draft-kv-cache", draft_kv]
        # Other families have no resolved-config fingerprint today; adding a
        # fabricated one is a failure. V4.1's fingerprint now also covers the
        # shared executor's prefill waves, which reach serve-native.
        if entry["family"] == "deepseek_v41" and "serve-native" in before["command"]:
            position = before["command"].index("--max-output-tokens") + 2
            before["command"][position:position] = ["--mapped-scale-preload-gib", "0"]
            command = after["command"]
            context_position = command.index("--max-context-tokens") + 1
            context = command[context_position]
            launch_config = dict(line.split("=", 1) for line in (ROOT / selected["config"]).read_text().splitlines()
                                 if line and not line.startswith("#"))
            launch_config.update(selected["set"])
            pinned_context = launch_config.get("MAX_CONTEXT_TOKENS")
            if pinned_context:
                assert context == pinned_context
            else:
                # Automatic context stays automatic; either CLI encoding has the same meaning.
                assert context in {"0", "auto"}, (entry["name"], context)
            waves = command[command.index("--prefill-waves") + 1]
            assert waves == ("3" if int(selected["set"]["SPARK_COUNT"]) else "1"), (entry["name"], waves)
            anchor = "--decode-lanes" if "--decode-lanes" in before["command"] else "--mapped-scale-preload-gib"
            position = before["command"].index(anchor) + 2
            # The reserve the units cut.
            reserve = command[command.index("--prefill-reserve-rows") + 1]
            before["command"][position:position] = ["--prefill-waves", waves, "--prefill-reserve-rows", reserve]
            if before["command"][before["command"].index("--rtx-gpus") + 1] == "1" and "--dspark" in before["command"]:
                before["command"][position:position] = ["--decode-rows", "128"]
            # Serve's unit is the planner's: a third of the reserve with Sparks.
            if waves == "3":
                before["command"][before["command"].index("--prefill-batch-tokens") + 1] = "2752"
            if before["command"][before["command"].index("--rtx-gpus") + 1] == "2" and "--dspark" in before["command"]:
                before["command"].insert(before["command"].index("--dspark") + 1, "--tp2-dspark-experts")
            position = before["command"].index("--mapped-scale-preload-gib") + 2
            before["command"][position:position] = ["--expert-usage"]

        if old["host"] == "coordinator" and entry["family"] != "deepseek_v41":
            # Every family's coordinator now takes its GPUs as V4.1's always did: CDI by
            # UUID and CUDA_VISIBLE_DEVICES in logical order (COORDINATOR_GPUS, primary first).
            from launcher_sandbox import FAKE_GPU_UUIDS
            indices = [option.split("=", 1)[1] for option in before["options"] if option.startswith("--device nvidia.com/gpu=")]
            uuids = [FAKE_GPU_UUIDS[int(index)] for index in indices]
            before["options"] = sorted([option for option in before["options"] if not option.startswith("--device nvidia.com/gpu=")]
                                       + [f"--device nvidia.com/gpu={uuid}" for uuid in uuids])
            before["env"]["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
        if old["host"] != "coordinator" and "--device-budget-bytes" in before["command"]:
            # Historical captures used the 100GiB weight budget as a device cap.
            # The stub planner now admits 108GiB unless the config overrides it.
            config = dict(line.split("=", 1) for line in (ROOT / selected["config"]).read_text().splitlines()
                          if line and not line.startswith("#"))
            config.update(selected["set"])
            expected = str(config.get("SPARK_MEMORY_CAP", 108 << 30))
            assert after["command"][after["command"].index("--device-budget-bytes") + 1] == expected
            before["command"][before["command"].index("--device-budget-bytes") + 1] = expected
        # The new default is an explicit checkpoint-native view, not an implicit
        # target-weight conversion. Historical captures predate this selector.
        if (entry["family"] in {"glm5", "glm5_flash", "kimi_k3", "step5", "muse_spark"}
                and (old["host"] != "coordinator" or entry["family"] in {"glm5", "glm5_flash"})):
            anchor = "--device-budget-bytes" if old["host"] != "coordinator" else "--embedding-placement"
            position = before["command"].index(anchor) + 2
            before["command"][position:position] = ["--core-view", "original"]
        if old["host"] == "coordinator" and entry["family"] == "glm5_flash":
            position = before["command"].index("--kda-fp8") + 1
            before["command"][position] = "off"
            for flag in ("--kda-output-shard", "--kda-prefill-expanded"):
                if flag in before["command"]:
                    before["command"].remove(flag)
        if old["host"] == "coordinator" and entry["family"] in DECODE_GRAPH_FAMILIES:
            # One typed `--decode-graphs` engine flag (default on) for these families;
            # historical captures carried it at family-specific positions or not at all.
            position = after["command"].index("--decode-graphs")
            assert after["command"][position + 1] == ("false" if decode_graphs == "off" else "true")
            del after["command"][position:position + 2]
            if "--decode-graphs" in before["command"]:
                position = before["command"].index("--decode-graphs")
                del before["command"][position:position + 2]
        if old["host"] == "coordinator" and "--coordinator-weight-budget-gib" not in before["command"]:
            # Serve admits resident weights against the planner's budget; historical
            # captures predate passing it and fell back to the 80 GiB default.
            planned = {str(int(plan[plan.index("--gpu-memory-cap") + 1]) / 2**30)
                       for plan in current["plans"] if "--gpu-memory-cap" in plan}
            assert len(planned) == 1, (entry["name"], planned)
            budget = planned.pop()
            command = after["command"]
            assert command.count("--coordinator-weight-budget-gib") == 1
            assert command[command.index("--coordinator-weight-budget-gib") + 1] == budget
            anchor_flag = "--snapshot" if entry["family"] != "deepseek_v41" else None
            if anchor_flag:
                position = before["command"].index(anchor_flag) + 2
            else:
                position = command.index("--coordinator-weight-budget-gib")
            before["command"][position:position] = ["--coordinator-weight-budget-gib", budget]
        if old["host"] == "coordinator" and entry["family"] == "mimo_v2" and "--draft" in after["command"]:
            # Rust now emits the same default FP8 choice for every MiMo alias.
            # Its position moves from family_args to draft_args; no KV/owner key changes.
            position = after["command"].index("--draft-fp8")
            assert after["command"].count("--draft-fp8") == 1
            assert after["command"][position + 1] == "true"
            del after["command"][position:position + 2]
            if "--draft-fp8" in before["command"]:
                position = before["command"].index("--draft-fp8")
                assert before["command"][position + 1] == "true"
                del before["command"][position:position + 2]
        if old["host"] == "coordinator" and entry["family"] == "qwen4" and "--mtp" in before["command"]:
            # Rust now forwards the recursive depth after admission. Its value
            # and uniqueness stay contractual; only the argv position changes.
            expected = before["command"].index("--mtp")
            actual = after["command"].index("--mtp")
            assert before["command"].count("--mtp") == after["command"].count("--mtp") == 1
            assert before["command"][expected + 1] == after["command"][actual + 1] == "3"
            del before["command"][expected:expected + 2]
            del after["command"][actual:actual + 2]
        fingerprint = "CUTEAFD_RELEASE_CONFIG_SHA256"
        if entry["family"] == "deepseek_v41" and fingerprint in before["env"]:
            assert after["env"][fingerprint] != before["env"][fingerprint], (entry["name"], old["host"])
            before["env"][fingerprint] = after["env"][fingerprint]
        if "--spark-memory-samples" in after["command"]:
            position = after["command"].index("--spark-memory-samples")
            samples = json.loads(after["command"][position + 1])
            assert samples and all(sample["bytes"] == 124211863552 and sample["boot_id"] == "fixture"
                                   for sample in samples)
            del after["command"][position:position + 2]
        assert after == before, (entry["name"], old["host"])
    # Non-default P3-C values receive a settings-only preflight before the
    # unchanged deployment plans. Validate the specific preflight channel.
    preflights = [p for p in current["plans"] if "--resolve-settings-only" in p]
    if entry["family"] == "mimo_v2" and (draft_kv != "fp8" or swa_kv in ("bf16", "fp8")):
        assert len(preflights) == 1
        assert "/run/cuteafd-p3c-kv-check.config" in preflights[0]
    else:
        assert not preflights
    assert all("--deployment" in plan for plan in current["plans"] if plan not in preflights)


@pytest.mark.parametrize("explicit", [None, 104 << 30])
def test_v41_worker_budget_comes_from_typed_deployment(explicit: int | None) -> None:
    entry = release_entry(next(e for e in ENTRIES if e["name"] == "v41-flash-min"))
    if explicit is not None:
        entry["set"]["SPARK_MEMORY_CAP"] = str(explicit)
    result = capture(ROOT, entry["name"], release_entry=entry)
    for plan in result["plans"]:
        if explicit is None:
            assert "--spark-memory-cap" not in plan
        else:
            assert plan[plan.index("--spark-memory-cap") + 1] == str(explicit)
    workers = [parse_run(run["argv"])["command"] for run in result["containers"] if run["host"] != "coordinator"]
    assert len(workers) == int(entry["set"]["SPARK_COUNT"])
    for worker in workers:
        assert worker[worker.index("--device-budget-bytes") + 1] == str(explicit or (108 << 30))


@pytest.mark.parametrize("entry", [e for e in ENTRIES if e["family"] != "deepseek_v41"], ids=lambda e: e["name"])
def test_all_family_deployment_dry_run_starts_no_serving_containers(entry: dict) -> None:
    result = capture(ROOT, entry["name"], release_entry=release_entry(entry), dry_run=True)
    assert result["containers"] == []
    assert len(result["plans"]) == 1
    assert "--deployment" in result["plans"][0]


def exlr8_entry(manifest: str = "up1", **overrides: str) -> dict:
    entry = release_entry(next(e for e in ENTRIES if e["name"] == "glm53-exl3-max"))
    entry["set"].update(SPARK_COUNT="4", SPECULATOR="off", RTX_EXPERT_LAYERS="0",
        ATTENTION_PLACEMENT="context", EXLR8_MANIFEST=manifest, **overrides)
    return entry


@pytest.mark.parametrize("speculator", ["dflash2", "off", "unset"])
def test_exlr8_uses_glm_drafter_default_and_explicit_opt_out(speculator: str, tmp_path: Path) -> None:
    entry = exlr8_entry()
    launcher = None
    if speculator == "unset":
        launcher = tmp_path / "run-family.sh"
        source = ROOT / "scripts/launch/run-family.sh"
        # The release fixture has explicit settings; remove both before resolution.
        launcher.write_text(source.read_text().replace(
            'exlr8_manifest="$(get EXLR8_MANIFEST)"',
            'unset \'cfg[SPECULATOR]\' \'cfg[SPECULATOR_MODEL_ID]\'\n'
            'exlr8_manifest="$(get EXLR8_MANIFEST)"'))
    else:
        entry["set"]["SPECULATOR"] = speculator
    result = capture(ROOT, f"exlr8-{speculator}", release_entry=entry, launcher_source=launcher)
    plan = result["plans"][0]
    selected = "off" if speculator == "off" else "dflash2"
    assert plan[plan.index("--speculator") + 1] == selected
    for run in result["containers"]:
        command = parse_run(run["argv"])["command"]
        if "serve-glm" in command:
            assert ("--draft" in command) == (selected == "dflash2")
            if selected == "dflash2":
                assert "models--incoai--GLM-5.3-DFlash2/snapshots/" in command[command.index("--draft") + 1]
        else:
            assert "expertd-native" in command
            assert "--draft" not in command


@pytest.mark.parametrize("manifest", ["up1", "bit325"])
def test_exlr8_forwards_checkpoint_native_selection(manifest: str) -> None:
    result = capture(ROOT, f"exlr8-{manifest}", release_entry=exlr8_entry(manifest))
    assert len(result["plans"]) == 1
    plan = result["plans"][0]
    assert plan[plan.index("--exlr8-manifest") + 1] == manifest
    assert "--exlr8-dense-from" not in plan
    assert "--prefill-lanes" not in plan and "CUTEAFD_GLM_PREFILL_LANES=2" not in plan
    assert len(result["containers"]) == 5
    for run in result["containers"]:
        parsed = parse_run(run["argv"])
        command = parsed["command"]
        assert command[command.index("--exlr8-manifest") + 1] == manifest
        if "serve-glm" in command:
            assert "--exlr8-dense-from" not in command
            assert command[command.index("--prefill-waves") + 1] == "3"
            assert "CUTEAFD_GLM_PREFILL_LANES" not in parsed["env"]
        else:
            assert "expertd-native" in command


@pytest.mark.parametrize("waves", ["1", "2", "3", "4"])
def test_exlr8_launcher_preserves_explicit_prefill_waves(waves: str) -> None:
    result = capture(ROOT, f"exlr8-waves-{waves}", release_entry=exlr8_entry(PREFILL_WAVES=waves))
    plan = result["plans"][0]
    assert plan[plan.index("--prefill-waves") + 1] == waves
    coordinator = parse_run(result["containers"][0]["argv"])
    assert coordinator["command"][coordinator["command"].index("--prefill-waves") + 1] == waves
    assert "CUTEAFD_GLM_PREFILL_LANES" not in coordinator["env"]


@pytest.mark.parametrize("gpus,attention", [("1", "auto"), ("1", "heads"), ("2", "auto"), ("2", "context"), ("2", "heads"), ("2", "layers")])
@pytest.mark.parametrize("ranks", range(1, 7))
def test_exlr8_launcher_accepts_canonical_spark_worlds(ranks: int, gpus: str, attention: str) -> None:
    entry = exlr8_entry()
    entry["set"].update(SPARK_COUNT=str(ranks), RTX_GPUS=gpus, COORDINATOR_GPUS="0,1"[:2 * int(gpus) - 1],
                        ATTENTION_PLACEMENT=attention)
    result = capture(ROOT, f"exlr8-world-{ranks}-{gpus}-{attention}", release_entry=entry)
    coordinator = parse_run(result["containers"][0]["argv"])["command"]
    assert ("--split-device" in coordinator) == (gpus == "2")
    assert len(result["containers"]) == ranks + 1
    workers = [parse_run(run["argv"])["command"] for run in result["containers"][1:]]
    for rank, command in enumerate(workers):
        assert command[command.index("--rank") + 1] == str(rank)
        assert command[command.index("--world") + 1] == str(ranks)


@pytest.mark.parametrize("overrides,reason", [
    ({"RTX_GPUS": "0"}, "RTX GPUs"),
    ({"RTX_GPUS": "3"}, "RTX GPUs"),
    ({"RTX_GPUS": "1"}, "heads or two-GPU context/layers attention"),
    ({"RTX_GPUS": "1", "ATTENTION_PLACEMENT": "layers"}, "heads or two-GPU context/layers attention"),
    ({"SPARK_COUNT": "9"}, "0..8 Spark ranks"),
    ({"SPECULATOR": "mtp"}, "SPECULATOR=off or dflash2"),
])
def test_exlr8_launcher_refuses_unsupported_route(overrides: dict, reason: str) -> None:
    entry = exlr8_entry()
    entry["set"].update(overrides)
    with pytest.raises(RuntimeError, match=reason):
        capture(ROOT, "exlr8-refusal", release_entry=entry, dry_run=True)


def test_deployment_goldens_cover_the_complete_release_matrix() -> None:
    names = {e['name'] for e in ENTRIES}
    captures = {p.stem for p in FIXTURES.glob('*.json')}
    assert set(BASELINE_CAPTURES) <= names
    assert set(BASELINE_CAPTURES.values()) <= captures
    assert captures | set(BASELINE_CAPTURES) == names
    assert {e["family"] for e in ENTRIES} == {
        "deepseek_v41", "deepseek_v4", "glm5", "glm5_flash", "mimo_v2", "qwen4"}


@pytest.mark.parametrize("quota", ["0", "auto", "16GiB"])
def test_host_cache_reaches_plan_and_serve(quota: str) -> None:
    entry = release_entry(next(e for e in ENTRIES if e["name"] == "glm53-exl3-max"))
    entry["set"].update(HOST_CACHE_BYTES=quota)
    result = capture(ROOT, f"host-budget-{quota}", release_entry=entry)
    plan = result["plans"][0]
    serve = parse_run(result["containers"][0]["argv"])["command"]
    assert plan[plan.index("--host-cache-bytes") + 1] == quota
    actual = serve[serve.index("--host-cache-bytes") + 1] if "--host-cache-bytes" in serve else "0"
    assert actual == quota
    assert "--full-prefill-logits" not in plan
    assert "--full-prefill-logits" not in serve


@pytest.mark.parametrize("family", ["deepseek_v4", "glm5", "glm5_flash", "mimo_v2", "qwen4"])
@pytest.mark.parametrize("quota", [None, "0", "16GiB"])
def test_generic_host_default_matches_plan_and_serve(family: str, quota: str | None) -> None:
    entry = release_entry(next(e for e in ENTRIES if e["family"] == family))
    entry["set"].pop("HOST_CACHE_BYTES", None)
    if quota is not None:
        entry["set"]["HOST_CACHE_BYTES"] = quota
    result = capture(ROOT, f"host-default-{family}-{quota}", release_entry=entry)
    plan = result["plans"][0]
    serve = parse_run(result["containers"][0]["argv"])["command"]
    expected = quota if quota is not None else "auto"
    assert plan[plan.index("--host-cache-bytes") + 1] == expected
    assert serve.count("--host-cache-bytes") == int(expected != "0")
    if expected != "0":
        assert serve[serve.index("--host-cache-bytes") + 1] == expected


@pytest.mark.parametrize("quota", [None, "0", "2GiB"])
@pytest.mark.parametrize("vision", ["off", "rtx"])
def test_effective_media_cache_quota_reaches_plan(quota: str | None, vision: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import v41_launch_capture

    original_checkpoint = v41_launch_capture.release_checkpoint
    monkeypatch.setattr(v41_launch_capture, "release_checkpoint",
        lambda family, model: {**original_checkpoint(family, model), "vision_config": {"hidden_size": 1024}})
    entry = release_entry(next(e for e in ENTRIES if e["name"] == "mimo26-flash-min"))
    entry["set"].update(VISION=vision)
    entry["set"].pop("MEDIA_CACHE_BYTES", None)
    if quota is not None:
        entry["set"]["MEDIA_CACHE_BYTES"] = quota
    result = capture(ROOT, f"media-budget-{quota}-{vision}", release_entry=entry)
    plan = result["plans"][0]
    serve = parse_run(result["containers"][0]["argv"])["command"]
    expected = vision != "off" and quota is not None
    for command in (plan, serve):
        assert ("--media-cache-bytes" in command) == expected
        if expected:
            assert command[command.index("--media-cache-bytes") + 1] == quota


def test_implicit_mimo_host_cache_matches_effective_serve_argv() -> None:
    entry = release_entry(next(e for e in ENTRIES if e["name"] == "mimo26-flash-min"))
    entry["set"].pop("HOST_CACHE_BYTES", None)
    result = capture(ROOT, "implicit-host-cache", release_entry=entry)
    plan = result["plans"][0]
    serve = parse_run(result["containers"][0]["argv"])["command"]
    actual = serve[serve.index("--host-cache-bytes") + 1] if "--host-cache-bytes" in serve else "0"
    assert serve.count("--host-cache-bytes") == 1
    assert actual == "auto"
    assert plan[plan.index("--host-cache-bytes") + 1] == actual


@pytest.mark.parametrize("card,lanes,concurrency,resolved", [
    ("v41-flash-max", "2", "16", "2"),
    ("v41-flash-max", "1", "16", "1"),
    ("v41-flash-max", "2", "1", "1"),
    ("mimo-pro-max", "1", "16", "1"),
    ("mimo-pro-max", "1", "1", "1"),
    ("glm53-exl3-max", "1", "16", None),
])
def test_decode_lanes_forward_planner_resolution(card, lanes, concurrency, resolved):
    entry = release_entry(next(e for e in ENTRIES if e["name"] == card))
    entry["set"].update(DECODE_LANES=lanes, CONCURRENCY=concurrency)
    result = capture(ROOT, "decode-" + card + "-" + lanes + "-" + concurrency, release_entry=entry)
    plan = result["plans"][0]
    assert plan[plan.index("--decode-lanes") + 1] == lanes
    command = parse_run(result["containers"][0]["argv"])["command"]
    if resolved is None:
        assert "--decode-lanes" not in command
    else:
        assert command[command.index("--decode-lanes") + 1] == resolved


@pytest.mark.parametrize("card,lanes", [("v41-flash-max", "3"), ("glm53-exl3-max", "2"),
    ("mimo-pro-max", "0"), ("mimo-pro-max", "2"), ("mimo-pro-max", "3")])
def test_decode_lanes_refuse_invalid_or_unsupported_before_serving(card, lanes):
    entry = release_entry(next(e for e in ENTRIES if e["name"] == card))
    entry["set"]["DECODE_LANES"] = lanes
    with pytest.raises(RuntimeError, match="unsupported --decode-lanes|DECODE_LANES must be"):
        capture(ROOT, "decode-refuse-" + card + "-" + lanes, release_entry=entry)


@pytest.mark.parametrize("card,decode_rows,concurrency,expected", [
    ("v41-flash-max", "128", "16", "128"),
    ("v41-flash-max", "256", "32", "256"),
    ("v41-flash-max", "auto", "16", None),
])
def test_decode_rows_forward_planner_resolution(card, decode_rows, concurrency, expected):
    entry = release_entry(next(e for e in ENTRIES if e["name"] == card))
    entry["set"].update(DECODE_ROWS=decode_rows, CONCURRENCY=concurrency)
    result = capture(ROOT, "decode-rows-" + card + "-" + decode_rows + "-" + concurrency, release_entry=entry)
    plan = result["plans"][0]
    assert plan[plan.index("--decode-rows") + 1] == decode_rows
    command = parse_run(result["containers"][0]["argv"])["command"]
    if expected is None:
        assert "--decode-rows" not in command
    else:
        assert command[command.index("--decode-rows") + 1] == expected


@pytest.mark.parametrize("card,decode_rows", [("v41-flash-max", "0"), ("v41-flash-max", "wide"),
    ("v41-flash-max", "512"), ("mimo-pro-max", "128")])
def test_decode_rows_refuse_invalid_or_unsupported_before_serving(card, decode_rows):
    entry = release_entry(next(e for e in ENTRIES if e["name"] == card))
    entry["set"]["DECODE_ROWS"] = decode_rows
    with pytest.raises(RuntimeError, match="DECODE_ROWS|unsupported DECODE_ROWS|supports DECODE_ROWS"):
        capture(ROOT, "decode-rows-refuse-" + card + "-" + decode_rows, release_entry=entry)


@pytest.mark.parametrize("card", ["v41-flash-min", "v41-flash-max", "v4-flash-max"])
@pytest.mark.parametrize("setting,plan_val,serve_val", [
    (None, "on", "true"),
    ("on", "on", "true"),
    ("off", "off", "false"),
])
def test_v4_and_v41_decode_graphs_forward_to_plan_and_serve(card, setting, plan_val, serve_val):
    entry = release_entry(next(e for e in ENTRIES if e["name"] == card))
    if setting is not None:
        entry["set"]["DECODE_GRAPHS"] = setting
    result = capture(ROOT, f"decode-graphs-{card}-{setting or 'default'}", release_entry=entry)
    assert result["plans"]
    for plan in result["plans"]:
        assert plan[plan.index("--decode-graphs") + 1] == plan_val
    command = parse_run(result["containers"][0]["argv"])["command"]
    assert command.count("--decode-graphs") == 1
    assert command[command.index("--decode-graphs") + 1] == serve_val
