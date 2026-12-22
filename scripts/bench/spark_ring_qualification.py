#!/usr/bin/env python3
"""Build a matching WIP slot, preflight on CPU or run one bounded ring smoke."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PROFILED = ("glm5", "glm5_flash", "mimo_v2", "step5")
MARKER = "spark_ring_connected "
CASES = {"default": (8, 8388608), "small": (2, 4097), "large": (3, 16777216)}
FP8 = "qwen4_moe_fp8"
FP8_CASES = {**CASES, "wide": (3, 33554432)}


def cases(profile):
    return FP8_CASES if profile == FP8 else CASES


def engine_family(profile):
    return "qwen4_moe" if profile == FP8 else profile


# CheckpointIdentity::from_view on the selected release views. Refresh with
# cuteafd-transport's installed_spark_ring_controls when advancing a config.
CARDS = {
    "glm5_flash": ("glmf-mc-original-min", 2, 19867, [4096, 288, 8, 2048, 45],
                   "7a73ca09d9d6218003722052e1b8389445c984cfaef832f7b1a1115a69eb0634"),
    "glm5": ("glm53-mc-original-min", 4, 19869, [6144, 256, 8, 2048, 78],
             "a873790c273414f6fcee04a0b3fc104bd4ab8e7f0b4f77b8dfb01feed2576739"),
    "mimo_v2": ("mimo26-flash-min", 2, 19861, [4096, 256, 8, 2048, 48],
                "a5ade9d7468df360b73204a1eaa581e0fee8cfeeffbb4b9770f98c50fde1fdc1"),
    "step5": ("step5-mc-original-min", 3, 19871, [4096, 352, 8, 1536, 91],
              "1e7748a55ba36be8d374a001b7bc7c4829f315e17120c3bfc257ac41cdf2da89"),
    FP8: ("qwen4-35b-a3b-fp8", 1, 19873, [2048, 256, 8, 512, 40],
          "503fcf5b4fc5c8bdd3556b196ccb1c569bea02e31cb968053c74645e390fb65f"),
    "qwen4_moe": ("qwen4-mul1-k4", 1, 19873, [2048, 256, 8, 512, 40],
                  "d54123bed2e510fe2ae73f636acd6306166e82eda1f27dac1bb3c8b6e60b86d3"),
}

# Bind each CheckpointIdentity above to its selected release before any WIP
# action. A refreshed config and gate matrix alone must not reuse old controls.
PINS = {
    "glm5_flash": ("wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC", "558931fe149f59b49d19b2376a692bd7a12fb8b7", "original"),
    "glm5": ("wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC", "2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e", "original"),
    "mimo_v2": ("XiaomiMiMo/MiMo-V2.6-Flash-MOPD", "2479e2d0029eca9a34cc7e7f55a121925f81908e", "original"),
    "step5": ("wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC", "aedda90d25bd02bb6520bcaf88e06e6c9bc932c4", "original"),
    FP8: ("Qwen/Qwen4-35B-A3B-FP8", "96ea0a8503cae69ab63ba4710bce595e50d2998e", "original"),
    "qwen4_moe": ("wrldsuksgo2mars/Qwen4-35B-A3B-MUL1-K4-MC", "037120cc1c8e7da51d4e30f6d0073008990ee775", "k6-compact"),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def strict_object(items):
    obj = dict(items)
    require(len(items) == len(obj), "duplicate JSON field")
    return obj


def integer(value):
    require(type(value) is int and value >= 0, "expected unsigned integer")
    return value


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def expected_links(family, case, admission):
    _, world, _, geometry, checkpoint = CARDS[family]
    require(integer(admission["world"]) == world, "wrong world")
    require(canonical(admission["geometry"]) == canonical(geometry), "wrong geometry")
    require(admission["checkpoint"] == checkpoint, "wrong checkpoint or view")
    depth, slot = cases(family)[case]
    rings = dict(depth=depth, slot_bytes=slot, max_frame_bytes=64 << 20, alignment=4096)
    require(canonical(admission["rings"]) == canonical(rings), "wrong ring settings")
    specs = admission["endpoints"]
    count = 2 if family in ("glm5", "mimo_v2") else 1
    require(type(specs) is list and len(specs) == count, "wrong endpoint count")
    hidden, _, topk, _, _ = geometry
    links = []
    for i, spec in enumerate(specs):
        rows = integer(spec["capacity"])
        require(1 <= rows <= 4096, "invalid endpoint rows")
        ingress = spec["ingress"]
        require(ingress in ("bf16", "fp8_k32"), "unknown ingress")
        if family != "qwen4_moe":
            require(rows == ([64, 2752] if count == 2 else [2752])[i], "wrong endpoint rows")
        require(ingress == ("bf16" if engine_family(family) == "qwen4_moe" else "fp8_k32"), "wrong endpoint ingress")
        single = family == "mimo_v2" and i == 0
        expected = dict(capacity=rows, ingress=ingress)
        if single:
            expected["ring_depth"] = 1
        require(canonical(spec) == canonical(expected), "invalid endpoint override")
        d = 1 if single else depth
        width = hidden * 2 if ingress == "bf16" else hidden + hidden // 32
        request = ((96 + rows * (40 + 12 * topk) + 15) // 16) * 16 + rows * width
        response = 96 + rows * (4 + 2 * hidden)
        pair = []
        for wire in (request, response):
            size = max(wire, slot)
            require(size <= rings["max_frame_bytes"], "frame exceeds contract")
            stride = ((size + 4095) // 4096) * 4096
            pair.append(dict(slot_capacity_bytes=size, slot_stride_bytes=stride,
                             depth=d, registered_span_bytes=d * stride))
        links.append(pair)
    if count == 2:
        require(specs[0]["capacity"] < specs[1]["capacity"], "decode and prefill roles reversed")
    return links


def verify(lines, family, case):
    _, world, port, _, _ = CARDS[family]
    seen, identity, totals = set(), None, {}
    count = 2 if family in ("glm5", "mimo_v2") else 1
    for line in lines:
        if "spark_ring_connected" not in line:
            continue
        require(line.startswith(MARKER) and len(line) < 8192, "damaged ring receipt")
        record = json.loads(line[len(MARKER):], object_pairs_hook=strict_object)
        admission = record["admission"]
        rank, endpoint = integer(admission["rank"]), integer(record["endpoint"])
        require(rank < world and endpoint < count, "rank or endpoint outside card")
        require((rank, endpoint) not in seen, "duplicate or reconnected endpoint")
        seen.add((rank, endpoint))
        require(record["peer"] == f"10.55.0.{rank+1}:{port}", "peer/rank mismatch")
        require(re.fullmatch("[0-9a-f]{64}", admission["selection"]), "invalid selection digest")
        links = expected_links(family, case, admission)
        common = canonical({k: v for k, v in admission.items() if k != "rank"})
        require(identity in (None, common), "mixed admission receipts")
        identity = common
        require(canonical([record["request"], record["response"]]) == canonical(links[endpoint]),
                "connected request or reply differs from independent wire sizing")
        total = sum(r["registered_span_bytes"] for pair in links for r in pair)
        require(integer(admission["mapped_ring_bytes"]) == total, "worker mapped budget differs")
        totals[rank] = total
    require(len(seen) == world * count, f"incomplete coverage {len(seen)}/{world * count}")
    return dict(family=family, case=case, mapped_bytes_by_rank=totals, admission=json.loads(identity))


def card(family):
    name, world, port, _, _ = CARDS[family]
    if engine_family(family) == "qwen4_moe":
        variant = "fp8" if family == FP8 else "exl3-k4-mc-mul1"
        entry = dict(name=name, family=engine_family(family), gpus=[1], sparks=["ostrich"],
                     config=f"examples/configs/qwen4-35b-a3b-{variant}-1rtx-1spark.config",
                     set=dict(ADDR="0.0.0.0:8773", EXPERT_PORT=str(port), COORDINATOR_GPUS="1",
                              SPARK_COUNT="1", SPARK_0_HOST="ostrich", SPARK_0_LANE_A="10.55.0.1"))
    else:
        gate = json.loads((ROOT / "scripts/bench/kits/gate/matrix-gate.json").read_text())
        entry, = [x for x in gate["entries"] if x["name"] == name]
    values = entry["set"]
    require(entry["family"] == engine_family(family) and len(entry["sparks"]) == world
            and int(values["EXPERT_PORT"]) == port and int(values["SPARK_COUNT"]) == world
            and all(values[f"SPARK_{r}_LANE_A"] == f"10.55.0.{r+1}" for r in range(world)), "card drift")
    config = (ROOT / entry["config"]).read_text()
    pinned = dict(line.split("=", 1) for line in config.splitlines() if re.match("^[A-Z_]+=", line))
    require(re.fullmatch("[a-f0-9]{40}", pinned["MODEL_REVISION"]), "unpinned checkpoint")
    require((pinned["MODEL_ID"], pinned["MODEL_REVISION"], pinned.get("CORE_VIEW", "original")) == PINS[family],
            "checkpoint pin or view changed; refresh installed ring controls")
    for key in ("MODEL_ID", "MODEL_REVISION", "CORE_VIEW"):
        require(values.get(key, pinned.get(key)) == pinned.get(key), f"changed {key}")
    if family == FP8:
        # Bind the scheduled workload to the combined BF16 endpoint in the CPU controls.
        values.update(MODEL_ID=pinned["MODEL_ID"], MODEL_REVISION=pinned["MODEL_REVISION"],
                      CORE_VIEW=pinned.get("CORE_VIEW", "original"))
        values.update(EXPERT_BACKEND="spark", RTX_EXPERT_LAYERS="0", SPECULATOR="off",
                      PREFILL_ROWS="2752", DECODE_ROWS="64")
    if family in ("glm5", "glm5_flash"):
        draft, revision = (("incoai/GLM-5.3-DFlash2", "425aa615ce320caac34400208b30808c8f14f76c")
                           if family == "glm5" else
                           ("incoai/GLM-5.3-Flash-DFlash2", "bf582e4eacc1810f76656d1811693ff6c6737d2a"))
        require(values["SPECULATOR"] == "dflash2" and pinned["SPECULATOR_MODEL_ID"] == draft,
                "changed GLM drafter")
        values["SPECULATOR_MODEL_REVISION"] = revision
    if family in ("mimo_v2", "step5"):
        for key in ("MODEL_ID", "MODEL_REVISION", "SPECULATOR"):
            require(values.setdefault(key, pinned[key]) == pinned[key], f"changed {key}")
        if family == "step5":
            require(values.setdefault("SPECULATOR_DEPTH", pinned["SPECULATOR_DEPTH"]) == "3", "changed MTP")
    values.update(PROFILE="transport-timing", VISION="off", AUDIO="off")
    entry.update(timeout_s=1200, run_timeout_s=240)
    return entry


def stage(dest, family, case, instance, slot, *, mode='stage'):
    require(all(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,39}", s) for s in (instance, slot)), "invalid WIP")
    require(case in cases(family), "wrong case for profile")
    entry = card(family)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "matrix-rings.json").write_text(json.dumps(dict(entries=[entry]), indent=2))
    depth, slot_bytes = cases(family)[case]
    env = {} if case == "default" else dict(CUTEAFD_VERBS_HOST_RING_DEPTH=str(depth),
                                            CUTEAFD_VERBS_HOST_RING_SLOT_BYTES=str(slot_bytes))
    cmd = [sys.executable, str(ROOT / "scripts/bench/wip-cards.py"), "--kit", str(dest),
           "--matrix", "--cards", entry["name"], "--arm", f"rings={instance}:{slot}",
           "--arm-repo", f"rings={ROOT}", "--state", str(dest / "state"), "--no-notify",
           "--wait", "14400", "--panels", "none", "--levels", "1", "--sweep-tokens", "16",
           "--dirty-window-retries", "0"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if mode == "build":
        require(case == "default", "one shared build for all ring settings")
        # The pinned source checkout is the launcher for --build. Runtime overrides
        # must never cause a second build with a different source or package scope.
        index = cmd.index("--arm-repo")
        cmd[index:index + 2] = ["--build", f"rings={revision}", "--build-only",
                               "--task", instance, "--seed", "kakapo"]
    elif mode == "preflight":
        cmd += ["--preflight-only"]
    else:
        require(mode in ("launch", "stage"), "unknown mode")
    plan = dict(mode=mode, family=family, case=case, command=cmd, env=env, source=revision)
    (dest / "plan.json").write_text(json.dumps(plan, indent=2))
    return plan


def check_roles(artifacts, family, slot, revision):
    """A borrowed expert role is unsuitable for comparing admission and wire geometry."""
    hosts = ["raptor", *card(family)["sparks"]]
    require(set(artifacts) == set(hosts), "wrong role inventory")
    for host in hosts:
        role = artifacts[host]
        require(role["slot"] == slot and role["sealed_source_revision"] == revision,
                f"wrong role source on {host}")
        for key in ("seal_sha256", "artifact_manifest_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", role[key]), f"missing {key} on {host}")
            if host != "raptor":
                require(role[key] != artifacts["raptor"][key], f"coordinator reused as Spark on {host}")
    return artifacts


def checked_preflight(root, plan, slot):
    def read(path):
        return json.loads(path.read_text(), object_pairs_hook=strict_object)
    state = root / "state"
    require(canonical(read(state / "preflight.json")) == canonical(dict(status="pass", jobs=1)),
            "incomplete preflight")
    job, = state.glob("*/job.json")
    record = read(job)
    family = plan["family"]
    require(record["card"] == CARDS[family][0] and record["launcher"]["commit"] == plan["source"],
            "wrong preflight launcher")
    return check_roles(record["artifacts"], family, slot, plan["source"])


def read(path):
    return json.loads(path.read_text(), object_pairs_hook=strict_object)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def installed_inputs(root, family, index):
    """Installed placement metadata only. This does not certify remote worker binaries."""
    pin = read(ROOT / "third_party/sparkinfer.lock.json")["revision"]
    require(index["sparkinfer_revision"] == pin, "stale placement pin")
    hashes = {}

    def checked(relative):
        path = root / relative
        hashes[relative] = digest(path)
        require(index["files"][relative] == hashes[relative], "changed placement input " + relative)
        record = read(path)
        require(record["sparkinfer_revision"] == pin, "stale program pin")
        return record

    for name, capability in (("PROGRAMS.json", [12, 0]), ("PROGRAMS.spark.json", [12, 1])):
        manifest = checked("share/" + name)
        require(manifest["capability"] == capability and manifest["capacities"]["decode_rows"] >= 64
                and manifest["capacities"]["prefill_rows"] >= 2752, "wrong program role or capacity")
        if capability == [12, 1]:
            require({"expert_reply_quantize", "expert_reply_dequantize", "expert_reply_stage"}
                    <= {p["name"] for p in manifest["programs"]}, "missing Spark reply programs")
        elif family == "mimo_v2":
            model = manifest["families"]["mimof"]
            require(model["name"] == "mimo_v26_flash"
                    and [model[k] for k in ("hidden", "routed_experts", "top_k", "moe_inter")] == CARDS[family][3][:4],
                    "wrong coordinator MiMo geometry")
    if family == "mimo_v2":
        return dict(pin=pin, engine=index["engine_commit"], hashes=hashes)
    package = {"glm5": "exl3-glm-k45", "glm5_flash": "exl3-glmf-k34", "step5": "exl3-step5-k46"}[family]
    for capacity in (80, 2752):
        record = checked(f"share/exl3/{package}/rtx-tp1/m{capacity}/v41_exl3.json")
        require(record["gpu"] == "sm120" and record["capacity"] == capacity
                and [record[k] for k in ("hidden", "experts", "top_k", "intermediate")] == CARDS[family][3][:4],
                "wrong coordinator EXL3 export")
    return dict(pin=pin, engine=index["engine_commit"], hashes=hashes)


def step_arenas(worker, roles):
    """Match load_exl3's allocator identity to the ordered push regions for each TP rank."""
    arenas = worker.get("arenas")
    world = len(roles)
    require(isinstance(arenas, list) and len(arenas) == world, "missing Step-5 arenas")
    for rank, arena in enumerate(arenas):
        peak, layers = worker["peaks"][rank], roles[rank]["layers"]
        require(integer(arena["rank"]) == rank and layers == list(range(integer(layers[0]), CARDS["step5"][3][-1]))
                and layers[0] >= 3, "wrong Step-5 selection")
        regions = arena["regions"]
        names = [f"BackboneExl3Tp {{ layer: {layer}, rank: {rank}, world: {world} }}.0" for layer in layers]
        require([name for name, size in regions] == names, "wrong Step-5 arena views")
        digest = hashlib.sha256(json.dumps(regions, separators=(",", ":")).encode()).hexdigest()
        require(arena["id"] == "experts.exl3.gpu.0." + digest, "wrong Step-5 arena identity")
        extent = 0
        for _, size in regions:
            require(integer(size) > 0, "empty Step-5 arena view")
            extent = ((extent + 255) // 256) * 256 + size
        require(extent == integer(arena["backing"]) == integer(peak["resident"]), "wrong Step-5 backing")
        # The push ring belongs to startup only. It replaces mount staging.
        validation = integer(arena["validation"])
        require(validation <= integer(peak["scratch"]) and integer(arena["push_load"]) ==
                extent + (128 << 20) + validation + integer(peak["headroom"]) <= integer(peak["serve"]),
                "wrong Step-5 push peak")
    return arenas


def profiled_owners(family, case, deployment, worker, *, step_reserve=None):
    """Reconcile CLI deployment and the installed_profiled_deployment_rings worker test."""
    _, world, _, geometry, checkpoint = CARDS[family]
    settings = card(family)["set"]
    suffix = "/models--" + settings["MODEL_ID"].replace("/", "--") + "/snapshots/" + settings["MODEL_REVISION"]
    report = deployment["report"]
    require(deployment["family"] == report["family"] == worker["family"] == family
            and deployment["wip_launchable"] is True and report["fits"] is True
            and deployment["snapshot"] == report["snapshot"] and deployment["snapshot"].endswith(suffix)
            and deployment["speculator"] == ("mtp" if family == "step5" else "dflash2") and deployment["rtx_gpus"] == 1
            and deployment["spark_expert_world"] == deployment["spark_ranks"] == worker["world"] == world
            and deployment["topology"]["tp"] == world, "wrong deployment")
    roles = deployment["spark_roles"]
    require([integer(role["rank"]) for role in roles] == list(range(world))
            and all(role["experts"] is True and role["layers"] == roles[0]["layers"] and role["layers"]
                    for role in roles), "wrong expert role")
    model = worker["model"]
    rows = [integer(deployment[k]) for k in ("decode_rows", "prefill_unit_rows", "prefill_waves", "decode_lanes")]
    require(rows == [64, 2752, 3, 1], "wrong planner rows")
    require(canonical(model["executions"]) == canonical(dict(
        decode=[dict(capacity=64, compiled_capacity=80)],
        prefill=dict(capacity=2752, compiled_capacity=4096 if family == "mimo_v2" else 2752,
                     unit_rows=2752, buffered_units=3))),
        "wrong execution owners")
    pairs = expected_links(family, case, dict(world=world, geometry=geometry, checkpoint=checkpoint, **model))
    per = sum(side["registered_span_bytes"] for link in pairs for side in link)
    require(integer(worker["per_rank"]) == per, "wrong worker budget")
    devices = [device for device in deployment["memory_layout"]["devices"] if device["kind"] == "spark"]
    require([integer(device["index"]) for device in devices] == list(range(world)), "wrong worker order")
    for device in devices:
        require([integer(i["bytes"]) for i in device["items"] if i["group"] == "rdma rings"] == [per],
                "wrong planner ring charge")
    phase_names = {"Load", "DraftLoad", "PostTargetKv", "Warmup", "Ready", "Growth"}
    ledger = report["phase_ledger"]

    def phase_rows(budget):
        selected = strict_object([(p["phase"], p) for p in ledger["phases"] if p["budget"] == budget])
        require(set(selected) == phase_names, "missing phases for " + budget)
        return selected

    host = phase_rows("host" if family == "step5" else "coordinator host RAM")
    other_rank_bytes, mount_load = [], []
    if family in ("mimo_v2", "step5"):
        mimo = family == "mimo_v2"
        group, lifetime = (("mimo/transport/rdma-rings", "post_ready_reserve") if mimo
                           else ("Step-5 host transport rings", "ready_resident"))
        require([(integer(i["bytes"]), i["basis"], i["lifetime"]) for i in report["host_ledger"]["items"]
                 if i["group"] == group] == [(per * world, "exact", lifetime)], "wrong host ring charge")
        require(all(integer(p["opaque"]) == 0 for p in host.values()), "opaque host charge")
        phases = {name: integer(p["owned"]) for name, p in host.items()}
        inactive = set()
    else:
        phases = {name: integer(p["opaque"]) for name, p in host.items()}
        inactive = {"Load", "DraftLoad"} if family == "glm5" else {"Load"}
    separate = {
        "mimo_v2": "Spark worker budget; MiMo Spark owners are admitted by the Spark leg",
        "glm5": "physical capacity; all GLM owners and maintained runtime figures charged in recipe",
        "glm5_flash": "Spark worker physical capacity; worker owners supplied by caller",
    }
    budgets = strict_object([(b["id"], b) for b in ledger["budgets"]])
    peaks = worker["peaks"]
    require([integer(p["rank"]) for p in peaks] == list(range(world)), "wrong peak ranks")
    require(step_reserve is None or family == "step5", "unexpected reserve override")
    override = 0 if step_reserve is None else integer(step_reserve)
    arenas = step_arenas(worker, roles) if family == "step5" else []
    for rank, device in enumerate(devices):
        key = f"spark{rank}"
        total = sum(integer(item["bytes"]) for item in device["items"])
        limit = integer(device["worker_budget_bytes"])
        require(total <= limit <= integer(device["capacity_bytes"]), "over worker budget")
        peak = peaks[rank]
        load = sum(integer(peak[k]) for k in ("resident", "staging", "pinned", "scratch", "headroom"))
        process = integer(peak["process"])
        # An explicit Step-5 reserve stays in future peaks and budget headroom.
        runtime = [(i["group"], i["bytes"]) for i in device["items"]
                   if i["group"] in ("Spark worker process resident", "context+modules", "SPARK_RESERVE")]
        if step_reserve is None:
            require(process > 0 and runtime == [("Spark worker process resident", process)],
                    "wrong worker process charge")
        else:
            require(process == 0 and runtime == [("SPARK_RESERVE", override)], "wrong worker reserve")
        # A stale checkpoint share can be hidden by offsetting intake or
        # driver charges. Check the individual mount and serve owners too.
        weights = "routed expert arena" if family == "step5" else "routed_expert"
        driver = integer(peak["headroom"]) - override
        for group, expected in ((weights, integer(peak["resident"])), ("driver page tables", driver)):
            require([integer(i["bytes"]) for i in device["items"] if i["group"] == group]
                    == [expected], "wrong " + group)
        require(all(i["group"] not in ("expert waves", "expert intake") for i in device["items"]),
                "duplicate execution charge")
        serve = integer(peak["serve"])
        reserve = [i["bytes"] for i in device["items"] if i["group"] == "MiMo mount staging above serve"]
        require(integer(peak["load"]) == load and max(load, serve) == total - process
                and reserve == ([load - serve] if family == "mimo_v2" and load > serve else [])
                and serve == total - process - sum(reserve), "wrong mount peaks")
        other_rank_bytes.append(serve + process - per)
        mount_load.append({k: value for k, value in peak.items() if k != "serve"})
        # GLM and MiMo admit the worker through the separate rank
        # layout. Step-5 projects that same total into each phase.
        source = separate.get(family)
        if source:
            require(budgets[key]["baseline"]["Forecast"]["source"] == source,
                    "wrong Spark admission source")
        else:
            require(integer(budgets[key]["headroom"]) == override and integer(budgets[key]["physical_bytes"]) == limit,
                    "wrong Step-5 budget headroom")
        for row in phase_rows(key).values():
            if family == "step5":
                require(integer(row["opaque"]) == driver and integer(row["available"]) + override == limit,
                        "wrong Step-5 phase ownership")
            require(integer(row["owned"]) + integer(row["opaque"]) == (0 if source else total - override)
                    and total - override <= integer(row["available"]), "wrong Spark phase charge")
    rest = {phase: amount - (0 if phase in inactive else per * world) for phase, amount in phases.items()}
    require(min(rest.values()) >= 0, "missing host charge")
    return dict(per_rank=per, coordinator=per * world, other_host_bytes=rest, other_rank_bytes=other_rank_bytes,
                mount_load=mount_load, arenas=arenas, layers=roles[0]["layers"],
                endpoints=model["endpoints"], executions=model["executions"])


def profiled_suite(family, deployments, workers):
    results = {case: profiled_owners(family, case, deployments[case], workers[case]) for case in CASES}
    for field in ("other_host_bytes", "other_rank_bytes", "mount_load", "arenas", "layers", "endpoints", "executions"):
        require(all(canonical(row[field]) == canonical(results["default"][field]) for row in results.values()),
                "changed " + field)
    return results


def installed_profiled(family, root, placement, worker_log):
    """Bind each CPU worker receipt to the actual planner output and both program manifests."""
    require(family in PROFILED and placement and worker_log, "requires placement and worker log")
    inputs = installed_inputs(placement, family, read(placement / "INPUTS.json"))
    prefix = "installed_profiled_worker "
    records = [json.loads(line[len(prefix):], object_pairs_hook=strict_object)
               for line in worker_log.read_text().splitlines() if line.startswith(prefix)]
    selected = strict_object([(record["deployment"], record) for record in records if record["family"] == family])
    require(len(selected) == len(CASES), "wrong number of worker receipts")
    deployments, workers = {}, {}
    for case in CASES:
        path = root / f"{family}-{case}.json"
        key = digest(path)
        require(key in selected, "different planner solve")
        worker = selected[key]
        require(worker["coordinator_programs"] == inputs["hashes"]["share/PROGRAMS.json"]
                and worker["spark_programs"] == inputs["hashes"]["share/PROGRAMS.spark.json"], "wrong role inputs")
        deployments[case], workers[case] = read(path), worker
    return dict(inputs=inputs, cases=profiled_suite(family, deployments, workers),
                solves={case: worker["deployment"] for case, worker in workers.items()})


def native_rings(dest, entry, links):
    """Check both native peers and every worker reservation, even for equal total spans."""
    def records(host, event):
        marker = "protocol_v2_verbs_persistent_" + event + " "
        path = dest / "smoke/logs" / f"{dest.name}.{host}.log"
        with path.open() as log:
            for line in log:
                if marker in line:
                    # Ignore native device status strings, which may contain their own key=value pairs.
                    fields = line.split(marker, 1)[1].split(' client_status=', 1)[0].split(' server_status=', 1)[0]
                    yield strict_object([field.split("=", 1) for field in fields.split()])

    def dimensions(row):
        return tuple(integer(int(row[key])) for key in (
            "ring_depth", "request_capacity", "request_stride", "request_span",
            "response_capacity", "response_stride", "response_span"))

    expected = sorted((req["depth"], req["slot_capacity_bytes"], req["slot_stride_bytes"],
                       req["registered_span_bytes"], rsp["slot_capacity_bytes"],
                       rsp["slot_stride_bytes"], rsp["registered_span_bytes"]) for req, rsp in links)
    reservations = sorted((d, rc, rs, sc, ss, rs + ss) for d, rc, _, rs, sc, _, ss in expected)
    total = sum(r[-1] for r in reservations)
    clients = list(records("coordinator", "client_connect"))
    require(len(clients) == len(links) * len(entry["sparks"]), "wrong native connection count")
    for rank, host in enumerate(entry["sparks"]):
        peer = entry["set"][f"SPARK_{rank}_LANE_A"] + ":" + str(entry["set"]["EXPERT_PORT"])
        # Connections can arrive out of order. Preserve duplicates when comparing the two sides.
        selected = [r for r in clients if r["addr"] == peer]
        servers = list(records(host, "server_connect"))
        require(sorted(map(dimensions, selected)) == sorted(map(dimensions, servers)) == expected,
                f"native ring geometry mismatch on {host}")
        budgets = list(records(host, "server_ring_budget"))
        require(sorted(tuple(int(row[key]) for key in ("depth", "request_capacity", "request_span",
                                                       "response_capacity", "response_span", "reserved_bytes"))
                       for row in budgets) == reservations, f"wrong ring reservation on {host}")
        require(all(int(r["budget_limit"]) == total and
                    int(r["reserved_bytes"]) <= int(r["budget_used"]) <= int(r["budget_peak"]) <= total
                    for r in budgets) and max(int(r["budget_used"]) for r in budgets) == total,
                f"wrong live ring budget on {host}")


def measured(path, family, case, plan, receipt, ledger):
    """Rejoin a single physical smoke to the scheduler job and both ends' peaks."""
    entry = card(family)
    depth, slot_bytes = cases(family)[case]
    overrides = {} if case == "default" else dict(CUTEAFD_VERBS_HOST_RING_DEPTH=str(depth),
                                                 CUTEAFD_VERBS_HOST_RING_SLOT_BYTES=str(slot_bytes))
    require(plan["mode"] == "launch" and plan["env"] == overrides, "wrong launch settings")
    state = path / "state"
    job, = read(state / "plan.json")["jobs"]
    dest = state / job["entry"]["name"]
    require(dest.name == entry["name"] + "-rings-r1" and dest.parent == state and Path(job["state"]) == dest,
            "wrong job path")
    scheduler = job
    job = read(dest / "job.json")
    require(canonical({k: job[k] for k in scheduler}) == canonical(scheduler)
            and canonical(read(state / "preflight.json")) == canonical(dict(status="pass", jobs=1))
            and job["spark_role_hosts"] == entry["sparks"], "changed scheduled job")
    result = read(dest / "result.json")
    summary, = read(state / "summary.json")["rows"]
    require(canonical(summary) == canonical(dict(result, state=str(dest))), "changed result")
    launch = job["entry"]
    require(job["launcher"]["commit"] == plan["source"] and launch["levels"] == [1]
            and launch["sweep_tokens"] == 16 and launch["sparks"] == entry["sparks"]
            and launch["gpus"] == entry["gpus"] and launch["family"] == entry["family"]
            and all(launch["set"].get(k) == v for k, v in entry["set"].items()), "wrong card or workload")
    require(job["card"] == result["card"] == entry["name"] and job["arm"] == result["arm"] == "rings"
            and job["repeat"] == result["repeat"] == 1 and result["status"] == "pass"
            and result["exit_code"] == 0 and result["simulated"] is False
            and result["launcher"] == job["launcher"] and result["artifacts"] == job["artifacts"],
            "unsuccessful or mismatched run")
    require(job["planned_speculator"] == launch["set"]["SPECULATOR"] == result["served_speculator"],
            "drafter mismatch")
    flag, slot = launch["run_args"]
    require(flag == "--wip", "unsealed launch")
    roles = check_roles(job["artifacts"], family, slot, plan["source"])
    current = read_log(dest / "smoke/logs" / (dest.name + ".coordinator.log"), family, case)
    require(canonical(current) == canonical(receipt), "changed coordinator log")
    native_rings(dest, launch, expected_links(family, case, current["admission"]))
    ranks = current["mapped_bytes_by_rank"]
    peaks = {f"{dest.name}.{host}.log": ranks[rank] for rank, host in enumerate(entry["sparks"])}
    peaks[f"{dest.name}.coordinator.log"] = sum(ranks.values())
    for observed in (ledger(dest)["spark_ring_peak_bytes"], result["spark_ring_peaks"],
                     result["ledger"]["spark_ring_peak_bytes"]):
        require(canonical(peaks) == canonical(observed), "different endpoint peaks")
    return roles


def load_ledger():
    import runpy
    return runpy.run_path(str(ROOT / "scripts/bench/wip-cards.py"))["ledger"]


def compare(root, family, installed=None, preflight=None):
    """Require successful launches with identical roles, view and endpoint shapes."""
    ledger = load_ledger()
    signature, totals = None, {}
    for case in cases(family):
        path = root / case
        plan = read(path / "plan.json")
        receipt = read(path / "receipt.json")
        require((plan["family"], plan["case"]) == (family, case), "wrong run")
        roles = measured(path, family, case, plan, receipt, ledger)
        admission = receipt["admission"]
        if family in PROFILED:
            require(installed is not None and preflight is not None, "comparison requires installed owners and preflight")
            source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            require(plan["source"] == source, "stale launcher and roles")
            pin = read(preflight / case / "plan.json")
            require(pin["mode"] == "preflight" and pin["source"] == plan["source"]
                    and pin["family"] == family and pin["case"] == case and pin["env"] == plan["env"],
                    "different preflight source or overrides")
            pinned = checked_preflight(preflight / case, pin, roles["raptor"]["slot"])
            require(roles == pinned, "different preflight roles")
            expected = installed["cases"][case]
            require(expected["endpoints"] == admission["endpoints"]
                    and all(value == expected["per_rank"] for value in receipt["mapped_bytes_by_rank"].values()),
                    "connected endpoints differ from installed owners")
        shape = (roles, plan["source"], admission["checkpoint"], admission["endpoints"])
        require(signature in (None, shape), "changed roles, revision, view or endpoint shape")
        signature = shape
        totals[case] = receipt["mapped_bytes_by_rank"]
    return totals


def read_log(path, family, case):
    with path.open() as log:
        summary = verify(log, family, case)
    with path.open("rb") as raw:
        summary["log_sha256"] = hashlib.file_digest(raw, "sha256").hexdigest()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stage", "build", "preflight", "launch", "verify", "compare", "owners"])
    parser.add_argument("family", choices=CARDS, help="qualification profile (qwen4_moe selects EXL3)")
    parser.add_argument("case", nargs="?", choices=FP8_CASES)
    parser.add_argument("path", type=Path, help="fresh run directory or coordinator log for verify")
    parser.add_argument("--instance", default="codex-rings856")
    parser.add_argument("--slot", default="codex-rings856")
    parser.add_argument("--placement", type=Path, help="installed placement-inputs root")
    parser.add_argument("--worker-log", type=Path, help="installed_profiled_deployment_rings output for three solves")
    parser.add_argument("--solves", type=Path, help="directory of FAMILY-CASE.json CLI deployments for compare")
    parser.add_argument("--preflight-root", type=Path, help="matched preflight campaign (one directory per case)")
    args = parser.parse_args()
    path = args.path.resolve()
    if args.mode == "owners":
        require(args.case is None, "owners takes the full campaign")
        print(json.dumps(installed_profiled(args.family, path, args.placement, args.worker_log)))
        return
    if args.mode == "compare":
        require(args.case is None, "compare takes a family and campaign directory")
        installed = installed_profiled(args.family, args.solves, args.placement, args.worker_log) if args.solves else None
        print(json.dumps(compare(path, args.family, installed, args.preflight_root)))
        return
    require(args.case in cases(args.family), "case required and must match profile")
    if args.mode != "verify":
        plan = stage(path, args.family, args.case, args.instance, args.slot, mode=args.mode)
        if args.mode == "stage":
            print(json.dumps(plan))
            return
        env = os.environ.copy()
        for k in ("CUTEAFD_VERBS_HOST_RING_DEPTH", "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES"):
            env.pop(k, None)
        env.update(plan["env"])
        subprocess.run(plan["command"], cwd=ROOT, env=env, check=True)
        if args.mode == "preflight":
            roles = checked_preflight(path, plan, args.slot)
            (path / "roles.json").write_text(json.dumps(roles, indent=2))
            return
        if args.mode == "build":
            return
        path, = (path / "state").rglob("*.coordinator.log")
    summary = read_log(path, args.family, args.case)
    if args.mode == "launch":
        if args.family == FP8:
            # A single wide smoke must also attest both ends of the native link and the served workload.
            measured(args.path.resolve(), args.family, args.case, plan, summary, load_ledger())
        (args.path / "receipt.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
