"""Use installed_spark_ring_controls output as transport inputs, never as live evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("rings", HERE.parent / "bench/spark_ring_qualification.py")
rings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rings)
CONTROLS = [json.loads(s) for s in (HERE / "fixtures/spark-ring-controls.jsonl").read_text().splitlines()]


def envelopes(control):
    # Exercise parsing only. The seal here identifies the CPU test data.
    admission = {k: v for k, v in control.items() if k not in ("name", "links")}
    admission.update(selection=hashlib.sha256(rings.canonical(control).encode()).hexdigest(),
                     mapped_ring_bytes=sum(d["registered_span_bytes"] for pair in control["links"] for d in pair))
    port = rings.CARDS[control["name"]][2]
    return [copy.deepcopy(dict(peer=f"10.55.0.{rank+1}:{port}", admission=dict(admission, rank=rank),
                               endpoint=i, request=req, response=rsp))
            for rank in range(control["world"]) for i, (req, rsp) in enumerate(control["links"])]


def parse(records, family, case):
    return rings.verify([rings.MARKER + json.dumps(record) for record in reversed(records)], family, case)


@pytest.mark.parametrize("family", rings.CARDS)
@pytest.mark.parametrize("case", rings.CASES)
def test_real_controls_and_bounded_launch_matrix(tmp_path, family, case):
    control, = [c for c in CONTROLS if c["name"] == family
                and (c["rings"]["depth"], c["rings"]["slot_bytes"]) == rings.CASES[case]]
    records = envelopes(control)
    report = parse(records, family, case)
    assert len(report["mapped_bytes_by_rank"]) == control["world"]
    for invalid in [records[:-1], records + records[:1]]:
        with pytest.raises(ValueError):
            parse(invalid, family, case)
    with pytest.raises(ValueError):
        rings.verify(["spark_ring_cpu " + json.dumps(control)], family, case)
    plan = rings.stage(tmp_path / "job", family, case, "codex-stage", "codex-slot")
    assert bool(plan["env"]) == (case != "default")
    assert "--no-notify" in plan["command"] and "--build" not in plan["command"]
    assert "--levels" in plan["command"] and "--matrix" in plan["command"]


@pytest.mark.parametrize("field,value", [
    ("admission.rank", True), ("admission.rank", 4), ("admission.world", 3),
    ("admission.checkpoint", rings.CARDS["step5"][-1]), ("admission.selection", "bad"),
    ("admission.mapped_ring_bytes", 0), ("peer", "10.55.0.2:19869"), ("endpoint", -1),
    ("request.slot_capacity_bytes", 1), ("request.slot_stride_bytes", 4096),
    ("response.registered_span_bytes", 1), ("request.depth", 1),
    ("admission.rings.slot_bytes", 4096), ("admission.rings.depth", 8),
])
def test_refuse_changed_glm_receipt(field, value):
    records = envelopes(CONTROLS[1])
    *keys, key = field.split(".")
    obj = records[0]
    for part in keys:
        obj = obj[part]
    obj[key] = value
    with pytest.raises(ValueError):
        parse(records, "glm5", "small")


def test_refuse_mimo_decode_depth_and_cross_run_splice():
    records = envelopes(CONTROLS[5])
    records[0]["admission"]["endpoints"][0]["ring_depth"] = 3
    with pytest.raises(ValueError, match="override"):
        parse(records, "mimo_v2", "large")
    records = envelopes(CONTROLS[5])
    records[0]["admission"]["selection"] = envelopes(CONTROLS[4])[0]["admission"]["selection"]
    with pytest.raises(ValueError, match="mixed"):
        parse(records, "mimo_v2", "large")


def test_reject_unjoined_and_duplicate_fields():
    old = HERE / "fixtures/memory-glm53-final-pair.json"
    with pytest.raises(ValueError, match="incomplete"):
        rings.verify(old.read_text().splitlines(), "glm5", "default")
    with pytest.raises(ValueError, match="duplicate"):
        rings.verify([rings.MARKER + '{"rank":0,"rank":1}'], "glm5", "default")


@pytest.mark.parametrize("family", rings.CARDS)
def test_stage_through_wip_card_generation(tmp_path, family):
    wip_spec = importlib.util.spec_from_file_location("wip_cards", HERE.parent / "bench/wip-cards.py")
    cards = importlib.util.module_from_spec(wip_spec)
    wip_spec.loader.exec_module(cards)
    kit = tmp_path / "kit"
    plan = rings.stage(kit, family, "large", "codex-stage", "codex-slot")
    cmd = plan["command"]
    entry, = cards.load_cards(kit, [cmd[cmd.index("--cards") + 1]])
    arm = cards.arms_from([cmd[cmd.index("--arm") + 1]])["rings"]
    entry["profile"] = "panels:"
    entry["levels"] = [1]
    job = cards.generate(entry, "rings", arm, kit / "state", kit / "key", {}, set(), None, 1)
    argv = cards.smoke_command("cuteafd", rings.ROOT, job)
    generated, = json.loads(Path(argv[argv.index("--matrix") + 1]).read_text())["entries"]
    settings = generated["set"]
    if family == rings.FP8:
        assert generated["family"] == "qwen4_moe"
        assert (settings["MODEL_ID"], settings["MODEL_REVISION"], settings["CORE_VIEW"]) == rings.PINS[family]
        assert settings["SPECULATOR"] == "off" and settings["RTX_EXPERT_LAYERS"] == "0"
        assert settings["PREFILL_ROWS"] == "2752"
    _, world, port, _, _ = rings.CARDS[family]
    assert generated["run_args"] == ["--wip", "codex-slot"]
    assert settings["SPARK_COUNT"] == str(world)
    assert settings["PROFILE"] == "transport-timing"
    assert all(settings.get(k) == v for k, v in rings.card(family)["set"].items())
    assert settings["EXPERT_PORT"] == str(port)
    assert generated["prelaunch"]["required"] and generated["precheck"]["required"]
    for rank in range(world):
        assert settings[f"SPARK_{rank}_LANE_A"] == f"10.55.0.{rank+1}"


def test_staged_logs_are_not_measurements(tmp_path):
    family = "step5"
    for control in [c for c in CONTROLS if c["name"] == family]:
        case, = [k for k, pair in rings.CASES.items() if pair[0] == control["rings"]["depth"]]
        dest = tmp_path / case
        rings.stage(dest, family, case, "codex-stage", "codex-slot")
        state = dest / "state"
        state.mkdir()
        log = state / "cpu.coordinator.log"
        log.write_text("".join(rings.MARKER + json.dumps(r) + "\n" for r in envelopes(control)))
        (dest / "receipt.json").write_text(json.dumps(rings.read_log(log, family, case)))
    with pytest.raises(ValueError, match="launch settings"):
        rings.compare(tmp_path, family)


def test_build_once_preflight_each_geometry(tmp_path):
    def stage(mode, case):
        return rings.stage(tmp_path / mode / case, "qwen4_moe", case, "codex-rings", "codex-slot", mode=mode)
    build = stage("build", "default")
    cmd = build["command"]
    assert "--build-only" in cmd and "--arm-repo" not in cmd and not build["env"]
    assert cmd[cmd.index("--build") + 1] == "rings=" + build["source"]
    with pytest.raises(ValueError, match="shared build"):
        stage("build", "small")
    for case in rings.CASES:
        dry, launch = stage("preflight", case), stage("launch", case)
        assert dry["source"] == launch["source"] == build["source"]
        assert dry["env"] == launch["env"]
        assert "--arm-repo" in dry["command"] and "--build" not in dry["command"]
        assert rings.canonical(dry["command"]).replace("/preflight/", "/launch/") == rings.canonical(
            launch["command"] + ["--preflight-only"])

def test_glm_preflight_pins_drafter_and_rejects_partial_roles(tmp_path):
    plan = rings.stage(tmp_path / "kit", "glm5", "default", "codex-test", "codex-test", mode="preflight")
    assert plan["command"][-1] == "--preflight-only"
    assert rings.card("glm5")["set"]["SPECULATOR_MODEL_REVISION"] == "425aa615ce320caac34400208b30808c8f14f76c"
    with pytest.raises(ValueError, match="inventory"):
        rings.check_roles({}, "glm5", "codex-test", plan["source"])


@pytest.mark.parametrize("family", ["glm5", "glm5_flash", "mimo_v2", "step5"])
def test_stale_profiled_endpoint_rejected_before_sizing(family):
    control, = [c for c in CONTROLS if c["name"] == family and c["rings"]["depth"] == 3]
    records = envelopes(control)
    for record in records:
        record["admission"]["endpoints"][0]["capacity"] -= 1
    with pytest.raises(ValueError, match="wrong endpoint rows"):
        parse(records, family, "large")
    records = envelopes(control)
    for record in records:
        record["admission"]["endpoints"][0]["ingress"] = "bf16"
    with pytest.raises(ValueError, match="wrong endpoint ingress"):
        parse(records, family, "large")


def test_installed_step5_arena_ids_bind_rank_layer_order_and_push_costs():
    # Compact installed_profiled_deployment_rings receipt. The three real TP3
    # allocations have identical byte extents and distinct allocator identities.
    receipt = rings.read(HERE / "fixtures/step5-tp3-arenas.json")
    assert receipt["snapshot"] == rings.card("step5")["set"]["MODEL_REVISION"]
    sizes = [size for count, size in receipt["view_runs"] for _ in range(count)]
    layers = list(range(receipt["first_layer"], receipt["first_layer"] + len(sizes)))
    roles, arenas, peaks = [], [], []
    for rank, identity in enumerate(receipt["ids"]):
        roles.append(dict(rank=rank, layers=layers))
        regions = [[f"BackboneExl3Tp {{ layer: {layer}, rank: {rank}, world: 3 }}.0", size]
                   for layer, size in zip(layers, sizes)]
        arenas.append(dict(receipt["arena"], rank=rank, id=identity, regions=regions))
        peaks.append(dict(receipt["peak"], rank=rank))
    assert rings.step_arenas(dict(arenas=arenas, peaks=peaks), roles) == arenas
    for change, reason in [
        (dict(id=arenas[1]["id"]), "identity"),
        (dict(regions=list(reversed(arenas[0]["regions"]))), "views"),
        (dict(backing=arenas[0]["backing"] - 1), "backing"),
        (dict(push_load=peaks[0]["load"]), "push peak"),
        (dict(validation=peaks[0]["scratch"] + 1), "push peak"),
    ]:
        with pytest.raises(ValueError, match=reason):
            rings.step_arenas(dict(arenas=[arenas[0] | change, *arenas[1:]], peaks=peaks), roles)


@pytest.mark.parametrize("family", rings.CARDS)
def test_repin_refused_before_staging(tmp_path, monkeypatch, family):
    config = rings.ROOT / rings.card(family)["config"]
    read = Path.read_text
    replacement = rings.PINS["glm5" if family != "glm5" else "step5"][1]

    def repinned(path, *args, **kwargs):
        text = read(path, *args, **kwargs)
        return text.replace(rings.PINS[family][1], replacement) if path == config else text

    monkeypatch.setattr(Path, "read_text", repinned)
    dest = tmp_path / "stage"
    with pytest.raises(ValueError, match="checkpoint pin or view changed"):
        rings.stage(dest, family, "default", "codex-stage", "codex-slot", mode="launch")
    assert not dest.exists()


def test_native_ring_dimensions_and_budget(tmp_path):
    # MiMo small physical smoke, 2026-12-16. Device identities and driver status omitted.
    logs = rings.read(HERE / "fixtures/spark-ring-mimo-small.json")
    dest = tmp_path / "smoke/logs"
    dest.mkdir(parents=True)
    for host, lines in logs.items():
        (dest / f"{tmp_path.name}.{host}.log").write_text("\n".join(lines))
    control, = [c for c in CONTROLS if c["name"] == "mimo_v2" and c["rings"]["depth"] == 2]
    entry = rings.card("mimo_v2")
    rings.native_rings(tmp_path, entry, control["links"])
    worker = dest / f"{tmp_path.name}.ostrich.log"
    original = worker.read_text()
    # Both corruptions leave the final peak and registered spans unchanged.
    for field, message in [("request_capacity=279136", "geometry mismatch"),
                           ("budget_limit=69926912", "live ring budget")]:
        worker.write_text(original.replace(field, field + "0"))
        with pytest.raises(ValueError, match=message):
            rings.native_rings(tmp_path, entry, control["links"])


def test_fp8_wide_override_and_identity(tmp_path):
    fp8 = rings.FP8
    control, = [c for c in CONTROLS if c["name"] == fp8 and c["rings"]["slot_bytes"] == 33554432]
    records = envelopes(control)
    assert parse(records, fp8, "wide")["mapped_bytes_by_rank"] == {0: 201326592}
    plan = rings.stage(tmp_path / "wide", fp8, "wide", "rings859", "codex-rings859-fp8")
    assert plan["env"] == {"CUTEAFD_VERBS_HOST_RING_DEPTH": "3", "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES": "33554432"}
    with pytest.raises(ValueError, match="wrong case"):
        rings.stage(tmp_path / "wrong", "qwen4_moe", "wide", "rings859", "codex-rings859-fp8")
    with pytest.raises(ValueError, match="ring settings"):
        parse(records, fp8, "large")
    for profile, other in ((fp8, "qwen4_moe"), ("qwen4_moe", fp8)):
        default, = [c for c in CONTROLS if c["name"] == profile and c["rings"]["depth"] == 8]
        with pytest.raises(ValueError, match="checkpoint"):
            parse(envelopes(default), other, "default")


@pytest.mark.parametrize("key,value,error", [
    ("rank", 1, "outside card"), ("world", 2, "world"),
    ("ingress", "fp8_k32", "ingress"), ("capacity", 2048, "endpoint rows"),
    ("mapped_ring_bytes", 100663296, "mapped budget"),
])
def test_fp8_requires_combined_bf16_link(key, value, error):
    control, = [c for c in CONTROLS if c["name"] == rings.FP8 and c["rings"]["slot_bytes"] == 33554432]
    records = envelopes(control)
    admission = records[0]["admission"]
    target = admission["endpoints"][0] if key in ("ingress", "capacity") else admission
    target[key] = value
    with pytest.raises(ValueError, match=error):
        parse(records, rings.FP8, "wide")
