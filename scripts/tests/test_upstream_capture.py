"""Upstream capture tooling (L1b #514): launcher isolation, capture mechanics against stub modules,
the Ling vLLM driver against stubbed upstream interfaces, and the compare report. No vLLM anywhere."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "python/tools/upstream_capture"
for path in (TOOL, ROOT / "python/reference"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import capture_core as core
import launch
from families.ling3 import sources, upstream_plan

IMAGE = "example/backend@sha256:" + "ab" * 32
container = pytest.mark.container_torch
try:
    import torch
except ImportError:  # pragma: no cover - host gate venv without torch
    torch = None


def _snapshot(tmp_path, weight_map):
    """An HF-cache-shaped snapshot: files are symlinks into a blob store outside the snapshot."""
    blobs, snapshot = tmp_path / "store/blobs", tmp_path / "repo/snapshots" / sources.REVISION
    blobs.mkdir(parents=True), snapshot.mkdir(parents=True)
    files = {"config.json": "{}", "tokenizer.json": "{}",
             "model.safetensors.index.json": json.dumps({"metadata": {"n": 1}, "weight_map": weight_map})}
    files.update({shard: shard for shard in set(weight_map.values())})
    for name, text in files.items():
        (blobs / f"blob-{name}").write_text(text)
        (snapshot / name).symlink_to(blobs / f"blob-{name}")
    return snapshot


def _plan(tmp_path, **extra):
    plan = {"schema": launch.PLAN_SCHEMA, "family": "vllm_ling3", "model": {"dir": "/model", "revision": sources.REVISION},
            "windows": [{"id": "w00", "layers": [0, 2]}, {"id": "w02", "layers": [2, 4]}],
            "probes": [{"id": "text-a", "token_ids": [1, 2, 3]}], **extra}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


# --- launcher ---------------------------------------------------------------------------------------

def test_docker_command_is_isolated(tmp_path):
    snapshot = _snapshot(tmp_path, {"a": "model-00001.safetensors"})
    out = tmp_path / "out"
    out.mkdir()
    argv = launch.docker_argv(image=IMAGE, out=out, model_files=launch.snapshot_files(snapshot), window="w00",
                              name="cap", uid=1001, gid=1001)
    joined = " ".join(argv)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--pull never", "--user 1001:1001", "--rm", "--ipc private"):
        assert flag in joined, flag
    assert not {"--privileged", "-v", "--volume", "--env-file", "--net=host", "--gpus"} & set(argv)
    mounts = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--mount"]
    writable = [mount for mount in mounts if not mount.endswith(",readonly")]
    assert writable == [f"type=bind,src={out.resolve()},dst=/capture"]
    # every other mount is one resolved snapshot file under /model, never a directory or the blob store
    for mount in mounts:
        if mount in writable:
            continue
        source = Path(re.search(r"src=([^,]+)", mount).group(1))
        assert source.is_file() and re.search(r"dst=/model/[A-Za-z0-9._-]+,readonly$", mount)
    assert argv[argv.index("--entrypoint") + 1] == "python3" and argv[argv.index("--entrypoint") + 2] == IMAGE
    assert argv[-5:] == ["/capture/driver/driver.py", "--plan", "/capture/plan.json", "--window", "w00"]
    # the container gets a fixed environment, never the host's
    environment = dict(argv[i + 1].split("=", 1) for i, arg in enumerate(argv) if arg == "--env")
    assert environment == launch.ENVIRONMENT and environment["HF_HUB_OFFLINE"] == "1"
    assert environment["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"   # taps live in the engine's own process


@pytest.mark.parametrize("image", ["vllm/vllm-openai:v0.35.0", "vllm/vllm-openai", "x@sha256:abc", "x@sha256:" + "g" * 64])
def test_unpinned_images_are_refused(tmp_path, image):
    (tmp_path / "out").mkdir()
    with pytest.raises(ValueError, match="pinned"):
        launch.docker_argv(image=image, out=tmp_path / "out", model_files={}, window="w00", name="c", uid=1, gid=1)


def test_snapshot_files_resolve_through_the_cache_and_refuse_directories(tmp_path):
    snapshot = _snapshot(tmp_path, {"a": "model-00001.safetensors"})
    files = launch.snapshot_files(snapshot)
    assert set(files) == {"config.json", "tokenizer.json", "model.safetensors.index.json", "model-00001.safetensors"}
    assert all(path.parent.name == "blobs" and path.is_file() and not path.is_symlink() for path in files.values())
    (snapshot / "nested").mkdir()
    with pytest.raises(ValueError, match="plain file"):
        launch.snapshot_files(snapshot)


def test_launcher_prints_commands_without_docker_and_stages_the_driver(tmp_path, capsys):
    snapshot = _snapshot(tmp_path, {"a": "model-00001.safetensors"})
    probe_input = tmp_path / "picture.png"
    probe_input.write_bytes(b"png")
    out = tmp_path / "out"
    code = launch.main(["--plan", str(_plan(tmp_path)), "--out", str(out), "--snapshot", str(snapshot), "--image", IMAGE,
                        "--windows", "w02", "--input", f"{probe_input}:logo.png", "--print"])
    printed = capsys.readouterr().out
    assert code == 0 and printed.count("docker run") == 1 and "--window w02" in printed
    assert sorted(p.name for p in (out / "driver").iterdir()) == ["capture_core.py", "driver.py", "vllm_ling3.py"]
    assert (out / "input/logo.png").read_bytes() == b"png" and json.loads((out / "plan.json").read_text())["family"] == "vllm_ling3"
    with pytest.raises(SystemExit, match="unknown windows"):
        launch.main(["--plan", str(tmp_path / "plan.json"), "--out", str(out), "--snapshot", str(snapshot),
                     "--image", IMAGE, "--windows", "w99", "--print"])
    wrong = tmp_path / "repo/snapshots/other"
    wrong.mkdir()
    with pytest.raises(SystemExit, match="revision"):
        launch.main(["--plan", str(tmp_path / "plan.json"), "--out", str(out), "--snapshot", str(wrong), "--image", IMAGE, "--print"])


@pytest.mark.parametrize("change", [{"schema": "other"}, {"family": "ling3"}, {"windows": [{"id": "W 0", "layers": [0, 1]}]},
                                    {"windows": [{"id": "w", "layers": [0, 1]}, {"id": "w", "layers": [1, 2]}]},
                                    {"probes": [{"id": "../x", "token_ids": [1]}]}])
def test_plan_validation(tmp_path, change):
    with pytest.raises(ValueError):
        launch.load_plan(_plan(tmp_path, **change))


def test_only_the_container_driver_imports_upstream_code():
    """No file of ours imports vLLM or SGLang at module level, and the launcher imports no driver module."""
    pattern = re.compile(r"^(?:import|from)\s+(vllm|sglang)\b", re.M)
    offenders = [str(path.relative_to(ROOT)) for base in ("python", "scripts", "quantization")
                 for path in (ROOT / base).rglob("*.py") if pattern.search(path.read_text(errors="ignore"))]
    assert offenders == []
    indented = re.compile(r"^\s+(?:import|from)\s+(vllm|sglang)\b", re.M)
    lazy = sorted(str(path.relative_to(ROOT)) for base in ("python", "scripts", "quantization")
                  for path in (ROOT / base).rglob("*.py") if indented.search(path.read_text(errors="ignore")))
    assert lazy == ["python/tools/upstream_capture/vllm_ling3.py"]
    assert not re.search(r"^(?:import|from)\s+(capture_core|driver|vllm_ling3)\b", (TOOL / "launch.py").read_text(), re.M)
    before = set(sys.modules)
    importlib.import_module("vllm_ling3")
    assert not any(name == "vllm" or name.startswith("vllm.") for name in set(sys.modules) - before)


# --- plan -------------------------------------------------------------------------------------------

def test_ling_plan_covers_every_layer_and_the_position_cases():
    l2 = {"set_sha256": "s", "windows": [{"id": "legacy", "tokens": list(range(300))}, {"id": "b", "tokens": list(range(120))}]}
    plan = upstream_plan.build(l2, width=8, image_file=sources.VLLM_IMAGE, expect=sources.VLLM_IMAGE_FILES)
    assert plan["image"] == sources.VLLM_IMAGE        # the pin the launcher holds --image to
    spans = [window["layers"] for window in plan["windows"] if "mtp_layer" not in window]
    assert spans[0][0] == 0 and spans[-1][1] == 72 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    drafter = plan["windows"][-1]
    assert drafter["mtp_layer"] == 72 and drafter["layers"] == spans[-1] and drafter["engine"]["speculative_config"]["method"] == "mtp"
    assert drafter["config_attributes"] == {"num_nextn_predict_layers": 1, "n_predict": 1}
    probes = {probe["id"]: probe for probe in plan["probes"]}
    assert len(probes["text-a"]["token_ids"]) == 257 and len(probes["text-a"]["token_ids"]) % 64 != 0
    images = [[part["type"] for part in probe["messages"][0]["content"]] for probe in plan["probes"] if "messages" in probe]
    assert ["image", "text"] in images                                     # text after one image
    assert ["text", "image", "text", "image", "text"] in images            # two images, text between and after
    assert all((ROOT / source).is_file() for source in plan["inputs"].values())
    assert launch.IMAGE_RE.fullmatch(plan["image"]) and plan["model"]["revision"] == sources.REVISION
    # the image's model file differs from the pinned commit's only in the recorded non-numeric method
    different = {k for k in sources.VLLM_FILES if sources.VLLM_FILES[k] != sources.VLLM_IMAGE_FILES[k]}
    assert different == {"vllm/model_executor/models/bailing_moe_v3.py"}
    with pytest.raises(ValueError):
        upstream_plan.text_probe(l2["windows"], "b", 200)


# --- capture mechanics ------------------------------------------------------------------------------

def test_shard_selection_and_derived_model_directory(tmp_path):
    weight_map = {"model.layers.0.a": "model-00001.safetensors", "model.layers.1.a": "model-00002.safetensors",
                  "model.layers.10.a": "model-00003.safetensors", "lm_head.weight": "model-00003.safetensors",
                  "model.layers.5.a": "model-00004.safetensors"}
    snapshot = _snapshot(tmp_path, weight_map)
    patterns = core.layer_patterns([1], extra=("lm_head.*",))
    assert core.select_shards(weight_map, patterns) == ["model-00002.safetensors", "model-00003.safetensors"]
    found = core.derive_model_dir(snapshot, tmp_path / "derived", patterns)
    names = sorted(path.name for path in (tmp_path / "derived").iterdir())
    assert names == ["config.json", "model-00002.safetensors", "model-00003.safetensors", "model.safetensors.index.json",
                     "tokenizer.json"]
    index = json.loads((tmp_path / "derived/model.safetensors.index.json").read_text())
    # layer 10 shares a kept shard, so it stays listed; layers 0 and 5 are gone with their shards
    assert set(index["weight_map"]) == {"model.layers.1.a", "model.layers.10.a", "lm_head.weight"} and found["tensors"] == 3
    with pytest.raises(ValueError, match="no checkpoint tensor"):
        core.select_shards(weight_map, ["model.layers.99.*"])
    assert core.check_digests({"a": "1", "b": None}, {"a": "1", "b": "2"}) == ["b: found None, expected 2"]


@container
def test_recorder_copies_names_and_skips(tmp_path):
    recorder = core.Recorder(max_bytes=64)
    value = torch.arange(4, dtype=torch.bfloat16)
    recorder.record("x", value)
    assert recorder.tensors == {}                       # not armed
    recorder.arm()
    recorder.record("x", value)
    value += 1                                          # upstream updates buffers in place after the tap
    recorder.record("x", value)
    recorder.record("pair", (value, [value.float(), 3]))
    recorder.record("big", torch.arange(100.0))
    recorder.record("none", None)
    assert recorder.tensors["x"].tolist() == [0, 1, 2, 3] and recorder.tensors["x#1"].tolist() == [1, 2, 3, 4]
    assert recorder.tensors["x"].dtype == torch.bfloat16 and set(recorder.tensors) == {"x", "x#1", "pair.0", "pair.1.0"}
    assert recorder.meta == {"pair.1.1": "3"} and recorder.skipped["big"]["bytes"] == 400
    description = recorder.flush(tmp_path / "taps/p/w.safetensors", extra_meta={"probe": "p"})
    from safetensors.torch import load_file
    loaded = load_file(str(tmp_path / "taps/p/w.safetensors"))
    assert torch.equal(loaded["x#1"], recorder.tensors["x#1"]) and loaded["x"].dtype == torch.bfloat16
    assert description["tensors"]["pair.1.0"] == {"shape": [4], "dtype": "float32"} and description["probe"] == "p"
    assert json.loads((tmp_path / "taps/p/w.json").read_text())["sha256"] == core.sha256_file(tmp_path / "taps/p/w.safetensors")


@container
def test_module_taps_reach_classes_that_bypass_forward_hooks():
    class Direct(torch.nn.Module):          # vLLM's torch.compile support: __call__ runs forward directly
        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

        def forward(self, x, *, scale=1.0):
            return x * scale

    root = torch.nn.Module()
    root.blocks = torch.nn.ModuleList([Direct(), Direct()])
    recorder = core.Recorder()
    found = core.hook_modules(root, recorder, outputs=(r"blocks\.\d+",), inputs=(r"blocks\.0",))
    recorder.arm()
    x = torch.ones(2)
    assert torch.equal(root.blocks[1](root.blocks[0](x, scale=3.0)), 3 * x)
    assert torch.equal(recorder.tensors["blocks.0:in.0"], x) and torch.equal(recorder.tensors["blocks.1:out"], 3 * x)
    assert recorder.meta["blocks.0:in.scale"] == "3.0" and "blocks.1:in.0" not in recorder.tensors
    for handle in found["handles"]:
        handle.remove()
    recorder.arm()
    root.blocks[0](x)
    assert recorder.tensors == {}


@container
def test_a_module_shared_between_layers_records_under_the_running_layer_only():
    class Layer(torch.nn.Module):
        def __init__(self, shared):
            super().__init__()
            self.rotary = shared

        def forward(self, x):
            return self.rotary(x)

    root = torch.nn.Module()
    shared = torch.nn.Identity()
    root.layers = torch.nn.ModuleList([Layer(shared), Layer(shared)])
    recorder = core.Recorder()
    found = core.hook_modules(root, recorder, outputs=(r"layers\.\d+\.rotary",), scopes=(r"layers\.\d+",))
    assert {"layers.0.rotary", "layers.1.rotary"} <= set(found["hooked"])
    recorder.arm()
    root.layers[1](root.layers[0](torch.zeros(2)) + 1)
    assert sorted(recorder.tensors) == ["layers.0.rotary:out", "layers.1.rotary:out"]
    assert recorder.tensors["layers.1.rotary:out"].sum() == 2 and recorder.scopes == []


@container
def test_module_hooks_and_function_taps():
    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm, self.proj = torch.nn.LayerNorm(4), torch.nn.Linear(4, 4)

        def forward(self, x, positions, residual=None):
            return self.proj(namespace.kernel(self.norm(x), scale=2.0, cache=x)), x

    namespace = types.SimpleNamespace(kernel=lambda x, scale, cache: x * scale)
    root = torch.nn.Module()
    root.layers = torch.nn.ModuleList([Layer(), Layer()])
    recorder = core.Recorder()
    found = core.hook_modules(root, recorder, outputs=(r"layers\.\d+(\..*)?",), inputs=(r"layers\.\d+", r".*\.norm"),
                              scopes=(r"layers\.\d+",))
    core.tap_function(namespace, "kernel", recorder, argnames=("x",), skip=("cache",))
    assert found["hooked"] == {"layers.0": "Layer", "layers.0.norm": "LayerNorm", "layers.0.proj": "Linear",
                               "layers.1": "Layer", "layers.1.norm": "LayerNorm", "layers.1.proj": "Linear"}
    x = torch.randn(3, 4)
    root.layers[0](x, torch.arange(3))                  # unarmed (engine warm-up): nothing recorded
    assert recorder.tensors == {} and recorder.scopes == []
    recorder.arm()
    hidden, _ = root.layers[0](x, torch.arange(3))
    root.layers[1](hidden, torch.arange(3), residual=x)
    recorder.disarm()
    names = set(recorder.tensors)
    assert {"layers.0:in.0", "layers.0:in.1", "layers.0:out.0", "layers.0:out.1", "layers.0.norm:in.0", "layers.0.norm:out",
            "layers.0.proj:out", "layers.0/kernel:in.x", "layers.0/kernel:out", "layers.1:in.residual",
            "layers.1/kernel:out"} <= names
    assert "layers.0.proj:in.0" not in names and not any("cache" in name for name in names)
    assert recorder.meta["layers.0/kernel:in.scale"] == "2.0" and recorder.scopes == []
    assert torch.equal(recorder.tensors["layers.0/kernel:out"], recorder.tensors["layers.0.norm:out"] * 2)


# --- the Ling vLLM driver against stubbed upstream interfaces -----------------------------------------

def _stub_upstream(monkeypatch, total=4):
    """Minimal stand-ins for the upstream names ``vllm_ling3.install`` patches (same call contracts)."""
    calls = types.SimpleNamespace(load=0)

    class PPMissingLayer(torch.nn.Identity):
        pass

    class Group:
        is_first_rank = is_last_rank = True
        rank_in_group, world_size = 0, 1

    class DecoderLayer(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index, self.input_layernorm = index, torch.nn.Identity()

        def forward(self, hidden_states, positions, residual=None):
            g = bm.fused_kda_gate(hidden_states, None, 2, g_bias=None, lower_bound=-5.0)
            residual = hidden_states if residual is None else hidden_states + residual
            return self.input_layernorm(residual) + self.index + 0 * g.sum(), residual

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 2
            self.word_embeddings = torch.nn.Embedding(8, 2) if bm.get_pp_group().is_first_rank else PPMissingLayer()
            self.start_layer, self.end_layer, self.layers = bm.make_layers(total, lambda prefix: DecoderLayer(
                int(prefix.rsplit(".", 1)[1])), prefix="model.layers")
            self.norm = torch.nn.LayerNorm(2)

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            if bm.get_pp_group().is_first_rank:
                hidden, residual = self.word_embeddings(input_ids), None
            else:
                hidden, residual = intermediate_tensors["hidden_states"], intermediate_tensors["residual"]
            for layer in self.layers[self.start_layer:self.end_layer]:
                hidden, residual = layer(hidden, positions, residual)
            return self.norm(hidden + residual)

    class CausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Model()

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

        def compute_logits(self, hidden):
            return hidden.sum(-1, keepdim=True)

        def load_weights(self, weights):
            calls.load += 1
            return set()

    class VL(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual, self.linear_proj = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
            self.visual.merger = torch.nn.Identity()

        def load_weights(self, weights):
            return set()

    bm = types.ModuleType("stub_bailing")
    bm.PPMissingLayer, bm.get_pp_group, bm.IntermediateTensors = PPMissingLayer, lambda: Group(), dict
    bm.make_layers = lambda *a, **k: pytest.fail("the upstream make_layers must be replaced")
    bm.fused_kda_gate = lambda g, a_log, dim, g_bias=None, lower_bound=None: g * 0.5
    bm.causal_conv1d_fn = bm.chunk_kda = lambda *a, **k: None
    bm.BailingMoeV3Model, bm.BailingMoeV3ForCausalLM = Model, CausalLM
    vl = types.ModuleType("stub_vl")
    vl.BailingMoeV3VLForConditionalGeneration = VL
    ops = types.ModuleType("stub_ops")
    ops.l2norm_fwd = lambda x, eps=1e-6: x
    import vllm_ling3
    monkeypatch.setattr(vllm_ling3, "MODEL_MODULE", "stub_bailing")
    monkeypatch.setattr(vllm_ling3, "VL_MODULE", "stub_vl")
    monkeypatch.setattr(vllm_ling3, "KDA_OPS_MODULE", "stub_ops")
    for module in (bm, vl, ops):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return vllm_ling3, bm, vl, calls


@container
def test_first_window_builds_only_its_layers_and_taps_once(monkeypatch):
    driver, bm, vl, calls = _stub_upstream(monkeypatch)
    recorder = core.Recorder()
    state = driver.State({"id": "w00", "layers": [0, 2]}, 4, recorder)
    driver.install(state)
    lm = bm.BailingMoeV3ForCausalLM()
    kinds = [type(layer).__name__ for layer in lm.model.layers]
    assert kinds == ["DecoderLayer", "DecoderLayer", "PPMissingLayer", "PPMissingLayer"]
    assert isinstance(lm.model.word_embeddings, torch.nn.Embedding) and not state.injecting
    lm.load_weights(iter(()))
    lm.load_weights(iter(()))                           # the loader may call twice: hooks are installed once
    assert calls.load == 2 and state.built and not state.injecting and not state.last
    ids, positions = torch.tensor([1, 2, 3]), torch.arange(3).expand(3, -1)
    lm(ids, positions)                                  # warm-up, unarmed
    assert recorder.tensors == {} and recorder.forwards == 0
    recorder.arm()
    out = lm(ids, positions)
    recorder.disarm()
    assert recorder.forwards == 1 and "lm:logits" not in recorder.tensors
    assert torch.equal(recorder.tensors["model:positions"], positions)
    assert {"model.layers.0:in.0", "model.layers.1:out.0", "model.layers.1:out.1", "model.layers.0.input_layernorm:out",
            "model.norm:out", "model.layers.1/fused_kda_gate:out"} <= set(recorder.tensors)
    assert not any(name.endswith("#1") for name in recorder.tensors)
    assert recorder.meta["model.layers.0/fused_kda_gate:in.lower_bound"] == "-5.0"
    pair = recorder.tensors["model.layers.1:out.0"] + recorder.tensors["model.layers.1:out.1"]
    torch.testing.assert_close(lm.model.norm(pair), out)


@container
def test_later_window_takes_the_previous_boundary_pair(monkeypatch):
    driver, bm, vl, calls = _stub_upstream(monkeypatch)
    recorder = core.Recorder()
    state = driver.State({"id": "w02", "layers": [2, 4]}, 4, recorder)
    driver.install(state)
    lm = bm.BailingMoeV3ForCausalLM()
    assert [type(layer).__name__ for layer in lm.model.layers] == ["PPMissingLayer", "PPMissingLayer", "DecoderLayer", "DecoderLayer"]
    # built as the first rank (embeddings exist for the authentic request path), run as a later rank
    assert isinstance(lm.model.word_embeddings, torch.nn.Embedding)
    lm.load_weights(iter(()))
    assert state.injecting and state.last
    ids, positions = torch.tensor([1, 2, 3]), torch.arange(3).expand(3, -1)
    warm = lm(ids, positions)                           # unarmed: zeros stand in, nothing recorded
    assert warm.shape == (3, 2) and recorder.tensors == {}
    state.carry = {"hidden_states": torch.full((3, 2), 2.0), "residual": torch.full((3, 2), 5.0)}
    recorder.arm()
    lm(ids, positions)
    recorder.disarm()
    assert torch.equal(recorder.tensors["model.layers.2:in.0"], state.carry["hidden_states"])
    assert torch.equal(recorder.tensors["model.layers.2:in.2"], state.carry["residual"])
    assert recorder.tensors["lm:logits"].shape == (3, 1)        # the last window records full logits
    # a second forward of the same request (a decode step) is not captured and gets no boundary pair
    state.carry = {"hidden_states": torch.full((3, 2), 2.0), "residual": torch.full((3, 2), 5.0)}
    recorder.arm()
    state.capturing = True
    lm(ids, positions)
    names = set(recorder.tensors)
    lm(ids[:1], positions[:, :1])
    assert not recorder.armed and state.extra_forwards == 1 and set(recorder.tensors) == names
    state.carry = {"hidden_states": torch.ones(5, 2), "residual": torch.ones(5, 2)}
    recorder.arm()
    with pytest.raises(RuntimeError, match="carry rows"):
        lm(ids, positions)
    recorder.disarm()
    with pytest.raises(ValueError, match="outside"):
        driver.sliced_make_layers(2, 5, 4, bm.PPMissingLayer)


@container
def test_vision_roots_are_tapped_once(monkeypatch):
    driver, bm, vl, calls = _stub_upstream(monkeypatch)
    recorder = core.Recorder()
    state = driver.State({"id": "w00", "layers": [0, 2]}, 4, recorder)
    driver.install(state)
    model = vl.BailingMoeV3VLForConditionalGeneration()
    model.load_weights(iter(()))
    model.load_weights(iter(()))
    assert {"vl.visual", "vl.visual.merger", "vl.linear_proj"} <= set(state.hooked)
    recorder.arm()
    model.linear_proj(model.visual(torch.ones(4, 2)))
    assert set(recorder.tensors) == {"vl.visual:in.0", "vl.visual:out", "vl.linear_proj:in.0", "vl.linear_proj:out"}
    assert core.path_matches("vl.visual.blocks.3", driver.OUTPUTS) and core.path_matches("vl.visual.patch_embed", driver.OUTPUTS)


def test_window_patterns_and_tap_patterns():
    import vllm_ling3 as driver
    outer = types.SimpleNamespace(text_config=types.SimpleNamespace(num_nextn_predict_layers=0))
    assert driver.set_config_attributes({"num_nextn_predict_layers": 1}, outer) is outer
    assert outer.num_nextn_predict_layers == 1 and outer.text_config.num_nextn_predict_layers == 1
    flat = driver.set_config_attributes({"n_predict": 1}, types.SimpleNamespace(text_config={"kept": "dict"}))
    assert flat.n_predict == 1 and flat.text_config == {"kept": "dict"}
    patterns = driver.window_patterns({"id": "w64", "layers": [64, 66], "mtp_layer": 72})
    assert patterns[:3] == ["model.layers.64.*", "model.layers.65.*", "model.layers.72.*"] and "lm_head.*" in patterns
    for name in ("model.layers.3.self_attn.o_norm", "model.layers.3.input_layernorm", "mtp.model.layers.72.enorm",
                 "model.layers.7.self_attn.mla_attn.mla_attn", "model.layers.7.self_attn.rotary_emb",
                 "model.layers.5.mlp.experts", "model.layers.5.mlp.shared_experts.act_fn", "model.layers.5"):
        assert core.path_matches(name, driver.INPUTS), name
    for name in ("vl.visual.blocks.0.mlp.act_fn", "model.layers.5.mlp.experts.runner", "model.layers.5.self_attn.qkv_proj"):
        assert not core.path_matches(name, driver.INPUTS), name
    assert core.path_matches("model.layers.5.self_attn.qkv_proj", driver.OUTPUTS)
    assert not core.path_matches("vl.visual.blocks.0.attn", driver.OUTPUTS)


# --- compare ----------------------------------------------------------------------------------------

@container
def test_metrics_and_decisions():
    import compare
    generator = torch.Generator().manual_seed(3)
    truth = torch.randn(4000, generator=generator)
    upstream = truth.to(torch.bfloat16)
    exact = compare.metrics(truth, upstream)
    assert exact["exact"] == 1.0 and exact["ulp_p99"] <= 0.5 and 1e-4 < exact["rel_l2"] < 5e-3
    off = compare.metrics(truth * 1.01, upstream)
    assert off["exact"] < 0.5 and off["rel_l2"] > 5 * exact["rel_l2"]
    ids = compare.metrics(torch.tensor([1, 2, 3]), torch.tensor([1, 2, 4]))
    assert ids == {"exact": pytest.approx(2 / 3), "elements": 3}
    with pytest.raises(ValueError, match="shape"):
        compare.metrics(truth[:3], upstream)

    report = compare.Report({"op": compare.Tolerance("one BF16 rounding", rel_l2_max=5e-3, exact_min=0.99)})
    with pytest.raises(KeyError, match="tolerance"):
        report.add(tap="other", probe="p", layer=0, variant="v", values=exact)
    for layer in (0, 1):
        report.add(tap="op", probe="p", layer=layer, variant="s=a", values=exact)
        report.add(tap="op", probe="p", layer=layer, variant="s=b", values=off)
        report.add(tap="op", probe="p", layer=layer, variant="t=a", values=exact)
        report.add(tap="op", probe="p", layer=layer, variant="t=b", values=exact)
    decisive = report.decide("s", tap="op", candidates={"a": "s=a", "b": "s=b"})
    assert decisive["verdict"] == "a" and decisive["decisive"] and decisive["within_tolerance"]
    assert report.decide("s", tap="op", candidates={"a": "s=a", "b": "s=b"}, metric="exact")["decisive"]
    same = report.decide("t", tap="op", candidates={"a": "t=a", "b": "t=b"})
    assert not same["decisive"]                          # equal evidence is never a verdict
    missing = report.decide("u", tap="op", candidates={"a": "u=a", "b": "s=b"})
    assert report.decide("v", tap="op", candidates={})["verdict"] is None    # a tap with no rows at all
    with pytest.raises(ValueError, match="upstream tensor has 1 non-finite"):
        compare.metrics(torch.zeros(2), torch.tensor([0.0, float("nan")]))
    assert missing["verdict"] is None and not missing["decisive"]
    bad = compare.Report({"op": compare.Tolerance("tight", rel_l2_max=1e-9)})
    bad.add(tap="op", probe="p", layer=0, variant="s=a", values=exact)
    bad.add(tap="op", probe="p", layer=0, variant="s=b", values=off)
    assert not bad.decide("s", tap="op", candidates={"a": "s=a", "b": "s=b"})["decisive"]   # best is out of tolerance
    summary = report.summary()
    assert summary["op|s=b"]["within"] is False and summary["op|s=a"]["rows"] == 2


# --- review #1491 findings, one named test each ---------------------------------------------------

@pytest.mark.parametrize("change", [{"probes": [{"id": "p", "token_ids": [1]}, {"id": "p", "token_ids": [2]}]},
                                    {"probes": []}, {"windows": []}])
def test_review_1491_i2_plan_rejects_duplicate_probe_ids_and_empty_plans(tmp_path, change):
    with pytest.raises(ValueError, match="unique lowercase slugs|at least one window and one probe"):
        launch.load_plan(_plan(tmp_path, **change))


def test_review_1491_i2_launch_json_keeps_every_invocation(tmp_path):
    path = tmp_path / "launch.json"
    assert launch.earlier_invocations(path) == []
    path.write_text(json.dumps({"started": "first", "staged": {"plan.json": "aa"}, "runs": [{"window": "w00"}], "earlier": []}))
    second = {"started": "second", "staged": {"plan.json": "bb"}, "runs": [], "earlier": launch.earlier_invocations(path)}
    path.write_text(json.dumps(second))
    history = launch.earlier_invocations(path)
    assert [entry["started"] for entry in history] == ["first", "second"]
    assert history[0]["staged"] == {"plan.json": "aa"} and all("earlier" not in entry for entry in history)


def test_review_1491_i5_image_argument_must_match_the_plan_pin(tmp_path, capsys):
    snapshot = _snapshot(tmp_path, {"a": "model-00001.safetensors"})
    plan = _plan(tmp_path, image=IMAGE)
    other = "example/backend@sha256:" + "cd" * 32
    with pytest.raises(SystemExit, match="does not match plan image"):
        launch.main(["--plan", str(plan), "--out", str(tmp_path / "out"), "--snapshot", str(snapshot), "--image", other, "--print"])
    assert not (tmp_path / "out").exists()                 # refused before anything is staged
    assert launch.main(["--plan", str(plan), "--out", str(tmp_path / "out"), "--snapshot", str(snapshot),
                        "--image", IMAGE, "--print"]) == 0


def test_review_1491_i3_a_single_candidate_is_never_decisive():
    import compare
    report = compare.Report({"op": compare.Tolerance("identity", exact_min=1.0)})
    report.add(tap="op", probe="p", layer=0, variant="s=a", values={"exact": 1.0, "elements": 4})
    lone = report.decide("s", tap="op", candidates={"a": "s=a"}, metric="exact")
    assert lone["verdict"] == "a" and lone["within_tolerance"] and not lone["decisive"]


@container
def test_review_1491_i4_arming_clears_a_scope_left_by_a_failed_forward():
    class Layer(torch.nn.Module):
        def forward(self, x, fail=False):
            if fail:
                raise RuntimeError("boom")
            return x + 1

    root = torch.nn.Module()
    root.layers = torch.nn.ModuleList([Layer(), Layer()])
    recorder = core.Recorder()
    core.hook_modules(root, recorder, outputs=(r"layers\.\d+",), scopes=(r"layers\.\d+",))
    recorder.arm()
    with pytest.raises(RuntimeError, match="boom"):
        root.layers[0](torch.zeros(1), fail=True)
    assert recorder.scopes == ["layers.0"]                 # the hook that pops it never ran
    recorder.disarm()
    assert recorder.scopes == []
    recorder.scopes.append("layers.0")                     # and a stale scope never survives arming
    recorder.arm()
    root.layers[1](torch.zeros(1))
    assert list(recorder.tensors) == ["layers.1:out"] and recorder.scopes == []


def test_review_1491_n2_a_window_without_a_predecessor_is_a_clear_error():
    import vllm_ling3 as driver
    plan = {"windows": [{"id": "w00", "layers": [0, 8]}, {"id": "w16", "layers": [16, 24]},
                        {"id": "mtp", "layers": [0, 8], "mtp_layer": 72}]}
    assert driver.previous_window(plan, plan["windows"][0]) is None
    with pytest.raises(RuntimeError, match="window w16 starts at layer 16, but no preceding window ends there"):
        driver.previous_window(plan, plan["windows"][1])
    assert driver.previous_window(plan, {"id": "w08", "layers": [8, 16]})["id"] == "w00"   # never the MTP window


def test_review_1491_n3_probe_images_are_closed_after_decoding(tmp_path, monkeypatch):
    import vllm_ling3 as driver
    events = []

    class Picture:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            events.append("closed")

        def convert(self, mode):
            events.append(mode)
            return "decoded"

    monkeypatch.setitem(sys.modules, "PIL", types.SimpleNamespace(Image=types.SimpleNamespace(open=lambda path: Picture())))
    kind, messages = driver.build_prompt({"messages": [{"role": "user", "content": [
        {"type": "image", "path": "input/a.png"}, {"type": "text", "text": "hi"}]}]}, tmp_path)
    assert kind == "chat" and events == ["RGB", "closed"]
    assert messages[0]["content"] == [{"type": "image_pil", "image_pil": "decoded"}, {"type": "text", "text": "hi"}]


def test_review_1491_n3_a_reused_work_directory_is_refused(tmp_path):
    snapshot = _snapshot(tmp_path, {"model.layers.0.x": "model-00001.safetensors"})
    core.derive_model_dir(snapshot, tmp_path / "work/model", ["model.layers.0.*"])
    with pytest.raises(FileExistsError, match="already exists; use a fresh work directory"):
        core.derive_model_dir(snapshot, tmp_path / "work/model", ["model.layers.0.*"])


# --- self-consistency control: chunked prefill, boundary taps ---------------------------------------

@container
def test_chunked_prefill_feeds_the_boundary_pair_chunk_by_chunk(monkeypatch):
    driver, bm, vl, calls = _stub_upstream(monkeypatch)
    recorder = core.Recorder()
    state = driver.State({"id": "w02", "layers": [2, 4]}, 4, recorder, chunked=True, boundary_only=True)
    driver.install(state)
    lm = bm.BailingMoeV3ForCausalLM()
    lm.load_weights(iter(()))
    assert sorted(state.hooked) == ["model.layers.3", "model.norm"]          # the boundary and the final norm only
    carry = {"hidden_states": torch.arange(10.0).reshape(5, 2), "residual": torch.ones(5, 2)}
    whole = driver.State({"id": "w02", "layers": [2, 4]}, 4, core.Recorder())  # reference: one forward
    state.carry, state.offset = carry, 0
    recorder.arm()
    ids, positions = torch.tensor([1, 2, 3, 4, 5]), torch.arange(5).expand(3, -1)
    first = lm(ids[:3], positions[:, :3])
    second = lm(ids[3:], positions[:, 3:])
    assert recorder.armed and recorder.forwards == 2 and state.offset == 5
    assert [recorder.tensors[name].shape[-1] for name in ("model:positions", "model:positions#1")] == [3, 2]
    joined = core.joined(recorder.tensors, "model.layers.3:out.0")
    assert joined.shape == (5, 2) and torch.equal(joined[3:], recorder.tensors["model.layers.3:out.0#1"])
    assert core.joined(recorder.tensors, "lm:logits").shape == (5, 1)
    assert not any("/" in name or ".input_layernorm" in name for name in recorder.tensors)   # no operator taps
    # the same rows in one forward give the same boundary: only the engine's chunking differs
    del whole
    recorder.arm()
    state.offset = 0
    lm(ids, positions)
    assert torch.equal(recorder.tensors["model.layers.3:out.0"], joined)
    with pytest.raises(RuntimeError, match="carry rows .* at row 5"):           # more rows than the pair holds
        lm(ids[:1], positions[:, :1])
    assert first.shape == (3, 2) and second.shape == (2, 2)


def test_chunked_prefill_plan_is_the_same_probes_without_the_drafter():
    l2 = {"set_sha256": "s", "windows": [{"id": "legacy", "tokens": list(range(300))}, {"id": "b", "tokens": list(range(120))}]}
    plain = upstream_plan.build(l2, width=8, image_file=sources.VLLM_IMAGE, expect=sources.VLLM_IMAGE_FILES)
    control = upstream_plan.build(l2, width=8, image_file=sources.VLLM_IMAGE, expect=sources.VLLM_IMAGE_FILES,
                                  chunked_prefill=64)
    assert control["probes"] == plain["probes"] and control["prefill"] == "chunked" and control["taps"] == "boundary"
    assert control["engine"]["max_num_batched_tokens"] == 64 != plain["engine"]["max_num_batched_tokens"]
    assert [w["id"] for w in control["windows"]] == [w["id"] for w in plain["windows"] if "mtp_layer" not in w]
    assert "prefill" not in plain and "taps" not in plain
