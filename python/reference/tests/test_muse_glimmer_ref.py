"""Pure-CPU contract tests for the Muse-Glimmer-1.5-30B F32 reference adapter.

Pure-Python lock, cast-ledger, registry, parser, and launcher tests run even
without Torch. Torch/Transformers tests exercise synthetic tiny Muse-Glimmer
text + vision checkpoints end-to-end on CPU (prefix qualification, official vs
tiled geometry equality, mid-run and post-completion atomic latest.json resume,
live F32 observation hooks, non-square vision features, and LANCZOS fail-closed
guards), plus real 4bc2b4050e6e snapshot header/lock preflight when present.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[3]
REF_DIR = ROOT / "python/reference"
if str(REF_DIR) not in sys.path:
    sys.path.insert(0, str(REF_DIR))

from families.muse_glimmer import golden, model as glimmer

DEFAULT_REAL_SNAPSHOT = Path(
    os.environ.get(
        "MUSE_GLIMMER_TEST_SNAPSHOT",
        str(
            Path.home()
            / ".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B"
            / "snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
        ),
    )
)


# ---- Pure-Python contracts (run without Torch) ----


def test_reference_lock_and_cast_ledger_integrity():
    lock = glimmer.LOCK
    assert lock["schema"] == "cuteafd.muse_glimmer.reference-lock/1"
    assert lock["checkpoint"] == "meta-models/Muse-Glimmer-1.5-30B"
    assert lock["snapshot_revision"] == "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
    assert len(lock["shards"]) == 12
    assert sum(row["bytes"] for row in lock["shards"].values()) == lock["total_shard_bytes"] == 59553432752
    assert lock["tensor_count"] == 1436
    assert lock["tensor_dtypes"] == {"BF16": 1436}
    assert len(lock["headers_sha256"]) == 64
    assert lock["determinism"] == {
        "dtype": "float32",
        "matmul_precision": "highest",
        "torch_matmul_tf32": False,
        "cudnn_tf32": False,
    }

    ledger = glimmer.verify_cast_ledger()
    assert ledger["modeling_sha256"] == lock["transformers_files"]["models/muse_glimmer/modeling_muse_glimmer.py"]
    assert ledger["casts"] and ledger["vision_casts"]
    assert all(row["output"] != "review required" for row in ledger["casts"] + ledger["vision_casts"])
    with pytest.raises(ValueError, match="cast ledger"):
        glimmer.verify_cast_ledger("0" * 64)


def test_cast_ledger_ast_covers_every_modeling_cast():
    modeling_path = ROOT / "third_party/transformers/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py"
    if not modeling_path.is_file():
        pytest.skip("third_party/transformers submodule not checked out")
    assert glimmer.sha256(modeling_path) == glimmer.SOURCE_PINS["models/muse_glimmer/modeling_muse_glimmer.py"]

    ledger = glimmer.verify_cast_ledger()
    text_entries = {(row["line"], row["expression"]) for row in ledger["casts"]}
    vision_entries = {(row["line"], row["expression"]) for row in ledger["vision_casts"]}

    src = modeling_path.read_text()
    tree = ast.parse(src)
    cast_attrs = {"float", "half", "bfloat16", "double", "long", "int", "bool", "to", "type", "type_as", "softmax"}
    # Lines 1..535: text decoder through MuseGlimmerTextModel. Lines 536+: vision & wrapper.
    discovered_text = set()
    discovered_vision = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_cast = (
            (isinstance(func, ast.Attribute) and func.attr in cast_attrs)
            or any(kw.arg == "dtype" for kw in node.keywords)
            or (isinstance(func, ast.Name) and func.id == "maybe_autocast")
        )
        if not is_cast:
            continue
        seg = " ".join(ast.get_source_segment(src, node).split())
        # Exclude pure parameter init zeros/ones without dtype=
        if seg in ("torch.ones(dim)", "torch.zeros(dim)"):
            continue
        if node.lineno <= 535:
            discovered_text.add((node.lineno, seg))
        else:
            discovered_vision.add((node.lineno, seg))

    # Every discovered cast in the text decoder must appear verbatim in casts.
    missing_text = discovered_text - text_entries
    assert not missing_text, f"Unaccounted text casts in modeling_muse_glimmer.py: {sorted(missing_text)}"
    missing_vision = discovered_vision - vision_entries
    assert not missing_vision, f"Unaccounted vision casts in modeling_muse_glimmer.py: {sorted(missing_vision)}"


def test_media_registry_and_packaging_discovery():
    import fidelity_media

    assert "muse_glimmer" in fidelity_media.media_families()
    assert fidelity_media.has_media_adapter("muse_glimmer")
    adapter = fidelity_media.official_media_adapter("muse_glimmer")
    assert callable(adapter.window_features)
    assert callable(adapter.validate_spans)

    # package-reference-only-fidelity invokes Family.golden_meta(None) without Torch.
    assert golden.Family.golden_meta(None)["root_arithmetic"] == glimmer.ROOT_ARITHMETIC

    spec = importlib.util.spec_from_file_location(
        "pkg_ref_only", ROOT / "scripts/bench/package-reference-only-fidelity.py"
    )
    pkg_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pkg_mod)
    assert any(root() == glimmer.ROOT_ARITHMETIC for root, _ in pkg_mod.ROOT_PRECISIONS)

    fs_spec = importlib.util.spec_from_file_location("fidelity_set_mod", ROOT / "scripts/bench/fidelity-set.py")
    fs_mod = importlib.util.module_from_spec(fs_spec)
    fs_spec.loader.exec_module(fs_mod)
    assert "muse_glimmer" in fs_mod.FAMILIES


def test_parse_muse_glimmer_response_channels_and_atem_tools():
    from fidelity_generation import parse_muse_glimmer_response

    tools = [{
        "type": "function",
        "function": {
            "name": "search_files",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "case_sensitive": {"type": "boolean"},
                },
            },
        },
    }]
    text = (
        " to=self<|message|>Plan the search.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking files.<|eom|>"
        '<|start|>assistant to=search_files<|message|><atem:function_calls>\n'
        '<atem:invoke name="search_files">\n'
        '<atem:parameter name="query">foo &amp; bar</atem:parameter>\n'
        '<atem:parameter name="limit">5</atem:parameter>\n'
        '<atem:parameter name="case_sensitive">true</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    )
    parsed = parse_muse_glimmer_response(text, tools)
    assert parsed["reasoning_content"] == "Plan the search."
    assert parsed["content"] == "Checking files."
    assert len(parsed["tool_calls"]) == 1
    call = parsed["tool_calls"][0]["function"]
    assert call["name"] == "search_files"
    assert json.loads(call["arguments"]) == {"query": "foo &amp; bar", "limit": 5, "case_sensitive": True}

    plain = " to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Final answer.<|eot|>"
    parsed_plain = parse_muse_glimmer_response(plain, None)
    assert parsed_plain == {
        "role": "assistant",
        "reasoning_content": "Think.",
        "content": "Final answer.",
        "tool_calls": [],
    }


def test_spark_golden_launcher_syntax_and_dry_run(tmp_path):
    launcher = ROOT / "python/reference/families/muse_glimmer/spark_golden.sh"
    assert launcher.is_file()
    syntax = subprocess.run(["bash", "-n", str(launcher)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    fake_snap = tmp_path / "snapshots" / glimmer.REVISION
    fake_snap.mkdir(parents=True)
    fake_windows = tmp_path / "windows.json"
    fake_windows.write_text("{}")
    fake_legacy = tmp_path / "legacy.json"
    fake_legacy.write_text("{}")

    for mode, extra in (
        ("check", []),
        ("prefix-only", ["--windows", str(fake_windows), "--out", str(tmp_path / "out-prefix")]),
        ("golden", ["--windows", str(fake_windows), "--out", str(tmp_path / "out-golden"), "--media"]),
        (
            "generate-text",
            [
                "--work-dir", str(tmp_path / "work"),
                "--legacy-reference", str(fake_legacy),
                "--version", "muse-glimmer-v1_test",
                "--out", str(tmp_path / "windows-gen.json"),
            ],
        ),
    ):
        res = subprocess.run(
            [
                "bash", str(launcher),
                "--mode", mode,
                "--snapshot", str(fake_snap),
                "--image", "cuteafd-spark-expert-dev:latest",
                "--dry-run",
                *extra,
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        cmd = res.stdout
        assert "--user" in cmd
        assert "HOME=/tmp" in cmd
        assert "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor" in cmd
        assert "USER=" in cmd
        assert "--name" in cmd
        assert "/src:ro" in cmd
        if mode == "check":
            assert "--gpus" not in cmd
            assert "--check-only" in cmd
        else:
            assert "--gpus all" in cmd
            assert "--memory 112g" in cmd


# ---- CPU Torch + Transformers synthetic & real-snapshot contracts ----


def _require_torch_transformers():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    if not hasattr(transformers, "MuseGlimmerTextConfig"):
        pytest.skip("transformers lacks MuseGlimmerTextConfig")
    return torch, transformers


def _tiny_text_config():
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

    config = MuseGlimmerTextConfig(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=5,
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    config.use_cache = False
    return config


def _randomize(torch, module):
    with torch.no_grad():
        for name, value in list(module.named_parameters()) + list(module.named_buffers()):
            if value.dtype.is_floating_point and "inv_freq" not in name:
                value.copy_(torch.randn_like(value) * (0.3 if value.ndim > 1 else 0.5))


def _write_checkpoint(tmp_path: Path, tensors: dict, *, name: str = "snapshot") -> Path:
    from safetensors.torch import save_file

    snapshot = tmp_path / name
    snapshot.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(snapshot / "shard.safetensors"))
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "shard.safetensors" for k in tensors}})
    )
    (snapshot / "config.json").write_text("{}")
    (snapshot / "tokenizer.json").write_text("{}")
    return snapshot


@contextlib.contextmanager
def _single_thread_f32(torch):
    previous, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    glimmer.configure_f32()
    try:
        yield
    finally:
        torch.set_default_dtype(previous)
        torch.set_num_threads(threads)


def test_muse_glimmer_source_pins_and_configure_f32(monkeypatch):
    torch, _ = _require_torch_transformers()
    identity = glimmer.source_identity()
    assert identity["transformers"] == glimmer.TRANSFORMERS_VERSION
    assert identity["modeling_muse_glimmer_sha256"] == glimmer.SOURCE_PINS["models/muse_glimmer/modeling_muse_glimmer.py"]

    monkeypatch.setattr(glimmer, "SOURCE_PINS", {**glimmer.SOURCE_PINS, "masking_utils.py": "0" * 64})
    with pytest.raises(ValueError, match="source differs"):
        glimmer.source_identity()

    with _single_thread_f32(torch):
        arith = glimmer.configure_f32()
        assert arith == glimmer.LOCK["determinism"]


def test_muse_glimmer_layer_major_matches_official_model_and_centered_f32_norms(tmp_path):
    torch, _ = _require_torch_transformers()
    from transformers.models.muse_glimmer import modeling_muse_glimmer as reference

    with _single_thread_f32(torch):
        config = _tiny_text_config()
        official = reference.MuseGlimmerTextModel(config).eval()
        _randomize(torch, official)
        head = (torch.randn(config.vocab_size, config.hidden_size) * 0.3).bfloat16()
        tensors = {
            glimmer.PREFIX + k: v.detach().bfloat16()
            for k, v in official.state_dict().items()
            if "rotary" not in k
        }
        tensors[glimmer.HEAD] = head
        official.load_state_dict(
            {k[len(glimmer.PREFIX):]: v.float() for k, v in tensors.items() if k.startswith(glimmer.PREFIX)},
            strict=False,
        )
        snapshot = _write_checkpoint(tmp_path, tensors)
        ids = torch.randint(1, config.vocab_size, (1, 23))

        # Prove centered RMSNorm with BF16 weight equals F32-promoted weight bit-for-bit
        # because MuseGlimmerTextCenteredRMSNorm computes (1.0 + self.weight.float()) in F32.
        probe_x = torch.randn(1, 11, config.hidden_size, dtype=torch.float32)
        bf16_norm = reference.MuseGlimmerTextCenteredRMSNorm(config.hidden_size, eps=config.post_norm_eps)
        f32_norm = reference.MuseGlimmerTextCenteredRMSNorm(config.hidden_size, eps=config.post_norm_eps)
        w_bf16 = tensors[glimmer.PREFIX + "layers.0.post_attention_layernorm.weight"]
        bf16_norm._parameters["weight"] = torch.nn.Parameter(w_bf16.clone(), requires_grad=False)
        f32_norm._parameters["weight"] = torch.nn.Parameter(w_bf16.float(), requires_grad=False)
        assert torch.equal(bf16_norm(probe_x), f32_norm(probe_x))

        with torch.inference_mode():
            expected = glimmer.logits(official(input_ids=ids).last_hidden_state, head.float(), config)
            checkpoint = glimmer.Checkpoint(snapshot)
            assert glimmer.check_all(checkpoint, config) == 3 + config.num_hidden_layers * 12
            outer = glimmer.load_outer(checkpoint, config, device="cpu", dtype=torch.float32)
            hidden = outer["embed"](ids)
            for index in range(config.num_hidden_layers):
                layer = glimmer.load_layer(checkpoint, config, index, device="cpu", dtype=torch.float32)
                for norm_name in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                    "post_feedforward_layernorm.weight",
                ):
                    assert layer.get_parameter(norm_name).dtype == torch.float32
                hidden = glimmer.layer_forward(layer, config, index, hidden, outer["rotary"])
            actual = glimmer.logits(outer["norm"](hidden), outer["head"], config)
        assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_muse_glimmer_fixed_geometry_prefix_is_bit_exact_and_masks_match():
    torch, _ = _require_torch_transformers()
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.muse_glimmer import modeling_muse_glimmer as reference

    with _single_thread_f32(torch):
        config = _tiny_text_config()
        rotary = reference.MuseGlimmerTextRotaryEmbedding(config)
        hidden = torch.randn(1, 300, config.hidden_size)

        # Verify eager masks match transformers masking_utils bit-for-bit.
        pos = torch.arange(16)[None]
        kw = dict(config=config, inputs_embeds=hidden[:, :16], attention_mask=None, past_key_values=None, position_ids=pos)
        assert torch.equal(create_causal_mask(**kw), glimmer.layer_mask(config, 3, 16, device=hidden.device, dtype=hidden.dtype))
        assert torch.equal(
            create_sliding_window_causal_mask(**kw),
            glimmer.layer_mask(config, 0, 16, device=hidden.device, dtype=hidden.dtype),
        )

        # Test both sliding RoPE (index 0) and full NoPE (index 3) layers.
        for layer_idx in (0, 3):
            layer = reference.MuseGlimmerTextDecoderLayer(config, layer_idx).eval()
            _randomize(torch, layer)
            with torch.inference_mode(), glimmer.geometry(reference):
                long_out = glimmer.layer_forward(layer, config, layer_idx, hidden, rotary)
                short_out = glimmer.layer_forward(layer, config, layer_idx, hidden[:, :170], rotary)
            with torch.inference_mode():
                plain_out = glimmer.layer_forward(layer, config, layer_idx, hidden, rotary)
            assert torch.equal(long_out[:, :170], short_out)
            assert torch.allclose(long_out, plain_out, atol=1e-5, rtol=1e-5)


def _synthetic_panel(torch, tmp_path: Path, snapshot: Path, vocab: int, lengths: list[int], *, with_media: bool = False, hidden: int = 64):
    from fidelity_windows import SET_SCHEMA, bucket, set_hash

    gen = torch.Generator().manual_seed(7)
    windows = []
    for i, length in enumerate(lengths):
        tokens = torch.randint(10, vocab, (length,), generator=gen).tolist()
        start = length - 64
        windows.append({
            "id": f"w{i}",
            "block": "E",
            "bucket": bucket(start),
            "tokens": tokens,
            "roles": ["ctx"] * (start + 10) + ["gen"] * (length - start - 10),
            "score_from": start,
        })
    manifest = {
        "schema": SET_SCHEMA,
        "family": "muse_glimmer",
        "model": "fixture",
        "checkpoint": "fixture",
        "version": "test",
        "quick_windows": ["w0"],
        "windows": windows,
        "tokenizer_sha256": hashlib.sha256((snapshot / "tokenizer.json").read_bytes()).hexdigest(),
    }
    adapter, features = None, None
    if with_media:
        features = {"ab" * 32: torch.randn(4, hidden).bfloat16()}
        for window in manifest["windows"]:
            window["tokens"][1:7] = [3, 5, 5, 5, 5, 4]
            window["media"] = [{
                "kind": "image",
                "start": 2,
                "len": 4,
                "grid": [1, 4, 4],
                "key": "ab" * 32,
                "fixture": {"path": "image.png", "sha256": "cd" * 32},
            }]
        manifest["image_processor"] = {"merge": 2, "row_markers": 0}
        adapter = types.SimpleNamespace(
            validate_spans=lambda m, s: None,
            provenance=lambda a, m: {"synthetic_test_adapter": True},
            window_features=lambda a, m: (features, {"fixture": True}),
        )
    manifest["set_sha256"] = set_hash(manifest)
    path = tmp_path / "windows.json"
    path.write_text(json.dumps(manifest))
    return path, adapter, features


def _build_synthetic_family(torch, monkeypatch, tmp_path: Path):
    from transformers.models.muse_glimmer import modeling_muse_glimmer as reference

    config = _tiny_text_config()
    official = reference.MuseGlimmerTextModel(config).eval()
    _randomize(torch, official)
    tensors = {
        glimmer.PREFIX + k: v.detach().bfloat16()
        for k, v in official.state_dict().items()
        if "rotary" not in k
    }
    tensors[glimmer.HEAD] = (torch.randn(config.vocab_size, config.hidden_size) * 0.3).bfloat16()
    snapshot = _write_checkpoint(tmp_path, tensors)
    monkeypatch.setattr(glimmer, "load_official", lambda s, **kw: (reference, config))
    monkeypatch.setattr(glimmer, "source_identity", lambda: {"fixture": True})

    family = golden.Family.__new__(golden.Family)
    family.trace_common_hidden = ()
    family.reference, family.config = reference, config
    family.checkpoint = glimmer.Checkpoint(snapshot)
    family.layers = config.num_hidden_layers
    family.dtype = torch.float32
    family.outer = None
    family.rotary = reference.MuseGlimmerTextRotaryEmbedding(config)
    return family, snapshot, config


@pytest.mark.parametrize("geometry", ["tiled", "official-full"])
@pytest.mark.parametrize("with_media", [False, True])
def test_muse_glimmer_golden_end_to_end_cpu_qualify_and_resume(tmp_path, monkeypatch, geometry, with_media):
    torch, _ = _require_torch_transformers()
    import numpy as np
    import layer_major

    with _single_thread_f32(torch):
        monkeypatch.setattr(layer_major, "DEVICE", "cpu")
        monkeypatch.setattr(layer_major.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=2**41))

        family, snapshot, config = _build_synthetic_family(torch, monkeypatch, tmp_path)
        assert family.name == "muse_glimmer"
        assert family.carry_spec(0) == ()
        assert family.layer_tensors(0) == family.tensors(0)
        assert len(family.layer_tensors(0)) == 12
        assert family.layer_bytes(0) > 0 and family.work_bytes(64) > 0 and family.state_bytes(64) == 64 * 64 * 4

        panel, adapter, features = _synthetic_panel(
            torch, tmp_path, snapshot, config.vocab_size, [700, 300], with_media=with_media, hidden=config.hidden_size
        )

        def make_args(out_dir: Path, *, pilot_layers=None):
            return types.SimpleNamespace(
                snapshot=snapshot,
                windows=panel,
                out=out_dir,
                layers=None,
                pilot_layers=pilot_layers,
                prefix_only=False,
                wait_shards=0,
                geometry=geometry,
                official_state=None,
                media=with_media,
                official_tokens=16 if with_media else 512,
            )

        out = tmp_path / "golden"
        layer_major.run(make_args(out), family, media_adapter=adapter)
        meta = json.loads((out / "meta.json").read_text())
        if geometry == "tiled":
            assert meta["prefix_qualification"]["passed"]
            assert meta["official_forward"]["passed"]
            assert (out / "qualified-gate.json").is_file()
        else:
            from fidelity_windows import validate_reference

            assert validate_reference(meta, json.loads(panel.read_text())) == config.vocab_size
            assert not {"prefix_qualification", "fixed_rows", "official_forward"}.intersection(meta)
        assert meta["scored_tokens"] == 128
        assert len(meta["seconds_per_layer"]) == config.num_hidden_layers

        # Compare w1 scored logits against independent untiled official forward.
        window = json.loads(panel.read_text())["windows"][1]
        with torch.inference_mode():
            cp = glimmer.Checkpoint(snapshot)
            outer = glimmer.load_outer(cp, config, device="cpu", dtype=torch.float32)
            hidden = outer["embed"](torch.tensor([window["tokens"]]))
            if with_media:
                hidden[0, 2:6] = features["ab" * 32].float()
            for index in range(config.num_hidden_layers):
                layer = glimmer.load_layer(cp, config, index, device="cpu", dtype=torch.float32)
                hidden = glimmer.layer_forward(layer, config, index, hidden, outer["rotary"])
            head_in = hidden[0] if geometry == "official-full" else hidden[0, window["score_from"] - 1 : -1]
            expected = glimmer.logits(outer["norm"](head_in), outer["head"], config).numpy()
            if geometry == "official-full":
                expected = expected[window["score_from"] - 1 : -1]
        actual = np.fromfile(out / "windows" / "w1" / "logits.bin", dtype="<f4").reshape(expected.shape)
        assert np.allclose(actual, expected, atol=1e-5, rtol=1e-5)

        # Resume after completion reproduces byte-identical logits.
        first_w0 = (out / "windows" / "w0" / "logits.bin").read_bytes()
        first_w1 = (out / "windows" / "w1" / "logits.bin").read_bytes()
        family.outer = None
        layer_major.run(make_args(out), family, media_adapter=adapter)
        assert (out / "windows" / "w0" / "logits.bin").read_bytes() == first_w0
        assert (out / "windows" / "w1" / "logits.bin").read_bytes() == first_w1

        # Mid-run atomic latest.json resume (stop after layer 1, then complete layers 2-3).
        if geometry == "tiled" and not with_media:
            resumed_out = tmp_path / "golden-resumed"
            family.outer = None
            layer_major.run(make_args(resumed_out, pilot_layers=2), family, media_adapter=adapter)
            state_dir = tmp_path / "golden-resumed-layer-state"
            latest = json.loads((state_dir / "latest.json").read_text())
            assert latest["layer"] == 1
            assert (state_dir / "layer002").is_dir()
            family.outer = None
            layer_major.run(make_args(resumed_out), family, media_adapter=adapter)
            assert json.loads((state_dir / "latest.json").read_text())["layer"] == config.num_hidden_layers - 1
            assert (resumed_out / "windows" / "w0" / "logits.bin").read_bytes() == first_w0
            assert (resumed_out / "windows" / "w1" / "logits.bin").read_bytes() == first_w1


def test_muse_glimmer_observe_fails_closed_on_bf16_and_trace_cleans_hooks(tmp_path, monkeypatch):
    torch, _ = _require_torch_transformers()
    import layer_major

    monkeypatch.setattr(layer_major, "DEVICE", "cpu")
    family, _, _ = _build_synthetic_family(torch, monkeypatch, tmp_path)

    class BadModule(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.bfloat16)

    bad = BadModule()
    with pytest.raises(ValueError, match="non-F32 floating output"):
        with family.observe(bad, 0):
            bad(torch.ones(1, 4, dtype=torch.float32))
    assert not bad._forward_hooks

    # Activation trace removes hooks even on failure.
    layer = family.load_layer(0)
    monkeypatch.setenv("CUTEAFD_ACTIVATION_TRACE_POSITION", "0")
    monkeypatch.setenv("CUTEAFD_ACTIVATION_TRACE_DIR", str(tmp_path / "trace"))
    monkeypatch.delenv("CUTEAFD_TRACE_LAYER", raising=False)
    with pytest.raises(RuntimeError, match="injected"), golden.activation_trace(layer, 0, torch.zeros(1, 1, 64)):
        raise RuntimeError("injected")
    assert all(not child._forward_hooks for child in layer.modules())


def test_muse_glimmer_media_nonsquare_vision_and_lanczos_fail_closed(tmp_path, monkeypatch):
    torch, _ = _require_torch_transformers()
    pytest.importorskip("torchvision")
    from PIL import Image
    from safetensors.torch import save_file
    import muse_glimmer_media as media
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
        MuseGlimmerVisionConfig,
    )
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerModel,
        MuseGlimmerRMSNorm,
        MuseGlimmerVisionAdapter,
        MuseGlimmerVisionModel,
    )
    from transformers.video_utils import VideoMetadata

    # Verify fail-closed guard on pre-release torchvision (< 0.27 final triggers BICUBIC fallback).
    import torchvision
    from packaging.version import Version
    if Version(torchvision.__version__.split("+")[0]) < Version("0.27"):
        with pytest.raises(ValueError, match="refusing silent BICUBIC fallback"):
            media._require_cpu_lanczos()

    # Build tiny synthetic Muse-Glimmer vision checkpoint on CPU.
    with _single_thread_f32(torch):
        vcfg = MuseGlimmerVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=14,
            patch_temporal=2,
            merge_size=2,
            pos_emb_height=4,
            pos_emb_width=4,
            max_position_embeddings=16,
            rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
            layer_types=["window_attention", "full_attention"],
        )
        tcfg = MuseGlimmerTextConfig(
            vocab_size=100,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=12,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        raw_cfg = {
            "model_type": "muse_glimmer",
            "image_token_id": 92,
            "video_token_id": 91,
            "out_hidden_size": 128,
            "projector_hidden_size": 40,
            "projector_hidden_act": "gelu",
            "text_config": tcfg.to_dict(),
            "vision_config": {
                **vcfg.to_dict(),
                "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
                "video_compression_ratio": 4,
            },
        }
        cfg = MuseGlimmerConfig(**raw_cfg)
        cfg.vision_config._attn_implementation = "eager"

        tower = MuseGlimmerVisionModel(cfg.vision_config).eval()
        adapter = MuseGlimmerVisionAdapter(cfg).eval()
        proj = torch.nn.Linear(cfg.projector_hidden_size, cfg.text_config.hidden_size, bias=False).eval()
        _randomize(torch, tower)
        _randomize(torch, adapter)
        _randomize(torch, proj)

        tensors = {}
        for mod, prefix in (
            (tower, "model.vision_tower."),
            (adapter, "model.vision_adapter."),
            (proj, "model.vision_projection."),
        ):
            for k, v in mod.state_dict().items():
                tensors[prefix + k] = v.detach().bfloat16()

        snap = tmp_path / "vision_snap"
        snap.mkdir()
        save_file(tensors, str(snap / "shard.safetensors"))
        (snap / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "shard.safetensors" for k in tensors}})
        )
        (snap / "config.json").write_text(json.dumps(raw_cfg))
        (snap / "processor_config.json").write_text(json.dumps({
            "image_processor": {
                "image_processor_type": "MuseGlimmerImageProcessor",
                "do_convert_rgb": True,
                "do_normalize": True,
                "do_rescale": True,
                "do_resize": True,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "max_image_tokens": 4096,
                "merge_size": 2,
                "patch_size": 14,
                "resample": 1,
                "rescale_factor": 1.0 / 255.0,
                "temporal_patch_size": 2,
            },
            "video_processor": {
                "video_processor_type": "MuseGlimmerVideoProcessor",
                "do_convert_rgb": True,
                "do_normalize": True,
                "do_rescale": True,
                "do_resize": True,
                "do_sample_frames": False,
                "fps": 2.0,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "max_video_frame_tokens": 256,
                "merge_size": 2,
                "num_frames": 600,
                "patch_size": 14,
                "resample": 1,
                "rescale_factor": 1.0 / 255.0,
                "return_metadata": True,
                "temporal_patch_size": 2,
                "video_compression_ratio": 4,
            },
        }))

        assert media.video_contract(snap)["video_compression_ratio"] == 4
        modules, loaded_cfg = media.load_modules(snap, torch.float32, device="cpu")
        assert loaded_cfg.vision_config.rope_parameters["rope_type"] == "axial"

        # Exercise two distinct NON-SQUARE images (portrait 56x84 and wide landscape 112x56).
        for fname, size, expected_grid, expected_len in (
            ("portrait.png", (56, 84), [1, 6, 4], 6),
            ("landscape.png", (112, 56), [1, 4, 8], 8),
        ):
            buf = io.BytesIO()
            Image.new("RGB", size, (40, 140, 210)).save(buf, format="PNG")
            raw_bytes = buf.getvalue()
            (tmp_path / fname).write_bytes(raw_bytes)
            span = {
                "kind": "image",
                "start": 2,
                "len": expected_len,
                "grid": expected_grid,
                "key": hashlib.sha256(raw_bytes).hexdigest(),
                "fixture": {"path": fname, "sha256": hashlib.sha256(raw_bytes).hexdigest()},
            }
            with torch.inference_mode():
                feats = media.encode_span(modules, loaded_cfg, snap, tmp_path, span, torch.float32, device="cpu")
            assert tuple(feats.shape) == (expected_len, tcfg.hidden_size)
            assert torch.isfinite(feats).all()

            # Cross-check directly against official MuseGlimmerModel.get_image_features with exact BF16->F32 weights.
            norm = MuseGlimmerRMSNorm(eps=tcfg.rms_norm_eps, with_scale=False)
            from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
            proc_cfg = json.loads((snap / "processor_config.json").read_bytes())["image_processor"]
            proc = MuseGlimmerImageProcessor(**{k: v for k, v in proc_cfg.items() if k != "image_processor_type"})
            prepared = proc(images=Image.open(io.BytesIO(raw_bytes)), return_tensors="pt", device="cpu")
            owner = types.SimpleNamespace(
                config=loaded_cfg,
                vision_tower=modules[0],
                vision_adapter=modules[1],
                vision_projection=modules[2],
                perception_emb_norm=norm,
            )
            with torch.inference_mode():
                direct = torch.cat(
                    MuseGlimmerModel.get_image_features(
                        owner,
                        pixel_values=prepared["pixel_values"].float(),
                        image_grid_thw=prepared["image_grid_thw"],
                        return_dict=True,
                    ).pooler_output
                )
            assert torch.equal(feats, direct)

        # Exercise official video preprocessing + get_video_features on a 4-frame non-square clip.
        frames = torch.randint(0, 255, (4, 3, 56, 84), dtype=torch.uint8)
        vmeta = VideoMetadata(total_num_frames=4, fps=2.0, width=84, height=56)
        with torch.inference_mode():
            vfeats, vgrids = media.encode_video(modules, loaded_cfg, snap, [frames], [vmeta], torch.float32, device="cpu")
        assert vgrids == [[2, 4, 6]]
        assert len(vfeats) == 1 and tuple(vfeats[0].shape) == (12, tcfg.hidden_size)
        assert torch.isfinite(vfeats[0]).all()


def test_real_muse_glimmer_snapshot_headers_lock_and_preflight():
    if not DEFAULT_REAL_SNAPSHOT.is_dir():
        pytest.skip(f"real Muse-Glimmer snapshot absent: {DEFAULT_REAL_SNAPSHOT}")
    torch, _ = _require_torch_transformers()
    import fidelity_media
    import muse_glimmer_media as media

    receipt = golden.preflight(DEFAULT_REAL_SNAPSHOT, full_weights=False)
    assert receipt["mode"] == "cpu-preflight"
    assert receipt["family"] == "muse_glimmer"
    assert receipt["text_tensors"] == 627
    assert receipt["pilot_tokens"] == len(glimmer.LOCK["pilot_input_ids"])
    assert receipt["snapshot_identity"]["shards"] == 12
    assert receipt["snapshot_identity"]["tensor_count"] == 1436
    assert receipt["snapshot_identity"]["tensor_dtypes"] == {"BF16": 1436}

    assert fidelity_media.processor_contract(DEFAULT_REAL_SNAPSHOT) == {"merge": 2, "row_markers": 0}
    assert media.video_contract(DEFAULT_REAL_SNAPSHOT)["max_video_frame_tokens"] == 256

    # Verify layer_bytes and validate_spans on real tokenizer/config without loading weights.
    import layer_major

    prev = layer_major.DEVICE
    layer_major.DEVICE = "cpu"
    try:
        family = golden.Family(DEFAULT_REAL_SNAPSHOT, full_weights=False)
        assert family.layers == 52
        assert len(family.layer_tensors(0)) == 12
        # 12 BF16 tensors/layer promoted to F32:
        # 4 norms (6656) + q/gate/o (3*4096*6656) + k/v (2*256*6656) + mlp gate/up/down (3*19968*6656)
        expected_elems = 4 * 6656 + 3 * 4096 * 6656 + 2 * 256 * 6656 + 3 * 19968 * 6656
        assert family.layer_bytes(0) == expected_elems * 4
        assert family.state_bytes(2048) == 2048 * 6656 * 4

        # Validate span marker check against real tokenizer (<|image_start|=200080, <|patch|=200092, <|image_end|=200081).
        valid_manifest = {
            "windows": [{
                "id": "img0",
                "tokens": [200000, 200080, 200092, 200092, 200092, 200092, 200081, 10, 11, 12],
                "roles": ["ctx"] * 8 + ["gen", "gen"],
                "score_from": 8,
                "media": [{
                    "kind": "image",
                    "start": 2,
                    "len": 4,
                    "grid": [1, 4, 4],
                    "key": "a" * 64,
                    "fixture": {"path": "img.png", "sha256": "b" * 64},
                }],
            }]
        }
        media.validate_spans(valid_manifest, DEFAULT_REAL_SNAPSHOT)

        # Audio span must fail closed (Muse-Glimmer has no audio tower).
        bad_audio = {
            "windows": [{
                "id": "aud0",
                "tokens": [200000, 10, 11, 12],
                "roles": ["ctx", "ctx", "gen", "gen"],
                "score_from": 2,
                "media": [{
                    "kind": "audio",
                    "start": 1,
                    "len": 1,
                    "samples": 1920,
                    "pcm_sha256": "c" * 64,
                    "key": "a" * 64,
                    "fixture": {"path": "a.wav", "sha256": "b" * 64},
                }],
            }]
        }
        with pytest.raises(ValueError):
            media.validate_spans(bad_audio, DEFAULT_REAL_SNAPSHOT)
    finally:
        layer_major.DEVICE = prev
