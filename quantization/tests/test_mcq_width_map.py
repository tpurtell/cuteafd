"""FITQ 2.0 width-map (``qf-widthmap/1``), ``int8row`` embedding, mixed dense/expert/MTP widths,
and weight-only vision-tower quantization tests (CPU offline).
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
from pathlib import Path
import struct
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import (  # noqa: E402
    calibrate,
    cli,
    encode,
    fitq2,
    fitq2_card,
    fitq2_verify,
    fork,
    journal as journaling,
    naming,
    probe,
    profiles,
    source as sourcing,
    width_map,
)
from mcq.adapters import glm5_flash  # noqa: E402
import mcq_glm5_flash_tiny as tiny  # noqa: E402
import test_mcq_fitq2_run as fitq2_run  # noqa: E402


# 128-aligned vision config so all 2D vision .weight linears are eligible for FITQ 2.0 quantization,
# while 1D norms/biases and 4D/5D conv weights stay exact.
VISION_128 = dict(
    tiny.VISION,
    hidden_size=128,
    intermediate_size=256,
    num_heads=2,
    out_hidden_size=128,
    projection_intermediate_size=256,
)

WIDTH_MAP_RECIPE = """adapter = "glm5_flash"
source = "{snapshot}"
codebooks = ["fitq2"]
core_widths = []
panel_revision = "{panel}"
output = "{output}"
width_map = "{width_map}"
{extra}
[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "gb10"
min_expert_rows = 64
"""


@pytest.fixture(scope="module")
def snapshot_v128(tmp_path_factory):
    """Tiny GLM-5.3-Flash snapshot with 128-aligned vocab and 128-aligned vision linear layers."""
    tiny.cpu_kda()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tiny, "VOCAB", 128)
        patch.setattr(tiny, "VISION", VISION_128)
        return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source_v128")), seed=19)


@pytest.fixture(scope="module")
def adapter_v128(snapshot_v128):
    return glm5_flash.Adapter(sourcing.SnapshotSource(snapshot_v128), [], core_widths=(6,), expert_bits=4)


def _write_json(path: Path, doc: dict) -> Path:
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return path


def _mixed_map_doc(*, embedding="int8row", vision="fq6", mtp="fq4p5", head="plain8",
                   target_bpw=3.85, include_target_bpw=True):
    """Realistic multi-code qf-widthmap/1 covering heterogeneous layers, experts, dense, head, MTP, vision, embedding."""
    pfx = "model.language_model.layers."
    groups = {
        # Layer 0 (dense KDA): mix fq5, fq6, plain8, and exact passthrough.
        f"{pfx}0.self_attn.q_proj": "fq6",
        f"{pfx}0.self_attn.k_proj": "fq5",
        f"{pfx}0.self_attn.v_proj": "plain8",
        f"{pfx}0.self_attn.o_proj": "exact",
        f"{pfx}0.mlp.gate_proj": "5",
        f"{pfx}0.mlp.up_proj": "5",
        f"{pfx}0.mlp.down_proj": "6",
        # Layer 1 (dense KDA): mix fq4p5 and plain8 (other modules fall back to role_codes).
        f"{pfx}1.self_attn.q_proj": "fq4p5",
        f"{pfx}1.mlp.down_proj": "8",
        # Layer 3 (routed MLA): 2 distinct expert codes (fq3p5, fq4p5) + mixed dense.
        f"{pfx}3.self_attn.q_a_proj": "plain8",
        f"{pfx}3.self_attn.q_b_proj": "fq5",
        f"{pfx}3.self_attn.o_proj": "fq6",
        f"{pfx}3.mlp.experts": "fq3p5",
        f"{pfx}3.mlp.experts.0.gate_up": "fq4p5",
        f"{pfx}3.mlp.experts.0.down": "fq4p5",
        f"{pfx}3.mlp.experts.5.down": "4.5",
        # Layer 4 (routed KDA): 3 distinct expert codes (fq3, fq4, fq5) — heterogeneous from layer 3.
        f"{pfx}4.mlp.experts.gate_up": "fq3",
        f"{pfx}4.mlp.experts.down": "fq4",
        f"{pfx}4.mlp.experts.2.gate_proj": "fq5",
        f"{pfx}4.mlp.experts.2.up_proj": "fq5",
        f"{pfx}4.mlp.experts.7.down_proj": "fq5",
        # MTP layer 5: explicit override on q_a_proj + experts; other 6 MTP core modules come from top-level ``mtp``.
        f"{pfx}5.self_attn.q_a_proj": "fq6",
        f"{pfx}5.mlp.experts.gate_up": "fq4",
        f"{pfx}5.mlp.experts.down": "fq4p5",
        # Vision specific override on one vision linear (when vision != exact).
        **({"model.visual.blocks.0.attn.proj": "fq5"} if vision != "exact" else {}),
    }
    doc = {
        "format": "qf-widthmap/1",
        "groups": groups,
        "embedding": embedding,
        "vision": vision,
        "head": head,
        "mtp": mtp,
        "role_codes": {
            "attn": "fq6",
            "linear_attn": "fq5p5",
            "mlp": "fq6",
            "shared": "fq6",
        },
    }
    if include_target_bpw and target_bpw is not None:
        doc["target_bpw"] = target_bpw
    return doc


def _explicit_complete_doc(adapter, *, core_code="fq6", expert_code="fq4",
                           embedding="exact", vision="exact", head="fq6", mtp="fq5"):
    """Build a 100% explicit width map with NO role_codes and NO default, covering every module of ``adapter``."""
    drafter_units = {u for u in adapter.units() if any(m.drafter for m in adapter.modules(u))}
    groups = {}
    for unit in adapter.units():
        for mod in adapter.modules(unit):
            if mod.expert:
                groups[mod.name] = expert_code
            elif unit == "head" or unit in drafter_units:
                continue  # covered by top-level head / mtp
            else:
                groups[mod.name] = core_code
    return {
        "format": "qf-widthmap/1",
        "groups": groups,
        "embedding": embedding,
        "vision": vision,
        "head": head,
        "mtp": mtp,
    }


def _analytical_hessians(snapshot: Path, prompts: list[torch.Tensor], work_dir: Path, *,
                         min_expert_rows: int | None = None,
                         prior_samples: int = calibrate.PRIOR_SAMPLES):
    """Independently compute analytical X^T X Hessians for every core, head, MTP, and routed expert module
    directly in PyTorch FP64 over the adapter's source forward (with ``hessian=None``) — completely
    independent of ``CausalPass``, ``encode.capture_stage``, and ``calibrate.combine_expert_hessians``."""
    source = sourcing.SnapshotSource(snapshot)
    adapter = glm5_flash.Adapter(source, prompts, core_widths=(6,), expert_bits=4)
    device = torch.device("cpu")
    core_h: dict[str, tuple[torch.Tensor, int]] = {}
    expert_h: dict[str, tuple[torch.Tensor, int, int]] = {}
    edge_records: list[dict[str, torch.Tensor]] = []

    def _blend_fp64(h_nat_64, n, w_nat, h_prior_64, prior_count, alpha):
        """Independent FP64 smooth Bayesian shrinkage matching the shipped global-prior contract."""
        prior_weight = min(alpha, prior_count)
        identity = max(0, alpha - prior_count)
        prior_scale = float(prior_weight) / prior_count
        eff_n = n if (n > 0 and w_nat > 0.0) else 0
        if eff_n == 0:
            h_64 = prior_scale * h_prior_64
            identity_scale = 1.0
        else:
            scale = (w_nat / n) * prior_scale
            prior_diag_mean = float(h_prior_64.diagonal().mean().item()) / prior_count
            diag_mean = float((h_nat_64.diagonal() + scale * h_prior_64.diagonal()).mean().item()) / (n + prior_weight)
            if diag_mean < 1e-20 and prior_diag_mean >= 1e-20:
                scaled_nat = (float(n) / w_nat) * h_nat_64
                if bool(torch.isfinite(scaled_nat).all()):
                    h_64 = scaled_nat + prior_scale * h_prior_64
                else:
                    eff_n = 0
                    h_64 = prior_scale * h_prior_64
                identity_scale = 1.0
            else:
                h_64 = h_nat_64 + scale * h_prior_64
                identity_scale = w_nat / n
        if identity:
            h_64 = h_64.clone()
            h_64.diagonal().add_(float(identity) * identity_scale)
        return h_64.to(torch.float32), eff_n + prior_weight + identity, identity

    class _MemScratch:
        def __init__(self):
            self._rows = []

        def append(self, rec):
            self._rows.append({k: v.detach().cpu().clone() for k, v in rec.items()})

        def complete(self):
            pass

        def records(self, *keys, device=None):
            for idx, rec in enumerate(self._rows):
                if keys:
                    yield idx, {k: rec[k] for k in keys if k in rec}
                else:
                    yield idx, dict(rec)

    for unit in adapter.units():
        scratches = {}
        context = calibrate.UnitContext(
            unit,
            device,
            lambda *keys, start=0, _recs=edge_records: (
                (i, {k: r[k] for k in keys} if keys else dict(r))
                for i, r in enumerate(_recs[start:], start)
            ),
            lambda name, _s=scratches: _s.setdefault(name, _MemScratch()),
            hessian=None,
        )
        reads = adapter.read_plan(unit)
        with source.open(reads, work_dir / f"_ref_prefetch_{unit}") as prefetcher:
            core_lease = prefetcher.take(reads[0].id)
            module = adapter.build(unit, core_lease.tensors, context)
            core_lease.release()
            for read in reads[1:]:
                if read.native:
                    lease = prefetcher.take(read.id)
                    adapter.gather(module, lease.tensors, context)
                    lease.release()

            for cap in adapter.stages(module, context):
                rows_list = [r.detach().reshape(-1, r.shape[-1]).double() for r in cap.rows()]
                x_all = torch.cat(rows_list, dim=0)
                h_ref = (x_all.T @ x_all).to(torch.float32)
                n_rows = int(x_all.shape[0])
                for mod_name in cap.modules:
                    core_h[mod_name] = (h_ref, n_rows)

            spec = adapter.expert_groups(unit)
            combined = bank = None
            if spec is not None:
                alpha0 = min_expert_rows if min_expert_rows is not None else 2 * spec.width
                bank = calibrate.ExpertBank(
                    adapter.routes(module, context),
                    tokens=adapter.tokens(unit),
                    width=spec.width,
                    experts=spec.count,
                    top_k=spec.top_k,
                    device=device,
                    input_dtype=spec.input_dtype,
                    prior_weight=alpha0,
                )
                emath = adapter.expert_math(module, context)
                limit = emath.limit
                reducer = bank.reducer()

                # Layer-level exact global stage-0 prior H_all = X_all^T X_all and
                # deterministic midpoint-strided stage-1 A_down sample indices.
                x_all_bank = bank.inputs.float().double()
                n_total = int(x_all_bank.shape[0])
                h0_prior_64 = x_all_bank.T @ x_all_bank
                s1 = min(n_total, prior_samples)
                if s1 == n_total:
                    prior_idx = torch.arange(n_total, dtype=torch.int64, device=device)
                else:
                    j = torch.arange(s1, dtype=torch.int64, device=device)
                    q, r = divmod(n_total, 2 * s1)
                    prior_idx = (2 * j + 1) * q + torch.div((2 * j + 1) * r, 2 * s1, rounding_mode="floor")
                x_prior_s1 = bank.inputs[prior_idx]

                group_reads = [r for r in reads[1:] if not r.native]
                for g_idx, g_read in enumerate(group_reads):
                    lease = prefetcher.take(g_read.id)
                    experts_here = list(range(g_idx * spec.group_size,
                                              min((g_idx + 1) * spec.group_size, spec.count)))
                    weights_here = {
                        e: {p: w.detach().cpu().clone() for p, w in emath.weights(lease.tensors, e).items()}
                        for e in experts_here
                    }
                    lease.release()
                    for e in experts_here:
                        nat_rows, nat_gamma = bank.natural(e)
                        n = len(nat_rows)
                        w_gate = weights_here[e]["gate_proj"]
                        w_up = weights_here[e]["up_proj"]
                        w_down = weights_here[e]["down_proj"]

                        # Stage 0 (gate_proj, up_proj): linear g-weighted natural H_nat + smooth global prior H_all.
                        x_nat = bank.inputs[nat_rows]
                        if n:
                            x0_64 = x_nat.float().double()
                            h0_nat_64 = (x0_64.T * nat_gamma.double()) @ x0_64
                            w_nat = float(nat_gamma.sum(dtype=torch.float64).item())
                        else:
                            h0_nat_64 = None
                            w_nat = 0.0
                        h0, count0, id0 = _blend_fp64(h0_nat_64, n, w_nat, h0_prior_64, n_total, alpha0)
                        for part in ("gate_proj", "up_proj"):
                            expert_h[emath.name(e, part)] = (h0, count0, id0)

                        # Stage 1 (down_proj): linear g-weighted natural SwiGLU H_nat + smooth strided global prior A_down.
                        def _swiglu(x, _wg=w_gate, _wu=w_up, _lim=limit):
                            xb = x.to(torch.bfloat16)
                            gate = (xb @ _wg.T).clamp(max=_lim)
                            up = (xb @ _wu.T).clamp(min=-_lim, max=_lim)
                            return torch.nn.functional.silu(gate) * up

                        width1 = int(w_down.shape[1])
                        alpha1 = min_expert_rows if min_expert_rows is not None else 2 * width1
                        if n:
                            act_nat = _swiglu(x_nat)
                            a1_64 = act_nat.float().double()
                            h1_nat_64 = (a1_64.T * nat_gamma.double()) @ a1_64
                            reducer.add(e, [(act_nat @ w_down.T).to(torch.bfloat16)])
                        else:
                            h1_nat_64 = None
                            reducer.add(e, ())
                        act_prior = _swiglu(x_prior_s1).float().double()
                        h1_prior_64 = act_prior.T @ act_prior
                        h1, count1, id1 = _blend_fp64(h1_nat_64, n, w_nat, h1_prior_64, s1, alpha1)
                        expert_h[emath.name(e, "down_proj")] = (h1, count1, id1)
                combined = reducer.finish()
            edge_records = [{k: v.detach().cpu().clone() for k, v in rec.items()}
                            for rec in adapter.finish(module, context, combined, bank)]
    return core_h, expert_h


# ---------------------------------------------------------------------------------------------- unit tests: width_map


def test_width_spec_parsing_and_refusals():
    for raw, want in (
        ("exact", "exact"),
        ("8", "plain8"),
        ("plain8", "plain8"),
        ("0.5", "fq0p5"),
        ("0.75", "fq0p75"),
        ("1", "fq1"),
        ("1.25", "fq1p25"),
        ("1.5", "fq1p5"),
        ("1.75", "fq1p75"),
        ("2", "fq2"),
        ("2.5", "fq2p5"),
        ("3", "fq3"),
        ("3.5", "fq3p5"),
        ("4", "fq4"),
        ("4.5", "fq4p5"),
        ("5", "fq5"),
        ("5.5", "fq5p5"),
        ("6", "fq6"),
        ("fq4", "fq4"),
    ):
        assert width_map.parse_width_spec(raw) == want

    # :EFFORT suffixes fail closed loudly with pinned FITQ_BEAM=1024 disclosure.
    for effort_spec in ("fq6:banana", "fq6:2x", "fq3p5:2x", "4:keep512", "6:fast", "exact:1x",
                        "8:1x", "plain8:1x", "fq4:", "fq4:a:b", "fq4:1 x"):
        with pytest.raises(ValueError, match="FITQ_BEAM=1024"):
            width_map.parse_width_spec(effort_spec)

    for bad in ("", "7", "3.25", "t4", "fq7", 4, None):
        with pytest.raises(ValueError):
            width_map.parse_width_spec(bad)

    assert width_map.parse_embedding_mode("int8row") == "int8row"
    assert width_map.parse_embedding_mode("int8") == "int8row"
    assert width_map.parse_embedding_mode("exact") == "exact"
    for bad in ("int6row", "packedrow", "fq4", ""):
        with pytest.raises(ValueError):
            width_map.parse_embedding_mode(bad)

    assert width_map.parse_vision_mode("int8") == "plain8"
    assert width_map.parse_vision_mode("fq6") == "fq6"
    with pytest.raises(ValueError, match="FITQ_BEAM=1024"):
        width_map.parse_vision_mode("fq6:1x")
    with pytest.raises(ValueError):
        width_map.parse_vision_mode("omit")

    assert width_map.parse_mtp_mode("asshipped") == "exact"
    assert width_map.parse_mtp_mode("plain8") == "plain8"
    with pytest.raises(ValueError, match="FITQ_BEAM=1024"):
        width_map.parse_mtp_mode("fq4:banana")


def test_precedence_mtp_control_heterogeneous_layers_and_audit_defaults(adapter_v128, tmp_path):
    doc = _mixed_map_doc(mtp="fq4p5")
    path = _write_json(tmp_path / "map.json", doc)
    wm = width_map.WidthMap.load(path)
    resolved = wm.resolve(adapter_v128)
    pfx = "model.language_model.layers."

    # Dense precedence & exact passthrough.
    assert resolved.code_of(f"{pfx}0.self_attn.q_proj") == "fq6"
    assert resolved.code_of(f"{pfx}0.self_attn.k_proj") == "fq5"
    assert resolved.code_of(f"{pfx}0.self_attn.v_proj") == "plain8"
    assert resolved.code_of(f"{pfx}0.self_attn.o_proj") == "exact"
    assert resolved.module_bits[f"{pfx}0.self_attn.o_proj"] is None
    assert resolved.code_of(f"{pfx}0.mlp.gate_proj") == "fq5"
    assert resolved.code_of(f"{pfx}0.mlp.down_proj") == "fq6"
    # Unmapped linear_attn falls back to role_codes["linear_attn"] -> defaulted_modules.
    assert resolved.code_of(f"{pfx}1.self_attn.k_proj") == "fq5p5"
    assert resolved.defaulted_modules[f"{pfx}1.self_attn.k_proj"] == {
        "code": "fq5p5",
        "from": "role_codes:linear_attn",
    }
    # Explicit top-level section keys (head, mtp, vision, embedding) live in explicit_overrides (NOT defaulted_modules).
    assert resolved.code_of("lm_head") == "plain8"
    assert resolved.explicit_overrides["lm_head"] == {"code": "plain8", "from": "head"}
    assert "lm_head" not in resolved.defaulted_modules

    # Top-level ``mtp`` explicitly controls every un-overridden MTP core module (NOT role_codes or fq6!).
    mtp_unoverridden = (
        f"{pfx}5.self_attn.kv_a_proj_with_mqa",
        f"{pfx}5.self_attn.q_b_proj",
        f"{pfx}5.self_attn.o_proj",
        f"{pfx}5.mlp.shared_experts.gate_proj",
        f"{pfx}5.mlp.shared_experts.up_proj",
        f"{pfx}5.mlp.shared_experts.down_proj",
    )
    for mod in mtp_unoverridden:
        assert resolved.code_of(mod) == "fq4p5", f"top-level mtp failed to control {mod}"
        assert resolved.explicit_overrides[mod] == {"code": "fq4p5", "from": "mtp"}
        assert mod not in resolved.defaulted_modules
    assert resolved.code_of(f"{pfx}5.self_attn.q_a_proj") == "fq6"
    assert resolved.explicit_overrides[f"{pfx}5.self_attn.q_a_proj"] == {
        "code": "fq6",
        "from": f"groups:{pfx}5.self_attn.q_a_proj",
    }

    # Changing top-level ``mtp`` to ``plain8`` and ``exact`` directly flips all un-overridden MTP core modules
    # (proves ignoring top-level ``mtp`` would immediately fail!).
    for mtp_code in ("plain8", "exact"):
        alt = width_map.WidthMap.from_dict(_mixed_map_doc(mtp=mtp_code)).resolve(adapter_v128)
        for mod in mtp_unoverridden:
            assert alt.code_of(mod) == mtp_code
            assert alt.explicit_overrides[mod] == {"code": mtp_code, "from": "mtp"}
        # MTP experts still came from groups (fq4 / fq4p5), unaffected by mtp=exact/plain8.
        assert alt.code_of(f"{pfx}5.mlp.experts.0.gate_proj") == "fq4"
        assert alt.code_of(f"{pfx}5.mlp.experts.0.down_proj") == "fq4p5"

    # Routed expert specificity: level 5 (exact proj) > level 4 (<e>.kind) > level 3 (kind) > level 2 (all).
    assert resolved.code_of(f"{pfx}3.mlp.experts.0.gate_proj") == "fq4p5"
    assert resolved.code_of(f"{pfx}3.mlp.experts.0.up_proj") == "fq4p5"
    assert resolved.code_of(f"{pfx}3.mlp.experts.0.down_proj") == "fq4p5"
    assert resolved.code_of(f"{pfx}3.mlp.experts.1.gate_proj") == "fq3p5"
    assert resolved.code_of(f"{pfx}3.mlp.experts.5.down_proj") == "fq4p5"

    assert resolved.code_of(f"{pfx}4.mlp.experts.0.gate_proj") == "fq3"
    assert resolved.code_of(f"{pfx}4.mlp.experts.0.down_proj") == "fq4"
    assert resolved.code_of(f"{pfx}4.mlp.experts.2.gate_proj") == "fq5"
    assert resolved.code_of(f"{pfx}4.mlp.experts.2.up_proj") == "fq5"
    assert resolved.code_of(f"{pfx}4.mlp.experts.7.down_proj") == "fq5"

    # Heterogeneous per-layer routed expert code sets and CuteAFD's own max_layer_codes capability guard.
    assert resolved.layer_expert_codes == {
        3: ("fq3p5", "fq4p5"),
        4: ("fq3", "fq4", "fq5"),
        5: ("fq4", "fq4p5"),
    }
    assert resolved.max_layer_codes == 3
    with pytest.raises(ValueError, match="max_layer_codes=2"):
        wm.resolve(adapter_v128, max_layer_codes=2)

    # Embedding & vision + audit partition completeness.
    assert resolved.embedding == "int8row"
    assert resolved.embedding_encoding == "int8row"
    assert resolved.embedding_name == "model.language_model.embed_tokens.weight"
    assert resolved.explicit_overrides[resolved.embedding_name] == {"code": "int8row", "from": "embedding"}
    assert resolved.vision_mode == "fq6"
    assert resolved.vision_encoding == "weight_only_uncalibrated_H_I"
    assert resolved.vision_codes["model.visual.blocks.0.attn.proj.weight"] == "fq5"
    assert resolved.vision_codes["model.visual.blocks.0.attn.qkv.weight"] == "fq6"
    assert resolved.explicit_overrides["model.visual.blocks.0.attn.proj"] == {
        "code": "fq5",
        "from": "groups:model.visual.blocks.0.attn.proj",
    }
    assert resolved.explicit_overrides["model.visual.blocks.0.attn.qkv"] == {
        "code": "fq6",
        "from": "vision",
    }
    assert not (resolved.explicit_overrides.keys() & resolved.defaulted_modules.keys())
    expected_all_targets = (
        set(resolved.modules)
        | {n.removesuffix(".weight") for n in resolved.vision_codes}
        | {resolved.embedding_name}
    )
    assert (resolved.explicit_overrides.keys() | resolved.defaulted_modules.keys()) == expected_all_targets
    # Every entry in defaulted_modules must strictly come from role_codes:* or default.
    assert all(
        entry["from"] == "default" or entry["from"].startswith("role_codes:")
        for entry in resolved.defaulted_modules.values()
    )

    # 100% explicit width map (groups + top-level embedding/vision/head/mtp, no role_codes/default) has 0 defaulted_modules!
    full_explicit = width_map.WidthMap.from_dict(_explicit_complete_doc(adapter_v128)).resolve(adapter_v128)
    assert full_explicit.defaulted_modules == {}
    assert full_explicit.summary()["defaulted_module_count"] == 0
    assert full_explicit.explicit_overrides.keys() == expected_all_targets

    # Section resolution via role_codes (without top-level embedding/vision/head/mtp) lands in defaulted_modules.
    rc_doc = {
        "format": "qf-widthmap/1",
        "groups": {},
        "role_codes": {
            "embedding": "int8row",
            "vision": "fq6",
            "head": "plain8",
            "mtp": "fq5",
            "mtp_experts": "fq4",
            "experts": "fq4",
            "core": "fq6",
        },
    }
    rc_resolved = width_map.WidthMap.from_dict(rc_doc).resolve(adapter_v128)
    assert rc_resolved.explicit_overrides == {}
    assert rc_resolved.defaulted_modules["lm_head"] == {"code": "plain8", "from": "role_codes:head"}
    assert rc_resolved.defaulted_modules[resolved.embedding_name] == {
        "code": "int8row",
        "from": "role_codes:embedding",
    }
    assert rc_resolved.defaulted_modules["model.visual.blocks.0.attn.qkv"] == {
        "code": "fq6",
        "from": "role_codes:vision",
    }
    assert rc_resolved.defaulted_modules[f"{pfx}5.self_attn.o_proj"] == {
        "code": "fq5",
        "from": "role_codes:mtp",
    }


def test_width_map_fail_closed_contracts(adapter_v128, tmp_path):
    pfx = "model.language_model.layers."

    # 1. Duplicate JSON keys refused.
    dup = tmp_path / "dup.json"
    dup.write_text('{"format":"qf-widthmap/1","groups":{"lm_head":"fq6","lm_head":"plain8"}}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        width_map.WidthMap.load(dup)

    # 2. NaN refused.
    nan_p = tmp_path / "nan.json"
    nan_p.write_text('{"format":"qf-widthmap/1","groups":{},"target_bpw":NaN}')
    with pytest.raises(ValueError, match="non-JSON constant"):
        width_map.WidthMap.load(nan_p)

    # 3. Unknown top-level keys (typos like vison/embeding, non-qf-widthmap fields) fail closed.
    for bad_key, bad_val in (
        ("vison", "fq6"),
        ("embeding", "int8row"),
        ("allocation_source", "foo"),
        ("summary", {}),
    ):
        bad_doc = _explicit_complete_doc(adapter_v128)
        bad_doc[bad_key] = bad_val
        with pytest.raises(ValueError, match="unknown top-level key"):
            width_map.WidthMap.from_dict(bad_doc)

    # 4. Wrong format refused (only qf-widthmap/1 is accepted).
    with pytest.raises(ValueError, match="expected 'qf-widthmap/1'"):
        width_map.WidthMap.from_dict({"format": "other-format/1", "groups": {}})

    # 5. Conflicting top-level section vs role_codes refused.
    conflict_doc = _explicit_complete_doc(adapter_v128, head="plain8")
    conflict_doc["role_codes"] = {"head": "fq6"}
    with pytest.raises(ValueError, match="conflicting 'head'"):
        width_map.WidthMap.from_dict(conflict_doc)

    # 6. Complete explicit map with NO role_codes and NO default resolves cleanly.
    complete = _explicit_complete_doc(adapter_v128)
    assert width_map.WidthMap.from_dict(complete).resolve(adapter_v128).embedding == "exact"

    # 7. Omitting ANY required top-level section (embedding, vision, head, mtp) FAILS CLOSED!
    for section, match in (
        ("embedding", "omits required 'embedding'"),
        ("vision", "omits required 'vision'"),
        ("head", "without an assigned width"),
        ("mtp", "without an assigned width"),
    ):
        missing = _explicit_complete_doc(adapter_v128)
        del missing[section]
        with pytest.raises(ValueError, match=match):
            width_map.WidthMap.from_dict(missing).resolve(adapter_v128)

    # 8. Omitting a single core module OR an entire layer's core modules without explicit default FAILS CLOSED!
    missing_one = _explicit_complete_doc(adapter_v128)
    del missing_one["groups"][f"{pfx}0.self_attn.k_proj"]
    with pytest.raises(ValueError, match="without an assigned width"):
        width_map.WidthMap.from_dict(missing_one).resolve(adapter_v128)

    missing_layer = _explicit_complete_doc(adapter_v128)
    layer1_core = [k for k in list(missing_layer["groups"]) if k.startswith(f"{pfx}1.")]
    assert len(layer1_core) == 7
    for k in layer1_core:
        del missing_layer["groups"][k]
    with pytest.raises(ValueError, match="7 module\\(s\\) without an assigned width"):
        width_map.WidthMap.from_dict(missing_layer).resolve(adapter_v128)

    # Adding an explicit map-declared ``default`` resolves the 7 omitted core modules and lists every one in audit!
    missing_layer["default"] = "fq5p5"
    with_default = width_map.WidthMap.from_dict(missing_layer).resolve(adapter_v128)
    for k in layer1_core:
        assert with_default.code_of(k) == "fq5p5"
        assert with_default.defaulted_modules[k] == {"code": "fq5p5", "from": "default"}

    # 9. Omitting routed experts without explicit default FAILS CLOSED!
    missing_experts = _explicit_complete_doc(adapter_v128)
    for k in [k for k in list(missing_experts["groups"]) if ".experts." in k]:
        del missing_experts["groups"][k]
    with pytest.raises(ValueError, match="without an assigned width"):
        width_map.WidthMap.from_dict(missing_experts).resolve(adapter_v128)

    # 10. Unmatched key, .weight suffix, bare single-expert key, exact/plain8 on routed experts refused.
    bad_unmatched = _explicit_complete_doc(adapter_v128)
    bad_unmatched["groups"]["no.such.module"] = "fq6"
    with pytest.raises(ValueError, match="matches zero"):
        width_map.WidthMap.from_dict(bad_unmatched).resolve(adapter_v128)

    bad_weight = _explicit_complete_doc(adapter_v128)
    bad_weight["groups"]["lm_head.weight"] = "fq6"
    with pytest.raises(ValueError, match="without '.weight'"):
        width_map.WidthMap.from_dict(bad_weight).resolve(adapter_v128)

    bad_bare = _explicit_complete_doc(adapter_v128)
    bad_bare["groups"][f"{pfx}3.mlp.experts.0"] = "fq4"
    with pytest.raises(ValueError, match="requires its kind"):
        width_map.WidthMap.from_dict(bad_bare).resolve(adapter_v128)

    bad_exact_exp = _explicit_complete_doc(adapter_v128)
    bad_exact_exp["groups"][f"{pfx}3.mlp.experts.0.down_proj"] = "exact"
    with pytest.raises(ValueError, match="exact.*routed expert"):
        width_map.WidthMap.from_dict(bad_exact_exp).resolve(adapter_v128)

    bad_plain8_exp = _explicit_complete_doc(adapter_v128)
    bad_plain8_exp["groups"][f"{pfx}3.mlp.experts.0.down_proj"] = "8"
    with pytest.raises(ValueError, match="plain8.*routed expert"):
        width_map.WidthMap.from_dict(bad_plain8_exp).resolve(adapter_v128)

    # 11. Split gate_proj != up_proj refused by default, allowed with explicit opt-in.
    split_gu_doc = _explicit_complete_doc(adapter_v128)
    split_gu_doc["groups"][f"{pfx}3.mlp.experts.0.gate_proj"] = "fq4"
    split_gu_doc["groups"][f"{pfx}3.mlp.experts.0.up_proj"] = "fq3p5"
    split_gu = width_map.WidthMap.from_dict(split_gu_doc)
    with pytest.raises(ValueError, match="paired gate_proj/up_proj"):
        split_gu.resolve(adapter_v128)
    opted = split_gu.resolve(adapter_v128, allow_split_gate_up=True)
    assert opted.code_of(f"{pfx}3.mlp.experts.0.gate_proj") == "fq4"
    assert opted.code_of(f"{pfx}3.mlp.experts.0.up_proj") == "fq3p5"

    # 12. allow_split=false refuses per-expert heterogeneity within a (layer, kind).
    no_split = _explicit_complete_doc(adapter_v128)
    no_split["allow_split"] = False
    no_split["groups"][f"{pfx}3.mlp.experts.0.down_proj"] = "fq4p5"
    with pytest.raises(ValueError, match="allow_split=false"):
        width_map.WidthMap.from_dict(no_split).resolve(adapter_v128)

    # 13. mtp='exact' without explicit MTP expert allocation fails closed (cannot apply exact to routed MTP experts).
    bad_mtp_exp = _explicit_complete_doc(adapter_v128, mtp="exact")
    for k in [k for k in list(bad_mtp_exp["groups"]) if k.startswith(f"{pfx}5.mlp.experts.")]:
        del bad_mtp_exp["groups"][k]
    with pytest.raises(ValueError, match="cannot be applied to routed MTP expert"):
        width_map.WidthMap.from_dict(bad_mtp_exp).resolve(adapter_v128)


def test_int8row_hardcoded_golden_bytes_and_scale_floor(monkeypatch):
    """Independent hardcoded golden byte vectors for encode_int8row / decode_int8row (IEEE-754 binary16
    raw uint16 scales + exact uint8 codes): exact-zero/FP16-underflow rows floor to SCALE_FLOOR = 2^-14
    (0x0400), while positive subnormal FP16 scales (0 < s < 2^-14) are preserved with full precision."""
    sub_unit = 2.0 ** -18  # 3.814697265625e-06 (positive subnormal FP16, raw uint16 = 0x0040)
    rows_f32 = np.array([
        # Row 0: all zeros -> s == 0 floors to SCALE_FLOOR = 2^-14 (0x0400), all codes 128
        [0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        # Row 1: FP16-underflow tiny row (absmax/127 -> 0.0 in FP16) -> SCALE_FLOOR (0x0400), all codes 128
        [1e-7, -1e-7, 0.0, 1e-8, -2e-8, 0.0, 0.0, 0.0],
        # Row 2: tiny positive subnormal-scale row (absmax = 127 * 2^-18 -> exact subnormal FP16 scale 2^-18 = 0x0040;
        # MUST preserve 0x0040 and non-zero codes, NOT floor to 2^-14 or crush to zero!)
        # Divided by 2^-18: [127, -127, 63.5, -63.5, 2, -3, 0.5, 1.5] -> RNE [127, -127, 64, -64, 2, -3, 0, 2]
        [127.0 * sub_unit, -127.0 * sub_unit, 63.5 * sub_unit, -63.5 * sub_unit,
         2.0 * sub_unit, -3.0 * sub_unit, 0.5 * sub_unit, 1.5 * sub_unit],
        # Row 3: exact scale = 0.25 (raw F16 uint16 = 0x3400); divided by 0.25 -> [127, -127, 0.5, 1.5, -1.5, 2.5, 4, -5]
        [31.75, -31.75, 0.125, 0.375, -0.375, 0.625, 1.0, -1.25],
        # Row 4: exact scale = 1.0 (raw F16 uint16 = 0x3C00); tie-to-even at 63.5, -63.5, 0.5, 1.5, 2.5, -2.5
        [127.0, -127.0, 63.5, -63.5, 0.5, 1.5, 2.5, -2.5],
    ], dtype=np.float32)

    # Hardcoded expected raw little-endian uint16 FP16 scale words:
    # 0x0400 = 2^-14 (SCALE_FLOOR), 0x0040 = 2^-18 (subnormal), 0x3400 = 0.25, 0x3C00 = 1.0.
    expected_scale_u16 = np.array([0x0400, 0x0400, 0x0040, 0x3400, 0x3C00], dtype="<u2")
    # Hardcoded expected uint8 quantized codes (u = q + 128, RNE clamped to [-127, 127]).
    expected_u8 = np.array([
        [128, 128, 128, 128, 128, 128, 128, 128],
        [128, 128, 128, 128, 128, 128, 128, 128],
        [255,   1, 192,  64, 130, 125, 128, 130],
        [255,   1, 128, 130, 126, 130, 132, 123],
        [255,   1, 192,  64, 128, 130, 130, 126],
    ], dtype=np.uint8)
    expected_decoded = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [127.0 * sub_unit, -127.0 * sub_unit, 64.0 * sub_unit, -64.0 * sub_unit,
         2.0 * sub_unit, -3.0 * sub_unit, 0.0, 2.0 * sub_unit],
        [31.75, -31.75, 0.0, 0.5, -0.5, 0.5, 1.0, -1.25],
        [127.0, -127.0, 64.0, -64.0, 0.0, 2.0, 2.0, -2.0],
    ], dtype=np.float32)

    for src in (rows_f32, torch.from_numpy(rows_f32)):
        for chunk_rows in (1024, 2, 1):
            got_s, got_u8 = fitq2.encode_int8row(src, name="embed", chunk_rows=chunk_rows)
            assert got_s.dtype == np.dtype("<f2") and got_u8.dtype == np.uint8
            assert np.array_equal(got_s.view("<u2"), expected_scale_u16)
            assert np.array_equal(got_u8, expected_u8)
            decoded = fitq2.decode_int8row(got_s, got_u8)
            assert decoded.dtype == np.float32
            assert np.array_equal(decoded, expected_decoded)
            # Subnormal row 2 keeps non-zero codes and < 0.1% squared relative error (not crushed to zero).
            assert bool(np.any(got_u8[2] != 128))
            sq_err = float(np.sum((decoded[2].astype(np.float64) - rows_f32[2].astype(np.float64)) ** 2)
                           / np.sum(rows_f32[2].astype(np.float64) ** 2))
            assert sq_err < 1e-3, f"subnormal row squared error too large: {sq_err}"

    # Mutation sensitivity check: mutating SCALE_FLOOR to 2^-13 breaks the exact-zero/underflow golden rows
    # (0x0400 -> 0x0800) while leaving the positive subnormal row 2 (0x0040) and its codes untouched!
    with monkeypatch.context() as mp:
        mp.setattr(fitq2, "SCALE_FLOOR", 2.0 ** -13)
        mut_s, mut_u8 = fitq2.encode_int8row(rows_f32, name="embed")
        assert not np.array_equal(mut_s.view("<u2"), expected_scale_u16)
        assert list(mut_s.view("<u2")[:3]) == [0x0800, 0x0800, 0x0040]
        assert np.array_equal(mut_u8[2], expected_u8[2])

    # Overflow / NaN / Inf rows fail closed.
    for bad_tensor in (
        torch.tensor([[1e30, 0.0]], dtype=torch.float32),
        torch.tensor([[float("nan"), 1.0]], dtype=torch.float32),
        torch.tensor([[float("inf"), 1.0]], dtype=torch.float32),
    ):
        with pytest.raises(ValueError, match="not representable in fp16"):
            fitq2.encode_int8row(bad_tensor, name="bad")


def test_recipe_width_map_validation_identity_and_name_parity(snapshot_v128, tmp_path):
    wm_path = _write_json(tmp_path / "map.json", _mixed_map_doc())
    recipe_path = tmp_path / "recipe.toml"
    recipe_path.write_text(WIDTH_MAP_RECIPE.format(
        snapshot=snapshot_v128, panel=tiny.PANEL, output=tmp_path / "out", width_map=wm_path, extra=""
    ))
    loaded = cli.Recipe.load(recipe_path)
    assert loaded.is_fitq2 and loaded.width_map == wm_path.resolve() and loaded.core_code is None
    assert loaded.expert_bits is None
    id1 = loaded.identity()
    assert id1["width_map_canonical_sha256"] == loaded.width_map_canonical_sha256
    assert "width_map" not in id1  # paths stay out of numeric identity

    # Moving or reformatting the same map file keeps the exact same numeric identity.
    moved = tmp_path / "other_name.json"
    moved.write_text(json.dumps(json.loads(wm_path.read_text()), indent=2, sort_keys=True))
    recipe_moved = tmp_path / "recipe_moved.toml"
    recipe_moved.write_text(WIDTH_MAP_RECIPE.format(
        snapshot=snapshot_v128, panel=tiny.PANEL, output=tmp_path / "out", width_map=moved, extra=""
    ))
    assert cli.Recipe.load(recipe_moved).identity() == id1

    # Editing any entry (e.g. embedding or a width) changes identity (resume safety).
    doc2 = _mixed_map_doc(embedding="exact")
    wm2 = _write_json(tmp_path / "map2.json", doc2)
    recipe2 = tmp_path / "recipe2.toml"
    recipe2.write_text(WIDTH_MAP_RECIPE.format(
        snapshot=snapshot_v128, panel=tiny.PANEL, output=tmp_path / "out", width_map=wm2, extra=""
    ))
    assert cli.Recipe.load(recipe2).identity() != id1

    # CLI --width-map works when recipe omits width_map and expert_bits, and refuses conflict when both disagree.
    no_wm = tmp_path / "recipe_no_wm.toml"
    no_wm.write_text(
        f'adapter = "glm5_flash"\nsource = "{snapshot_v128}"\ncodebooks = ["fitq2"]\n'
        f'core_widths = []\npanel_revision = "{tiny.PANEL}"\noutput = "{tmp_path / "out"}"\n\n'
        '[numerics]\ncovariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"\nhost_class = "gb10"\n'
    )
    via_cli = cli.Recipe.load(no_wm, width_map=wm_path)
    assert via_cli.width_map == wm_path.resolve() and via_cli.core_code is None and via_cli.expert_bits is None
    with pytest.raises(ValueError, match="conflicting width_map"):
        cli.Recipe.load(recipe_path, width_map=wm2)

    # CLI --width-map with expert_bits in recipe TOML MUST fail closed (strictly mutually exclusive).
    with_bits = tmp_path / "recipe_with_bits.toml"
    with_bits.write_text(
        f'adapter = "glm5_flash"\nsource = "{snapshot_v128}"\ncodebooks = ["fitq2"]\nexpert_bits = 4\n'
        f'core_widths = []\npanel_revision = "{tiny.PANEL}"\noutput = "{tmp_path / "out"}"\n\n'
        '[numerics]\ncovariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"\nhost_class = "gb10"\n'
    )
    with pytest.raises(ValueError, match="mutually exclusive with expert_bits"):
        cli.Recipe.load(with_bits, width_map=wm_path)

    # All recipe mutual exclusions fail closed.
    for extra, match in (
        ('expert_bits = 4\n', "mutually exclusive with expert_bits"),
        ('expert_widths = [3, 4]\nexpert_target = 3.5\n', "mutually exclusive"),
        ('expert_target = 3.5\n', "mutually exclusive"),
        ('core_code = "fq6"\n', "mutually exclusive"),
        ('refit_scales = 1\n', "no refit_scales"),
    ):
        bad = tmp_path / "bad.toml"
        bad.write_text(WIDTH_MAP_RECIPE.format(
            snapshot=snapshot_v128, panel=tiny.PANEL, output=tmp_path / "out", width_map=wm_path, extra=extra
        ))
        with pytest.raises(ValueError, match=match):
            cli.Recipe.load(bad)

    # Regression (NIT): run, audit, and verify (_package) MUST derive the exact same package name
    # when target_bpw is absent — both for mixed core AND for uniform non-default core (plain8).
    source = sourcing.SnapshotSource(snapshot_v128)
    adapter = glm5_flash.Adapter(source, [], core_widths=(6,), expert_bits=4)
    for label, doc in (
        ("mixed_no_target", _mixed_map_doc(include_target_bpw=False)),
        ("plain8_no_target", _explicit_complete_doc(
            adapter, core_code="plain8", expert_code="fq3p5", head="plain8", mtp="plain8"
        )),
    ):
        wm_nt = _write_json(tmp_path / f"{label}.json", doc)
        rec_nt_path = tmp_path / f"{label}.toml"
        rec_nt_path.write_text(WIDTH_MAP_RECIPE.format(
            snapshot=snapshot_v128, panel=tiny.PANEL, output=tmp_path / f"out_{label}", width_map=wm_nt, extra=""
        ))
        rec_nt = cli.Recipe.load(rec_nt_path)
        resolved = cli._resolve_width_map(rec_nt, glm5_flash.Adapter, source)
        run_pkgs = cli.packages(rec_nt, source, tmp_path / f"r_{label}", resolved=resolved, adapter=adapter)
        verify_pkg = cli._package(rec_nt, source, tmp_path / f"r_{label}", None)
        audit_pkgs = list(cli.audit(rec_nt, tmp_path / f"a_{label}")["packages"])
        assert len(run_pkgs) == 1
        assert run_pkgs[0].name == verify_pkg.name == audit_pkgs[0], label
        if label == "plain8_no_target":
            assert verify_pkg.name.endswith("-plain8")


# ---------------------------------------------------------------------------------------------- end-to-end CausalPass


def test_e2e_width_map_mixed_dense_experts_int8row_vision_exact_hessians_and_resume(snapshot_v128, tmp_path):
    """Full CausalPass through cli.run with a mixed qf-widthmap/1:
      - Records and verifies the EXACT Hessian tensor H passed to the encoder for EVERY module:
        * calibrated H matching analytical X^T X for mixed core/MLP/attention/head/MTP/routed modules,
        * zero encode / zero Hessian calls for ``exact`` modules,
        * exact bitwise ``torch.eye(K)`` (count=1) for weight-only vision linears,
      - heterogeneous per-layer routed experts (layer 3: fq3p5/fq4p5, layer 4: fq3/fq4/fq5, layer 5: fq4/fq4p5),
      - top-level ``mtp="fq4p5"`` controlling un-overridden MTP core modules,
      - int8row embedding matching source byte-for-byte + scale-floor corruption refusal in verify-fitq2,
      - honest cuteafd.json and model card,
      - exact interrupt/resume + resume refusal on map edit.
    """
    from safetensors import safe_open

    wm_path = _write_json(tmp_path / "width_map.json", _mixed_map_doc(mtp="fq4p5"))
    recipe_path = tmp_path / "recipe.toml"
    recipe_path.write_text(WIDTH_MAP_RECIPE.format(
        snapshot=snapshot_v128, panel=tiny.PANEL, output=tmp_path / "output", width_map=wm_path, extra=""
    ))
    loaded = cli.Recipe.load(recipe_path)

    # Header-only audit reports width_map summary, explicit_overrides vs defaulted_modules, and planned bytes.
    audit_report = cli.audit(loaded, tmp_path / "audit_root")
    assert audit_report["kind"] == "fitq2"
    wm_audit = audit_report["width_map"]
    assert wm_audit["embedding"] == "int8row"
    assert wm_audit["embedding_encoding"] == "int8row"
    assert wm_audit["vision_mode"] == "fq6"
    assert wm_audit["vision_encoding"] == "weight_only_uncalibrated_H_I"
    assert wm_audit["max_layer_codes"] == 3
    assert wm_audit["layer_expert_codes"] == {
        "3": ["fq3p5", "fq4p5"],
        "4": ["fq3", "fq4", "fq5"],
        "5": ["fq4", "fq4p5"],
    }
    assert "model.language_model.layers.0.self_attn.q_proj" in wm_audit["explicit_overrides"]
    assert "model.language_model.layers.1.self_attn.k_proj" in wm_audit["defaulted_modules"]
    assert wm_audit["explicit_overrides"]["model.language_model.layers.5.self_attn.o_proj"] == {
        "code": "fq4p5",
        "from": "mtp",
    }
    pkg_name = "glm5-flash-tiny-FITQ2-3.85bpw"
    assert list(audit_report["packages"]) == [pkg_name]
    assert list(audit_report)[0] == "summary"
    assert audit_report["summary"]["package"] == pkg_name
    assert audit_report["summary"]["output_bytes"] == audit_report["output_bytes"]

    # Full run via cli.run, recording the EXACT Hessian tensor H passed into the encoder for every module.
    recorded_hessians: dict[str, tuple[torch.Tensor, int, int, str]] = {}
    recorded_ids: dict[str, int] = {}
    seen_at_encoder: set[int] = set()
    recorded_lock = threading.Lock()     # workers=2 slot encodes write these together
    fitq2_run.clear_encodes()
    with pytest.MonkeyPatch.context() as patch:
        fitq2_run.prepare(patch, tmp_path / "root")

        orig_probe_run = probe.run

        def probe_and_clear(*args, **kwargs):
            try:
                return orig_probe_run(*args, **kwargs)
            finally:
                with recorded_lock:
                    recorded_hessians.clear()
                    recorded_ids.clear()
                    seen_at_encoder.clear()

        patch.setattr(probe, "run", probe_and_clear)

        orig_fake = fitq2_run.fake_encode

        def verifying_fake_encode(weight, H_data, code, **kwargs):
            with recorded_lock:
                seen_at_encoder.add(id(H_data["H"]))
            return orig_fake(weight, H_data, code, **kwargs)

        def verifying_fake_encode_many(specs, **kwargs):
            return [verifying_fake_encode(s["weight"], s["H_data"], s["code"],
                                          seed=s["seed"], sign_in_key=s["sign_in_key"]) for s in specs]

        orig_fork_module = fork.fork_module
        stub_enc = SimpleNamespace(
            encode_projection=verifying_fake_encode,
            encode_projections=verifying_fake_encode_many,
            reconstruct_rotated=fitq2_run.real_encoder().reconstruct_rotated,
        )
        patch.setattr(
            fork,
            "fork_module",
            lambda name: stub_enc if name == "exllamav3.modules.quant.exl3_lib.fitq2" else orig_fork_module(name),
        )

        orig_spec = encode.Fitq2Codec._spec

        def recording_spec(self, weight, raw, bits, name):
            spec = orig_spec(self, weight, raw, bits, name)
            hessian = (
                raw["H"].detach().cpu().clone(),
                int(raw["count"]),
                int(raw.get("identity_rows", 0)),
                spec["code"],
            )
            with recorded_lock:
                recorded_ids[name] = id(raw["H"])
                recorded_hessians[name] = hessian
            return spec

        patch.setattr(encode.Fitq2Codec, "_spec", recording_spec)
        cal_records, _ = cli._records(tmp_path / "root", loaded, "calibration")
        result = cli.run(loaded, tmp_path / "root", device="cpu", workers=2, budgets=tiny.BUDGETS)
        encodes = fitq2_run.snapshot_encodes()

    assert all(hid in seen_at_encoder for hid in recorded_ids.values())

    assert result["status"] == "complete"
    assert list(result["packages"]) == [pkg_name]
    pkg_row = result["packages"][pkg_name]
    assert pkg_row["kind"] == "fitq2" and pkg_row["verify_fitq2"] == "passed"
    pkg_dir = Path(pkg_row["output"])

    # Compute independent analytical X^T X Hessians from the prepared calibration corpus.
    cal_prompts = [torch.tensor(row["input_ids"]) for row in cal_records]
    ref_core_h, ref_expert_h = _analytical_hessians(
        snapshot_v128, cal_prompts, tmp_path / "ref_work", min_expert_rows=64
    )

    # Independent verification with real fork decoder.
    vreport = fitq2_verify.verify(pkg_dir, name=pkg_name, fork_decode=fitq2_verify.fork_decoder())
    assert vreport["status"] == "passed"
    assert any(row.get("code") == "int8row" and row["comparison"] == "int8row-f16-scale-bounds"
               for row in vreport["decode"])

    manifest = json.loads((pkg_dir / fitq2.MANIFEST).read_text())
    tensors = manifest["tensors"]
    shards = manifest["meta"]["shards"]
    addendum = json.loads((pkg_dir / fitq2.ADDENDUM).read_text())

    # 1. Exact passthrough module had ZERO encode / ZERO Hessian calls and matches source bytes verbatim.
    exact_mod = "model.language_model.layers.0.self_attn.o_proj"
    assert exact_mod not in recorded_hessians, "exact module must receive zero Hessian/encode calls"
    assert not any(name == exact_mod for name, _ in encodes), "exact module must skip encoding"
    exact_rec = tensors[exact_mod + ".weight"]
    assert exact_rec["kind"] == "exact" and exact_rec["dtype"] == "BF16"
    src_idx = json.loads((snapshot_v128 / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(snapshot_v128 / src_idx[exact_mod + ".weight"]), "pt") as sf:
        src_exact_bytes = bytes(memoryview(journaling.tensor_bytes(sf.get_tensor(exact_mod + ".weight"))).cast("B"))
    got_exact_bytes = fitq2_verify._read_part(pkg_dir, shards[exact_rec["shard"]], exact_rec["parts"]["data"])
    assert got_exact_bytes == src_exact_bytes

    # 2. Exact Hessian value verification for EVERY encoded module!
    # 2a. Vision linears MUST receive EXACT bitwise torch.eye(K) (count=1, identity_rows=0).
    #     Replacing H with 2*I or any calibrated Hessian fails torch.equal immediately!
    vision_quant_mods = [
        rname.removesuffix(".weight")
        for rname, rec in tensors.items()
        if rec.get("role") == "vision" and rec["kind"] in ("packed", "plain8")
    ]
    assert vision_quant_mods
    for vmod in vision_quant_mods:
        assert vmod in recorded_hessians
        h_got, h_count, h_id, vcode = recorded_hessians[vmod]
        k_dim = tensors[vmod + ".weight"]["shape"][1]
        assert h_count == 1 and h_id == 0
        assert torch.equal(h_got, torch.eye(k_dim, dtype=torch.float32)), f"{vmod} did not get exact H = I"
        assert vcode == tensors[vmod + ".weight"].get("code", "plain8")

    # 2b. Quantized core/MLP/attention/head/MTP core modules MUST match analytical X^T X!
    checked_core = 0
    for mod_name, (h_ref, ref_count) in ref_core_h.items():
        if mod_name == exact_mod:
            assert mod_name not in recorded_hessians
            continue
        assert mod_name in recorded_hessians, f"missing calibrated encode for {mod_name}"
        h_got, h_count, h_id, _ = recorded_hessians[mod_name]
        assert h_count == ref_count and h_id == 0
        assert not torch.equal(h_got, torch.eye(h_got.shape[0], dtype=torch.float32)), f"{mod_name} got H=I!"
        assert torch.allclose(h_got, h_ref, rtol=1e-4, atol=1e-4), (
            f"{mod_name}: max diff {(h_got - h_ref).abs().max().item()}"
        )
        checked_core += 1
    assert checked_core == len(ref_core_h) - 1

    # 2c. Quantized routed experts (layers 3, 4, MTP layer 5) MUST match analytical ExpertBank Hessians!
    assert ref_expert_h
    for exp_name, (h_ref, ref_count, ref_id) in ref_expert_h.items():
        assert exp_name in recorded_hessians, f"missing routed expert encode for {exp_name}"
        h_got, h_count, h_id, _ = recorded_hessians[exp_name]
        assert h_count == ref_count and h_id == ref_id
        assert not torch.equal(h_got, torch.eye(h_got.shape[0], dtype=torch.float32)), f"{exp_name} got H=I!"
        assert torch.allclose(h_got, h_ref, rtol=1e-4, atol=1e-4), (
            f"{exp_name}: max diff {(h_got - h_ref).abs().max().item()}"
        )

    # 3. Verify top-level mtp='fq4p5' took effect in the output manifest for un-overridden MTP core modules.
    assert tensors["model.language_model.layers.5.self_attn.o_proj.weight"]["code"] == "fq4p5"
    assert tensors["model.language_model.layers.5.mlp.shared_experts.down_proj.weight"]["code"] == "fq4p5"
    assert tensors["model.language_model.layers.5.self_attn.q_a_proj.weight"]["code"] == "fq6"

    # 4. Verify int8row embedding manifest entry, parts, sha256, and byte-exact payload.
    emb_name = "model.language_model.embed_tokens.weight"
    emb_rec = tensors[emb_name]
    assert set(emb_rec) == {"kind", "layer", "role", "shape", "shard", "parts"}
    assert emb_rec["kind"] == "int8row" and emb_rec["layer"] == -1 and emb_rec["role"] == "embedding"
    assert emb_rec["parts"] == {"scale": f"{emb_name}.scales", "u8": f"{emb_name}.q"}
    with safe_open(str(snapshot_v128 / src_idx[emb_name]), "pt") as sf:
        emb_src = sf.get_tensor(emb_name)
    want_scale, want_u8 = fitq2.encode_int8row(emb_src, name=emb_name)
    got_scale_bytes = fitq2_verify._read_part(pkg_dir, shards[emb_rec["shard"]], emb_rec["parts"]["scale"])
    got_u8_bytes = fitq2_verify._read_part(pkg_dir, shards[emb_rec["shard"]], emb_rec["parts"]["u8"])
    assert got_scale_bytes == want_scale.tobytes()
    assert got_u8_bytes == want_u8.tobytes()
    h = hashlib.sha256()
    h.update(got_scale_bytes)
    h.update(got_u8_bytes)
    assert manifest["meta"]["tensor_sha256"][emb_name] == h.hexdigest()

    # Positive subnormal FP16 scale (0x0001 = 2^-24) MUST be accepted by verify-fitq2, while non-positive /
    # non-finite scales (0.0, -0.0, negative subnormal, -1.0, +Inf, NaN) MUST fail closed!
    patch_dir = tmp_path / "patch_scale_pkg"
    patch_dir.mkdir()
    for p in pkg_dir.iterdir():
        (patch_dir / p.name).write_bytes(p.read_bytes())
    scale_path, scale_start, _ = fitq2_verify._part_extent(patch_dir, shards[emb_rec["shard"]], emb_rec["parts"]["scale"])
    orig_shard = scale_path.read_bytes()
    subnormal_shard = bytearray(orig_shard)
    subnormal_shard[scale_start:scale_start + 2] = struct.pack("<H", 0x0001)  # positive subnormal FP16 (2^-24)
    scale_path.write_bytes(subnormal_shard)
    orig_manifest = (patch_dir / fitq2.MANIFEST).read_bytes()
    sub_manifest = json.loads(orig_manifest)
    h_sub = hashlib.sha256()
    h_sub.update(fitq2_verify._read_part(patch_dir, shards[emb_rec["shard"]], emb_rec["parts"]["scale"]))
    h_sub.update(fitq2_verify._read_part(patch_dir, shards[emb_rec["shard"]], emb_rec["parts"]["u8"]))
    sub_manifest["meta"]["tensor_sha256"][emb_name] = h_sub.hexdigest()
    (patch_dir / fitq2.MANIFEST).write_text(json.dumps(sub_manifest))
    assert fitq2_verify.verify(patch_dir, name=pkg_name, fork_decode=fitq2_verify.fork_decoder())["status"] == "passed"
    (patch_dir / fitq2.MANIFEST).write_bytes(orig_manifest)
    for bad_bits in (0x0000, 0x8000, 0x8001, 0xBC00, 0x7C00, 0x7E00):
        bad_shard = bytearray(orig_shard)
        bad_shard[scale_start:scale_start + 2] = struct.pack("<H", bad_bits)
        scale_path.write_bytes(bad_shard)
        with pytest.raises(fitq2_verify.Problems, match="finite positive FP16"):
            fitq2_verify.verify(patch_dir, name=pkg_name, fork_decode=fitq2_verify.fork_decoder())

    # 5. Verify quantized vision linears (fq6 default + fq5 override) and exact vision norms/biases/convs.
    assert tensors["model.visual.blocks.0.attn.proj.weight"]["kind"] == "packed"
    assert tensors["model.visual.blocks.0.attn.proj.weight"]["code"] == "fq5"
    assert tensors["model.visual.blocks.0.attn.proj.weight"]["role"] == "vision"
    assert tensors["model.visual.blocks.0.attn.qkv.weight"]["code"] == "fq6"
    assert tensors["model.visual.blocks.0.attn.qkv.bias"]["kind"] == "exact"
    assert tensors["model.visual.blocks.0.norm1.weight"]["kind"] == "exact"
    assert tensors["model.visual.patch_embed.proj.weight"]["kind"] == "exact"

    # 6. Verify mixed dense core & plain8 head & heterogeneous routed experts & single-pass encode.
    assert tensors["model.language_model.layers.0.self_attn.q_proj.weight"]["code"] == "fq6"
    assert tensors["model.language_model.layers.0.self_attn.k_proj.weight"]["code"] == "fq5"
    assert tensors["model.language_model.layers.0.self_attn.v_proj.weight"]["kind"] == "plain8"
    assert tensors["lm_head.weight"]["kind"] == "plain8" and tensors["lm_head.weight"]["role"] == "head"
    by_layer = collections.defaultdict(set)
    for rname, rec in tensors.items():
        if rec["role"] == "expert":
            by_layer[rec["layer"]].add(rec["code"])
    assert {l: sorted(cs) for l, cs in by_layer.items()} == {
        3: ["fq3p5", "fq4p5"],
        4: ["fq3", "fq4", "fq5"],
        5: ["fq4", "fq4p5"],
    }
    assert set(encodes.values()) == {1}

    # 7. Verify cuteafd.json and card honesty (NO false claims about verbatim vision/embedding or calibrated vision!).
    assert addendum["provenance"]["embedding_encoding"] == "int8row"
    assert addendum["provenance"]["vision_encoding"] == "weight_only_uncalibrated_H_I"
    assert addendum["provenance"]["width_map"]["embedding_encoding"] == "int8row"
    assert addendum["provenance"]["width_map"]["vision_encoding"] == "weight_only_uncalibrated_H_I"

    num_files = json.loads((tmp_path / "root/journal/identity.json").read_text())["identity"]["numeric_files"]
    assert "width_map.py" in num_files
    (snapshot_v128 / "README.md").write_text("---\nlicense: apache-2.0\n---\n")
    card_text = fitq2_card.render(pkg_dir, name=pkg_name, source_snapshot=snapshot_v128)
    assert "FITQ 2.0 mixed:" in card_text
    assert "| Token embedding (1) | FITQ 2.0 `int8row` (U8 + F16 row scales) |" in card_text
    assert "FITQ 2.0 (weight-only, uncalibrated `H = I`):" in card_text
    assert "quantized vision linear layers are encoded weight-only without calibration (`H = I`)" in card_text
    assert "Vision tower, embeddings" not in card_text
    assert "Every layer is calibrated on the original model's activations." not in card_text

    # 8. Interrupt + resume produces byte-identical files, and editing the map refuses stale resume.
    resume_root = tmp_path / "resume_root"
    resume_out = tmp_path / "resume_out"
    resume_recipe_path = tmp_path / "resume_recipe.toml"
    resume_recipe_path.write_text(WIDTH_MAP_RECIPE.format(
        snapshot=snapshot_v128, panel=tiny.PANEL, output=resume_out, width_map=wm_path, extra=""
    ))
    resume_loaded = cli.Recipe.load(resume_recipe_path)

    class StopMidRun(Exception):
        pass

    def stop_hook(unit, done):
        if (unit, done) == ("layer-04", 1):
            raise StopMidRun

    with pytest.MonkeyPatch.context() as patch:
        fitq2_run.prepare(patch, resume_root)
        with pytest.raises(StopMidRun):
            cli.run(resume_loaded, resume_root, device="cpu", workers=2, budgets=tiny.BUDGETS,
                    hooks=dict(group=stop_hook))
        mutated_wm = _write_json(tmp_path / "mutated.json", _mixed_map_doc(embedding="exact"))
        mutated_recipe_path = tmp_path / "mutated_recipe.toml"
        mutated_recipe_path.write_text(WIDTH_MAP_RECIPE.format(
            snapshot=snapshot_v128, panel=tiny.PANEL, output=resume_out, width_map=mutated_wm, extra=""
        ))
        with pytest.raises(ValueError, match="different numeric identity"):
            cli.run(cli.Recipe.load(mutated_recipe_path), resume_root, device="cpu", workers=2, budgets=tiny.BUDGETS)
        resumed = cli.run(resume_loaded, resume_root, device="cpu", workers=2, budgets=tiny.BUDGETS)

    resumed_dir = Path(resumed["packages"][pkg_name]["output"])
    assert sorted(p.name for p in pkg_dir.iterdir()) == sorted(p.name for p in resumed_dir.iterdir())
    for p in sorted(pkg_dir.iterdir()):
        assert p.read_bytes() == (resumed_dir / p.name).read_bytes(), p.name


@pytest.mark.parametrize(
    "embedding,vision,want_emb_enc,want_vis_enc",
    [
        ("exact", "exact", "exact", "exact"),
        ("int8row", "exact", "int8row", "exact"),
        ("exact", "fq6", "exact", "weight_only_uncalibrated_H_I"),
    ],
)
def test_card_and_addendum_honesty_across_vision_and_embedding_modes(
    snapshot_v128, tmp_path, embedding, vision, want_emb_enc, want_vis_enc
):
    """Verify exact vs quantized embedding/vision honesty in both cuteafd.json and fitq2_card across all modes."""
    wm_path = _write_json(tmp_path / "map.json", _mixed_map_doc(
        embedding=embedding, vision=vision, head="exact", target_bpw=4.0
    ))
    recipe_path = tmp_path / "recipe.toml"
    recipe_path.write_text(WIDTH_MAP_RECIPE.format(
        snapshot=snapshot_v128, panel=tiny.PANEL, output=tmp_path / "output", width_map=wm_path, extra=""
    ))
    loaded = cli.Recipe.load(recipe_path)
    fitq2_run.clear_encodes()
    with pytest.MonkeyPatch.context() as patch:
        fitq2_run.prepare(patch, tmp_path / "root")
        result = cli.run(loaded, tmp_path / "root", device="cpu", workers=1, budgets=tiny.BUDGETS)
        encodes = fitq2_run.snapshot_encodes()
    pkg_name, pkg_row = next(iter(result["packages"].items()))
    pkg_dir = Path(pkg_row["output"])
    tensors = json.loads((pkg_dir / fitq2.MANIFEST).read_text())["tensors"]
    addendum = json.loads((pkg_dir / fitq2.ADDENDUM).read_text())

    assert addendum["provenance"]["embedding_encoding"] == want_emb_enc
    assert addendum["provenance"]["vision_encoding"] == want_vis_enc
    assert tensors["lm_head.weight"]["kind"] == "exact"
    assert not any(name == "lm_head" for name, _ in encodes)

    if embedding == "exact":
        assert tensors["model.language_model.embed_tokens.weight"]["kind"] == "exact"
    else:
        assert tensors["model.language_model.embed_tokens.weight"]["kind"] == "int8row"
    if vision == "exact":
        vis_tensors = [r for n, r in tensors.items() if n.startswith("model.visual.")]
        assert vis_tensors and all(r["kind"] == "exact" for r in vis_tensors)
        assert not any(name.startswith("model.visual.") for name, _ in encodes)
    else:
        assert any(name.startswith("model.visual.") for name, _ in encodes)

    (snapshot_v128 / "README.md").write_text("---\nlicense: apache-2.0\n---\n")
    card = fitq2_card.render(pkg_dir, name=pkg_name, source_snapshot=snapshot_v128)
    assert "Vision tower, embeddings" not in card
    if embedding == "int8row":
        assert "| Token embedding (1) | FITQ 2.0 `int8row` (U8 + F16 row scales) |" in card
    else:
        assert "| Token embedding (1) | As in the source (`exact`) |" in card
    if vision == "exact":
        assert "| Vision tower (" in card and "As in the source (`exact`) |" in card
        assert "Every layer is calibrated on the original model's activations." in card
        assert "weight-only" not in card
    else:
        assert "FITQ 2.0 (weight-only, uncalibrated `H = I`):" in card
        assert "quantized vision linear layers are encoded weight-only without calibration (`H = I`)" in card
        assert "Every layer is calibrated on the original model's activations." not in card


def test_real_fork_encode_int8row_vision_plain8_exact_and_heterogeneous_experts(tmp_path, monkeypatch):
    """Real pinned fork FITQ 2.0 encoder on CPU (beam=1) exercising int8row embedding + fq6 vision (H=I)
    + plain8 head + exact core + mixed fq3p5/fq4p5 experts, verified end-to-end by fitq2_verify."""
    quant = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    monkeypatch.setattr(quant, "get_quant_stream", lambda device: torch.cpu.current_stream())
    monkeypatch.setattr(quant, "quant_stream_scope", lambda device: contextlib.nullcontext(torch.cpu.current_stream()))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: torch.cpu.current_stream())
    monkeypatch.setattr(torch.cuda, "stream", torch.cpu.stream)
    monkeypatch.setattr(encode, "FITQ_BEAM", 1)

    g = torch.Generator().manual_seed(9)
    emb_w = torch.randn(64, 128, generator=g, dtype=torch.bfloat16) * 0.2
    emb_w[0].zero_()  # exact-zero row -> SCALE_FLOOR (0x0400)
    emb_w[1].fill_(0.0)
    emb_w[1, 0] = 127.0 * (2.0 ** -18)  # positive subnormal FP16 scale (0x0040)
    emb_w[1, 1] = -64.0 * (2.0 ** -18)
    vis_w = torch.randn(128, 128, generator=g, dtype=torch.bfloat16) * 0.02
    vis5_w = torch.randn(128, 128, generator=g, dtype=torch.bfloat16) * 0.02
    exact_w = torch.randn(128, 128, generator=g, dtype=torch.bfloat16) * 0.02
    exp0_w = torch.randn(128, 128, generator=g, dtype=torch.bfloat16) * 0.02
    exp1_w = torch.randn(128, 128, generator=g, dtype=torch.bfloat16) * 0.02
    head_w = torch.randn(128, 128, generator=g, dtype=torch.bfloat16) * 0.02

    items = [
        fitq2.Int8Row("model.embed_tokens.weight", (64, 128), "embed", -1, "native", "embedding"),
        fitq2.Linear("model.visual.proj.weight", "fq6", (128, 128), "embed", -1, "core", "vision"),
        fitq2.Linear("model.visual.fc.weight", "fq5", (128, 128), "embed", -1, "core", "vision"),
        fitq2.Exact("model.layers.0.self_attn.o_proj.weight", "BF16", (128, 128), "layer-00", 0, "native", "core"),
        fitq2.Linear("model.layers.0.mlp.experts.0.down_proj.weight", "fq3p5", (128, 128), "layer-00", 0, "experts", "expert"),
        fitq2.Linear("model.layers.0.mlp.experts.1.down_proj.weight", "fq4p5", (128, 128), "layer-00", 0, "experts", "expert"),
        fitq2.Linear("lm_head.weight", "plain8", (128, 128), "head", -1, "core", "head"),
    ]
    plan = fitq2.Plan(items, names=dict(embedding="model.embed_tokens.weight", experts="mlp.experts",
                                        head="lm_head.weight", layers="model.layers."),
                      model_type="glm5_next", min_bytes=1)
    codec = encode.Fitq2Codec()
    codec.bind([plan])

    rows_cal = torch.randn(256, 128, generator=g)
    raw_cal = dict(H=rows_cal.T @ rows_cal, count=256, identity_rows=0, finalized=False)
    raw_eye = dict(H=torch.eye(128, dtype=torch.float32), count=1, identity_rows=0, finalized=False)

    # Encode vision linears through CoreEncodes with VISION_ERROR_BARS (proves tight per-width bars pass real beam=1
    # fq6 & fq5 encodes, while a broken fq6 error at 1e-2 fails closed).
    vis_enc = next(encode.CoreEncodes(
        [({"model.visual.proj": vis_w, "model.visual.fc": vis5_w}, raw_eye,
          {"model.visual.proj": (6,), "model.visual.fc": (5,)})],
        "cpu", codecs=(codec,), parallel=False, max_error=calibrate.VISION_ERROR_BARS,
    ).results())[1][codec.name]
    vis_packed, vis_rec = vis_enc["model.visual.proj"].packed[6], vis_enc["model.visual.proj"].metrics[6]
    vis5_packed, vis5_rec = vis_enc["model.visual.fc"].packed[5], vis_enc["model.visual.fc"].metrics[5]
    assert calibrate.VISION_ERROR_BARS[6] <= 5e-3
    with pytest.raises(ValueError, match="training error outside contract"):
        encode._check_training_error("model.visual.proj", codec.name, 6, 1e-2, max_error=calibrate.VISION_ERROR_BARS)
    e0_packed, e0_rec = codec.encode(exp0_w, raw_cal, 3.5, "cpu", name="model.layers.0.mlp.experts.0.down_proj")
    e1_packed, e1_rec = codec.encode(exp1_w, raw_cal, 4.5, "cpu", name="model.layers.0.mlp.experts.1.down_proj")
    h_packed, h_rec = codec.encode(head_w, raw_cal, 8, "cpu", name="lm_head")

    source = SimpleNamespace(repo="org/Real-Model-BF16", revision="a" * 40, snapshot=tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="glm5_next")))
    pkg_adapter = SimpleNamespace(source=source, document=dict(model_type="glm5_next"), assets=(), name="test",
                                  complete=True)
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "out", dict(test="real_fork"),
                                 [f"Real-Model-FITQ2-4bpw-plain8/{f}" for f in plan.files])
    try:
        sink = fitq2.Writer(journal, plan, pkg_adapter, directory="Real-Model-FITQ2-4bpw-plain8", provenance={})
        sc, u8 = fitq2.encode_int8row(emb_w, name="model.embed_tokens.weight")
        assert int(sc.view("<u2")[0]) == 0x0400 and 0 < int(sc.view("<u2")[1]) < 0x0400
        for bad_bits in (0x0000, 0x8000, 0x8001, 0xBC00, 0x7C00, 0x7E00):
            bad_sc = sc.copy()
            bad_sc.view("<u2")[0] = bad_bits
            with pytest.raises(ValueError, match="finite positive FP16"):
                sink.int8row("embed", "model.embed_tokens.weight", bad_sc, u8)
        sink.int8row("embed", "model.embed_tokens.weight", sc, u8)
        sink.core("embed", "model.visual.proj", {6: vis_packed}, {6: dict(vis_rec, module="model.visual.proj", bits=6)})
        sink.core("embed", "model.visual.fc", {5: vis5_packed}, {5: dict(vis5_rec, module="model.visual.fc", bits=5)})
        sink.seal("embed")
        journal.seal("embed")
        sink.exact("layer-00", "model.layers.0.self_attn.o_proj.weight", journaling.tensor_bytes(exact_w))
        sink.experts("layer-00", 0, {
            "model.layers.0.mlp.experts.0.down_proj": e0_packed,
            "model.layers.0.mlp.experts.1.down_proj": e1_packed,
        }, [
            dict(e0_rec, module="model.layers.0.mlp.experts.0.down_proj", bits=3.5),
            dict(e1_rec, module="model.layers.0.mlp.experts.1.down_proj", bits=4.5),
        ])
        sink.seal("layer-00")
        journal.seal("layer-00")
        sink.core("head", "lm_head", {8: h_packed}, {8: dict(h_rec, module="lm_head", bits=8)})
        sink.seal("head")
        journal.seal("head")
        sink.finalize(None)
    finally:
        journal.close()

    report = fitq2_verify.verify(sink.output, name="Real-Model-FITQ2-4bpw-plain8",
                                 fork_decode=fitq2_verify.fork_decoder())
    assert report["status"] == "passed"
    assert report["codes"] == ["fq3p5", "fq4p5", "fq5", "fq6", "plain8"]
    assert any(row.get("code") == "int8row" and row["comparison"] == "int8row-f16-scale-bounds"
               for row in report["decode"])
    addendum = json.loads((sink.output / fitq2.ADDENDUM).read_text())
    assert addendum["provenance"]["embedding_encoding"] == "int8row"
    assert addendum["provenance"]["vision_encoding"] == "weight_only_uncalibrated_H_I"


def test_memory_admission_counts_int8row_vision_device_copies_and_deferred_exact(snapshot_v128, tmp_path):
    """Memory admission accounts for int8row host buffers, 2x device embedding copies (main + heldout),
    vision encoding, and deferred exact tensors."""
    wm_path = _write_json(tmp_path / "map.json", _mixed_map_doc())
    recipe_path = tmp_path / "recipe.toml"
    recipe_path.write_text(WIDTH_MAP_RECIPE.format(
        snapshot=snapshot_v128, panel=tiny.PANEL, output=tmp_path / "out", width_map=wm_path, extra=""
    ))
    loaded = cli.Recipe.load(recipe_path)
    source = sourcing.SnapshotSource(snapshot_v128)
    resolved = cli._resolve_width_map(loaded, glm5_flash.Adapter, source)
    adapter = glm5_flash.Adapter(source, [], core_widths=(6,), expert_bits=4)
    plan = fitq2.Plan.from_adapter(adapter, width_map=resolved)
    assert plan.deferred_exact_bytes() > 0

    emb_ext = adapter.inventory[resolved.embedding_name]
    emb_dev, emb_host = cli._embed_width_map_owners(adapter, resolved, [], plans=[plan])
    assert emb_dev["embed_weights"] == 2 * emb_ext.nbytes
    assert emb_host["int8row_embed"] > 0 and emb_host["vision_stage"] > 0
    assert emb_dev["vision_hessian"] > 0 and emb_dev["vision_encode"] > 0

    # Even with vision='exact' and embedding='int8row', device_owners still charges 2x embed device copies.
    wm_emb_only = width_map.WidthMap.from_dict(_mixed_map_doc(embedding="int8row", vision="exact")).resolve(adapter)
    dev_only, host_only = cli._embed_width_map_owners(adapter, wm_emb_only, [])
    assert dev_only["embed_weights"] == 2 * emb_ext.nbytes
    assert host_only["int8row_embed"] > 0
    assert "vision_hessian" not in dev_only

    # Tiny budget fails closed on embed/vision admission (both unified and discrete device cap).
    with pytest.raises(MemoryError):
        cli._admit_memory(adapter, [], profiles.profile("gb10"), 1, "cpu",
                          dict(mem_available=1 << 20, container_remaining=None),
                          plans=[plan], resolved=resolved)
    with pytest.raises(MemoryError):
        cli._admit_memory(adapter, [], profiles.profile("rtx"), 1, "cpu",
                          dict(mem_available=64 << 30, container_remaining=None,
                               device_free=emb_ext.nbytes, device_cap=emb_ext.nbytes),
                          plans=[plan], resolved=wm_emb_only)


def test_cli_main_audit_width_map_package_name_and_split_outer_vision(snapshot_v128, tmp_path, capsys):
    """CLI ``audit --width-map`` works end-to-end, lists explicit overrides vs map-declared defaults,
    honors ``package_name``, and splits ``embed`` vs ``embed:vision``."""
    wm_path = _write_json(tmp_path / "map.json", _mixed_map_doc())
    recipe_path = tmp_path / "recipe.toml"
    recipe_path.write_text(
        f'adapter = "glm5_flash"\nsource = "{snapshot_v128}"\ncodebooks = ["fitq2"]\n'
        f'core_widths = []\npanel_revision = "{tiny.PANEL}"\noutput = "{tmp_path / "out"}"\n'
        f'package_name = "glm5-flash-tiny-FITQ2-3.9bpw"\n\n'
        '[numerics]\ncovariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"\nhost_class = "gb10"\n'
    )
    cli.main(["audit", "--recipe", str(recipe_path), "--width-map", str(wm_path), "--root", str(tmp_path / "root")])
    raw_out = capsys.readouterr().out
    # Compact top-level summary MUST appear at the very top of stdout before the per-module listing.
    assert raw_out.startswith('{"summary":')
    assert raw_out.index('"summary"') < raw_out.index('"width_map"') < raw_out.index('"explicit_overrides"')
    payload = json.loads(raw_out)
    summary = payload["summary"]
    assert summary["package"] == "glm5-flash-tiny-FITQ2-3.9bpw"
    assert summary["output_bytes"] == payload["output_bytes"]
    assert summary["target_bpw"] == 3.85
    assert summary["expert_bpw"] == payload["width_map"]["expert_bpw"]
    assert summary["blended_bpw"] == payload["width_map"]["blended_bpw"]
    assert summary["embedding_encoding"] == "int8row"
    assert summary["vision_encoding"] == "weight_only_uncalibrated_H_I"
    assert summary["max_layer_codes"] == 3
    assert summary["explicit_override_count"] == len(payload["width_map"]["explicit_overrides"])
    assert summary["defaulted_module_count"] == len(payload["width_map"]["defaulted_modules"])
    assert summary["module_counts"] == payload["width_map"]["module_counts"]
    assert summary["vision_counts"] == payload["width_map"]["vision_counts"]
    assert payload["width_map"]["embedding"] == "int8row"
    assert payload["width_map"]["vision_mode"] == "fq6"
    assert payload["width_map"]["max_layer_codes"] == 3
    assert "model.language_model.layers.0.self_attn.q_proj" in payload["width_map"]["explicit_overrides"]
    assert "model.language_model.layers.1.self_attn.k_proj" in payload["width_map"]["defaulted_modules"]
    assert list(payload["packages"]) == ["glm5-flash-tiny-FITQ2-3.9bpw"]
    with pytest.raises(ValueError, match="package_name"):
        naming.fitq2_width_map_name("test/glm5-flash-tiny", 3.85, core_codes={"fq5", "fq6"},
                                    package_name="Wrong-Model-FITQ2-3.85bpw")

    # Force outer vision split into a separate shard from the int8row embedding.
    source = sourcing.SnapshotSource(snapshot_v128)
    adapter = glm5_flash.Adapter(source, [], core_widths=(6,), expert_bits=4)
    resolved = width_map.WidthMap.load(wm_path).resolve(adapter)
    split_plan = fitq2.Plan.from_adapter(adapter, width_map=resolved, split_outer_vision=True,
                                         min_bytes=1, max_bytes=1)
    emb_shard = split_plan.shard_of["model.language_model.embed_tokens.weight"]
    vis_shards = {split_plan.shard_of[name] for name in resolved.quantized_vision}
    assert emb_shard not in vis_shards
    assert all(split_plan.shard_of[split_plan.sign_of[name]] in vis_shards for name in resolved.quantized_vision)


def test_dense_only_adapter_with_width_map(tmp_path):
    """A dense-only adapter (zero routed experts) resolves and plans mixed dense + int8row width maps cleanly."""
    from mcq.adapters import _template
    snap = tmp_path / "dense_snap"
    snap.mkdir()
    tensors = {
        "model.embed_tokens.weight": torch.zeros(64, 128, dtype=torch.bfloat16),
        "model.layers.0.input_layernorm.weight": torch.ones(128, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
        "model.layers.0.self_attn.o_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
        "model.layers.0.mlp.down_proj.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(128, dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros(128, 128, dtype=torch.bfloat16),
    }
    from safetensors.torch import save_file
    save_file(tensors, snap / "model.safetensors")
    (snap / "config.json").write_text(json.dumps({"model_type": "tiny_dense"}))
    source = sourcing.SnapshotSource(snap)

    class DenseAdapter:
        name = "tiny_dense"
        document = {"model_type": "tiny_dense"}
        layers = 1
        fitq_names = dict(embedding="model.embed_tokens.weight", experts="mlp.experts",
                          head="lm_head.weight", layers="model.layers.")

        def __init__(self, src):
            self.source = src
            self.inventory = src.inventory()

        def units(self):
            return ["embed", "layer-00", "head"]

        def kind(self, unit):
            return unit

        def expert_groups(self, unit):
            return None

        def role(self, name):
            if name in ("model.embed_tokens.weight", "model.layers.0.input_layernorm.weight", "model.norm.weight"):
                return "native"
            return "core"

        def read_plan(self, unit):
            if unit == "embed":
                return [sourcing.ReadUnit("embed/core", (self.inventory["model.embed_tokens.weight"],), unit)]
            if unit == "head":
                return [sourcing.ReadUnit("head/core", (self.inventory["model.norm.weight"],
                                                        self.inventory["lm_head.weight"]), unit)]
            return [sourcing.ReadUnit("layer-00/core", tuple(
                self.inventory[n] for n in (
                    "model.layers.0.input_layernorm.weight",
                    "model.layers.0.self_attn.q_proj.weight",
                    "model.layers.0.self_attn.o_proj.weight",
                    "model.layers.0.mlp.down_proj.weight",
                )), unit)]

        def modules(self, unit):
            if unit == "head":
                return [_template.Module("lm_head", 128, 128, (6,))]
            if unit == "layer-00":
                return [
                    _template.Module("model.layers.0.self_attn.q_proj", 128, 128, (6,)),
                    _template.Module("model.layers.0.self_attn.o_proj", 128, 128, (6,)),
                    _template.Module("model.layers.0.mlp.down_proj", 128, 128, (6,)),
                ]
            return []

    adapter = DenseAdapter(source)
    doc = {
        "format": "qf-widthmap/1",
        "embedding": "int8row",
        "head": "plain8",
        "groups": {
            "model.layers.0.self_attn.q_proj": "fq5",
            "model.layers.0.self_attn.o_proj": "exact",
            "model.layers.0.mlp.down_proj": "fq6",
        },
    }
    wm = width_map.WidthMap.from_dict(doc)
    resolved = wm.resolve(adapter)
    assert resolved.expert_bpw is None
    assert resolved.layer_expert_codes == {}
    assert resolved.embedding == "int8row"
    assert resolved.vision_encoding == "none"
    assert resolved.code_of("model.layers.0.self_attn.q_proj") == "fq5"
    assert resolved.code_of("model.layers.0.self_attn.o_proj") == "exact"
    assert resolved.code_of("lm_head") == "plain8"
    plan = fitq2.Plan.from_adapter(adapter, width_map=resolved)
    assert plan.records["model.embed_tokens.weight"]["kind"] == "int8row"
    assert plan.records["model.layers.0.self_attn.q_proj.weight"]["code"] == "fq5"
    assert plan.records["model.layers.0.self_attn.o_proj.weight"]["kind"] == "exact"
    assert plan.records["lm_head.weight"]["kind"] == "plain8"
    name = naming.fitq2_width_map_name("org/Dense-7B-BF16", resolved.naming_bpw(),
                                        core_codes=resolved.core_codes(adapter))
    assert name.startswith("Dense-7B-FITQ2-") and name.endswith("bpw")
