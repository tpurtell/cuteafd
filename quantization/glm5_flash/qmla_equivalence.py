"""Diagnose the identity content transform on a committed GLM Flash MC pilot bank."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from qmla.capture import _atomic_json, eval_attention_output, load_layer_capture
from qmla.fit import _check_content_equivalence, _relative_l2


def projection_errors(u, weight, gamma, folded_weight):
    """Relative L2 over every expanded K/V channel before output rounding, in FP64."""
    sums = torch.zeros(4, dtype=torch.float64, device=weight.device)
    for tile in u.split(128):
        u64 = tile.double()
        weighted = u64 * gamma
        unrounded = weighted @ weight.T
        native = weighted.bfloat16().double() @ weight.T
        folded = u64 @ folded_weight.T
        sums += torch.stack(((folded - unrounded).square().sum(), unrounded.square().sum(),
                             (folded - native).square().sum(), native.square().sum()))
    if not bool(sums.isfinite().all() & (sums[[1, 3]] > 0).all()):
        raise ValueError("invalid FP64 K/V projection norm")
    return dict(folded_vs_unrounded=float((sums[0] / sums[1]).sqrt()),
                folded_vs_bf16_weighted_rms=float((sums[2] / sums[3]).sqrt()))


@torch.inference_mode()
def diagnose(capture_dir, layer_id, device):
    bank = load_layer_capture(capture_dir, layer_id)
    forward = bank.provenance["capture_forward"]
    expected = dict(repo="wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1",
                    revision="1bca67feffab2747e0e489e571185bc06336ee26",
                    view="original", routed_experts="exl3-k4-mul1")
    if any(forward.get(key) != value for key, value in expected.items()):
        raise ValueError("capture is not from the pinned MC original view")
    geom = bank.geometry
    if (geom.has_rope or geom.kind != "dsa" or geom.kv_lora_rank != 512
            or [len(bank.train), len(bank.val), len(bank.test)] != [16, 4, 4]
            or not bank.params.attention_arithmetic.startswith("bf16_")):
        raise ValueError("expected a GLM Flash NoPE native BF16 pilot layer and its 16/4/4 split")
    manifest = json.loads((capture_dir / f"layer-{layer_id:04d}.json").read_bytes())
    params = bank.params.to(device)
    rank = geom.kv_lora_rank
    identity = torch.eye(rank, device=device)
    scale = torch.ones(rank, device=device)
    gamma = params.kv_norm_weight.double()
    weight = params.kv_b_weight.double()
    folded = weight * gamma
    rows = []
    for saved in bank.val:
        seq = saved.to(device)
        native = eval_attention_output(seq, params, geom)
        native_replay_error = _relative_l2(native, seq.ref_output)
        # Run the very same function fit_content_layer uses, once per validation sequence
        # to retain the origin of the max and the production native attention rounding.
        fit_error = _check_content_equivalence((seq,), params, geom, identity, scale)
        if not math.isfinite(fit_error) or not math.isfinite(native_replay_error):
            raise ValueError(f"non-finite attention error for {seq.seq_id}")
        rows.append(dict(seq_id=seq.seq_id, tokens=seq.seq_len,
                         native_replay_vs_native_capture_rel_l2=native_replay_error,
                         folded_identity_vs_native_capture_rel_l2=fit_error,
                         fp64_projection_rel_l2=projection_errors(seq.u, weight, gamma, folded)))
    limit = 1e-5
    maximum = max(row["folded_identity_vs_native_capture_rel_l2"] for row in rows)
    return dict(status="passed" if maximum < limit else "failed", quantization_off=True,
                transform="R=I, S=1", split="val", layer_id=layer_id, capture_forward=forward,
                capture_xxh3_128=manifest["payload"]["xxh3_128"],
                attention_arithmetic=params.attention_arithmetic,
                max_folded_identity_vs_native_capture_rel_l2=maximum, strict_limit=limit, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = diagnose(args.captures, args.layer, args.device)
    _atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
