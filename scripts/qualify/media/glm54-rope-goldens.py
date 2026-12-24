#!/usr/bin/env python3
"""Rotary-position goldens for GLM-5.4, from the pinned transformers model file.

Executes the reference's own functions unchanged (extracted by AST, so the model
package is not imported): `get_rope_index` for prompts, `compute_3d_position_ids`
for generated rows, and the rotary embedding's axes, frequencies and angles.
The Rust side is `cuteafd_loader_io::media::rope`. CPU only, dev container:

  python3 scripts/qualify/media/glm54-rope-goldens.py --modeling modeling_glm_loop.py \
      --output scripts/fixtures/glm54-rope-positions.json
"""
import argparse
import ast
import hashlib
import itertools
import json
import pathlib
import types

import torch

MODELING_SHA256 = "2d5160fcabc47d26b7e97d932111cf12a40b8d9313cbbb87d2f096cf7063b413"
IMAGE, BEGIN, END, TEXT = 154854, 154830, 154831, 1000
SECTION, THETA, HEAD_DIM = [8, 12, 12], 8_000_000, 64
SHOWN_ROWS = 96  # longer prompts are pinned by hash only


def reference(path, wanted):
    """The named methods, undecorated except for staticmethod, on one bare class."""
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != MODELING_SHA256:
        raise SystemExit(f"modeling file differs from the pin: {digest}")
    body = []
    for cls in (node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)):
        for node in cls.body:
            if isinstance(node, ast.FunctionDef) and (cls.name, node.name) in wanted:
                node.decorator_list = [d for d in node.decorator_list
                                       if isinstance(d, ast.Name) and d.id == "staticmethod"]
                body.append(node)
    assert len(body) == len(wanted)
    module = ast.Module(body=[ast.ImportFrom("__future__", [ast.alias("annotations")], 0),
        ast.ClassDef(name="Reference", bases=[], keywords=[], body=body, decorator_list=[])], type_ignores=[])
    env = {"torch": torch, "itertools": itertools}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return env["Reference"]()


def layouts():
    """name -> (leading text, merged image grids, text between images, trailing text)."""
    odd = [(1, 16), (16, 1), (3, 7), (7, 3), (5, 5), (13, 29), (4, 4)]
    cases = {"text-only": (37, [], 0, 0)}
    for height, width in odd:
        cases[f"one-{height}x{width}"] = (5, [(height, width)], 0, 9)
    cases["image-at-start"] = (0, [(3, 6)], 0, 4)
    cases["image-at-end"] = (4, [(6, 3)], 0, 0)
    cases["only-an-image"] = (0, [(4, 5)], 0, 0)
    cases["two-adjacent"] = (2, [(4, 6), (6, 4)], 0, 3)
    cases["three-with-text"] = (11, [(2, 9), (9, 2), (5, 4)], 6, 13)
    cases["same-twice"] = (1, [(4, 4), (4, 4)], 1, 1)
    cases["sixteen"] = (3, [(1 + i % 5, 16 - i) for i in range(16)], 2, 5)
    cases["largest-80x100"] = (700, [(80, 100)], 0, 40)
    cases["largest-wide-1x8000"] = (3, [(1, 8000)], 0, 3)
    cases["two-largest"] = (17, [(100, 80), (89, 89)], 5, 21)
    return cases


def prompt(lead, grids, between, trail):
    ids, spans = [TEXT] * lead, []
    for i, (height, width) in enumerate(grids):
        ids += [TEXT] * (between if i else 0) + [BEGIN]
        spans.append({"start": len(ids), "grid": [1, 2 * height, 2 * width]})
        ids += [IMAGE] * (height * width) + [END]
    return ids + [TEXT] * trail, spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modeling", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    model, rotary = "GlmLoopModel", "GlmLoopRotaryEmbedding"
    ref = reference(args.modeling, {
        (model, "get_vision_position_ids"), (model, "get_rope_index"), (model, "compute_3d_position_ids"),
        (rotary, "compute_default_rope_parameters"), (rotary, "compute_mrope_axes")})
    ref.config = types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2))
    cases = []
    for name, layout in layouts().items():
        ids, images = prompt(*layout)
        tokens = torch.tensor([ids])
        grids = torch.tensor([image["grid"] for image in images]) if images else None
        ref.rope_deltas = None
        types_ = (tokens == IMAGE).int()
        if images:
            positions = ref.compute_3d_position_ids(tokens, None, image_grid_thw=grids, mm_token_type_ids=types_)
        else:
            positions, ref.rope_deltas = ref.get_rope_index(tokens, types_)
        cache = types.SimpleNamespace(get_seq_length=lambda n=len(ids): n)
        after = ref.compute_3d_position_ids(None, torch.empty(1, 5, 1), cache=cache)
        rows = positions[:, 0].T.to(torch.int32)
        case = {"name": name, "length": len(ids), "images": images, "delta": int(ref.rope_deltas),
                "generated": after[:, 0].T.tolist(),
                "sha256": hashlib.sha256(rows.contiguous().numpy().astype("<i4").tobytes()).hexdigest()}
        if len(ids) <= SHOWN_ROWS:
            case["positions"] = rows.tolist()
        cases.append(case)
    # Unequal T, H and W, so that each pair's axis is visible in its angle.
    config = types.SimpleNamespace(rope_parameters={"rope_theta": THETA}, head_dim=HEAD_DIM)
    inv_freq, _ = ref.compute_default_rope_parameters(config)
    axes = ref.compute_mrope_axes(SECTION)
    points = [[0, 1, 2], [700, 779, 731], [5, 5, 5], [1_000_003, 1_000_050, 1_000_111]]
    angles = [(torch.tensor(point)[axes].float() * inv_freq) for point in points]
    bits = lambda t: [int(v) for v in t.view(torch.int32)]
    # The reference embedding must give the same choice after its gather.
    for point, angle in zip(points, angles):
        freqs = torch.tensor(point)[:, None].float() * inv_freq
        assert torch.equal(freqs.gather(0, axes[None])[0], angle)
    document = {"modeling_sha256": MODELING_SHA256, "image_token": IMAGE, "text_token": TEXT,
        "begin": BEGIN, "end": END, "mrope_section": SECTION, "axes": axes.tolist(),
        "inv_freq_bits": bits(inv_freq), "points": points, "angle_bits": [bits(a) for a in angles],
        "cases": cases}
    text = json.dumps(document, separators=(",", ":")).replace('{"name"', '\n{"name"')
    args.output.write_text(text + "\n")
    print(f"{len(cases)} prompts -> {args.output}")


if __name__ == "__main__":
    main()
