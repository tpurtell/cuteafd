"""``mcq fitq2-card`` (#1065): a FITQ 2.0 package's model card from its own files. A synthetic package shaped like the
#1040 Qwen4 3bpw package renders the card that publish carried (wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw), byte for
byte; the fidelity line comes only from a receipt of exactly this package; release accepts the card it writes."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import cli, fitq2_card, release  # noqa: E402

REPO, REVISION = "Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"
NAME = "Qwen4-35B-A3B-FITQ2-3bpw"
SIBLINGS = {n: "wrldsuksgo2mars/" + n for n in ("Qwen4-35B-A3B-FITQ2-4bpw", "Qwen4-35B-A3B-FITQ2-K3.5")}
WEIGHTS = "ea617432cc96df5ae957735b4847f516aa1f14790cac0afc93f845226dff8fb7"
SOURCE_README = "---\nlibrary_name: transformers\nlicense: apache-2.0\npipeline_tag: image-text-to-text\n---\n\n# Qwen4\n"
PROVENANCE = dict(
    activations="original", expert_bits=3, tool=dict(commit="5e86ad74ba0ead1f3d33fe447cf2769e7162e50b", dirty=False),
    fork=dict(revision="7ea496aedddaeb191e757e58518ea4f8f7fa2412"),
    dataset=dict(repo_id="wrldsuksgo2mars/agentic-quant-panel-v3", revision="e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99"),
    components=dict(agentic=dict(count=1426, tokens=1135459), exl3_standard=dict(count=250, tokens=512000),
                    long_context=dict(count=12, tokens=251341, mode="full")),
    contract=dict(covariance="fp32-products-k128-fp64-sum-fp32-storage-v1"))
# The card of the #1040 publish, as on the Hub (README.md of wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw).
PUBLISHED = r"""
---
library_name: cuteafd
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
datasets:
- wrldsuksgo2mars/agentic-quant-panel-v3
tags:
- fitq
- fitq2
- quantized
- mixture-of-experts
- qwen4_moe
---

# Qwen4-35B-A3B FITQ2 3bpw

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) with its routed experts in FITQ 2.0 at exactly 3.000000 bits per weight, half of the expert matrices in the `fq2p5` code and half in `fq3p5`. The dense core is one FITQ 2.0 `fq6` core. Weights: 10 safetensors files, 37.25 GB.

Built for [cuteafd](https://github.com/tpurtell/cuteafd). **Loading it needs CuteAFD's FITQ 2.0 loader.** FITQ 2.0 stores packed codes in a standard safetensors container, described by `fitq_manifest.json` and `cuteafd.json`. Transformers, vLLM and other runtimes cannot load this repository.

**Engine fidelity is not measured yet.** This card makes no quality claim.

Siblings from the same encode: [Qwen4-35B-A3B-FITQ2-4bpw](https://huggingface.co/wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw), [Qwen4-35B-A3B-FITQ2-K3.5](https://huggingface.co/wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3.5).

## What is encoded how

| Part | Encoding |
| --- | --- |
| Routed experts: 40 layers and the MTP layer, 256 experts each, gate/up/down (31,488 matrices) | FITQ 2.0: `fq2p5` × 15,744 and `fq3p5` × 15,744 matrices (half and half); mean 3.000000 bpw |
| Dense core linear layers (260 matrices) and `lm_head` | FITQ 2.0 `fq6`: one core |
| Vision tower, embeddings, routers, norms and other small tensors (996) | As in the source |
| Per-layer n-gram embedding (PLE) tables (128) | As in the source |

Every quantized matrix carries input signs (±1) and FP32 row scales, with a 128-wide rotation.

## File layout

Each file holds whole layers; the experts and the core never share a file.

| File | Holds |
| --- | --- |
| `model-00001-of-00010.safetensors` | The `fq6` core and head, the vision tower and every tensor kept as in the source except the PLE tables |
| `model-00002-of-00010.safetensors` | Routed experts of layers 0–13, with their input signs |
| `model-00003-of-00010.safetensors` | Routed experts of layers 14–27, with their input signs |
| `model-00004-of-00010.safetensors` | Routed experts of layers 28–39, with their input signs |
| `model-00005-of-00010.safetensors` | Routed experts of the MTP layer |
| `model-00006-of-00010 to model-00010-of-00010` | The PLE tables |
| `reply-ref-00001-of-00001.safetensors` | The reply reference: each routed layer's expert input means from calibration (F32) |
| `fitq_manifest.json`, `cuteafd.json` | The FITQ 2.0 manifest (every tensor's code, shape, file and parts) and the package addendum (source, family, reply reference) |
| `model.safetensors.index.json`, `config.json`, tokenizer and processor files | As the source has them, the index naming the packed parts |
| `per-module-errors.csv` | Quantization error per module |

## How it was made

- **Source:** `Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8` (BF16).
- **Tool:** cuteafd's MCQ (`quantization/mcq`), commit `5e86ad74`, with the [tpurtell/GPTQModel](https://github.com/tpurtell/GPTQModel) FITQ 2.0 encoder at `7ea496ae`. One encode wrote all three siblings.
- **Calibration:** [wrldsuksgo2mars/agentic-quant-panel-v3](https://huggingface.co/datasets/wrldsuksgo2mars/agentic-quant-panel-v3) at `e3ac6ee6`: 1,426 agentic records (1,135,459 tokens), 250 standard-pack records (512,000 tokens) and 12 long documents taken whole (251,341 tokens), 1,898,800 tokens in all. Every layer is calibrated on the original model's activations.
- **Covariance contract:** `fp32-products-k128-fp64-sum-fp32-storage-v1`.

## License

Qwen4-35B-A3B's own license (Apache 2.0) applies; see `LICENSE`. This repository changes only the weight encoding.
"""[1:]


def packed(code, shape, shard, layer, role):
    return dict(kind="packed", code=code, shape=shape, shard=shard, layer=layer, role=role, rot_in=128, rot_out=128)


def qwen4_like(tmp_path, *, codes=("fq2p5", "fq3p5"), name=NAME):
    """The #1040 3bpw package's structure: 40 layers + MTP of 256 experts, a 260-matrix fq6 core and head, 996 native
    tensors (with a vision tower), 128 PLE tables in five files, the reply reference, 10 files of 37.25 GB."""
    package = tmp_path / name
    package.mkdir(parents=True)
    groups = ["core", "experts", "experts", "experts", "mtp"] + ["tables"] * 5
    sizes = [4246142976, 4277911552] + [3592942019] * 8
    sizes[-1] += 37254856704 - sum(sizes)
    shards = [dict(file=f"model-{i + 1:05d}-of-00010.safetensors", bytes=size, group=group, sha256="0" * 64,
                   data_offset=0) for i, (group, size) in enumerate(zip(groups, sizes))]
    tensors = {}
    for layer in range(41):
        shard = 1 if layer < 14 else 2 if layer < 28 else 3 if layer < 40 else 4
        prefix = f"model.language_model.layers.{layer}." if layer < 40 else "mtp.layers.0."
        for expert in range(256):
            code = codes[expert % len(codes)]
            for projection, shape in (("gate", [512, 2048]), ("up", [512, 2048]), ("down", [2048, 512])):
                tensors[f"{prefix}mlp.experts.{expert}.{projection}_proj.weight"] = packed(code, shape, shard, layer,
                                                                                           "expert")
        tensors[f"L{layer}.in.experts.k2048"] = dict(kind="signs", role="signs", shard=shard, layer=layer, shape=[2048])
        if layer < 40:
            tensors[f"L{layer}.in.core.k2048"] = dict(kind="signs", role="signs", shard=0, layer=layer, shape=[2048])
    for i in range(260):
        tensors[f"model.language_model.layers.{i % 40}.core.{i}.weight"] = packed("fq6", [2048, 2048], 0, i % 40, "core")
    tensors["lm_head.weight"] = packed("fq6", [248320, 2048], 0, -1, "head")
    for i in range(996):
        native = f"model.visual.blocks.{i}.weight" if i < 400 else f"model.language_model.norm.{i}.weight"
        tensors[native] = dict(kind="exact", role="native", shard=0, layer=-1, dtype="BF16", shape=[8])
    for i in range(128):
        tensors[f"model.language_model.layers.1.ple.shard_{i}.weight"] = dict(
            kind="exact", role="table", shard=5 + i % 5, layer=1, dtype="BF16", shape=[8])
    (package / "fitq_manifest.json").write_text(json.dumps(dict(
        format="FITQ", version=2, tile_order="input_major", tensors=tensors,
        meta=dict(shards=shards, weights_sha256=WEIGHTS))))
    (package / "cuteafd.json").write_text(json.dumps(dict(
        schema="cuteafd-fitq-v1", source=dict(repo=REPO, revision=REVISION), base=dict(weights_sha256=WEIGHTS),
        family="qwen4_moe", provenance=dict(PROVENANCE, expert_bits=3 if len(codes) > 1 else 3.5),
        reply_ref=dict(file="reply-ref-00001-of-00001.safetensors"))))
    (package / "config.json").write_text(json.dumps(dict(model_type="qwen4_moe", vision_config={},
                                                         text_config=dict(dtype="bfloat16"))))
    for file in ("LICENSE", "preprocessor_config.json", "per-module-errors.csv", "model.safetensors.index.json"):
        (package / file).write_text("{}\n")
    snapshot = tmp_path / f"hub/models--Qwen--Qwen4-35B-A3B/snapshots/{REVISION}"
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "README.md").write_text(SOURCE_README)
    return package, snapshot


def test_the_card_mirrors_the_1040_publish_byte_for_byte(tmp_path):
    package, snapshot = qwen4_like(tmp_path)
    assert fitq2_card.render(package, name=NAME, siblings=SIBLINGS, source_snapshot=snapshot) == PUBLISHED


def test_a_one_code_package_has_its_exact_width_and_no_mean(tmp_path):
    name = "Qwen4-35B-A3B-FITQ2-K3.5"
    package, snapshot = qwen4_like(tmp_path, codes=("fq3p5",), name=name)
    text = fitq2_card.render(package, name=name, siblings={}, source_snapshot=snapshot)
    assert ("with its routed experts in FITQ 2.0 at 3.500000 bits per weight, every expert matrix in the one code "
            "`fq3p5`. The dense core is one FITQ 2.0 `fq6` core.") in text
    assert "| FITQ 2.0: `fq3p5` × 31,488 matrices (one code); 3.500000 bpw |" in text
    assert "Siblings" not in text and "One encode wrote" not in text


def test_an_uneven_three_code_mix_states_each_count_and_the_exact_mean(tmp_path):
    name = "Qwen4-35B-A3B-FITQ2-1.5bpw"
    package, snapshot = qwen4_like(tmp_path, codes=("fq1p25", "fq1p75", "fq2", "fq1p25"), name=name)
    text = fitq2_card.render(package, name=name, siblings={}, source_snapshot=snapshot)
    # 2 of 4 experts in fq1p25, one each in fq1p75 and fq2: (2 * 1.25 + 1.75 + 2) / 4 = 1.5625 bpw, not the target 3.
    assert "at 1.562500 bits per weight, the expert matrices in `fq1p25` (15,744), `fq1p75` (7,872) and `fq2` (7,872)" in text
    assert "FITQ 2.0: `fq1p25` × 15,744, `fq1p75` × 7,872 and `fq2` × 7,872 matrices; mean 1.562500 bpw" in text


def test_fidelity_comes_only_from_a_receipt_of_this_package(tmp_path):
    package, snapshot = qwen4_like(tmp_path)
    receipt = tmp_path / "fidelity.json"
    receipt.write_text(json.dumps(dict(package=NAME, weights_sha256=WEIGHTS, summary="Standard tier: KL 0.012.")))
    text = fitq2_card.render(package, name=NAME, siblings=SIBLINGS, source_snapshot=snapshot, fidelity=receipt)
    assert "**Engine fidelity:** Standard tier: KL 0.012." in text and "not measured yet" not in text
    for bad in (dict(package="Qwen4-35B-A3B-FITQ2-4bpw", weights_sha256=WEIGHTS, summary="x"),
                dict(package=NAME, weights_sha256="0" * 64, summary="x"),
                dict(package=NAME, weights_sha256=WEIGHTS, summary=""),
                dict(package=NAME, weights_sha256=WEIGHTS, summary="two\nlines")):
        receipt.write_text(json.dumps(bad))
        with pytest.raises(fitq2_card.CardError, match="fidelity receipt"):
            fitq2_card.render(package, name=NAME, siblings=SIBLINGS, source_snapshot=snapshot, fidelity=receipt)


def test_the_card_names_the_package_fitq2_only_and_needs_the_source_license(tmp_path):
    package, snapshot = qwen4_like(tmp_path)
    for name in ("Qwen4-35B-A3B-FITQ2-3bpw-MC", "Qwen4-35B-A3B-FITQp-K3-4M3P25-MC", "Other-FITQ2-3bpw"):
        with pytest.raises(fitq2_card.CardError, match="FITQ2"):
            fitq2_card.render(package, name=name, siblings=SIBLINGS, source_snapshot=snapshot)
    (snapshot / "README.md").write_text("---\nlibrary_name: transformers\n---\n")
    with pytest.raises(fitq2_card.CardError, match="no license"):
        fitq2_card.render(package, name=NAME, siblings=SIBLINGS, source_snapshot=snapshot)


def test_release_accepts_the_card_it_writes_and_the_cli_writes_it(tmp_path, capsys):
    package, snapshot = qwen4_like(tmp_path)
    root = tmp_path / "root"
    root.mkdir()
    packages = {NAME: dict(output=str(package), repo="wrldsuksgo2mars/" + NAME),
                **{n: dict(output=str(tmp_path / n), repo=r) for n, r in SIBLINGS.items()}}
    (root / "run.json").write_text(json.dumps(dict(status="complete", packages=packages)))
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(f'source = "{snapshot}"\n')
    card = tmp_path / "cards" / f"{NAME}.md"
    cli.main(["fitq2-card", "--recipe", str(recipe), "--root", str(root), "--package", NAME, "--card", str(card)])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "written" and result["fidelity"] == "not measured yet"
    assert card.read_text() == PUBLISHED
    release.check_card(card, package, NAME)
    with pytest.raises(SystemExit):
        cli.main(["fitq2-card", "--recipe", str(recipe), "--root", str(root), "--package", NAME])


@pytest.mark.parametrize("other", ["another-revision", "another-model", "not-a-snapshot", "symlink-to-another"])
def test_the_license_comes_only_from_the_snapshot_of_the_packages_own_source(tmp_path, other):
    package, snapshot = qwen4_like(tmp_path)
    hub = tmp_path / "hub"
    wrong = {"another-revision": hub / "models--Qwen--Qwen4-35B-A3B/snapshots" / ("f" * 40),
             "another-model": hub / f"models--Qwen--Qwen4-80B-A3B/snapshots/{REVISION}",
             "not-a-snapshot": tmp_path / "copies" / REVISION,
             "symlink-to-another": hub / f"models--org--Other/snapshots/{REVISION}"}[other]
    wrong.mkdir(parents=True)
    (wrong / "README.md").write_text(SOURCE_README.replace("apache-2.0", "other"))
    source = wrong
    if other == "symlink-to-another":     # a path named like the source that resolves to another model
        source = tmp_path / f"alias/models--Qwen--Qwen4-35B-A3B/snapshots/{REVISION}"
        source.parent.mkdir(parents=True)
        source.symlink_to(wrong)
    with pytest.raises(fitq2_card.CardError, match="is not Qwen/Qwen4-35B-A3B@"):
        fitq2_card.render(package, name=NAME, siblings=SIBLINGS, source_snapshot=source)


def test_panel_v5_card_keeps_the_verified_name_for_fidelity(tmp_path):
    name = "Qwen4-35B-A3B-FITQ2-K3"
    package, snapshot = qwen4_like(tmp_path, codes=("fq3",), name=name)
    repo = "org/" + name + "-cal-v5"
    fidelity = tmp_path / "fidelity.json"
    fidelity.write_text(json.dumps(dict(package=name, weights_sha256=WEIGHTS, summary="Generated rows passed.")))
    with pytest.raises(fitq2_card.CardError, match="pinned Qwen4"):
        fitq2_card.render(package, name=name, source_snapshot=snapshot, publication_repo=repo)
    path = package / "cuteafd.json"
    document = json.loads(path.read_text())
    document["provenance"] = dict(codebook="fitq2", recipe=dict(panel_revision="c3b001922ca68309bc32a7a3a2e56aa3"))
    path.write_text(json.dumps(document))
    text = fitq2_card.render(package, name=name, source_snapshot=snapshot, publication_repo=repo, fidelity=fidelity)
    assert "# Qwen4-35B-A3B FITQ2 K3-cal-v5\n" in text
    assert "datasets:\n- wrldsuksgo2mars/agentic-quant-panel-v5\n" in text
    assert "Panel v5" in text and "Generated rows passed." in text
    assert "Siblings" not in text


def native_v5_provenance():
    return dict(
        schema="cuteafd-mcq-v1",
        identity="9a275c65fb933523a77ae63981aa845f",
        codebook="fitq2",
        expert_bits=3,
        activations="original",
        source=dict(repo=REPO, revision=REVISION),
        tool=dict(commit="4c86ea9940da9eabf5b7509402df0fad777a9ed9", dirty=False),
        fork=dict(revision="bc982122b6f787bc1579e30c86780741a9597f91"),
        dataset=dict(
            repo_id="wrldsuksgo2mars/agentic-quant-panel-v5",
            revision="daf732cd9b1e0181b2326a75f49f334f82c7ec2f",
            sha256sums_sha256="6c864821bf893a6b2956c39ff99713ecc89ef15a01d8ed32360b64c00dc2dffe",
            manifest_sha256="96e1d8310bfdd1089ebf7d4f2fa02b78fcceda436892bd53a19e55a4f022acf4",
        ),
        components=dict(
            chat=dict(count=620, tokens=278861),
            code=dict(count=40, tokens=319884),
            exam=dict(count=259, tokens=239769),
            long_context=dict(count=10, tokens=245106),
            multilingual=dict(count=676, tokens=199994),
            raw=dict(count=197, tokens=159899),
            structured=dict(count=366, tokens=259966),
            tools=dict(count=154, tokens=300195),
        ),
        recipe=dict(
            activations="original",
            adapter="qwen4_moe",
            codebooks=["fitq2"],
            core_code="fq6",
            core_widths=[],
            expert_bits=3,
            expert_target=[3],
            expert_widths=[[3]],
            long_context="full",
            panel_revision="daf732cd9b1e0181b2326a75f49f334f82c7ec2f",
        ),
        chat=dict(preserve_thinking=True, reasoning_effort="high", tokenize=True, add_generation_prompt=True,
                  return_dict=False, padding=False, truncation=False, tools=[]),
        contract=dict(covariance="fp32-products-k128-fp64-sum-fp32-storage-v1"),
    )


def native_v5_reply_ref():
    return dict(
        file="reply-ref-00001-of-00001.safetensors",
        source=dict(repo=REPO, revision=REVISION),
        calibration=dict(
            dataset=dict(
                repo_id="wrldsuksgo2mars/agentic-quant-panel-v5",
                revision="daf732cd9b1e0181b2326a75f49f334f82c7ec2f",
                sha256sums_sha256="6c864821bf893a6b2956c39ff99713ecc89ef15a01d8ed32360b64c00dc2dffe",
            ),
            tokens=2003674,
        ),
    )


def test_native_panel_v5_card_renders_full_provenance_and_keeps_fidelity_name(tmp_path):
    name = "Qwen4-35B-A3B-FITQ2-K3"
    package, snapshot = qwen4_like(tmp_path, codes=("fq3",), name=name)
    path = package / "cuteafd.json"
    document = json.loads(path.read_text())
    document["provenance"] = native_v5_provenance()
    document["reply_ref"] = native_v5_reply_ref()
    path.write_text(json.dumps(document))
    repo = "wrldsuksgo2mars/" + name + "-cal-v5"
    fidelity = tmp_path / "fidelity.json"
    fidelity.write_text(json.dumps(dict(package=name, weights_sha256=WEIGHTS, summary="Generated rows passed.")))
    text = fitq2_card.render(package, name=name, source_snapshot=snapshot, publication_repo=repo, fidelity=fidelity)
    assert "# Qwen4-35B-A3B FITQ2 K3-cal-v5\n" in text
    assert "datasets:\n- wrldsuksgo2mars/agentic-quant-panel-v5\n" in text
    assert "commit `4c86ea99`" in text and "encoder at `bc982122`" in text
    assert "[wrldsuksgo2mars/agentic-quant-panel-v5](https://huggingface.co/datasets/wrldsuksgo2mars/agentic-quant-panel-v5) at `daf732cd`" in text
    assert "10 long documents taken whole (245,106 tokens)" in text
    assert "2,003,674 tokens in all. Every layer is calibrated on the original model's activations." in text
    assert "`preserve_thinking=true`, `reasoning_effort=\"high\"`" in text
    assert "Generated rows passed." in text
    card = tmp_path / "card.md"
    card.write_text(text)
    release.check_card(card, package, name)


@pytest.mark.parametrize("failure", [
    "dirty-true", "dirty-missing", "dirty-int", "bad-tool-commit",
    "wrong-source-rev", "prov-source-mismatch", "wrong-dataset-repo", "wrong-dataset-rev",
    "wrong-sha256sums", "wrong-manifest-sha", "missing-manifest-sha", "extra-dataset-key",
    "wrong-recipe-rev", "hybrid-curve-with-dataset", "wrong-adapter", "wrong-long-context",
    "missing-component", "extra-component", "wrong-token-total", "wrong-record-total", "bool-count",
    "bad-identity", "wrong-schema", "wrong-activations",
    "wrong-reply-ref-dataset", "wrong-reply-ref-tokens", "legacy-curve-dirty",
])
def test_native_panel_v5_rejects_unpinned_or_dirty_provenance(tmp_path, failure):
    from mcq import naming
    name = "Qwen4-35B-A3B-FITQ2-K3"
    package, snapshot = qwen4_like(tmp_path, codes=("fq3",), name=name)
    path = package / "cuteafd.json"
    document = json.loads(path.read_text())
    prov = native_v5_provenance()
    reply_ref = native_v5_reply_ref()
    if failure == "dirty-true":
        prov["tool"]["dirty"] = True
    elif failure == "dirty-missing":
        del prov["tool"]["dirty"]
    elif failure == "dirty-int":
        prov["tool"]["dirty"] = 0
    elif failure == "bad-tool-commit":
        prov["tool"]["commit"] = "short"
    elif failure == "wrong-source-rev":
        document["source"]["revision"] = "d" * 40
    elif failure == "prov-source-mismatch":
        prov["source"]["revision"] = "d" * 40
    elif failure == "wrong-dataset-repo":
        prov["dataset"]["repo_id"] = "other/agentic-quant-panel-v5"
    elif failure == "wrong-dataset-rev":
        prov["dataset"]["revision"] = "e" * 40
    elif failure == "wrong-sha256sums":
        prov["dataset"]["sha256sums_sha256"] = "0" * 64
    elif failure == "wrong-manifest-sha":
        prov["dataset"]["manifest_sha256"] = "0" * 64
    elif failure == "missing-manifest-sha":
        del prov["dataset"]["manifest_sha256"]
    elif failure == "extra-dataset-key":
        prov["dataset"]["extra"] = "unexpected"
    elif failure == "wrong-recipe-rev":
        prov["recipe"]["panel_revision"] = "e" * 40
    elif failure == "hybrid-curve-with-dataset":
        prov["recipe"]["panel_revision"] = naming.PANEL_V5_CURVE
    elif failure == "wrong-adapter":
        prov["recipe"]["adapter"] = "glm5_moe"
    elif failure == "wrong-long-context":
        prov["recipe"]["long_context"] = "windowed"
    elif failure == "missing-component":
        del prov["components"]["multilingual"]
    elif failure == "extra-component":
        prov["components"]["local_code"] = dict(count=1, tokens=1)
    elif failure == "wrong-token-total":
        prov["components"]["chat"]["tokens"] -= 1
    elif failure == "wrong-record-total":
        prov["components"]["chat"]["count"] -= 1
    elif failure == "bool-count":
        prov["components"]["chat"]["count"] = True
    elif failure == "bad-identity":
        prov["identity"] = "not-32-hex"
    elif failure == "wrong-schema":
        prov["schema"] = "other"
    elif failure == "wrong-activations":
        prov["activations"] = "quantized"
    elif failure == "wrong-reply-ref-dataset":
        reply_ref["calibration"]["dataset"]["repo_id"] = "wrldsuksgo2mars/agentic-quant-panel-v3"
    elif failure == "wrong-reply-ref-tokens":
        reply_ref["calibration"]["tokens"] = 1898800
    elif failure == "legacy-curve-dirty":
        prov = dict(codebook="fitq2", recipe=dict(panel_revision=naming.PANEL_V5_CURVE),
                    tool=dict(commit="3e40e0365930f0a873454605e401d2f794c3c59f", dirty=True))
    document["provenance"] = prov
    document["reply_ref"] = reply_ref
    path.write_text(json.dumps(document))
    assert naming.panel_v5_provenance_kind(document) is None
    with pytest.raises(fitq2_card.CardError, match="pinned Qwen4"):
        fitq2_card.render(package, name=name, source_snapshot=snapshot,
                          publication_repo="wrldsuksgo2mars/" + name + "-cal-v5")


@pytest.mark.parametrize("bad_packages", [[NAME], NAME])
def test_fitq2_card_cli_refuses_non_dict_packages(tmp_path, bad_packages):
    root = tmp_path / "root"
    root.mkdir()
    (root / "run.json").write_text(json.dumps(dict(status="complete", packages=bad_packages)))
    recipe = tmp_path / "recipe.toml"
    recipe.write_text('source = "/nonexistent"\n')
    with pytest.raises(fitq2_card.CardError, match="complete run with the package"):
        cli.main(["fitq2-card", "--recipe", str(recipe), "--root", str(root), "--package", NAME,
                  "--card", str(tmp_path / "card.md")])
