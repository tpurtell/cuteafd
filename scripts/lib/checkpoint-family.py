#!/usr/bin/env python3
"""The launch family table: which family a checkpoint is, and which decoder
layers carry routed experts.

  checkpoint-family.py CONFIG_JSON   -> "FAMILY MODEL_TYPE FIRST_LAYER LAST_LAYER"

FAMILY is the long family id (deepseek_v41, deepseek_v4, glm5, glm5_flash, glm54,
mimo_v2, qwen4, qwen3_5, step5, kimi_k3, muse_spark, muse_glimmer, mistral_large4, minimax_m3, ling33). The Spark ranks serve routed experts on [FIRST, LAST]
(LAST -1: through the end); MTP/nextn layers past the decoder stay off them for
GLM 5.3 Flash and Qwen 3.8, whose serve paths do not run their MTP heads.

The layer patterns are read as the runtimes' config readers read them
(cuteafd-loader families/*/config.rs, plan/launch.rs): both spellings of a
pattern, each covering exactly every layer, agreeing when both are present.
rust/crates/cuteafd-loader/tests/fixtures/launch-families.json holds the cases
both implementations are checked against.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

FAMILIES = {
    "deepseek_v41": "deepseek_v41",
    "deepseek_v4": "deepseek_v4",
    "glm_moe_dsa": "glm5",
    "glm5_next": "glm5_flash",
    "glm_loop": "glm54",
    "mimo_v2_flash": "mimo_v2",
    "mimo_v2": "mimo_v2",
    "qwen4_exp": "qwen4",
    "qwen4_moe": "qwen4_moe",
    "qwen3_5": "qwen3_5",
    "step5_vl": "step5",
    "step5": "step5",
    "kimi_k3": "kimi_k3",
    "kimi_k31": "kimi_k3",
    "muse_glimmer": "muse_glimmer",
    "muse_spark": "muse_spark",
    "ergo": "ergo",
    "mistral_large4": "mistral_large4",
    "minimax_m3_vl": "minimax_m3",
    "inkling2": "inkling2",
    "inkling2_loop": "inkling2_mini",
    "hy_v4_flash": "hy4_flash",
    "hy_v4_vl": "hy4",
    "ernie5_5_moe": "ernie55_flash",
    "lfm3": "lfm3",
    "bailing_moe_v3_vl": "ling33",
}


def family_of(config: dict) -> str | None:
    """The family of a config with a model_type, None for an unknown one. Ling-3.3-flash and its drafter share
    the bailing_moe_v3_vl model_type; retired Ling-3.2-flash (without index_compress_ratio > 1) is unsupported.
    ling_model in header_policy.rs applies the same rule, checking the drafter first."""
    family = FAMILIES.get(config.get("model_type"))
    if family != "ling33":
        return family
    if config.get("dspark_config") is not None:
        raise SystemExit("this is Ling-3.3-flash-dspark, the drafter of Ling-3.3-flash and not a model to serve; "
                         "serve inclusionAI/Ling-3.3-flash")
    text = config.get("text_config")
    ratio = (text if isinstance(text, dict) else config).get("index_compress_ratio")
    if type(ratio) in (int, float) and ratio > 1:
        return "ling33"
    raise SystemExit("Ling-3.2-flash is no longer supported; serve inclusionAI/Ling-3.3-flash")


def _pattern(text: dict, layers: int, spellings: dict) -> list | None:
    """One per-layer pattern in either spelling (key -> {entry: value}); None when absent."""
    found = None
    for key, values in spellings.items():
        raw = text.get(key)
        if raw is None:
            continue
        if not isinstance(raw, list) or len(raw) != layers:
            raise SystemExit(f"{key} must be a list of {layers} entries")
        # Entries match by type too (JSON true is not 1, 1.0 is not 1).
        typed = {(type(entry), entry): value for entry, value in values.items()}
        try:
            decoded = [typed[(type(entry), entry)] for entry in raw]
        except (KeyError, TypeError):
            raise SystemExit(f"{key} has an unknown entry") from None
        if found is not None and found[1] != decoded:
            raise SystemExit(f"{found[0]} and {key} disagree")
        found = (key, decoded)
    return None if found is None else found[1]


def _dense_prefix(text: dict, layers: int) -> int:
    """GLM 5.x: dense layers are a prefix (mlp_layer_types or first_k_dense_replace)."""
    first_k = text.get("first_k_dense_replace")
    dense = _pattern(text, layers, {"mlp_layer_types": {"dense": True, "sparse": False}})
    if dense is None:
        if first_k is None:
            raise SystemExit("config lacks first_k_dense_replace")
        return int(first_k)
    first = dense.index(False) if False in dense else layers
    if any(dense[first:]):
        raise SystemExit("mlp_layer_types: dense layers must be a prefix")
    if first_k is not None and first_k != first:
        raise SystemExit("mlp_layer_types and first_k_dense_replace disagree")
    return first


def _step5_routed(text: dict) -> list[int]:
    routed = text.get("moe_layer_list")
    if (text.get("model_type") != "step5" or type(text.get("num_hidden_layers")) is not int
            or text["num_hidden_layers"] != 92 or not isinstance(routed, list)
            or any(type(layer) is not int for layer in routed)
            or sorted(routed) != list(range(3, 91))):
        raise SystemExit("unsupported Step-5 routed layer map")
    return sorted(routed)


def _is_nemochonk_config(config: dict) -> bool:
    pat = config.get("hybrid_layer_pattern")
    residual = config.get("residual")
    moe = config.get("moe")
    return (
        isinstance(pat, str) and len(pat) > 0
        and isinstance(config.get("gdp"), dict)
        and isinstance(residual, dict) and isinstance(residual.get("wide_residual"), dict)
        and isinstance(moe, dict) and type(moe.get("expert_latent_dim")) is int and moe["expert_latent_dim"] > 0
    )


def _nemochonk_moe_blocks(config: dict) -> tuple[int, list[int]]:
    pat = config.get("hybrid_layer_pattern")
    n_layers = config.get("n_layers")
    if not isinstance(pat, str) or type(n_layers) is not int or len(pat) != n_layers:
        raise SystemExit("nemochonk requires hybrid_layer_pattern length == n_layers")
    blocks = 0
    moe_blocks: list[int] = []
    i = 0
    while i < len(pat):
        ch = pat[i]
        if ch not in ("M", "*"):
            raise SystemExit(f"nemochonk unexpected sublayer {ch!r} at {i}")
        i += 1
        if i < len(pat) and pat[i] in ("-", "E"):
            if pat[i] == "E":
                moe_blocks.append(blocks)
            i += 1
        blocks += 1
    return blocks, moe_blocks


def describe(config: dict) -> tuple[str, str, int, int]:
    if _is_nemochonk_config(config):
        blocks, moe = _nemochonk_moe_blocks(config)
        first = moe[0] if moe else blocks
        last = moe[-1] if moe else -1
        kind = config.get("model_type") if isinstance(config.get("model_type"), str) else "nemochonk"
        return "nemochonk", kind, first, last
    text = config.get("text_config", config)
    kind = config.get("model_type", "?")
    family = family_of(config)
    if family is None:
        raise SystemExit(f"unsupported model_type {kind!r}; known: {', '.join(sorted(FAMILIES))}")
    first, last = 0, -1
    if family in ("glm5", "glm5_flash", "glm54", "mimo_v2", "qwen4", "qwen4_moe", "qwen3_5", "kimi_k3", "muse_spark", "ergo",
                  "mistral_large4", "minimax_m3", "inkling2", "inkling2_mini", "hy4_flash", "hy4", "ernie55_flash",
                  "lfm3", "muse_glimmer", "ling33"):
        layers = text.get("num_hidden_layers")
        if not isinstance(layers, int) or layers <= 0:
            raise SystemExit("config lacks num_hidden_layers")
    if family == "step5":
        routed = _step5_routed(text)
        first, last = routed[0], routed[-1]
    elif family == "glm5":
        first = _dense_prefix(text, layers)
    elif family == "glm54":
        # Physical layers: the looped ones hold one set of experts for both passes.
        first, last = _dense_prefix(text, layers), layers - 1
    elif family == "glm5_flash":
        kinds = {"linear_attention": "kda", "deepseek_sparse_attention": "mla"}
        if _pattern(text, layers, {"layer_types": kinds}) is None:
            raise SystemExit("config lacks layer_types")
        # Any per-layer pattern (serve-glmf reads dense[layer]); first_k_dense_replace agrees when present.
        first_k = text.get("first_k_dense_replace")
        dense = _pattern(text, layers, {"mlp_layer_types": {"dense": True, "sparse": False}})
        if dense is None:
            dense = [layer < (first_k or 0) for layer in range(layers)]
        elif first_k is not None and dense != [layer < first_k for layer in range(layers)]:
            raise SystemExit("mlp_layer_types and first_k_dense_replace disagree")
        first = dense.index(False) if False in dense else layers
        last = layers - 1
    elif family == "mimo_v2":
        dense = _pattern(text, layers, {"moe_layer_freq": {0: True, 1: False},
                                        "mlp_layer_types": {"dense": True, "sparse": False}})
        if dense is None:
            dense = [layer == 0 for layer in range(layers)]
        first = dense.index(False) if False in dense else layers
    elif family == "ernie55_flash":
        first = text.get("first_k_dense_replace")
        if type(first) is not int or not 0 <= first < layers:
            raise SystemExit("ERNIE requires a dense prefix followed by routed layers")
        last = layers - 1
    elif family == "ling33":
        # Dense prefix (layers 0-3), then every layer routed; the NextN layer stays off the Sparks.
        if text.get("model_type") != "bailing_hybrid":
            raise SystemExit(f"{family} needs text_config.model_type bailing_hybrid")
        first = text.get("first_k_dense_replace")
        if type(first) is not int or not 0 <= first < layers:
            raise SystemExit(f"{family} needs integer 0 <= first_k_dense_replace < num_hidden_layers")
        last = layers - 1
    elif family == "kimi_k3":
        # Dense prefix first_k_dense_replace (layer 0), then every layer routed.
        first = text.get("first_k_dense_replace", 0)
        if type(first) is not int or not 0 <= first < layers or text.get("moe_layer_freq", 1) != 1:
            raise SystemExit("unsupported kimi_k3 MoE layer pattern")
        last = layers - 1
    elif family == "muse_spark":
        # Every decoder layer is a MoE (mlp_layer_types all sparse).
        if _pattern(text, layers, {"mlp_layer_types": {"sparse": False}}) is None:
            raise SystemExit("config lacks mlp_layer_types")
        last = layers - 1
    elif family == "ergo":
        first = text.get("num_dense_blocks")
        if type(first) is not int or not 0 <= first < layers:
            raise SystemExit("ergo needs integer 0 <= num_dense_blocks < num_hidden_layers")
        dense = _pattern(text, layers, {"mlp_layer_types": {"dense": True, "sparse": False}})
        if dense is not None and dense != [layer < first for layer in range(layers)]:
            raise SystemExit("mlp_layer_types and num_dense_blocks disagree")
        last = layers - 1
    elif family == "mistral_large4":
        if text.get("model_type") != "mistral_large4_text":
            raise SystemExit("mistral_large4 needs text_config.model_type mistral_large4_text")
        # Dense prefix (mlp_layer_types / first_k_dense_replace); the bundled
        # mtp_dspark drafter is dense, so the Sparks serve backbone layers only.
        first = _dense_prefix(text, layers)
        last = layers - 1
    elif family in ("inkling2", "inkling2_mini"):
        # Every physical Inkling 2 layer is routed; the bundled dSpark drafter is dense.
        last = layers - 1
    elif family in ("hy4_flash", "hy4"):
        # Dense prefix (layer 0), then MoE layers 1..=last; DFly2 drafter is dense.
        dense = _pattern(text, layers, {"mlp_layer_types": {"dense": True, "sparse": False}})
        if dense is None:
            raise SystemExit("config lacks mlp_layer_types")
        first = dense.index(False) if False in dense else layers
        if any(dense[first:]):
            raise SystemExit(f"unsupported {family} MoE layer pattern: dense layer after a routed one")
        last = layers - 1
    elif family == "minimax_m3":
        # text_config.moe_layer_freq: 0 dense, 1 routed, one entry per layer (the
        # loader's MiniMaxM3Config reads the same list). The DSpark drafter is dense.
        freq = text.get("moe_layer_freq")
        if (not isinstance(freq, list) or len(freq) != layers
                or any(type(x) is not int or x not in (0, 1) for x in freq)):
            raise SystemExit("minimax_m3 needs text_config.moe_layer_freq of 0/1 per layer")
        first = freq.index(1) if 1 in freq else layers
        if 0 in freq[first:]:
            raise SystemExit("unsupported minimax_m3 MoE layer pattern: dense layer after a routed one")
        last = layers - 1
    elif family == "qwen4_moe":
        archs = config.get("architectures")
        if (not isinstance(text, dict) or text.get("model_type") != "qwen4_moe_text"
                or not isinstance(archs, list) or "Qwen4MoeForConditionalGeneration" not in archs):
            raise SystemExit("qwen4_moe model and text architectures disagree")
        kinds = {"linear_attention": "gdn", "full_attention": "full"}
        if _pattern(text, layers, {"layer_types": kinds}) is None:
            raise SystemExit("config lacks layer_types")
        last = layers - 1
    elif family in ("qwen4", "qwen3_5"):
        kinds = {"linear_attention": "gdn", "full_attention": "full"}
        if _pattern(text, layers, {"layer_types": kinds}) is None:
            raise SystemExit("config lacks layer_types")
        last = layers - 1
        if family == "qwen3_5":
            # Empty routed range: dense decoder blocks never start Spark workers.
            first = layers
    elif family in ("lfm3", "muse_glimmer"):
        kinds = {"full_attention": "full", "sliding_attention": "swa"}
        if family == "lfm3":
            kinds["conv"] = "conv"
        if _pattern(text, layers, {"layer_types": kinds}) is None:
            raise SystemExit("config lacks layer_types")
        # Both decoders are dense. Glimmer can place its vision encoder on a Spark.
        first = layers
        last = layers - 1
    return family, kind, first, last


def routed_layers(config: dict) -> int | None:
    """Count actual sparse layers, not the decoder extent or its first index."""
    if _is_nemochonk_config(config):
        _, moe = _nemochonk_moe_blocks(config)
        return len(moe)
    text = config.get("text_config", config)
    layers = text.get("num_hidden_layers", text.get("n_layers"))
    if layers is None:
        return None
    if type(layers) is not int or layers <= 0:
        raise SystemExit("invalid num_hidden_layers")
    family = family_of(config)
    if family == "step5":
        return len(_step5_routed(text))
    if family in ("deepseek_v41", "deepseek_v4", "qwen4"):
        return layers
    if family in ("lfm3", "muse_glimmer"):
        describe(config)
        return 0
    if family == "muse_spark":
        _, _, first, last = describe(config)
        return last - first + 1
    if family == "glm5":
        first = _dense_prefix(text, layers)
        if not 0 <= first <= layers:
            raise SystemExit("invalid first_k_dense_replace")
        return layers - first
    if family == "glm5_flash":
        # Reuse the runtime-equivalent pattern checks, including agreement.
        describe(config)
    if family in ("glm54", "kimi_k3", "mistral_large4", "minimax_m3", "inkling2", "inkling2_mini", "hy4_flash", "hy4", "ernie55_flash", "ergo", "qwen4_moe", "ling33"):
        _, _, first, last = describe(config)
        return last - first + 1
    dense = _pattern(text, layers, {"mlp_layer_types": {"dense": True, "sparse": False},
                                    "moe_layer_freq": {0: True, 1: False}})
    if dense is not None:
        return dense.count(False)
    first = text.get("first_k_dense_replace", 0) if family == "glm5_flash" else 1
    if type(first) is not int or not 0 <= first <= layers:
        raise SystemExit("invalid first_k_dense_replace")
    return layers - first


def load_config(path: str) -> dict:
    """The config at `path`. A NemoChonk config.json in Hugging Face form lacks the native fields (hybrid_layer_pattern,
    gdp, moe): they come from params.json beside it, as in _load_snapshot_config (wip_aot_scopes.py)."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    params = Path(path).with_name("params.json")
    if config.get("model_type") == "nemochonk" and "hybrid_layer_pattern" not in config and params.is_file():
        return {**json.loads(params.read_text(encoding="utf-8")), **config}
    return config


def onboard(value: str, config: dict | None = None) -> str:
    accepted = "RTX_EXPERT_LAYERS must be auto, all or N"
    count = routed_layers(config) if config is not None else None
    if value in ("auto", "all"):
        return value
    if re.fullmatch(r"[0-9]+", value):
        number = int(value)
        if count is not None and number > count:
            raise SystemExit(f"{accepted}; checkpoint has {count} routed layers")
        return str(number)
    raise SystemExit(accepted)


def main() -> int:
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--onboard":
        config = load_config(sys.argv[3]) if len(sys.argv) == 4 else None
        print(onboard(sys.argv[2], config))
        return 0
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    print(*describe(load_config(sys.argv[1])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
