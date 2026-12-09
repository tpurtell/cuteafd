"""In-container capture driver for Ling-3.2-flash on vLLM (``bailing_moe_v3*``).

Runs only inside the isolated capture container (see ``launch.py``); upstream modules are imported
inside functions, never at module import, so host tooling and tests can load this file without vLLM.

The 575 GB release does not fit one Spark, so the model runs as a chain of layer windows. A window is
vLLM's own pipeline-parallel slice: ``make_layers`` builds only layers [start, stop) (the others are
upstream ``PPMissingLayer``), the loader then skips the missing layers by itself, and a window after the
first receives the previous window's (hidden_states, residual) pair through the model's native
``intermediate_tensors`` path. Requests are always the authentic ones (same token ids and images), so
positions, state caches and attention metadata are produced by the engine itself.

Taps: forward hooks on every module of the window's layers (see ``OUTPUTS`` / ``INPUTS``) plus function
taps on the KDA gate, short convolution and chunk kernel and on the router's ``select_experts``.
"""
from __future__ import annotations

import functools
import importlib
import json
from pathlib import Path

import capture_core as core

MODEL_MODULE = "vllm.model_executor.models.bailing_moe_v3"
VL_MODULE = "vllm.model_executor.models.bailing_moe_v3_vl"
MTP_MODULE = "vllm.model_executor.models.bailing_moe_v3_mtp"
KDA_OPS_MODULE = "vllm.third_party.flash_linear_attention.ops.kda"

# Checkpoint tensors every window needs besides its own layers.
OUTER_PATTERNS = ("model.word_embeddings.*", "model.norm.*", "lm_head.*", "model.visual.*", "linear_proj.*")

LAYER = r"(mtp\.)?model\.layers\.\d+"
SCOPES = (LAYER,)
OUTPUTS = (LAYER + r"(\..*)?", r"model\.norm", r"mtp\..*", r"vl\.visual", r"vl\.visual\.merger", r"vl\.linear_proj",
           r"vl\.visual\.patch_embed", r"vl\.visual\.blocks\.\d+")
# Operator inputs worth their bytes: the layer itself, every norm, the gated norm, the rotary embedding,
# the attention core, gate and output projections, the activation and the expert block.
INPUTS = (LAYER, r"model\.norm", r"mtp\.model", r"vl\.visual", r"vl\.linear_proj") + tuple(
    LAYER + r"\.(.*\.)?" + leaf for leaf in (
        r"\w*layernorm", r"[eh]norm", r"o_norm", r"rotary_emb", r"mla_attn\.mla_attn", r"dense", r"o_proj", r"act_fn",
        r"g_proj", r"eh_proj", r"shared_experts", r"experts"))
# Engine-wide state caches passed to the tapped functions (hundreds of MB, not operator inputs).
FUNCTION_SKIP = ("conv_states", "metadata", "checkpoint_state", "checkpoint_offsets")
FUNCTION_TAPS = ("fused_kda_gate", "causal_conv1d_fn", "chunk_kda")
DIGEST_FILES = (
    "model_executor/models/bailing_moe_v3.py",
    "model_executor/models/bailing_moe_v3_vl.py",
    "model_executor/models/bailing_moe_v3_mtp.py",
    "model_executor/layers/rotary_embedding/bailing_mrope.py",
    "model_executor/layers/activation.py",
    "model_executor/layers/mla.py",
    "model_executor/layers/layernorm.py",
    "third_party/flash_linear_attention/ops/kda.py",
    "third_party/flash_linear_attention/ops/chunk.py",
    "third_party/flash_linear_attention/ops/l2norm.py",
    "third_party/flash_linear_attention/ops/fused_norm_gate.py",
)


def window_patterns(window: dict) -> list[str]:
    layers = list(range(*window["layers"])) + ([window["mtp_layer"]] if window.get("mtp_layer") is not None else [])
    return core.layer_patterns(layers, extra=OUTER_PATTERNS)


def sliced_make_layers(start: int, stop: int, total: int, missing_layer):
    """vLLM ``make_layers`` for a fixed [start, stop) slice: same return contract, upstream placeholders."""
    if not 0 <= start < stop <= total:
        raise ValueError(f"window [{start}, {stop}) outside 0..{total}")

    def make_layers(num_hidden_layers, layer_fn, prefix):
        import torch
        if num_hidden_layers != total:
            raise ValueError(f"model has {num_hidden_layers} layers; the plan says {total}")
        modules = ([missing_layer() for _ in range(start)]
                   + [layer_fn(prefix=f"{prefix}.{index}") for index in range(start, stop)]
                   + [missing_layer() for _ in range(stop, num_hidden_layers)])
        return start, stop, torch.nn.ModuleList(modules)
    return make_layers


class RankView:
    """The real pipeline-parallel group, except that a window after the first is not the first rank
    once the model is built (so the model takes ``intermediate_tensors``, as a later PP rank does)."""

    def __init__(self, group, state):
        self._group, self._state = group, state

    @property
    def is_first_rank(self):
        return self._group.is_first_rank and not self._state.injecting

    def __getattr__(self, name):
        return getattr(self._group, name)


class State:
    def __init__(self, window: dict, total_layers: int, recorder: core.Recorder):
        self.window, self.total, self.recorder = window, total_layers, recorder
        self.start, self.stop = window["layers"]
        self.built = False          # set once the language model has loaded its weights
        self.carry = None           # {"hidden_states", "residual"} for the armed request
        self.hooked: dict = {}
        self.language_model = None
        self.vision_hooked = False
        self.mtp_model = None
        self.capturing = False      # a probe request is in flight
        self.extra_forwards = 0     # target forwards after the captured prefill (not recorded)

    @property
    def injecting(self) -> bool:
        return self.built and self.start > 0

    @property
    def last(self) -> bool:
        return self.stop == self.total


def install(state: State) -> None:
    """Patch the upstream model module for one window. Must run before the engine builds the model."""
    bm = importlib.import_module(MODEL_MODULE)
    recorder = state.recorder
    bm.make_layers = sliced_make_layers(state.start, state.stop, state.total, bm.PPMissingLayer)
    real_group = bm.get_pp_group
    bm.get_pp_group = lambda: RankView(real_group(), state)
    for name in FUNCTION_TAPS:
        core.tap_function(bm, name, recorder, skip=FUNCTION_SKIP)
    # chunk_kda normalizes q and k itself; its module global is the function to tap (two calls: q, k)
    core.tap_function(importlib.import_module(KDA_OPS_MODULE), "l2norm_fwd", recorder, argnames=("x", "eps"))

    inner_forward = bm.BailingMoeV3Model.forward

    def model_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        import torch
        if state.injecting:
            tokens = positions.shape[-1]
            weight = self.norm.weight
            if recorder.armed and recorder.forwards == 0:
                pair = {key: value.to(device=weight.device) for key, value in state.carry.items()}
                if any(value.shape[0] != tokens for value in pair.values()):
                    raise RuntimeError(f"carry rows {[v.shape[0] for v in pair.values()]} != {tokens} request tokens")
            else:   # engine warm-up, or a decode step after the captured prefill: no boundary pair exists
                pair = {key: torch.zeros((tokens, self.embed_dim), dtype=weight.dtype, device=weight.device)
                        for key in ("hidden_states", "residual")}
            intermediate_tensors = bm.IntermediateTensors(pair)
        if recorder.armed:
            recorder.forwards += 1
            if recorder.forwards > 1:     # only the prefill forward is captured
                recorder.disarm()
                state.extra_forwards += 1
            else:
                recorder.record("model:positions", positions)
                recorder.record("model:input_ids", input_ids)
                recorder.record("model:inputs_embeds", inputs_embeds)
        elif state.capturing:
            state.extra_forwards += 1
        return inner_forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)

    bm.BailingMoeV3Model.forward = model_forward

    outer_forward = bm.BailingMoeV3ForCausalLM.forward

    def lm_forward(self, *args, **kwargs):
        hidden = outer_forward(self, *args, **kwargs)
        if recorder.armed and state.last:
            recorder.record("lm:logits", self.compute_logits(hidden))
        return hidden

    bm.BailingMoeV3ForCausalLM.forward = lm_forward

    load_weights = bm.BailingMoeV3ForCausalLM.load_weights

    def lm_load_weights(self, weights):
        loaded = load_weights(self, weights)
        if state.language_model is self:      # the loader may call this more than once
            return loaded
        found = core.hook_modules(self, recorder, outputs=OUTPUTS, inputs=INPUTS, scopes=SCOPES)
        state.hooked.update(found["hooked"])
        tap_routers(self, state)
        state.language_model, state.built = self, True
        return loaded

    bm.BailingMoeV3ForCausalLM.load_weights = lm_load_weights

    vl = importlib.import_module(VL_MODULE)
    vl_load = vl.BailingMoeV3VLForConditionalGeneration.load_weights

    def vl_load_weights(self, weights):
        loaded = vl_load(self, weights)
        if state.vision_hooked:
            return loaded
        state.vision_hooked = True
        for path, module in (("vl.visual", self.visual), ("vl.linear_proj", self.linear_proj)):
            # the root itself (named_modules gives it the empty path), then the tower's merger, patch
            # embedding and blocks
            found = core.hook_modules(_Root(module), recorder, outputs=OUTPUTS, inputs=INPUTS, prefix=path)
            state.hooked.update(found["hooked"])
        found = core.hook_modules(self.visual, recorder, outputs=OUTPUTS, inputs=(), prefix="vl.visual.")
        state.hooked.update(found["hooked"])
        return loaded

    vl.BailingMoeV3VLForConditionalGeneration.load_weights = vl_load_weights

    if state.window.get("mtp_layer") is not None:
        mtp = importlib.import_module(MTP_MODULE)
        mtp_load = mtp.BailingMoeV3MTPModel.load_weights

        def mtp_load_weights(self, weights):
            loaded = mtp_load(self, weights)
            if state.mtp_model is self:
                return loaded
            state.mtp_model = self
            found = core.hook_modules(self, recorder, outputs=OUTPUTS, inputs=INPUTS, scopes=SCOPES, prefix="mtp.")
            state.hooked.update(found["hooked"])
            tap_routers(self, state, prefix="mtp.")
            return loaded

        mtp.BailingMoeV3MTPModel.load_weights = mtp_load_weights


def tap_routers(root, state: State, prefix: str = "") -> None:
    """Record each layer's expert selection (its ``select_experts`` call) inside that layer's scope."""
    for path, module in root.named_modules():
        name = prefix + path
        if callable(getattr(module, "select_experts", None)) and core.path_matches(name, (SCOPES[0] + r"\..*",)):
            core.tap_function(module, "select_experts", state.recorder, argnames=("hidden_states", "router_logits"))
            state.hooked[name + "/select_experts"] = "function"


class _Root:
    """``named_modules`` view yielding only the root module under the empty path."""

    def __init__(self, module):
        self.module = module

    def named_modules(self, remove_duplicate: bool = True):
        return [("", self.module)]


def set_config_attributes(attributes: dict, config):
    """Set plain attributes on a model config and on its nested text config (``hf_overrides`` callable)."""
    for target in (config, getattr(config, "text_config", None)):
        if target is not None and not isinstance(target, dict):
            for key, value in attributes.items():
                setattr(target, key, value)
    return config


def load_carry(out: Path, probe: str, previous: dict) -> dict:
    """The previous window's last layer output: the native (hidden_states, residual) boundary pair."""
    from safetensors.torch import load_file
    last = previous["layers"][1] - 1
    tensors = load_file(str(out / "taps" / probe / f"{previous['id']}.safetensors"))
    return {"hidden_states": tensors[f"model.layers.{last}:out.0"], "residual": tensors[f"model.layers.{last}:out.1"]}


def build_prompt(probe: dict, out: Path):
    """(kind, request): token-id prompts go to ``generate``; message probes go to ``chat``."""
    if "token_ids" in probe:
        return "generate", {"prompt_token_ids": list(probe["token_ids"])}
    from PIL import Image
    messages = []
    for message in probe["messages"]:
        content = []
        for part in message["content"]:
            if part["type"] == "image":
                content.append({"type": "image_pil", "image_pil": Image.open(out / part["path"]).convert("RGB")})
            else:
                content.append({"type": "text", "text": part["text"]})
        messages.append({"role": message["role"], "content": content})
    return "chat", messages


def describe_output(output) -> dict:
    completion = output.outputs[0]
    logprobs = None
    if completion.logprobs:
        logprobs = [{str(token): float(entry.logprob) for token, entry in step.items()} for step in completion.logprobs]
    return {"prompt_token_ids": list(output.prompt_token_ids), "output_token_ids": list(completion.token_ids),
            "text": completion.text, "logprobs": logprobs}


def run(plan: dict, window: dict, out: Path, work: Path) -> dict:
    """Capture one window for every probe. Returns the window manifest (also written to disk)."""
    import torch
    import vllm
    package = Path(vllm.__file__).resolve().parent
    digests = core.file_digests(package, DIGEST_FILES)
    problems = core.check_digests({f"vllm/{k}": v for k, v in digests.items()}, plan.get("expect_files", {}))
    if problems:
        raise RuntimeError("upstream files differ from the plan's pins:\n" + "\n".join(problems))

    snapshot = Path(plan["model"]["dir"])
    derived = core.derive_model_dir(snapshot, work / "model", window_patterns(window))
    recorder = core.Recorder(max_bytes=int(plan.get("max_tap_bytes", 1 << 30)))
    state = State(window, int(plan["total_layers"]), recorder)
    install(state)

    from vllm import LLM, SamplingParams
    engine = {"model": str(work / "model"), "trust_remote_code": True, "enforce_eager": True, "seed": 0,
              "enable_prefix_caching": False, **plan.get("engine", {}), **window.get("engine", {})}
    if window.get("config_attributes"):
        # A callable override is the only kind the backend also applies to the drafter's config.
        engine["hf_overrides"] = functools.partial(set_config_attributes, dict(window["config_attributes"]))
    llm = LLM(**engine)
    if not state.built:
        raise RuntimeError("the engine did not build the tapped language model in this process")
    sampling = SamplingParams(temperature=0.0, max_tokens=int(window.get("max_tokens", 1)), logprobs=5)

    previous = None
    if state.start > 0:
        previous = next(w for w in plan["windows"] if w["layers"][1] == state.start and w.get("mtp_layer") is None)
    probes = {}
    for probe in plan["probes"]:
        if previous is not None:
            state.carry = load_carry(out, probe["id"], previous)
        kind, request = build_prompt(probe, out)
        recorder.arm()
        state.capturing, state.extra_forwards = True, 0
        try:
            if kind == "generate":
                output = llm.generate([request], sampling, use_tqdm=False)[0]
            else:
                output = llm.chat(request, sampling, use_tqdm=False,
                                  chat_template_kwargs=probe.get("chat_template_kwargs"))[0]
        finally:
            recorder.disarm()
            state.capturing = False
        result = describe_output(output)
        rows = recorder.tensors["model:positions"].shape[-1] if "model:positions" in recorder.tensors else None
        if recorder.forwards < 1 or rows != len(result["prompt_token_ids"]):
            raise RuntimeError(f"probe {probe['id']}: {recorder.forwards} forwards, first with {rows} rows for "
                               f"{len(result['prompt_token_ids'])} prompt tokens (expected one prefill forward)")
        if state.extra_forwards and window.get("mtp_layer") is None:
            raise RuntimeError(f"probe {probe['id']}: {state.extra_forwards} target forwards after the prefill")
        description = recorder.flush(out / "taps" / probe["id"] / f"{window['id']}.safetensors",
                                     extra_meta={"probe": probe["id"], "window": window,
                                                 "extra_forwards": state.extra_forwards, **result})
        probes[probe["id"]] = {"file": f"taps/{probe['id']}/{window['id']}.safetensors",
                               "sha256": description["sha256"], "tensors": len(description["tensors"]), **result}
        state.carry = None

    manifest = {
        "schema": core.SCHEMA, "family": "vllm_ling3", "window": window, "derived_model": derived,
        "versions": _versions(), "upstream_files": digests, "engine": {k: repr(v) for k, v in engine.items()},
        "resolved": _resolved(llm, torch), "modules": dict(sorted(state.hooked.items())), "probes": probes,
    }
    core.atomic_json(out / "windows" / f"{window['id']}.json", manifest)
    return manifest


def _resolved(llm, torch) -> dict:
    """What the engine resolved (recorded as evidence; a missing attribute never fails a finished capture)."""
    found = {"cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
             "capability": list(torch.cuda.get_device_capability(0))}
    config = getattr(llm, "model_config", None) or getattr(getattr(llm, "llm_engine", None), "model_config", None)
    if config is not None:
        found["dtype"] = str(getattr(config, "dtype", None))
        found["model_config"] = repr(config)[:4000]
        hf_config = getattr(config, "hf_config", None)
        if hf_config is not None and hasattr(hf_config, "to_json_string"):
            found["hf_config"] = json.loads(hf_config.to_json_string())
    return found


def _versions() -> dict:
    from importlib import metadata
    found = {}
    for name in ("vllm", "torch", "transformers", "triton", "safetensors", "flashinfer-python", "numpy"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found
