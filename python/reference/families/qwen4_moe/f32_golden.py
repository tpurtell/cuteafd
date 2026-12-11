#!/usr/bin/env python3
"""Stage-1 Qwen4 MoE BF16-root F32 layer-major diagnostic adapter.

The historical FP8 CUDA reference remains in golden.py. The new adapter needs
independently reviewed BF16 LFS and runtime locks. Full Standard qualification
is intentionally disabled until own-text and real sparse qualification land.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import layer_major
from families.qwen4_moe import model, sources
from families.qwen4_moe.phase_trace import PhaseTrace
from families.muse_spark.model import Checkpoint


class Family:
    name = "qwen4_moe"
    compare_official_head = True

    def __init__(self, snapshot, *, device, lfs_lock, lfs_sha, runtime_lock, runtime_sha, trace=None, native=False):
        self.snapshot = Path(snapshot)
        self.device = device
        self.trace = trace if trace is not None else PhaseTrace()
        with self.trace.span("payload_verify"):
            actual = sources.verify_snapshot(self.snapshot, lfs_lock, lfs_sha, trace=self.trace)
        with self.trace.span("runtime_verify"):
            self.source = {**actual, **sources.verify_vendor(runtime_lock, runtime_sha)}
        self.cast_ledger = Path(__file__).with_name("native-f32-cast-ledger.json" if native else "f32-cast-ledger.json")
        ledger = json.loads(self.cast_ledger.read_bytes())
        if (ledger["modeling_sha256"] != self.source["modeling_qwen4_moe_sha256"]
                or not ledger["casts"] or any(row["output"] == "review required" for row in ledger["casts"])):
            raise ValueError("vendor F32 cast ledger differs")
        import torch
        self.configure()
        from transformers.models.qwen4_moe import modeling_qwen4_moe as reference
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        self.reference = reference
        self.config = Qwen4MoeTextConfig(**json.loads((self.snapshot / "config.json").read_bytes())["text_config"])
        self.config._attn_implementation = "eager"
        self.config._experts_implementation = "eager"
        self.config.use_cache = False
        self.layers = self.config.num_hidden_layers
        if (self.layers, self.config.hidden_size, self.config.hc_count, self.config.vocab_size,
                self.config.num_experts, self.config.num_experts_per_tok, self.config.indexer_budget,
                self.config.ple_layer_ids) != (40, 2048, 4, 248320, 256, 8, 2048, [2]):
            raise ValueError("official text topology differs")
        self.checkpoint = Checkpoint(self.snapshot)
        self.trace.checkpoint = self.checkpoint
        self.outer = None
        self.qualified_source, self.gates = None, None
        with torch.device(device):
            self.rotary = reference.Qwen4MoeTextRotaryEmbedding(self.config)
        with self.trace.span("layer_plan_all"):
            self.check_all()

    configure = staticmethod(model.configure_f32)

    def provenance(self):
        if self.qualified_source is not None:
            return self.qualified_source
        return {**self.source, "reference_adapter_sha256": sources.sha256(model.__file__),
                "layer_major_sha256": sources.sha256(layer_major.__file__),
                "golden_sha256": sources.sha256(__file__),
                "sources_sha256": sources.sha256(sources.__file__),
                "shape_invariant_sha256": sources.sha256(Path(layer_major.__file__).with_name("shape_invariant.py")),
                "cast_ledger_sha256": sources.sha256(self.cast_ledger)}

    def tensors(self, index):
        prefix = f"{model.PREFIX}layers.{index}."
        return sorted(n for n in self.checkpoint.index if n.startswith(prefix))

    def _descriptor(self, name, shape, dtype):
        _, spec = self.checkpoint.descriptor(name)
        if list(shape) != spec["shape"] or dtype != spec["dtype"]:
            raise ValueError(f"official tensor shape/dtype mismatch: {name}")

    def _meta_layer(self, index):
        import torch
        with torch.device("meta"):
            return self.reference.Qwen4MoeTextDecoderLayer(self.config, index)

    def _layer_plan(self, index):
        import torch
        layer = self._meta_layer(index)
        expected = {}
        prefix = f"{model.PREFIX}layers.{index}."
        for name, value in list(layer.named_parameters()) + list(layer.named_buffers()):
            if name == model.PLE + "weight":
                if list(value.shape) != [128 * model.SHARD_ROWS, 128]:
                    raise ValueError("official PLE table extent differs")
                for shard in range(128):
                    full = prefix + f"{model.PLE}shard_{shard}.weight"
                    self._descriptor(full, (model.SHARD_ROWS, 128), "BF16")
                    expected[full] = None
            else:
                full = prefix + name
                self._descriptor(full, value.shape, "I64" if value.dtype == torch.int64 else "BF16")
                expected[full] = name
        if set(expected) != set(self.tensors(index)):
            raise ValueError(f"layer {index} has missing/unconsumed tensors: {sorted(set(expected) ^ set(self.tensors(index)))}")
        return layer, expected

    def check_layer(self, index):
        with self.trace.span("layer_plan", layer=index):
            self._layer_plan(index)

    def _mixer(self):
        import torch
        with torch.device("meta"):
            return self.reference.Qwen4MoeTextGatedResidual(self.config, use_combine=False)

    def outer_tensors(self, stage):
        embed = model.PREFIX + "embed_tokens.weight"
        if stage == "embed":
            return [embed]
        return [embed, "lm_head.weight", *(model.PREFIX + "hyper_connection_mixer." + n
                                          for n, _ in self._mixer().named_parameters())]

    def check_all(self):
        expected = set(self.outer_tensors("final"))
        for name in (model.PREFIX + "embed_tokens.weight", "lm_head.weight"):
            self._descriptor(name, (self.config.vocab_size, self.config.hidden_size), "BF16")
        for name, value in self._mixer().named_parameters():
            self._descriptor(model.PREFIX + "hyper_connection_mixer." + name, value.shape, "BF16")
        for i in range(self.layers):
            self.check_layer(i)
            expected.update(self.tensors(i))
        excluded = {n for n in self.checkpoint.index if n.startswith(("model.visual.", "mtp."))}
        if expected & excluded or expected | excluded != set(self.checkpoint.index):
            raise ValueError("unexpected target/excluded tensor inventory")

    def _mmap(self, name):
        from safetensors import safe_open
        shard, _ = self.checkpoint.descriptor(name)
        if shard not in self.checkpoint.files:
            self.checkpoint.files[shard] = safe_open(str(self.snapshot / shard), framework="pt", device="cpu")
        return self.checkpoint.files[shard].get_tensor(name)

    def _fill(self, module, name, value):
        import torch
        parent, _, leaf = name.rpartition(".")
        owner = module.get_submodule(parent) if parent else module
        if leaf in owner._parameters:
            owner._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)
        else:
            owner._buffers[leaf] = value

    def load_layer(self, index):
        with self.trace.span("layer_load", layer=index):
            return self._load_layer(index)

    def _load_layer(self, index):
        import torch
        layer, _ = self._layer_plan(index)
        prefix = f"{model.PREFIX}layers.{index}."
        for name, value in list(layer.named_parameters()) + list(layer.named_buffers()):
            if name == model.PLE + "weight":
                layer.ple.ple_embedding.ngram_embedding = model.lazy_ple(
                    self.checkpoint, prefix + model.PLE, value.shape[0], value.shape[1], self.device)
            elif name in model.EXPERTS:
                parent, _, leaf = name.rpartition(".")
                owner = layer.get_submodule(parent)
                del owner._parameters[leaf]
                object.__setattr__(owner, leaf, model.LazyExperts(self.checkpoint, prefix + name, self.device))
            else:
                stored = self.checkpoint.get(prefix + name, self.device)
                self._fill(layer, name, stored.float() if stored.is_floating_point() else stored)
        if any(x.is_meta or (x.is_floating_point() and x.dtype != torch.float32)
               for x in (*layer.parameters(), *layer.buffers())):
            raise ValueError("incomplete or non-F32 official layer")
        return layer.eval()

    def release_layer(self, module):
        self.checkpoint.close()

    def layer_bytes(self, index):
        import math
        extent = 0
        for name in self.tensors(index):
            _, spec = self.checkpoint.descriptor(name)
            if name.endswith(tuple(model.EXPERTS)):
                extent += math.prod(spec["shape"][1:]) * 4
            elif model.PLE not in name:
                extent += math.prod(spec["shape"]) * (8 if spec["dtype"] == "I64" else 4)
        return extent

    def state_bytes(self, tokens):
        return tokens * (self.config.hc_count * self.config.hidden_size * 4 + 8)

    def work_bytes(self, tokens):
        # Live full additive mask, bounded query tile, GDN per-chunk activations,
        # routed row gathers and selected PLE embeddings.
        return (tokens * tokens * 4 + 128 * self.config.num_attention_heads * tokens * 4 * 3
                + self.state_bytes(tokens) * 12 + tokens * self.config.linear_num_value_heads *
                self.config.linear_value_head_dim * 4 * 6)

    def initial_carry(self, window):
        import torch
        return {"tokens": torch.tensor([window["tokens"]], device=self.device, dtype=torch.long)}

    def embed(self, tokens):
        import torch
        import torch.nn.functional as F
        if self.outer is None:
            self.outer = self._mmap(model.PREFIX + "embed_tokens.weight")
        ids = torch.tensor([tokens], dtype=torch.long)
        return F.embedding(ids, self.outer).float().to(self.device).repeat(1, 1, self.config.hc_count)

    def release_outer(self):
        self.outer = None
        self.checkpoint.close()

    def geometry(self):
        return model.geometry(self.reference, tiled=True)

    def official_geometry(self):
        return model.geometry(self.reference, tiled=False)

    @contextmanager
    def observe(self, module, index):
        import torch

        def check(_module, _args, result):
            def inspect(value):
                if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != torch.float32:
                    raise ValueError(f"non-F32 output in {_module.__class__.__name__}")
                if isinstance(value, (tuple, list)):
                    for child in value:
                        inspect(child)
            inspect(result)

        handles = [m.register_forward_hook(check) for m in module.modules()]
        try:
            yield None
        finally:
            for handle in handles:
                handle.remove()

    def forward(self, module, index, hidden, carry):
        import torch
        tokens = carry["tokens"]
        if tokens.shape != hidden.shape[:2] or hidden.dtype != torch.float32:
            raise ValueError("invalid layer state")
        position_ids = torch.arange(tokens.shape[1], device=hidden.device)[None, None, :].expand(3, 1, -1)
        rotary = self.rotary(hidden[..., :self.config.hidden_size], position_ids)
        # Pinned official model uses cumulative valid-token counts for QSA.
        mask = self.reference.create_compression_mask(config=self.config,
            inputs_embeds=hidden[..., :self.config.hidden_size], attention_mask=None, cache=None)
        conv_mask = self.reference.create_recurrent_attention_mask(config=self.config,
            inputs_embeds=hidden[..., :self.config.hidden_size], attention_mask=None, cache=None)
        ids = tokens
        if conv_mask is not None:
            eos = self.config.eos_token_id
            eos = eos[0] if isinstance(eos, list) else eos
            ids = torch.where(conv_mask.bool(), tokens, eos)
        result = module(hidden, position_embeddings=rotary, attention_mask=mask,
                        conv_mask=conv_mask, cache=None, ple_input_ids=ids)
        return result, carry, ("tokens",)

    def load_final(self):
        mixer = self._mixer()
        for name, _ in mixer.named_parameters():
            self._fill(mixer, name, self.checkpoint.get(model.PREFIX + "hyper_connection_mixer." + name,
                                                       self.device).float())
        self.outer = (mixer.eval(), self.checkpoint.get("lm_head.weight", self.device).float())

    def final(self, hidden):
        import shape_invariant
        with self.geometry():
            return shape_invariant.linear(self.outer[0](hidden), self.outer[1])

    def official_final(self, hidden):
        import torch.nn.functional as F
        return F.linear(self.outer[0](hidden), self.outer[1])

    def release_final(self):
        self.release_outer()

    def payload_verification_receipt(self):
        # Constructor has fully hashed every stored shard against the reviewed
        # independent LFS manifest before this receipt can exist.
        if self.qualified_source is not None:
            raise ValueError("payload receipt belongs to pre-qualification base binding")
        return {"schema":"cuteafd.qwen4_moe.payload-verification/1","binding":self.provenance(),
                "all_shards_verified":True,"shards":33,"bytes":113_646_722_552}

    def golden_meta(self):
        return {"reference": "pinned Qwen4 MoE BF16 checkpoint, F32 text adapter",
                "root_arithmetic": sources.ROOT_ARITHMETIC,
                "diagnostic_only": self.qualified_source is None,
                **({"source_identity_provider":"families.qwen4_moe.qualification",
                    "gates":self.gates} if self.qualified_source is not None else {})}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "windows", "out", "lfs-lock", "runtime-lock"):
        a.add_argument("--" + name, type=Path, required=True)
    for name in ("lfs-sha", "runtime-sha"):
        a.add_argument("--" + name, required=True)
    a.add_argument("--device", choices=("cpu", "cuda"), required=True)
    mode = a.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot-layers", type=int, choices=range(1, 40))
    mode.add_argument("--prefix-only", action="store_true")
    mode.add_argument("--legacy-only", action="store_true", help="score only genuine first-party context anchor")
    mode.add_argument("--full-panel", action="store_true", help="future approved full scorer; actual Stage2 evidence mandatory")
    mode.add_argument("--native-fit", action="store_true", help="one real longest-window native fit")
    mode.add_argument("--native-panel", action="store_true", help="resume the proved fit and score the native panel")
    a.add_argument("--native-fit-sha256", help="immutable successful longest-window receipt")
    a.add_argument("--qualification-sha256", help="independently reviewed Stage2 evidence-manifest sha256")
    args = a.parse_args()
    native = args.native_fit or args.native_panel
    if args.native_panel != bool(args.native_fit_sha256) or (args.native_fit_sha256 and not sources.digest_is_sha256(args.native_fit_sha256)):
        raise ValueError("only the native panel requires an exact completed fit receipt")
    if args.full_panel or native:
        if args.device != "cuda" or args.out.name != "golden" or not sources.digest_is_sha256(args.qualification_sha256):
            raise ValueError("full scorer needs approved GPU venue and reviewed actual Stage2 evidence")
    elif args.qualification_sha256:
        raise ValueError("Stage2 qualification only binds the full scorer")
    # No hardware grant is implied by any mode; full scorer requires real sealed
    # sparse/cast/greedy/payload receipts and repeats full payload verification.
    layer_major.DEVICE = args.device
    manifest = layer_major.load_set(args.windows)
    if manifest["family"] != "qwen4_moe" or manifest["checkpoint"] != sources.CHECKPOINT:
        raise ValueError("requires own BF16-root qwen4_moe text manifest")
    if manifest.get("reference_snapshot", manifest.get("generation_arm", {})).get("snapshot_revision") != sources.REVISION:
        raise ValueError("manifest requires pinned BF16 root revision")
    if args.legacy_only:
        if args.device != "cuda":
            raise ValueError("qualified legacy needs approved GPU provenance; CPU is diagnostic only")
        from families.qwen4_moe.legacy import validate_legacy_manifest
        validate_legacy_manifest(manifest)
    if any(w.get("media") for w in manifest["windows"]):
        raise ValueError("text only")
    if native:
        from families.qwen4_moe import native_contract, native_runner
        import time
        started = time.monotonic()
        approved, gates, _ = native_contract.inputs(args.out.parent, manifest, approved=args.qualification_sha256)
    if args.full_panel:
        from families.qwen4_moe.qualification import stage2_evidence
        approved, gates, _ = stage2_evidence(args.out.parent, manifest,
                                            reviewed_bundle_sha=args.qualification_sha256)
    family = Family(args.snapshot, device=args.device, lfs_lock=args.lfs_lock,
                    lfs_sha=args.lfs_sha, runtime_lock=args.runtime_lock, runtime_sha=args.runtime_sha, native=native)
    if native:
        measured = family.payload_verification_receipt()
        if any(approved.get(k) != v for k,v in measured["binding"].items()):
            raise ValueError("live native payload/source differs from reviewed inputs")
        if native_contract.digest(measured) != approved["payload_receipt_sha256"]:
            raise ValueError("actual payload verification digest differs from native source")
        if measured["all_shards_verified"] is not True or measured["shards"] != 33 or measured["bytes"] != 113646722552:
            raise ValueError("native payload verification is incomplete")
        if any(approved[key] != supplied for key,supplied in (("runtime_lock_sha256",args.runtime_sha),("lfs_lock_sha256",args.lfs_sha))):
            raise ValueError("actual supplied locks differ from native evidence")
        return native_runner.run(args, family, manifest, approved, gates, started)
    if args.full_panel:
        if any(approved.get(k) != v for k,v in family.provenance().items()):
            raise ValueError("live source differs from independently reviewed Stage2 evidence")
        family.qualified_source, family.gates = approved, gates
    layer_major.run(args, family)


if __name__ == "__main__":
    main()
