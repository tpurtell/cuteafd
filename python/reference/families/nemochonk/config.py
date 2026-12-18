"""Configuration parsing, hybrid sublayer mapping, and tensor contract for Mistral 5 NemoChonk.

Parses consolidated Mistral `params.json` directly for both `NemoChonk-Nano-95B-A7B-Preview`
and `NemoChonk-Flash-422B-A24B-Preview` (plus synthetic tiny configs for CPU tests).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

CoreNumerics = Literal["bf16", "mxfp8_w8a8"]
RoutedActQuant = Literal["bf16", "mxfp8"]


def validate_core_numerics(core_numerics: str) -> CoreNumerics:
    """Validate `core_numerics` fail-closed (`'bf16'` or `'mxfp8_w8a8'`)."""
    if core_numerics not in ("bf16", "mxfp8_w8a8"):
        raise ValueError(
            f"Unsupported core_numerics={core_numerics!r}; expected 'bf16' or 'mxfp8_w8a8'"
        )
    return core_numerics  # type: ignore[return-value]


def validate_routed_act_quant(routed_act_quant: str) -> RoutedActQuant:
    """Validate `routed_act_quant` fail-closed (`'mxfp8'` or `'bf16'`)."""
    if routed_act_quant not in ("bf16", "mxfp8"):
        raise ValueError(
            f"Unsupported routed_act_quant={routed_act_quant!r}; expected 'mxfp8' or 'bf16'"
        )
    return routed_act_quant  # type: ignore[return-value]


_MIXER_SYMBOLS: dict[str, Literal["linear_attention", "full_attention"]] = {
    "M": "linear_attention",
    "*": "full_attention",
}
_FFN_SYMBOLS: dict[str, Literal["dense", "moe"]] = {
    "-": "dense",
    "E": "moe",
}


def parse_hybrid_layer_pattern(
    pattern: str,
) -> tuple[list[Literal["linear_attention", "full_attention"]], list[Literal["none", "dense", "moe"]]]:
    """Split `hybrid_layer_pattern` into decoder blocks (one mixer + at most one FFN).

    Matches `vllm/models/mistral/common/layer_pattern.py:parse_hybrid_layer_pattern`.
    """
    mixers: list[Literal["linear_attention", "full_attention"]] = []
    ffns: list[Literal["none", "dense", "moe"]] = []
    for index, symbol in enumerate(pattern):
        if symbol in _MIXER_SYMBOLS:
            mixers.append(_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern {pattern!r}: "
                "expected mixer (M or *) followed by at most one FFN (- or E)."
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in `pattern` to its 0-based decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


def _expand_pattern(values: list[str], target_len: int) -> list[str]:
    if len(values) == target_len:
        return list(values)
    if len(values) == 1:
        return values * target_len
    if target_len % len(values) == 0:
        return values * (target_len // len(values))
    raise ValueError(f"Cannot expand pattern of length {len(values)} to {target_len}")


@dataclass(frozen=True)
class BlockSpec:
    """Resolved architecture & consolidated sublayer-index layout for one decoder block."""

    block_idx: int
    mixer_sublayer_idx: int
    ffn_sublayer_idx: int | None
    mixer_type: Literal["linear_attention", "full_attention"]
    ffn_type: Literal["none", "dense", "moe"]
    use_sparse: bool
    has_indexer: bool

    @property
    def is_gdp(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_dsa(self) -> bool:
        return self.mixer_type == "full_attention"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def is_dense_ffn(self) -> bool:
        return self.ffn_type == "dense"


@dataclass(frozen=True)
class WideResidualConfig:
    num_residuals: int = 3
    wide_embedding: bool = False
    write_init_scale: float = 0.01
    retention_init: float = 0.999
    max_forget: float = 0.1


@dataclass(frozen=True)
class GDPConfig:
    n_qk_heads: int
    n_v_heads: int
    qk_head_dim: int
    v_head_dim: int
    conv_kernel_size: int = 4
    output_gate: str = "mamba2"
    decay_activation: str = "softplus"
    decay_lower_bound: float | None = None
    num_householder: int = 3


@dataclass(frozen=True)
class DSAConfig:
    topk: int
    n_heads: int
    head_dim: int = 128
    rope_head_dim: int = 0
    match_nope: bool = True
    ssmax_scaling: bool = False
    norm_eps: float = 1e-6
    sharing: tuple[str, ...] | None = None
    fp8_indexer: bool = True
    fp8_kv_cache: bool = True
    fp8_kv_cache_scale_floor: float = 0.0
    fp8_indexer_q_amax_floor: float = 0.0
    fp8_indexer_k_amax_floor: float = 0.0


@dataclass(frozen=True)
class MoEConfig:
    num_experts: int
    num_experts_per_tok: int
    expert_hidden_dim: int
    expert_latent_dim: int
    num_shared_experts: int = 1
    routed_scale: float = 3.16
    num_expert_groups: int = 1
    num_expert_groups_per_tok: int = 1
    expert_latent_rms_norm: bool = True
    shortcut_moe_pos1: bool = True
    experts_fake_quant: str | None = "mxfp4"
    renorm_strategy: str = "NORMALIZED_SIGMOID"
    use_load_balancing_bias: bool = True
    router_bias_space: Literal["score", "logit"] = "score"


@dataclass(frozen=True)
class MTPConfig:
    n_layers: int
    depth: int
    is_moe: bool
    norm_strategy: str = "megatron"
    shortcut_moe: bool = False
    target_activation_layers: str = "-1"
    nope: str = "nope"
    dsa: DSAConfig | None = None


@dataclass(frozen=True)
class VisionConfig:
    image_token_id: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 1540
    max_image_size: int = 1540
    patch_size: int = 14
    rope_theta: float = 10000.0
    mm_projector_id: str = "patch_merge"
    spatial_merge_size: int = 2
    add_pre_mm_projector_layer_norm: bool = True
    adapter_bias: bool = False
    projector_gelu_tanh_approximate: bool = True


@dataclass(frozen=True)
class QuantizationConfig:
    qscheme_act: str = "BLOCK"
    qformat_weight: str = "fp8_e4m3"
    qdynamic_act: bool = True
    qscheme_weight: str = "BLOCK"
    use_ue8m0_for_qscales: bool = True
    block_size_out: int = 1
    block_size_in: int = 32
    quantize_kv_a: bool = False
    qformat_act: str = "fp8_e4m3"
    quantize_attn_projections: bool = True
    quantize_indexer_q_projection: bool = True

    @property
    def is_ocp_mxfp8(self) -> bool:
        return (
            self.qformat_weight == "fp8_e4m3"
            and self.qscheme_weight == "BLOCK"
            and (self.block_size_out, self.block_size_in) == (1, 32)
            and self.use_ue8m0_for_qscales
        )


def _parse_dsa(raw: dict[str, Any] | None, *, pattern_len: int | None = None) -> DSAConfig | None:
    if not raw or not raw.get("topk"):
        return None
    sharing_raw = raw.get("sharing")
    sharing: tuple[str, ...] | None = None
    if sharing_raw is not None:
        parts = [p.strip() for p in sharing_raw.split(",")]
        if pattern_len is not None:
            parts = _expand_pattern(parts, pattern_len)
        sharing = tuple(parts)
    return DSAConfig(
        topk=int(raw["topk"]),
        n_heads=int(raw["n_heads"]),
        head_dim=int(raw.get("head_dim", 128)),
        rope_head_dim=int(raw.get("rope_head_dim", 0)),
        match_nope=bool(raw.get("match_nope", True)),
        ssmax_scaling=bool(raw.get("ssmax_scaling", False)),
        norm_eps=float(raw.get("norm_eps", 1e-6)),
        sharing=sharing,
        fp8_indexer=bool(raw.get("fp8_indexer", True)),
        fp8_kv_cache=bool(raw.get("fp8_kv_cache", False)),
        fp8_kv_cache_scale_floor=float(raw.get("fp8_kv_cache_scale_floor") or 0.0),
        fp8_indexer_q_amax_floor=float(raw.get("fp8_indexer_q_amax_floor") or 0.0),
        fp8_indexer_k_amax_floor=float(raw.get("fp8_indexer_k_amax_floor") or 0.0),
    )


@dataclass(frozen=True)
class NemoChonkConfig:
    """Unified configuration for Mistral 5 NemoChonk (Nano & Flash)."""

    dim: int
    n_sublayers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    norm_eps: float
    vocab_size: int
    tied_embeddings: bool
    max_position_embeddings: int
    hybrid_layer_pattern: str
    squared_relu_tanh_clamp_scale: float
    unemb_logits_in_fp32: bool
    gdp: GDPConfig
    wide_residual: WideResidualConfig
    moe: MoEConfig
    dsa: DSAConfig
    mtp: MTPConfig | None
    vision: VisionConfig | None
    quantization: QuantizationConfig | None
    packed_mxfp4_routed_experts: bool
    blocks: tuple[BlockSpec, ...]
    core_numerics: CoreNumerics = "bf16"

    def __post_init__(self) -> None:
        validate_core_numerics(self.core_numerics)

    @classmethod
    def from_file(
        cls, path: str | Path, *, core_numerics: CoreNumerics = "bf16"
    ) -> "NemoChonkConfig":
        p = Path(path)
        if p.is_dir():
            p = p / "params.json"
        return cls.from_dict(json.loads(p.read_text()), core_numerics=core_numerics)

    @classmethod
    def from_dict(
        cls, raw: dict[str, Any], *, core_numerics: CoreNumerics = "bf16"
    ) -> "NemoChonkConfig":
        validated_core_numerics = validate_core_numerics(core_numerics)
        pattern = str(raw["hybrid_layer_pattern"])
        n_sublayers = int(raw["n_layers"])
        if len(pattern) != n_sublayers:
            raise ValueError(
                f"hybrid_layer_pattern length {len(pattern)} != n_layers {n_sublayers}"
            )
        if raw.get("layer_naming_convention", "megatron") != "megatron":
            raise ValueError(f"Unsupported layer_naming_convention={raw.get('layer_naming_convention')!r}")
        if raw.get("ffn_type", "squared_relu") != "squared_relu":
            raise ValueError(f"Unsupported ffn_type={raw.get('ffn_type')!r}")
        if raw.get("nope", "nope") != "nope":
            raise ValueError(f"NemoChonk requires nope='nope', got {raw.get('nope')!r}")

        wr_raw = raw["residual"]["wide_residual"]
        ret_raw = wr_raw["retention"]
        wide_residual = WideResidualConfig(
            num_residuals=int(wr_raw["num_residuals"]),
            wide_embedding=bool(wr_raw.get("wide_embedding", False)),
            write_init_scale=float(wr_raw.get("write_init_scale", 0.01)),
            retention_init=float(ret_raw.get("init", 0.999)),
            max_forget=float(ret_raw["max_forget"]),
        )
        if wide_residual.wide_embedding:
            raise ValueError("wide_embedding=True is not supported")

        gdp_raw = raw["gdp"]
        decay_raw = gdp_raw.get("decay") or {
            "activation": "softplus",
            "lower_bound": gdp_raw.get("decay_lower_bound"),
        }
        gdp = GDPConfig(
            n_qk_heads=int(gdp_raw["n_qk_heads"]),
            n_v_heads=int(gdp_raw["n_v_heads"]),
            qk_head_dim=int(gdp_raw["qk_head_dim"]),
            v_head_dim=int(gdp_raw["v_head_dim"]),
            conv_kernel_size=int(gdp_raw.get("conv_kernel_size", 4)),
            output_gate=str(gdp_raw.get("output_gate", "mamba2")),
            decay_activation=str(decay_raw.get("activation", "softplus")),
            decay_lower_bound=(
                None if decay_raw.get("lower_bound") is None else float(decay_raw["lower_bound"])
            ),
            num_householder=int(gdp_raw.get("num_householder", 3)),
        )
        if (
            gdp.n_qk_heads != gdp.n_v_heads
            or gdp.output_gate != "mamba2"
            or gdp.decay_activation != "softplus"
            or gdp.conv_kernel_size < 1
        ):
            raise ValueError(f"Unsupported GDP config: {gdp}")

        moe_raw = raw["moe"]
        bias_space = str(moe_raw.get("router_bias_space", "score"))
        if bias_space not in ("score", "logit"):
            raise ValueError(f"Unsupported router_bias_space={bias_space!r}")
        moe = MoEConfig(
            num_experts=int(moe_raw["num_experts"]),
            num_experts_per_tok=int(moe_raw["num_experts_per_tok"]),
            expert_hidden_dim=int(moe_raw["expert_hidden_dim"]),
            expert_latent_dim=int(moe_raw["expert_latent_dim"]),
            num_shared_experts=int(moe_raw.get("num_shared_experts", 1)),
            routed_scale=float(moe_raw.get("routed_scale", 1.0)),
            num_expert_groups=int(moe_raw.get("num_expert_groups", 1)),
            num_expert_groups_per_tok=int(moe_raw.get("num_expert_groups_per_tok", 1)),
            expert_latent_rms_norm=bool(moe_raw.get("expert_latent_rms_norm", True)),
            shortcut_moe_pos1=bool(moe_raw.get("shortcut_moe_pos1", True)),
            experts_fake_quant=moe_raw.get("experts_fake_quant"),
            renorm_strategy=str(moe_raw.get("renorm_strategy", "NORMALIZED_SIGMOID")),
            use_load_balancing_bias=bool(moe_raw.get("use_load_balancing_bias", True)),
            router_bias_space=bias_space,  # type: ignore[arg-type]
        )
        if not moe.shortcut_moe_pos1 or not moe.expert_latent_rms_norm:
            raise ValueError(f"NemoChonk requires shortcut_moe_pos1 and expert_latent_rms_norm: {moe}")
        if moe.renorm_strategy != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported renorm_strategy={moe.renorm_strategy!r}")

        dsa = _parse_dsa(raw.get("dsa"), pattern_len=n_sublayers)
        if dsa is None:
            raise ValueError("NemoChonk requires a dsa config block")

        mtp_raw = raw.get("mtp")
        mtp: MTPConfig | None = None
        if isinstance(mtp_raw, dict) and mtp_raw:
            mtp = MTPConfig(
                n_layers=int(mtp_raw["n_layers"]),
                depth=int(mtp_raw["depth"]),
                is_moe=bool(mtp_raw.get("is_moe", True)),
                norm_strategy=str(mtp_raw.get("norm_strategy", "megatron")),
                shortcut_moe=bool(mtp_raw.get("shortcut_moe", False)),
                target_activation_layers=str(mtp_raw.get("target_activation_layers", "-1")),
                nope=str(mtp_raw.get("nope", "nope")),
                dsa=_parse_dsa(mtp_raw.get("dsa")),
            )

        vis_raw = raw.get("vision_encoder")
        vision: VisionConfig | None = None
        if isinstance(vis_raw, dict) and vis_raw:
            vision = VisionConfig(
                image_token_id=int(vis_raw.get("image_token_id", 10)),
                image_break_token_id=int(vis_raw.get("image_break_token_id", 12)),
                image_end_token_id=int(vis_raw.get("image_end_token_id", 13)),
                hidden_size=int(vis_raw["hidden_size"]),
                intermediate_size=int(vis_raw["intermediate_size"]),
                num_hidden_layers=int(vis_raw["num_hidden_layers"]),
                num_attention_heads=int(vis_raw["num_attention_heads"]),
                num_channels=int(vis_raw.get("num_channels", 3)),
                image_size=int(vis_raw.get("image_size", vis_raw.get("max_image_size", 1540))),
                max_image_size=int(vis_raw.get("max_image_size", vis_raw.get("image_size", 1540))),
                patch_size=int(vis_raw["patch_size"]),
                rope_theta=float(vis_raw.get("rope_theta", 10000.0)),
                mm_projector_id=str(vis_raw.get("mm_projector_id", "patch_merge")),
                spatial_merge_size=int(vis_raw.get("spatial_merge_size", 2)),
                add_pre_mm_projector_layer_norm=bool(vis_raw.get("add_pre_mm_projector_layer_norm", True)),
                adapter_bias=bool(vis_raw.get("adapter_bias", False)),
                projector_gelu_tanh_approximate=bool(vis_raw.get("projector_gelu_tanh_approximate", True)),
            )

        q_raw = raw.get("quantization")
        quantization: QuantizationConfig | None = None
        if isinstance(q_raw, dict) and q_raw:
            quantization = QuantizationConfig(
                qscheme_act=str(q_raw.get("qscheme_act", "BLOCK")),
                qformat_weight=str(q_raw.get("qformat_weight", "fp8_e4m3")),
                qdynamic_act=bool(q_raw.get("qdynamic_act", True)),
                qscheme_weight=str(q_raw.get("qscheme_weight", "BLOCK")),
                use_ue8m0_for_qscales=bool(q_raw.get("use_ue8m0_for_qscales", True)),
                block_size_out=int(q_raw.get("block_size_out", 1)),
                block_size_in=int(q_raw.get("block_size_in", 32)),
                quantize_kv_a=bool(q_raw.get("quantize_kv_a", False)),
                qformat_act=str(q_raw.get("qformat_act", "fp8_e4m3")),
                quantize_attn_projections=bool(q_raw.get("quantize_attn_projections", True)),
                quantize_indexer_q_projection=bool(q_raw.get("quantize_indexer_q_projection", True)),
            )

        packed_mxfp4 = bool((raw.get("converted") or {}).get("PackMxfp4RoutedExperts", False))

        # Resolve decoder blocks with exact consolidated sublayer indices.
        # In Megatron-consolidated ML5 checkpoints:
        #   - Dense FFN (`-`) keys live under their own sublayer index (`mixer_idx + 1`).
        #   - Shortcut MoE (`E`) keys live under the preceding mixer's sublayer index (`mixer_idx`),
        #     leaving sublayer index `mixer_idx + 1` empty in safetensors.
        mixers, ffns = parse_hybrid_layer_pattern(pattern)
        blocks: list[BlockSpec] = []
        sub_idx = 0
        seen_full_indexer = False
        for block_idx, (mixer, ffn) in enumerate(zip(mixers, ffns, strict=True)):
            mixer_sub_idx = sub_idx
            if ffn == "dense":
                ffn_sub_idx: int | None = sub_idx + 1
                sub_idx += 2
            elif ffn == "moe":
                ffn_sub_idx = mixer_sub_idx
                sub_idx += 2
            else:
                ffn_sub_idx = None
                sub_idx += 1

            if mixer == "full_attention":
                if dsa.sharing is not None:
                    mode = dsa.sharing[mixer_sub_idx]
                    if mode not in ("full", "shared", "off"):
                        raise ValueError(f"Invalid dsa.sharing mode {mode!r} at sublayer {mixer_sub_idx}")
                    if mode == "shared" and not seen_full_indexer:
                        raise ValueError(
                            f"dsa.sharing='shared' at sublayer {mixer_sub_idx} requires a preceding 'full' attention layer"
                        )
                    use_sparse = mode in ("full", "shared")
                    has_indexer = mode == "full"
                else:
                    use_sparse = True
                    has_indexer = True
                if has_indexer:
                    seen_full_indexer = True
            else:
                use_sparse = False
                has_indexer = False

            blocks.append(
                BlockSpec(
                    block_idx=block_idx,
                    mixer_sublayer_idx=mixer_sub_idx,
                    ffn_sublayer_idx=ffn_sub_idx,
                    mixer_type=mixer,
                    ffn_type=ffn,
                    use_sparse=use_sparse,
                    has_indexer=has_indexer,
                )
            )
        assert sub_idx == n_sublayers, f"Internal parse error: {sub_idx} != {n_sublayers}"

        return cls(
            dim=int(raw["dim"]),
            n_sublayers=n_sublayers,
            head_dim=int(raw["head_dim"]),
            hidden_dim=int(raw["hidden_dim"]),
            n_heads=int(raw["n_heads"]),
            n_kv_heads=int(raw["n_kv_heads"]),
            norm_eps=float(raw.get("norm_eps", 1e-5)),
            vocab_size=int(raw["vocab_size"]),
            tied_embeddings=bool(raw.get("tied_embeddings", False)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 1048576)),
            hybrid_layer_pattern=pattern,
            squared_relu_tanh_clamp_scale=float(raw.get("squared_relu_tanh_clamp_scale", 16.0)),
            unemb_logits_in_fp32=bool(raw.get("unemb_logits_in_fp32", True)),
            gdp=gdp,
            wide_residual=wide_residual,
            moe=moe,
            dsa=dsa,
            mtp=mtp,
            vision=vision,
            quantization=quantization,
            packed_mxfp4_routed_experts=packed_mxfp4,
            blocks=tuple(blocks),
            core_numerics=validated_core_numerics,
        )

    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    @property
    def has_mxfp8_core(self) -> bool:
        return self.quantization is not None and self.quantization.is_ocp_mxfp8

    @property
    def quantization_qdynamic_act(self) -> bool:
        """Whether this config enables dynamic MXFP8 core activation quantization."""
        return self.has_mxfp8_core and bool(self.quantization and self.quantization.qdynamic_act)

    def expected_tensor_contract(
        self,
        *,
        include_mtp: bool = True,
        include_vision: bool = True,
    ) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Exact `{checkpoint_key: (safetensors_dtype, shape)}` contract for this config.

        Covers 100% of tensors in real NemoChonk Nano-95B-A7B (60,861 keys) and
        Flash-422B-A24B (77,432 keys) consolidated safetensors checkpoints.
        """
        specs: dict[str, tuple[str, tuple[int, ...]]] = {}
        d = self.dim
        s = self.wide_residual.num_residuals
        mxfp8 = self.has_mxfp8_core
        block_in = self.quantization.block_size_in if self.quantization else 32

        def add(name: str, shape: tuple[int, ...], dtype: str = "BF16") -> None:
            if name in specs:
                raise ValueError(f"Duplicate tensor in contract: {name}")
            specs[name] = (dtype, shape)

        def add_linear(prefix: str, out_f: int, in_f: int, *, scaled: bool) -> None:
            add(f"{prefix}.weight", (out_f, in_f), "BF16")
            if scaled:
                if in_f % block_in != 0:
                    raise ValueError(f"{prefix}: in_features {in_f} not divisible by {block_in}")
                add(f"{prefix}.qscale_weight", (out_f, in_f // block_in), "F32")

        def add_wide_conn(prefix: str) -> None:
            add(f"{prefix}.reader.read_logit", (s,), "BF16")
            add(f"{prefix}.writer.write_logit", (s,), "BF16")
            add(f"{prefix}.writer.discount.retention_logit", (s,), "BF16")

        def add_indexer(prefix: str, dsa: DSAConfig, *, scale_wq_b: bool) -> None:
            add(f"{prefix}.q_input_norm.weight", (d,), "BF16")
            add(f"{prefix}.q_input_norm.bias", (d,), "BF16")
            add_linear(f"{prefix}.wq_b", dsa.n_heads * dsa.head_dim, d, scaled=scale_wq_b)
            add(f"{prefix}.wk.weight", (dsa.head_dim, d), "BF16")
            add(f"{prefix}.weights_proj.weight", (dsa.n_heads, d), "BF16")
            add(f"{prefix}.k_norm.weight", (dsa.head_dim,), "BF16")
            add(f"{prefix}.k_norm.bias", (dsa.head_dim,), "BF16")

        def add_moe(prefix: str, *, with_wide: bool, with_shortcut_norm: bool, scale_shared: bool) -> None:
            ne = self.moe.num_experts
            inter = self.moe.expert_hidden_dim
            latent = self.moe.expert_latent_dim
            shared_inter = inter * self.moe.num_shared_experts
            add(f"{prefix}.ffn_norm.weight", (d,), "BF16")
            if with_wide:
                add_wide_conn(f"{prefix}.ffn_connection")
                add(f"{prefix}.shortcut_moe_reader.read_logit", (s,), "BF16")
            if with_shortcut_norm:
                add(f"{prefix}.shortcut_moe_pre_norm.weight", (d,), "BF16")
            add(f"{prefix}.gate.weight", (ne, d), "BF16")
            if self.moe.use_load_balancing_bias:
                add(f"{prefix}.router_biases", (ne,), "F32")
            add(f"{prefix}.routed_expert_down_proj.weight", (latent, d), "BF16")
            add(f"{prefix}.routed_expert_norm.weight", (latent,), "BF16")
            add(f"{prefix}.routed_expert_up_proj.weight", (d, latent), "BF16")
            add_linear(f"{prefix}.shared_experts.w1", shared_inter, d, scaled=scale_shared)
            add_linear(f"{prefix}.shared_experts.w2", d, shared_inter, scaled=scale_shared)
            for e in range(ne):
                if self.packed_mxfp4_routed_experts:
                    add(f"{prefix}.experts.{e}.w1.weight", (inter, latent // 2), "U8")
                    add(f"{prefix}.experts.{e}.w1.weight_scale", (inter, latent // 32), "U8")
                    add(f"{prefix}.experts.{e}.w2.weight", (latent, inter // 2), "U8")
                    add(f"{prefix}.experts.{e}.w2.weight_scale", (latent, inter // 32), "U8")
                else:
                    add(f"{prefix}.experts.{e}.w1.weight", (inter, latent), "BF16")
                    add(f"{prefix}.experts.{e}.w2.weight", (latent, inter), "BF16")

        # Outer trunk tensors
        add("tok_embeddings.weight", (self.vocab_size, d), "BF16")
        add("wide_residual_readout.read_logit", (s,), "BF16")
        add("norm.weight", (d,), "BF16")
        if not self.tied_embeddings:
            add("output.weight", (self.vocab_size, d), "BF16")

        # Trunk blocks
        q_attn_scaled = mxfp8 and bool(self.quantization and self.quantization.quantize_attn_projections)
        q_idx_scaled = mxfp8 and bool(self.quantization and self.quantization.quantize_indexer_q_projection)
        for blk in self.blocks:
            mp = f"layers.{blk.mixer_sublayer_idx}"
            add(f"{mp}.attention_norm.weight", (d,), "BF16")
            add_wide_conn(f"{mp}.attention_connection")
            if blk.is_gdp:
                # GDP linear-attention projections stay BF16 (no qscale_weight in ML5 checkpoints).
                g = self.gdp
                q_dim = g.n_qk_heads * g.qk_head_dim
                k_dim = g.n_qk_heads * g.num_householder * g.qk_head_dim
                v_dim = g.n_v_heads * g.num_householder * g.v_head_dim
                o_dim = g.n_v_heads * g.v_head_dim
                add(f"{mp}.attention.wq.weight", (q_dim, d), "BF16")
                add(f"{mp}.attention.wk.weight", (k_dim, d), "BF16")
                add(f"{mp}.attention.wv.weight", (v_dim, d), "BF16")
                add(f"{mp}.attention.wo_gate.weight", (o_dim, d), "BF16")
                add(f"{mp}.attention.wo.weight", (d, o_dim), "BF16")
                add(f"{mp}.attention.w_decay.weight", (g.n_v_heads, d), "BF16")
                add(f"{mp}.attention.w_beta.weight", (g.n_v_heads * g.num_householder, d), "BF16")
                add(f"{mp}.attention.q_conv1d.weight", (q_dim, g.conv_kernel_size), "BF16")
                add(f"{mp}.attention.k_conv1d.weight", (k_dim, g.conv_kernel_size), "BF16")
                add(f"{mp}.attention.v_conv1d.weight", (v_dim, g.conv_kernel_size), "BF16")
                add(f"{mp}.attention.decay.A_log", (g.n_v_heads,), "BF16")
                add(f"{mp}.attention.decay.dt_bias", (g.n_v_heads,), "BF16")
                add(f"{mp}.attention.o_norm.weight", (o_dim,), "BF16")
            else:
                q_out = self.n_heads * self.head_dim
                kv_out = self.n_kv_heads * self.head_dim
                add_linear(f"{mp}.attention.wq", q_out, d, scaled=q_attn_scaled)
                add_linear(f"{mp}.attention.wk", kv_out, d, scaled=q_attn_scaled)
                add_linear(f"{mp}.attention.wv", kv_out, d, scaled=q_attn_scaled)
                add_linear(f"{mp}.attention.wo", d, q_out, scaled=q_attn_scaled)
                if blk.has_indexer:
                    add_indexer(f"{mp}.attention.indexer", self.dsa, scale_wq_b=q_idx_scaled)

            if blk.is_dense_ffn:
                assert blk.ffn_sublayer_idx is not None
                fp = f"layers.{blk.ffn_sublayer_idx}"
                add(f"{fp}.ffn_norm.weight", (d,), "BF16")
                add_wide_conn(f"{fp}.ffn_connection")
                add_linear(f"{fp}.ffn.ffn.w1", self.hidden_dim, d, scaled=mxfp8)
                add_linear(f"{fp}.ffn.ffn.w2", d, self.hidden_dim, scaled=mxfp8)
            elif blk.is_moe:
                assert blk.ffn_sublayer_idx == blk.mixer_sublayer_idx
                add_moe(mp, with_wide=True, with_shortcut_norm=True, scale_shared=mxfp8)

        # Native MTP head
        if include_mtp and self.mtp is not None:
            mtp = self.mtp
            if mtp.norm_strategy == "megatron":
                add("mtp_norm_e.weight", (d,), "BF16")
                add("mtp_norm_h.weight", (d,), "BF16")
            add_linear("mtp_linear", d, 2 * d, scaled=mxfp8)
            add("mtp_norm.weight", (d,), "BF16")
            for idx in range(mtp.n_layers):
                p = f"mtp_layers.{idx}"
                add(f"{p}.attention_norm.weight", (d,), "BF16")
                q_out = self.n_heads * self.head_dim
                kv_out = self.n_kv_heads * self.head_dim
                add_linear(f"{p}.attention.wq", q_out, d, scaled=q_attn_scaled)
                add_linear(f"{p}.attention.wk", kv_out, d, scaled=q_attn_scaled)
                add_linear(f"{p}.attention.wv", kv_out, d, scaled=q_attn_scaled)
                add_linear(f"{p}.attention.wo", d, q_out, scaled=q_attn_scaled)
                if mtp.dsa is not None:
                    add_indexer(f"{p}.attention.indexer", mtp.dsa, scale_wq_b=q_idx_scaled)
                if mtp.is_moe:
                    add_moe(
                        p,
                        with_wide=False,
                        with_shortcut_norm=mtp.shortcut_moe,
                        scale_shared=mxfp8,
                    )
                else:
                    add(f"{p}.ffn_norm.weight", (d,), "BF16")
                    add_linear(f"{p}.ffn.ffn.w1", self.hidden_dim, d, scaled=mxfp8)
                    add_linear(f"{p}.ffn.ffn.w2", d, self.hidden_dim, scaled=mxfp8)

        # Pixtral 30L Vision tower
        if include_vision and self.vision is not None:
            v = self.vision
            vh = v.hidden_size
            vi = v.intermediate_size
            merge = v.spatial_merge_size
            add("vision_encoder.patch_conv.weight", (vh, v.num_channels, v.patch_size, v.patch_size), "BF16")
            add("vision_encoder.ln_pre.weight", (vh,), "BF16")
            for idx in range(v.num_hidden_layers):
                vp = f"vision_encoder.transformer.layers.{idx}"
                add(f"{vp}.attention_norm.weight", (vh,), "BF16")
                add(f"{vp}.attention.wq.weight", (vh, vh), "BF16")
                add(f"{vp}.attention.wk.weight", (vh, vh), "BF16")
                add(f"{vp}.attention.wv.weight", (vh, vh), "BF16")
                add(f"{vp}.attention.wo.weight", (vh, vh), "BF16")
                add(f"{vp}.ffn_norm.weight", (vh,), "BF16")
                add(f"{vp}.feed_forward.w1.weight", (vi, vh), "BF16")
                add(f"{vp}.feed_forward.w2.weight", (vh, vi), "BF16")
                add(f"{vp}.feed_forward.w3.weight", (vi, vh), "BF16")
            if v.add_pre_mm_projector_layer_norm:
                add("pre_mm_projector_norm.weight", (vh,), "BF16")
            add("patch_merger.merging_layer.weight", (vh, vh * merge * merge), "BF16")
            add("vision_language_adapter.w_in.weight", (d, vh), "BF16")
            add("vision_language_adapter.w_out.weight", (d, d), "BF16")
            if v.adapter_bias:
                add("vision_language_adapter.w_in.bias", (d,), "BF16")
                add("vision_language_adapter.w_out.bias", (d,), "BF16")

        return specs
