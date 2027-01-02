#!/usr/bin/env python3
"""Shared native K6 core projections (trellis ABI v1).

Dimensions are local [K,N] after TP2 placement, not the full checkpoint sizes.
Whole/replicated MLA and latent operands retain their full dimensions. GLM
and Kimi kv_a use stored N640 with a caller-side N576 trim; Flash is NoPE
and uses native N512 without padding. Unpadded N576 is unsupported.
Independently calibrated projections are never concatenated. One fixed
arithmetic covers rows 1 through 4096.

KDA q/k/v/g share one activation and run as one grouped launch per H128
stage. Each projection retains its own payload, scales and rotation. Native
prefill decodes exact FP16 weights in shared memory, never into global scratch.
"""
from __future__ import annotations

import argparse
import inspect
import re
from functools import partial
import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer

# (name, K, N, shard side): side 1 = output units, side 2 = input units.
# Whole/replicated tensors use output units, as their EXL3 payload is unsliced.
KIMI_SHAPES = (
    ("kda_qkvg_tp2", 7168, 6144, 1),
    ("kda_o_tp2", 6144, 7168, 2),
    ("shared_gate_up_tp2", 7168, 3072, 1),
    ("shared_down_tp2", 3072, 7168, 2),
    ("latent_down", 7168, 3584, 1),
    ("latent_up", 3584, 7168, 1),
    ("mla_q_a", 7168, 1536, 1),
    ("mla_kv_a_padded", 7168, 640, 1),
    ("mla_q_b_owned", 1536, 18432, 1),
    ("mla_q_b_tp2", 1536, 9216, 1),
    ("mla_g_owned", 7168, 12288, 1),
    ("mla_o_owned", 12288, 7168, 1),
    ("lm_head", 7168, 163840, 1),
    ("shared_down_owned", 6144, 7168, 1),
)


# GLM 5.3 architecture, with whole and TP2 attention/FFN ownership. Builds do
# not read checkpoints; runtime headers must match one of these exact shapes.
GLM_SHAPES = (
    ("glm_q_a", 6144, 2048, 1),
    ("glm_kv_a_padded", 6144, 640, 1),
    ("glm_q_b", 2048, 16384, 1),
    ("glm_q_b_tp2", 2048, 8192, 1),
    ("glm_o", 16384, 6144, 1),
    ("glm_o_tp2", 8192, 6144, 2),
    ("glm_dense_gate_up", 6144, 12288, 1),
    ("glm_dense_gate_up_tp2", 6144, 6144, 1),
    ("glm_dense_down", 12288, 6144, 1),
    ("glm_dense_down_tp2", 6144, 6144, 2),
    ("glm_shared_gate_up", 6144, 2048, 1),
    ("glm_shared_gate_up_tp2", 6144, 1024, 1),
    ("glm_shared_down", 2048, 6144, 1),
    ("glm_shared_down_tp2", 1024, 6144, 2),
    ("glm_lm_head", 6144, 154880, 1),
)
# GLM-5.4 has GLM-5.3's matrices, plus its full-indexer linears (`wq_b` 2048->4096 and `wk` 6144->128, which stock
# FITQ 2.0 encodes natively on looped-region layers). Its kv_a stays BF16/decoded: 576 outputs are no multiple of the
# 128-row rotation. Its own family keeps the FITQ programs out of GLM-5.3 builds.
GLM54_SHAPES = (
    *tuple((name.replace("glm_", "glm54_", 1), *shape) for name, *shape in GLM_SHAPES if name != "glm_kv_a_padded"),
    ("glm54_index_q", 2048, 4096, 1),
    ("glm54_index_k", 6144, 128, 1),
)
# GLM Flash is NoPE: kv_a is N512, not the padded N640 GLM/Kimi operand.
# Gate/up and q/k/v remain independently calibrated projections.
GLMF_SHAPES = (
    ("glmf_kda_qkv", 4096, 8192, 1),
    ("glmf_kda_qkv_tp2", 4096, 4096, 1),
    ("glmf_kda_o", 8192, 4096, 1),
    ("glmf_kda_o_tp2", 4096, 4096, 2),
    ("glmf_q_a", 4096, 1536, 1),
    ("glmf_kv_a", 4096, 512, 1),
    ("glmf_q_b", 1536, 16384, 1),
    ("glmf_q_b_tp2", 1536, 8192, 1),
    ("glmf_o", 16384, 4096, 1),
    ("glmf_o_tp2", 8192, 4096, 2),
    ("glmf_dense_gate_up", 4096, 12288, 1),
    ("glmf_dense_gate_up_tp2", 4096, 6144, 1),
    ("glmf_dense_down", 12288, 4096, 1),
    ("glmf_dense_down_tp2", 6144, 4096, 2),
    ("glmf_shared_gate_up", 4096, 2048, 1),
    ("glmf_shared_gate_up_tp2", 4096, 1024, 1),
    ("glmf_shared_down", 2048, 4096, 1),
    ("glmf_shared_down_tp2", 1024, 4096, 2),
    ("glmf_lm_head", 4096, 154880, 1),
)
# Muse K/V share geometry, not calibration: run the KV program twice.
MUSE_SHAPES = (
    ("muse_q_tp2", 8192, 4096, 1),
    ("muse_q", 8192, 8192, 1),
    ("muse_kv_tp2", 8192, 512, 1),
    ("muse_kv", 8192, 1024, 1),
    ("muse_o_tp2", 4096, 8192, 2),
    ("muse_o", 8192, 8192, 1),
    ("muse_pre_expert", 8192, 4096, 1),
    ("muse_post_expert", 4096, 8192, 1),
    # The MoE frontend/backend split on a pair (single residency): pre_expert by output
    # columns, post_expert by input columns (an F32 K-split core reduced in rank order).
    ("muse_pre_expert_tp2", 8192, 2048, 1),
    ("muse_post_expert_tp2", 2048, 8192, 2),
    ("muse_lm_head", 8192, 202112, 1),
)

# Mistral Large 4: MLA without q-LoRA (wq straight from the hidden state),
# kv_a N576 padded to N640 on RoPE layers and native N512 on NoPE layers,
# 64 heads x 128 (v 128), dense layer 0 (I 24576), one shared expert (I 6144).
ML4_SHAPES = (
    ("ml4_q", 6144, 8192, 1),
    # Also the indexer's wq_b [4096, 6144] when the recipe moves it into the core.
    ("ml4_q_tp2", 6144, 4096, 1),
    ("ml4_kv_a_padded", 6144, 640, 1),
    ("ml4_kv_a_nope", 6144, 512, 1),
    ("ml4_o", 8192, 6144, 1),
    ("ml4_o_tp2", 4096, 6144, 2),
    ("ml4_dense_gate_up", 6144, 24576, 1),
    ("ml4_dense_gate_up_tp2", 6144, 12288, 1),
    ("ml4_dense_down", 24576, 6144, 1),
    ("ml4_dense_down_tp2", 12288, 6144, 2),
    ("ml4_shared_gate_up", 6144, 6144, 1),
    ("ml4_shared_gate_up_tp2", 6144, 3072, 1),
    ("ml4_shared_down", 6144, 6144, 1),
    ("ml4_shared_down_tp2", 3072, 6144, 2),
    ("ml4_lm_head", 6144, 204800, 1),
)
# Step-5 (head_dim 192, 64 Q / 4 KV heads): K6/K8 target core with the current
# two-GPU head split (q/k/v rows, o_proj columns) and whole FFNs and heads; its
# three MTP stages are K4 throughout, each with its own vocabulary head. A fifth
# element names a width other than K6. Shipping K4 names stay unchanged;
# explicit K8 screens get a _k8 suffix.
STEP5_SHAPES = (
    ("step5_q", 4096, 12288, 1),
    ("step5_q_tp2", 4096, 6144, 1),
    ("step5_kv", 4096, 768, 1),
    ("step5_kv_tp2", 4096, 384, 1),
    ("step5_o", 12288, 4096, 1),
    ("step5_o_tp2", 6144, 4096, 2),
    ("step5_shared_gate_up", 4096, 1536, 1),
    ("step5_shared_down", 1536, 4096, 1),
    ("step5_dense_gate_up", 4096, 13824, 1),
    ("step5_dense_down", 13824, 4096, 1),
    ("step5_lm_head", 4096, 128896, 1),
    ("step5_mtp_q", 4096, 12288, 1, 4),
    ("step5_mtp_kv", 4096, 768, 1, 4),
    ("step5_mtp_o", 12288, 4096, 1, 4),
    ("step5_mtp_gate_up", 4096, 13824, 1, 4),
    ("step5_mtp_down", 13824, 4096, 1, 4),
    ("step5_mtp_eh", 8192, 4096, 1, 4),
    ("step5_mtp_head", 4096, 128896, 1, 4),
)
# Body shapes cover both target F32 and recurrent-drafter BF16 egress.
INKLING_SHAPES = (
    ("inkling_q", 4608, 6144, 1), ("inkling_q_tp2", 4608, 3072, 1),
    ("inkling_rel", 4608, 768, 1), ("inkling_rel_tp2", 4608, 384, 1),
    ("inkling_kv", 4608, 1024, 1), ("inkling_kv_tp2", 4608, 512, 1),
    ("inkling_o", 6144, 4608, 1), ("inkling_o_tp2", 3072, 4608, 2),
    ("inkling_mlp_up", 4608, 18432, 1), ("inkling_mlp_up_tp2", 4608, 9216, 1),
    ("inkling_mlp_down", 18432, 4608, 1), ("inkling_mlp_down_tp2", 9216, 4608, 2),
    ("inkling_head", 4608, 201088, 1),
    ("inkling_head_rank0", 4608, 100608, 1),
    ("inkling_head_rank1", 4608, 100480, 1),
)
INKLING_TARGET_SHAPES = INKLING_SHAPES[:8] + INKLING_SHAPES[-3:]
# Hy4-flash (H=3072, q_lora=1024, kv_a=576 padded to 640, DSA 32h / SWA 64h,
# dense layer 0 I=13824, shared I=1536, LatentMoE H_latent=1536, vocab=120832):
# every TP1 and TP2 dimension is an exact multiple of 128; MUL1, and FITQ 2.0
# for HY4F_FITQ_STEMS.
HY4F_SHAPES = (
    ("hy4f_q_a", 3072, 1024, 1),
    ("hy4f_kv_a_padded", 3072, 640, 1),
    ("hy4f_q_b_dsa", 1024, 8192, 1),
    ("hy4f_q_b_dsa_tp2", 1024, 4096, 1),
    ("hy4f_q_b_swa", 1024, 16384, 1),
    ("hy4f_kv_b_dsa", 512, 14336, 1),
    ("hy4f_kv_b_dsa_tp2", 512, 7168, 1),
    ("hy4f_kv_b_swa", 512, 28672, 1),
    ("hy4f_gate_dsa", 3072, 8192, 1),
    ("hy4f_gate_dsa_tp2", 3072, 4096, 1),
    ("hy4f_gate_swa", 3072, 16384, 1),
    ("hy4f_o_dsa", 8192, 3072, 1),
    ("hy4f_o_dsa_tp2", 4096, 3072, 2),
    ("hy4f_o_swa", 16384, 3072, 1),
    ("hy4f_o_swa_tp2", 8192, 3072, 2),
    ("hy4f_dense_gate_up", 3072, 13824, 1),
    ("hy4f_dense_gate_up_tp2", 3072, 6912, 1),
    ("hy4f_dense_down", 13824, 3072, 1),
    ("hy4f_dense_down_tp2", 6912, 3072, 2),
    ("hy4f_shared_gate_up", 3072, 1536, 1),
    ("hy4f_shared_gate_up_tp2", 3072, 768, 1),
    ("hy4f_shared_down", 1536, 3072, 1),
    ("hy4f_shared_down_tp2", 768, 3072, 2),
    ("hy4f_draft_gate_up", 3072, 9216, 1),
    ("hy4f_draft_gate_up_tp2", 3072, 4608, 1),
    ("hy4f_draft_down", 9216, 3072, 1),
    ("hy4f_draft_down_tp2", 4608, 3072, 2),
    ("hy4f_lm_head", 3072, 120832, 1),
    ("hy4f_lm_head_tp2", 3072, 60416, 1),
)
# The matrices a native FITQ 2.0 Hy4-flash package can encode (#1159). The rest have no FITQ programs: kv_a
# stores 576 outputs, no multiple of the 128-row rotation; the drafter has its own fq6 projections; and the engine
# decodes the head to BF16 on the host. kv_b runs once, at load: absorbed MLA reads it as BF16.
HY4F_FITQ_STEMS = frozenset(name for name, *_ in HY4F_SHAPES
                            if name != "hy4f_kv_a_padded" and not name.startswith(("hy4f_draft_", "hy4f_lm_head")))
# DFly2.1 reuses DSA shapes and the existing draft FFN geometries. Only its
# fusion and logit correction need new geometries (lead rank only).
HY4F_DFLY_FQ6 = (
    ("hy4f_draft_join", 6144, 3072, 1),
    ("hy4f_draft_logit_down", 3072, 128, 1),
)
HY4F_DFLY_FQ6_ONLY = frozenset(item[0] for item in HY4F_DFLY_FQ6)
# Hy4 (H=6144, q_lora=2048, kv_a=576 padded to 640, uniform DSA 64h,
# dense layer 0 / DFly2 I=18432, shared I=2048, vocab=120832):
# every TP1 and TP2 dimension is an exact multiple of 128; MUL1 codebook only.
HY4_SHAPES = (
    ("hy4_q_a", 6144, 2048, 1),
    ("hy4_kv_a_padded", 6144, 640, 1),
    ("hy4_q_b_dsa", 2048, 16384, 1),
    ("hy4_q_b_dsa_tp2", 2048, 8192, 1),
    ("hy4_kv_b_dsa", 512, 28672, 1),
    ("hy4_kv_b_dsa_tp2", 512, 14336, 1),
    ("hy4_gate_dsa", 6144, 16384, 1),
    ("hy4_gate_dsa_tp2", 6144, 8192, 1),
    ("hy4_o_dsa", 16384, 6144, 1),
    ("hy4_o_dsa_tp2", 8192, 6144, 2),
    ("hy4_dense_gate_up", 6144, 18432, 1),
    ("hy4_dense_gate_up_tp2", 6144, 9216, 1),
    ("hy4_dense_down", 18432, 6144, 1),
    ("hy4_dense_down_tp2", 9216, 6144, 2),
    ("hy4_shared_gate_up_tp2", 6144, 1024, 1),
    ("hy4_shared_down", 2048, 6144, 1),
    ("hy4_shared_down_tp2", 1024, 6144, 2),
    ("hy4_lm_head", 6144, 120832, 1),
    ("hy4_lm_head_tp2", 6144, 60416, 1),
)
# Published 09ff8d43b2f compact target projections (K,N,rotation side).
# MLA attention is whole on its owning rank; HCA groups are independent
# 4096x1024 projections. KV-A already stores 640 columns (logical 576).
# Include H128 TP2 HCA, FFN slices, and the replicated dSpark tap projection.
ERNIE55F_TARGET_SHAPES = (
    ("ernie55f_q_a_group", 4096, 1024, 1),
    ("ernie55f_kv_comp", 4096, 512, 1),
    ("ernie55f_kv_a_stored", 4096, 640, 1),
    ("ernie55f_hca_q_up", 1024, 32768, 1),
    ("ernie55f_q_b_hca_tp2", 1024, 16384, 1),
    ("ernie55f_hca_gate", 1024, 8192, 1),
    ("ernie55f_hca_gate_tp2", 1024, 4096, 1),
    ("ernie55f_hca_o", 8192, 4096, 1),
    ("ernie55f_hca_o_tp2", 4096, 4096, 2),
    ("ernie55f_mla_o", 16384, 4096, 1),
    ("ernie55f_latent_in", 4096, 2048, 1),
    ("ernie55f_latent_out", 2048, 4096, 1),
    ("ernie55f_shared_down_tp2", 1024, 4096, 2),
    ("ernie55f_dense_up", 4096, 14336, 1),
    ("ernie55f_dense_down", 14336, 4096, 1),
    ("ernie55f_dense_up_tp2", 4096, 7168, 1),
    ("ernie55f_dense_down_tp2", 7168, 4096, 2),
)
ERNIE55F_SHAPES = (*ERNIE55F_TARGET_SHAPES, ("ernie55f_draft_feature", 12288, 4096, 1))
# Qwen4-35B-A3B MC compact core (#610): every layout places GDN, attention and the shared
# expert by whole layer, so every projection is a side-1 whole shape. The gated q_proj
# shares the GDN in_proj_qkv geometry, o_proj the GDN out_proj, and the shared-expert
# gate/up share k/v's. GDN in_proj_a/b (N32) and the shared-expert gate (N1) stay BF16.
QWEN4MOE_MTP_FC = ("qwen4moe_mtp_fc", 2048, 2048, 1)
QWEN4MOE_SHAPES = (
    ("qwen4moe_qkv", 2048, 8192, 1),
    ("qwen4moe_gdn_z", 2048, 4096, 1),
    ("qwen4moe_o", 4096, 2048, 1),
    ("qwen4moe_kv_shared_gate_up", 2048, 512, 1),
    ("qwen4moe_index_qk", 2048, 640, 1),
    ("qwen4moe_shared_down", 512, 2048, 1),
    ("qwen4moe_lm_head", 2048, 248320, 1),
)
# Ergo MC retains one calibrated payload per fused QKV, dense/shared up/down
# and vocabulary matrix. Q/K/V disjoint source bands are packed by the rank
# owner into one output slice; nothing is padded or dequantized.
ERGO_SHAPES = (
    ("ergo_qkv", 8192, 10240, 1),
    ("ergo_qkv_tp2", 8192, 5120, 1),
    ("ergo_wo_shared", 8192, 8192, 1),
    ("ergo_wo_shared_down_tp2", 4096, 8192, 2),
    ("ergo_shared_up_tp2", 8192, 4096, 1),
    ("ergo_dense_up", 8192, 32768, 1),
    ("ergo_dense_up_tp2", 8192, 16384, 1),
    ("ergo_dense_down", 32768, 8192, 1),
    ("ergo_dense_down_tp2", 16384, 8192, 2),
    ("ergo_lm_head", 8192, 262144, 1),
)
# DeepSeek V4.1 Flash Mia EXL3 (#887): MUL1 codebook only (no MCG/FITQ, no K8 clones,
# no *_live twins — V4.1 runs exact-row projections inside bucketed decode graphs).
# Backbone head (129280 / TP2 64640, F32 output) and indexer.wq_b are K6; backbone core
# attention (TP1: wq_a, wkv, wq_b, 8x wo_a.slice, wo_b) and shared_experts (TP1 + TP2:
# output-sharded w1/w3 and input-sharded w2) are K5; MTP 0..2 dense (TP1-only on GPU0:
# main_proj, attention, shared_experts) ship at K4 (MIN 2.9bpw) and K3 (MAX 2xRTX).
_V41_MTP_DENSE = (
    ("v41_mtp_main_proj", 15360, 5120, 1),
    ("v41_mtp_q_a", 5120, 1280, 1),
    ("v41_mtp_kv", 5120, 512, 1),
    ("v41_mtp_q_b", 1280, 32768, 1),
    ("v41_mtp_o_a_slice", 4096, 1024, 1),
    ("v41_mtp_o_b", 8192, 5120, 1),
    ("v41_mtp_shared_gate_up", 5120, 2304, 1),
    ("v41_mtp_shared_down", 2304, 5120, 1),
)
V41_SHAPES = (
    # Backbone K6
    ("v41_head", 5120, 129280, 1),
    ("v41_head_tp2", 5120, 64640, 1),
    ("v41_indexer_q_b", 1280, 4096, 1),
    # Backbone K5 (attention TP1 + shared experts TP1/TP2)
    ("v41_q_a", 5120, 1280, 1, 5),
    ("v41_kv", 5120, 512, 1, 5),
    ("v41_q_b", 1280, 32768, 1, 5),
    ("v41_o_a_slice", 4096, 1024, 1, 5),
    ("v41_o_b", 8192, 5120, 1, 5),
    ("v41_shared_gate_up", 5120, 2304, 1, 5),
    ("v41_shared_gate_up_tp2", 5120, 1152, 1, 5),
    ("v41_shared_down", 2304, 5120, 1, 5),
    ("v41_shared_down_tp2", 1152, 5120, 2, 5),
    # MTP 0..2 TP1-only K4 (MIN) and K3 (MAX)
    *((*shape, 4) for shape in _V41_MTP_DENSE),
    *((*shape, 3) for shape in _V41_MTP_DENSE),
)
# FITQ 2.0 uses the same whole attention and TP1/TP2 shared FFN geometries.
# Keep the MUL1-only vocabulary and draft out of this independent selection.
V41_FITQ_SHAPES = (
    *((name.replace("v41_", "v41_fitq_", 1), k, n, side)
      for name, k, n, side, *bits in V41_SHAPES if name == "v41_indexer_q_b" or bits == [5]),
    ("v41_fitq_engram_wkv", 6144, 25600, 1),
    ("v41_fitq_indexer_wk", 512, 128, 1),
)
V41_FITQ_CODES = ("fq2p5", "fq3", "fq4", "fq5", "fq5p5")

# NemoChonk Flash (dim=5632, dense=22528, shared=7168, dsa_q=8192, dsa_kv=256,
# gdp_q=5120, gdp_k=15360, gdp_v=7680, gdp_o=2560, vocab=262144) and Nano (dim=3072,
# dense=12288, shared=4096, dsa_q=4096, dsa_kv=256, gdp_q=3072, gdp_k=9216,
# gdp_v=4608, gdp_o=1536, vocab=262144) MC compact cores (#993): GDP wq/wk/wv remain
# independently calibrated projections; every TP1 and TP2 shape is H128-aligned.
NEMOCHONK_SHAPES = (
    # Flash TP1 / TP2
    ("nemochonk_flash_gdp_q", 5632, 5120, 1),
    ("nemochonk_flash_gdp_q_tp2", 5632, 2560, 1),
    ("nemochonk_flash_gdp_k", 5632, 15360, 1),
    ("nemochonk_flash_gdp_k_tp2", 5632, 7680, 1),
    ("nemochonk_flash_gdp_v_tp2", 5632, 3840, 1),
    ("nemochonk_flash_gdp_wo_gate_tp2", 5632, 1280, 1),
    ("nemochonk_flash_gdp_o", 2560, 5632, 1),
    ("nemochonk_flash_gdp_o_tp2", 1280, 5632, 2),
    ("nemochonk_flash_dsa_q", 5632, 8192, 1),
    ("nemochonk_flash_dsa_kv", 5632, 256, 1),
    ("nemochonk_flash_dsa_o", 8192, 5632, 1),
    ("nemochonk_flash_dense_up", 5632, 22528, 1),
    ("nemochonk_flash_dense_up_tp2", 5632, 11264, 1),
    ("nemochonk_flash_dense_down", 22528, 5632, 1),
    ("nemochonk_flash_dense_down_tp2", 11264, 5632, 2),
    # Quantized MTP envelopes & FITQ 2.0 MTP indexer/LatentMoE projections use whole weights even on TP2.
    ("nemochonk_flash_mtp_linear", 11264, 5632, 1),
    ("nemochonk_flash_mtp_index_k", 5632, 128, 1),
    ("nemochonk_flash_mtp_index_q", 5632, 1024, 1),
    ("nemochonk_flash_mtp_routed_down", 5632, 1536, 1),
    ("nemochonk_flash_mtp_routed_up", 1536, 5632, 1),
    ("nemochonk_flash_shared_up", 5632, 7168, 1),
    ("nemochonk_flash_shared_up_tp2", 5632, 3584, 1),
    ("nemochonk_flash_shared_down", 7168, 5632, 1),
    ("nemochonk_flash_shared_down_tp2", 3584, 5632, 2),
    ("nemochonk_flash_lm_head", 5632, 262144, 1),
    ("nemochonk_flash_lm_head_tp2", 5632, 131072, 1),
    # Nano TP1 / TP2
    ("nemochonk_nano_gdp_q", 3072, 3072, 1),
    ("nemochonk_nano_gdp_q_tp2", 3072, 1536, 1),
    ("nemochonk_nano_gdp_k", 3072, 9216, 1),
    ("nemochonk_nano_gdp_k_tp2", 3072, 4608, 1),
    ("nemochonk_nano_gdp_v_tp2", 3072, 2304, 1),
    ("nemochonk_nano_gdp_wo_gate_tp2", 3072, 768, 1),
    ("nemochonk_nano_gdp_o", 1536, 3072, 1),
    ("nemochonk_nano_gdp_o_tp2", 768, 3072, 2),
    ("nemochonk_nano_dsa_q", 3072, 4096, 1),
    ("nemochonk_nano_dsa_kv", 3072, 256, 1),
    ("nemochonk_nano_dsa_o", 4096, 3072, 1),
    ("nemochonk_nano_dense_up", 3072, 12288, 1),
    ("nemochonk_nano_dense_up_tp2", 3072, 6144, 1),
    ("nemochonk_nano_dense_down", 12288, 3072, 1),
    ("nemochonk_nano_dense_down_tp2", 6144, 3072, 2),
    # Quantized MTP envelope & FITQ 2.0 MTP indexer/LatentMoE projections use whole weights even on TP2
    # (mtp_routed_down (3072, 768, 1) shares nemochonk_nano_gdp_wo_gate_tp2).
    ("nemochonk_nano_mtp_linear", 6144, 3072, 1),
    ("nemochonk_nano_mtp_index_k", 3072, 128, 1),
    ("nemochonk_nano_mtp_index_q", 3072, 512, 1),
    ("nemochonk_nano_mtp_routed_up", 768, 3072, 1),
    ("nemochonk_nano_shared_up_tp2", 3072, 2048, 1),
    ("nemochonk_nano_shared_down_tp2", 2048, 3072, 2),
    ("nemochonk_nano_lm_head", 3072, 262144, 1),
    ("nemochonk_nano_lm_head_tp2", 3072, 131072, 1),
)
# Muse-Glimmer-1.5-30B FITQ 2.0 dense core (#1074, #1453): H=6656, I=19968,
# Q/attn.gate=4096, KV=256 (52 dense layers; vocab=202048 stays native BF16
# because 202048 % 128 == 64). Every TP1 and TP2 shape is H128-aligned;
# FITQ fq6 by default (srow_bytes=4), with F32 egress on TP2 input-sharded outputs.
GLIMMER_SHAPES = (
    ("glimmer_q", 6656, 4096, 1),
    ("glimmer_kv", 6656, 256, 1),
    ("glimmer_o", 4096, 6656, 1),
    ("glimmer_mlp_gu", 6656, 19968, 1),
    ("glimmer_mlp_down", 19968, 6656, 1),
    ("glimmer_q_tp2", 6656, 2048, 1),
    ("glimmer_kv_tp2", 6656, 128, 1),
    ("glimmer_o_tp2", 2048, 6656, 2),
    ("glimmer_mlp_gu_tp2", 6656, 9984, 1),
    ("glimmer_mlp_down_tp2", 9984, 6656, 2),
)
# Ling-3.3 KDA and FFN split on TP2. MLA stays whole and shares the KDA output
# geometry on one card. The two 4096-square TP2 shapes shard different sides.
LING33_SHAPES = (
    ("ling33_kda_qkv", 4096, 8192, 1),
    ("ling33_kda_qkv_tp2", 4096, 4096, 1),
    ("ling33_o", 8192, 4096, 1),
    ("ling33_kda_o_tp2", 4096, 4096, 2),
    ("ling33_q_a", 4096, 1536, 1),
    ("ling33_q_b", 1536, 12288, 1),
    ("ling33_dense_gate_up", 4096, 10240, 1),
    ("ling33_dense_gate_up_tp2", 4096, 5120, 1),
    ("ling33_dense_down", 10240, 4096, 1),
    ("ling33_dense_down_tp2", 5120, 4096, 2),
    ("ling33_shared_gate_up", 4096, 1280, 1),
    ("ling33_shared_gate_up_tp2", 4096, 640, 1),
    ("ling33_shared_down", 1280, 4096, 1),
    ("ling33_shared_down_tp2", 640, 4096, 2),
    ("ling33_lm_head", 4096, 157184, 1),
)

FAMILY_SHAPES = {"inkling2": INKLING_SHAPES, "kimik3": KIMI_SHAPES, "glm": GLM_SHAPES, "glm54": GLM54_SHAPES, "glmf": GLMF_SHAPES, "step5": STEP5_SHAPES, "muse": MUSE_SHAPES, "ml4": ML4_SHAPES, "hy4f": HY4F_SHAPES, "hy4": HY4_SHAPES, "ernie55f": ERNIE55F_SHAPES, "ergo": ERGO_SHAPES, "qwen4moe": QWEN4MOE_SHAPES, "v41": V41_SHAPES, "nemochonk": NEMOCHONK_SHAPES, "glimmer": GLIMMER_SHAPES, "ling33": LING33_SHAPES, "v41_fitq": V41_FITQ_SHAPES}
# Vocabulary heads by name: whole, and one card's half of a head split over two.
LM_HEADS = ("_lm_head", "_lm_head_tp2")
F32_OUTPUTS = (262144, 131072, 163840, 154880, 128896, 202112, 204800, 201088, 100608, 100480, 120832, 60416, 248320, 129280, 64640, 157184)
F32_GEOMETRIES = frozenset({(4096, 8192, 2), (2048, 8192, 2), (16384, 8192, 2), (2048, 6656, 2), (9984, 6656, 2)})


def output_dtype(k, n, side, f32_outputs=F32_OUTPUTS):
    return "f32" if n in f32_outputs or (k, n, side) in F32_GEOMETRIES else "bf16"


def _bits(item):
    return item[4] if len(item) > 4 else 6


def _suffix(item):
    bits = _bits(item)
    if bits == 6 or (bits == 4 and item[0].startswith("step5_")):
        return ""
    return f"_k{bits}"


def _key(item):
    """Runtime lookup key: (K, N, side, bits); K6 keeps its historical 3-tuple."""
    return item[1:4] + (() if _bits(item) == 6 else (_bits(item),))


def shapes_for(families):
    """Canonicalize equal geometries so runtime lookup is never ambiguous."""
    result, seen = [], set()
    for family in families:
        for item in (*FAMILY_SHAPES[family], *(tuple((*shape[:4], 8) for shape in FAMILY_SHAPES[family] if _bits(shape) == 6)
                                                if family in ("kimik3", "glm", "glm54", "glmf", "muse", "step5", "inkling2", "hy4f", "hy4", "ernie55f", "ergo",
                                                              "qwen4moe", "nemochonk", "glimmer", "ling33", "v41_fitq") else ())):
            if _key(item) not in seen:
                result.append(item)
                seen.add(_key(item))
        if family == "hy4f" and _fitq_dense(6):
            for item in HY4F_DFLY_FQ6:
                if _key(item) not in seen:
                    result.append(item)
                    seen.add(_key(item))
    # The draft FCs are FITQ-only. Optional codes extend the fq6 shape like the body.
    if "qwen4moe" in families:
        for item in (QWEN4MOE_MTP_FC, (*QWEN4MOE_MTP_FC, 8)):
            if _fitq_dense(_bits(item)) and _key(item) not in seen:
                result.append(item)
    return tuple(result)


# The programs only V4.1's matrices run, on SM120: decode of its eight wo_a slices as one launch, and prefill of every
# matrix. stem -> (module below b12x.gemm.trellis_linear, function, arguments). Which of them runs at which row count is the
# engine's rule (`serving_capacity/v41_routes.rs`); it refuses a package that lacks one its checkpoint needs.
V41_ARCH = 120
V41_PROGRAMS = {
    **{f"v41_wo_a_decode_k{bits}_s8": ("_v41_wo_a", "compile_v41_wo_a_decode_aot", dict(bits=bits, splits=8))
       for bits in (3, 4, 5)},
    "v41_wo_a_ingress_bf16": ("_v41_prefill_a16", "compile_v41_wo_a_ingress_bf16_aot", {}),
    "v41_prefill_a16_k5_wo_a": ("_v41_prefill_a16", "compile_v41_prefill_a16_aot",
                                dict(bits=5, side=1, out_f32=False, wo_a_mode=True)),
    "v41_h128_ingress_bf16": ("_v41_prefill_a16", "compile_v41_h128_ingress_bf16_aot", {}),
    **{f"v41_prefill_a16_k{bits}_s{side}_bf16": ("_v41_prefill_a16", "compile_v41_prefill_a16_aot",
                                                 dict(bits=bits, side=side, out_f32=False))
       for bits, side in ((3, 1), (4, 1), (5, 1), (5, 2), (6, 1))},
    "v41_wo_a_staged_ingress": ("_v41_prefill_unpacked", "compile_v41_wo_a_staged_ingress_aot", {}),
    "v41_staged_ingress": ("_v41_prefill_unpacked", "compile_v41_staged_ingress_aot", {}),
    **{f"v41_mul1_unpack_k{bits}_s{side}": ("_v41_prefill_unpacked", "compile_v41_mul1_unpack_aot", dict(bits=bits, side=side))
       for bits, side in ((3, 1), (4, 1), (5, 1), (5, 2), (6, 1))},
    "v41_prefill_unpacked_bf16": ("_v41_prefill_unpacked", "compile_v41_prefill_unpacked_aot", dict(out_f32=False)),
}


# The two specialised INT8 programs take all eight inverse-RoPE slices together.
# MTP wo_a (K3/K4) and the F32 vocabulary run decode only.
V41_A8_PROGRAMS = {
    "v41_wo_a_quant_a8": ("_v41_prefill_a8", "compile_v41_wo_a_quant_a8_aot", {}),
    "v41_prefill_a8_k5_wo_a": ("_v41_prefill_a8", "compile_v41_prefill_a8_aot",
                              dict(bits=5, side=1, out_f32=False, wo_a_mode=True)),
}


def v41_a8_program_names():
    return [*V41_A8_PROGRAMS, "v41_h128_quant_a8",
            *(f"v41_prefill_a8_k{bits}_s{side}_bf16" for bits, side in ((3, 1), (4, 1), (5, 1), (5, 2), (6, 1)))]


# The same programs prefill the plain MUL1 matrices of other families on SM120 (#912 Track 2, #1025): they take K and N
# as scalars, so one per (bits, side, output) serves every geometry, 16-bit (A16) or INT8 (A8) activations. Side-1
# matrices write BF16 rows with the output transform applied; the input half of a TP2 split writes the raw F32
# accumulator its peers reduce before the output transform. The LM heads prefill in decode-width spans through the
# fused decode programs and take none of these.
# Resolve isolated WIP builds independently of the release union. The Hy4 DFly2
# and ERNIE dSpark projections use the same stems as their target matrices.
# ERNIE Flash and Ergo qualify only TP1 target matrices. Only TP2 needs raw partials.
MUL1_PREFILL_FAMILIES = ("glmf", "qwen4moe", "hy4", "hy4f", "ernie55f", "ergo")
MUL1_PREFILL_BITS = (3, 4, 5, 6, 8)
_MUL1_BIT_PATTERN = "|".join(map(str, MUL1_PREFILL_BITS))


def _mul1_prefill_program(name):
    """`(module, function, arguments)` of a generic MUL1 prefill program stem, or None."""
    if name in V41_PROGRAMS:
        return V41_PROGRAMS[name]
    if name in V41_A8_PROGRAMS:
        return V41_A8_PROGRAMS[name]
    if name == "v41_h128_quant_a8":
        return ("_v41_prefill_a8", "compile_v41_h128_quant_a8_aot", {})
    output = lambda dtype: {"f32": dict(out_f32=True), "raw_f32": dict(out_raw_f32=True)}.get(dtype, dict(out_f32=False))
    if found := re.fullmatch(r"v41_prefill_unpacked_(f32|raw_f32)", name):
        return ("_v41_prefill_unpacked", "compile_v41_prefill_unpacked_aot", output(found[1]))
    if found := re.fullmatch(rf"v41_mul1_unpack_k({_MUL1_BIT_PATTERN})_s([12])", name):
        return ("_v41_prefill_unpacked", "compile_v41_mul1_unpack_aot", dict(bits=int(found[1]), side=int(found[2])))
    if found := re.fullmatch(rf"v41_prefill_(a16|a8)_k({_MUL1_BIT_PATTERN})_s([12])_(bf16|f32|raw_f32)", name):
        return (f"_v41_prefill_{found[1]}", f"compile_v41_prefill_{found[1]}_aot",
                dict(bits=int(found[2]), side=int(found[3]), **output(found[4])))
    return None


def mul1_prefill_program_names(families):
    """Every generic MUL1 prefill program the selected families' plain matrices can run (both precisions). The engine
    binds those its launch lists name (`formats::mul1_prefill`) and refuses a package that lacks one."""
    widths = sorted({(_bits(item), item[3], "raw_f32" if item[3] == 2 else output_dtype(*item[1:4]))
                     for family in MUL1_PREFILL_FAMILIES if family in families
                     for item in shapes_for((family,)) if "lm_head" not in item[0]
                     and (item[3] != 2 or family not in ("ernie55f", "ergo"))})
    if not widths:
        return []
    names = ["v41_h128_ingress_bf16", "v41_staged_ingress", "v41_h128_quant_a8"]
    for bits, side, dtype in widths:
        names += [f"v41_mul1_unpack_k{bits}_s{side}", f"v41_prefill_unpacked_{dtype}",
                  f"v41_prefill_a16_k{bits}_s{side}_{dtype}", f"v41_prefill_a8_k{bits}_s{side}_{dtype}"]
    return list(dict.fromkeys(names))


def mul1_prefill_abi_names():
    """Every generic MUL1 prefill stem a build can state, whichever families it holds: the engine's ABI table
    (`v41_core_abi.json`) lists each, as SparkInfer's compile calls name their operands."""
    dtypes = ("bf16", "f32", "raw_f32")
    return ["v41_h128_ingress_bf16", "v41_staged_ingress", "v41_h128_quant_a8",
            *(f"v41_prefill_unpacked_{dtype}" for dtype in dtypes),
            *(f"v41_mul1_unpack_k{bits}_s{side}" for bits in MUL1_PREFILL_BITS for side in (1, 2)),
            *(f"v41_prefill_{acts}_k{bits}_s{side}_{dtype}" for acts in ("a16", "a8")
              for bits in MUL1_PREFILL_BITS for side in (1, 2) for dtype in dtypes)]


def v41_program_names(families, arch):
    """The stems `families.dense_trellis_k6.v41_programs` states: V4.1's prefill and `wo_a` programs, then its fused
    decode ones, then the MUL1 prefill programs other families' matrices need. Empty on other GPUs; an older pin
    states those it has, so a pin without the generic prefill programs leaves those matrices on their 16-bit chain."""
    if arch != V41_ARCH:
        return []
    names = []
    if "v41" in families:
        names += [*(V41_PROGRAMS if _probed("supports_v41_core") else ()),
                  *(v41_mul1_decode_stem(*spec) for spec in (_v41_mul1_decode_specs() if _v41_mul1_decode() else ()))]
    if _probed("supports_mul1_prefill"):
        if "v41" in families and _probed("supports_v41_core"):
            names += v41_a8_program_names()
        names += [name for name in mul1_prefill_program_names(families) if name not in names]
    return names


def v41_programs(families, arch):
    result = []
    for name in v41_program_names(families, arch):
        if (program := _mul1_prefill_program(name)) is None:
            continue  # a fused decode program; `programs` compiles it
        module, function, params = program
        compile_aot = getattr(importlib.import_module(f"b12x.gemm.trellis_linear.{module}"), function)
        # `max_rows` only tells the package's readers: one decode launch takes at most 128 rows.
        stated = {**params, "max_rows": 128} if "_decode_" in name else params
        result.append((name, "v41_core", stated, partial(compile_aot, **params)))
    return result


# Projections sharing one activation and geometry, launched as one group of four.
GROUPED_SHAPES = {"kda_qkvg_tp2": 4}
GROUPED_MAX_ROWS = 4096
FUSED_K8_MAX_ROWS = 129
# Hy4's LM head (6144x120832, F32) loses 1-4% at 1-24 rows, and its TP2 sibling
# (6144x60416, F32) is unmeasured in the same wide/short class; keep both on the
# unfused 3-program path.
FUSED_K8_EXCLUDED = frozenset({(6144, 120832, 1), (6144, 60416, 1)})
INKLING_TARGET_F32_GEOMETRIES = frozenset(
    shape[1:4] for shape in INKLING_TARGET_SHAPES
    if shape[3] == 1 and shape[2] not in F32_OUTPUTS
)


# GLM 5.3 Flash, Qwen4 MoE and Hy4-flash FITQ cores: width-bound FITQ codes (K6 q4k6, K8 plain8),
# each exported once the pinned SparkInfer tree decodes it. K8 plain8 rows take the
# fused K8 program (and its live twin) once the pinned tree compiles it, exactly
# as MCG/MUL1 do; until then they run the unfused three-program path.
FITQ_DENSE_CODES = {6: ("fitq_q4k6",), 8: ("fitq_plain8",)}
# Families whose every shape has them; Hy4-flash names its own (HY4F_FITQ_STEMS).
FITQ_DENSE_FAMILIES = ("glmf", "glm54", "qwen4moe", "nemochonk", "glimmer", "ling33", "v41_fitq")
FITQ_DENSE_PREFIXES = tuple(f"{family}_" for family in FITQ_DENSE_FAMILIES)
# Codes a build adds by name (`--fitq-dense-codes`) for the families whose engine binds them, because a package may
# store any core matrix in any of them: package name -> (SparkInfer codebook, width key).
FITQ_EXTRA_CODES = {
    "fq0p5": ("fitq_fq0p5", 20050), "fq0p75": ("fitq_fq0p75", 20075),
    "fq1": ("fitq_fq1", 20100), "fq1p25": ("fitq_fq1p25", 20125),
    "fq1p5": ("fitq_fq1p5", 20150), "fq1p75": ("fitq_fq1p75", 20175),
    "fq2": ("fitq_fq2", 2020), "fq2p5": ("fitq_q3k2p5", 10325),
    "fq3": ("fitq_fq3", 2030), "fq3p5": ("fitq_q2k3p5", 10235),
    "fq4": ("fitq_t4", 4), "fq4p5": ("fitq_q3k4p5", 10345), "fq5": ("fitq_q3k5", 1035),
    "fq5p5": ("fitq_q3k5p5", 10355),
}
FITQ_EXTRA_FAMILIES = ("hy4f", *FITQ_DENSE_FAMILIES)


def fitq_extra_codes(family):
    """Extra widths used by this family. Union builds can request other families' codes too."""
    if family == "v41_fitq":
        return V41_FITQ_CODES
    return tuple(FITQ_EXTRA_CODES) if family in FITQ_EXTRA_FAMILIES else ()


def shared_codebooks(families):
    """Codebooks per owning `(name, bits)` in a build of `families`. `shapes_for` keeps
    the first family's name for every geometry, so an owner exports the union of what
    every selected family with that geometry needs (e.g. `hy4_q_b_dsa_tp2` stands for the
    Qwen4 MoE qkv projection in a hy4 + qwen4moe build and needs MCG and FITQ beside its
    own MUL1). Owners whose own codebooks already cover every sharer are omitted."""
    built = tuple(f for f in families if f != "ergo")
    owners = {_key(item): item[0] for item in shapes_for(built)}
    needed = {}
    for family in built:
        for item in shapes_for((family,)):
            books = needed.setdefault(_key(item), [])
            books.extend(book for book in _codebooks(item[0], _bits(item)) if book not in books)
    result = {}
    for key, books in needed.items():
        name, bits = owners[key], (key[3] if len(key) > 3 else 6)
        own = _codebooks(name, bits)
        if set(books) - set(own):
            result[(name, bits)] = own + tuple(book for book in books if book not in own)
    return result


def _sparkinfer_capabilities_module():
    import _sparkinfer_capabilities
    return _sparkinfer_capabilities


def _fitq_dense(bits):
    """The FITQ core codes at `bits` the pinned SparkInfer tree decodes."""
    if bits not in FITQ_DENSE_CODES or not _probed("supports_dense_fitq"):
        return ()
    return tuple(code for code in FITQ_DENSE_CODES[bits]
                 if code != "fitq_q4k6" or _probed("supports_dense_fitq_q4k6"))


def _probed(name):
    """The answer of the capability probe `name`. A probe that does not exist is an error: read as
    "unsupported", it would drop every program behind it without a word."""
    module = _sparkinfer_capabilities_module()
    probe = getattr(module, name, None)
    if probe is None:
        raise AttributeError(f"{module.__name__} ({getattr(module, '__file__', 'no file')}) has no capability probe {name}; "
                             "if it was renamed or moved, ask for its new name here")
    return bool(probe())


def _fitq_fused():
    return _probed("supports_fused_fitq")


def _fitq_a8():
    return _probed("supports_fitq_a8")


# SM120 adaptive fused V4.1 MUL1 decode programs (ABI v16):
# exact 1..128 row cap, exported only for SM120 when `"v41" in families` and the pinned
# SparkInfer tree provides `b12x.integration.cuteafd.v41_mul1_decode`.
V41_MUL1_DECODE_MAX_ROWS = 128
V41_MUL1_DECODE_ARCH = 120


def _v41_mul1_decode():
    return _probed("supports_v41_mul1_decode")


def v41_mul1_decode_stem(k, n, bits, side, dtype):
    return f"v41_mul1_decode_k{bits}_s{side}_i{k}_o{n}_{dtype}"


def _v41_mul1_decode_specs():
    """The 25 plain dense V4.1 shapes (every V41_SHAPES entry except *_o_a_slice)."""
    seen, specs = set(), []
    for item in V41_SHAPES:
        name, k, n, side = item[:4]
        if name in ("v41_o_a_slice", "v41_mtp_o_a_slice"):
            continue
        bits = _bits(item)
        dtype = output_dtype(k, n, side)
        key = (k, n, bits, side, dtype)
        if key not in seen:
            seen.add(key)
            specs.append(key)
    return tuple(specs)


def v41_mul1_decode_programs(families=("v41",), *, arch=None):
    """SM120 adaptive fused V4.1 MUL1 decode programs (ABI v16, 25 exact shapes).

    Leaves SM121, non-V4.1 builds, and SparkInfer pins without `v41_mul1_decode.py` untouched.
    """
    if "v41" not in families or arch != V41_MUL1_DECODE_ARCH or not _v41_mul1_decode():
        return []
    from b12x.integration.cuteafd.v41_mul1_decode import compile_v41_mul1_fused_aot

    result = []
    for k, n, bits, side, dtype in _v41_mul1_decode_specs():
        stem = v41_mul1_decode_stem(k, n, bits, side, dtype)
        params = dict(
            input_features=k,
            output_features=n,
            bits=bits,
            sharded_side=side,
            output_dtype=dtype,
            max_rows=V41_MUL1_DECODE_MAX_ROWS,
        )
        result.append((stem, "v41_mul1_decode", params,
                       partial(compile_v41_mul1_fused_aot, **params)))
    return result


# SM120 adaptive fused MUL1 dense decode programs for non-V4.1 families (ABI v16, #912):
# Stage 2 exports strictly the LM heads (glmf, qwen4moe, hy4f, hy4; K6 + K8; side=1; f32;
# mma_mode="bf16_f32", max_rows=128). Exported only on SM120 when the pinned SparkInfer tree
# provides `b12x.integration.cuteafd.v41_mul1_decode`. Leaves SM121, untouched families, and
# every existing MCG/FITQ/Kimi-grouped/transforms/FITQ-A8/V4.1 program definition unchanged.
MUL1_DECODE_ARCH = 120
MUL1_DECODE_MAX_ROWS = 128
MUL1_LM_HEAD_FAMILIES = ("glmf", "qwen4moe", "hy4f", "hy4")


def mul1_decode_stem(k, n, bits, side, dtype):
    return f"mul1_decode_k{bits}_s{side}_i{k}_o{n}_{dtype}"


def _mul1_lm_head_specs(families):
    """Exact SM120 Stage 2 LM-head shapes (K6 + K8, side=1, f32) for selected families."""
    seen, specs = set(), []
    for family in families:
        if family not in MUL1_LM_HEAD_FAMILIES:
            continue
        for item in FAMILY_SHAPES[family]:
            name, k, n, side = item[:4]
            if not name.endswith(LM_HEADS):
                continue
            dtype = output_dtype(k, n, side)
            if dtype != "f32" or side != 1:
                raise ValueError(f"unexpected MUL1 LM-head geometry for {name}: {(k, n, side, dtype)}")
            for bits in (6, 8):
                key = (k, n, bits, side, dtype)
                if key not in seen:
                    seen.add(key)
                    specs.append(key)
    return tuple(specs)


def mul1_program_names(families, arch):
    """The stems `families.dense_trellis_k6.mul1_programs` states (SM120 only)."""
    if arch != MUL1_DECODE_ARCH or not _v41_mul1_decode():
        return []
    return [mul1_decode_stem(*spec) for spec in _mul1_lm_head_specs(families)]


def mul1_decode_programs(families=(), *, arch=None):
    """SM120 adaptive fused MUL1 dense decode programs for non-V4.1 LM heads (ABI v16).

    Uses `mma_mode="bf16_f32"` (matching `v41_head`) to prevent FP16 range saturation on
    F32 vocabulary logits with zero weight-bandwidth penalty on memory-bound heads.
    """
    if arch != MUL1_DECODE_ARCH or not _v41_mul1_decode():
        return []
    specs = _mul1_lm_head_specs(families)
    if not specs:
        return []
    from b12x.integration.cuteafd.v41_mul1_decode import compile_v41_mul1_fused_aot

    result = []
    for k, n, bits, side, dtype in specs:
        stem = mul1_decode_stem(k, n, bits, side, dtype)
        params = dict(
            input_features=k,
            output_features=n,
            bits=bits,
            sharded_side=side,
            output_dtype=dtype,
            max_rows=MUL1_DECODE_MAX_ROWS,
            mma_mode="bf16_f32",
        )
        result.append((stem, "mul1_decode", params,
                       partial(compile_v41_mul1_fused_aot, **params)))
    return result


# FITQ A8 (INT8 IMMA) prefill (#491): every FITQ core projection except the LM head gets one fused
# H128 + A8 program. A8 scratch offsets are fixed by the compiled row capacity.
FITQ_A8_MAX_ROWS = 4096


def _runs_a8(name):
    """Whether `name` runs in INT8, at prefill or decode: never the LM head, nor Hy4-flash's kv_b, which only runs at
    load (Hy4 owns the geometry they share)."""
    return not (name.endswith(LM_HEADS) or name.startswith(("hy4f_kv_b_", "hy4_kv_b_")))


def _a8_books(name, bits, shared=None):
    """FITQ codebooks of `name` at `bits` with A8 prefill programs."""
    if not _runs_a8(name):
        return ()
    books = tuple(book for book in _codebooks(name, bits, shared) if book.startswith("fitq"))
    if not books or not _fitq_a8():
        return ()
    return books


def _a8_policy(name, book, bits, shared=None):
    if book not in _a8_books(name, bits, shared):
        return {}
    width = "_k8" if bits == 8 else ""
    return {"a8_program": f"trellis_{name}_{book}{width}_a8"}


def _codebooks(name, bits=6, shared=None):
    """Codebooks of `name` at `bits`; `shared` (see `shared_codebooks`) widens an owner
    of a geometry other selected families also use."""
    if shared and (name, bits) in shared:
        return shared[(name, bits)]
    if name.startswith("hy4f_draft_"):
        return (() if name in HY4F_DFLY_FQ6_ONLY else ("mul1",)) + (_fitq_dense(6) if bits == 6 else ())
    if name == QWEN4MOE_MTP_FC[0]:
        return _fitq_dense(bits)
    if name.startswith("inkling_head_rank"):
        return ("mcg",)
    if name.startswith(("glimmer_", "glm54_", "ling33_", "v41_fitq_")):
        return _fitq_dense(bits)
    if name in HY4F_FITQ_STEMS:
        return ("mul1", *_fitq_dense(bits))
    if name.startswith(("hy4f_", "hy4_", "ernie55f_", "ergo_", "v41_")):
        return ("mul1",)
    return ("mcg", "mul1", *(_fitq_dense(bits) if name.startswith(FITQ_DENSE_PREFIXES) else ()))


def _is_fitq_codebook(book):
    return isinstance(book, str) and book.startswith("fitq_")


def _native_input_name(k, book, groups=1):
    order = "_fitq2" if _is_fitq_codebook(book) else ""
    group = f"_g{groups}" if groups != 1 else ""
    return f"trellis_input_k{k}_bf16{order}{group}"


def _require_fitq2_input_order(compile_trellis_input_aot):
    try:
        parameters = inspect.signature(compile_trellis_input_aot).parameters
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "FITQ 2.0 dense trellis input transform requires inspectable "
            "compile_trellis_input_aot(..., fitq2_order=True)"
        ) from exc
    explicit = (
        "fitq2_order" in parameters
        and parameters["fitq2_order"].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if not (explicit or has_var_kw):
        raise ValueError(
            "FITQ 2.0 dense trellis input transform requires SparkInfer "
            "compile_trellis_input_aot(..., fitq2_order=True)"
        )


def _fused_codebooks(name, shared=None):
    """Codebooks with fused K8 programs: FITQ plain8 only on a pinned tree that fuses it."""
    if name.startswith("glimmer_"):
        # Glimmer binds base-only programs and admits the split H128 scratch layout.
        return ()
    return tuple(book for book in _codebooks(name, 8, shared) if not book.startswith("fitq") or _fitq_fused())


def row_policies(families=("kimik3",)):
    result = []
    shared = shared_codebooks(families)
    for item in shapes_for(tuple(f for f in families if f != "ergo")):
        name, k, n, side = item[:4]
        bits = _bits(item)
        for book in _codebooks(name, bits, shared):
            has_fused = (bits == 8 and (k, n, side) not in FUSED_K8_EXCLUDED
                         and book in _fused_codebooks(name, shared))
            result.append(dict(shape=name, input_features=k, output_features=n,
                sharded_side=side, codebook=book,
                **({} if bits == 6 else {"bits": bits}),
                native_program=f"trellis_{name}_{book}{_suffix(item)}",
                native_input=_native_input_name(k, book),
                output_program=f"trellis_output_n{n}_{output_dtype(k, n, side)}",
                **({"fused_program": f"trellis_{name}_{book}_k8_fused"} if has_fused else {}),
                **({"fused_f32_program": f"trellis_{name}_{book}_k8_fused_f32"}
                   if has_fused and (k, n, side) in INKLING_TARGET_F32_GEOMETRIES else {}),
                **({"grouped": grouped_policy(name, k, n, book, bits)} if name in GROUPED_SHAPES else {}),
                **_a8_policy(name, book, bits, shared)))
    return result


def static_row_policies(families):
    if "ergo" not in families:
        return []
    return [
        dict(shape=name, input_features=k, output_features=n, sharded_side=side,
             codebook="mul1", bits=_bits(item),
             native_program=f"trellis_{name}_mul1{_suffix(item)}_static",
             native_input=f"trellis_input_k{k}_bf16",
             output_program=f"trellis_output_n{n}_{output_dtype(k,n,side)}")
        for item in shapes_for(("ergo",)) for name,k,n,side in [item[:4]]
    ]


def static_programs():
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_static_aot
    from b12x.integration.cuteafd.trellis_transform import (
        compile_trellis_input_aot, compile_trellis_output_aot,
    )
    shapes = shapes_for(("ergo",))
    result = []
    for item in shapes:
        name,k,n,side = item[:4]
        params = dict(input_features=k, output_features=n, bits=_bits(item),
                      sharded_side=side, max_rows=4096)
        result.append((f"trellis_{name}_mul1{_suffix(item)}_static",
                       "trellis_linear_static", params,
                       partial(compile_trellis_linear_static_aot, **params)))
    for k in sorted({item[1] for item in shapes}):
        params = dict(features=k, input_dtype="bf16", output_dtype="bf16", max_rows=4096)
        result.append((f"trellis_input_k{k}_bf16", "trellis_input", params,
                       partial(compile_trellis_input_aot, **params)))
    for n,dtype in sorted({(item[2], output_dtype(*item[1:4])) for item in shapes}):
        params = dict(features=n, output_dtype=dtype, max_rows=4096)
        result.append((f"trellis_output_n{n}_{dtype}", "trellis_output", params,
                       partial(compile_trellis_output_aot, **params)))
    return result


def grouped_policy(name, k, n, book, bits=6):
    groups = GROUPED_SHAPES[name]
    return dict(groups=groups, max_rows=GROUPED_MAX_ROWS,
                native_program=f"trellis_{name}_{book}{'_k8' if bits == 8 else ''}_g{groups}",
                native_input=_native_input_name(k, book, groups),
                output_program=f"trellis_output_n{n}_bf16_g{groups}")


def programs(*, families=("kimik3",), input_dtype="f16", arch=None):
    # Keep all Kimi compile calls in their original order. Other families append
    # only new geometry/transform entries, including in a multi-family build.
    result, seen_names, seen_shapes = [], set(), set()
    for family in (f for f in families if f != "ergo"):
        family_shapes = shapes_for((family,))
        shapes = tuple(shape for shape in family_shapes if _key(shape) not in seen_shapes)
        seen_shapes.update(_key(shape) for shape in shapes)
        family_fitq_ks = {
            item[1] for item in family_shapes
            if any(_is_fitq_codebook(book) for book in _codebooks(item[0], _bits(item)))
        }
        for item in programs_for_shapes(shapes, input_dtype=input_dtype, families=families,
                                        _fitq_input_ks=family_fitq_ks):
            if item[0] not in seen_names:
                result.append(item)
                seen_names.add(item[0])
    if "inkling2" in families:
        from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot
        for n in sorted({shape[2] for shape in INKLING_TARGET_SHAPES}):
            name = f"trellis_output_n{n}_f32"
            if name not in seen_names:
                params = dict(features=n, output_dtype="f32", max_rows=4096)
                result.append((name, "trellis_output", params, partial(compile_trellis_output_aot, **params)))
                seen_names.add(name)
    if "ergo" in families:
        if input_dtype != "bf16":
            raise ValueError("Ergo static compact core requires BF16 ingress")
        for item in static_programs():
            if item[0] not in seen_names:
                result.append(item)
                seen_names.add(item[0])
    for item in v41_mul1_decode_programs(families, arch=arch):
        if item[0] not in seen_names:
            result.append(item)
            seen_names.add(item[0])
    for item in mul1_decode_programs(families, arch=arch):
        if item[0] not in seen_names:
            result.append(item)
            seen_names.add(item[0])
    return result


def programs_for_shapes(shapes, *, max_rows=4096, f32_outputs=F32_OUTPUTS, input_dtype="f16",
                        families=(), _fitq_input_ks=None):
    """Explicit-shape hook for small native fixture packages; production uses the table. `families` is the build that
    owns the shapes: it gives them the codebooks its families need (`shared_codebooks`). Without it every
    shape has its own codebooks."""
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_linear_aot, compile_trellis_linear_fused_aot,
    )
    from b12x.integration.cuteafd.trellis_transform import (
        compile_trellis_input_aot, compile_trellis_output_aot,
    )
    if input_dtype not in ("f16", "bf16"):
        raise ValueError("trellis input dtype must be f16 or bf16")
    shared = shared_codebooks(families)
    core_dtype = {"input_dtype": "bf16"} if input_dtype == "bf16" else {}
    ingress_dtype = {"output_dtype": "bf16"} if input_dtype == "bf16" else {}
    result = []
    active = []
    for item in shapes:
        name, k, n, side = item[:4]
        books = _codebooks(name, _bits(item), shared)
        if books:
            active.append(item)
        for codebook in books:
            params = dict(input_features=k, output_features=n, bits=_bits(item),
                          codebook=codebook, sharded_side=side,
                          rotation_count=1, max_rows=max_rows, **core_dtype)
            if name.startswith("inkling_head_rank"):
                params.update(compact_head_shard=True, input_dtype="bf16")
            result.append((f"trellis_{name}_{codebook}{_suffix(item)}", "trellis_linear", params,
                           partial(compile_trellis_linear_aot, **params)))
    natural_ks = sorted({
        item[1] for item in active
        if any(not _is_fitq_codebook(book) for book in _codebooks(item[0], _bits(item), shared))
    })
    for k in natural_ks:
        params = dict(features=k, input_dtype="bf16", max_rows=max_rows, **ingress_dtype)
        result.append((f"trellis_input_k{k}_bf16", "trellis_input", params,
                       partial(compile_trellis_input_aot, **params)))
    fitq_ks = sorted(
        {
            item[1] for item in shapes
            if any(_is_fitq_codebook(book) for book in _codebooks(item[0], _bits(item), shared))
        }
        if _fitq_input_ks is None
        else _fitq_input_ks
    )
    if fitq_ks:
        _require_fitq2_input_order(compile_trellis_input_aot)
        for k in fitq_ks:
            params = dict(features=k, input_dtype="bf16", max_rows=max_rows, fitq2_order=True, **ingress_dtype)
            result.append((f"trellis_input_k{k}_bf16_fitq2", "trellis_input", params,
                           partial(compile_trellis_input_aot, **params)))
    for n, dtype in sorted({(item[2], output_dtype(*item[1:4], f32_outputs))
                            for item in active}):
        params = dict(features=n, output_dtype=dtype, max_rows=max_rows)
        result.append((f"trellis_output_n{n}_{dtype}", "trellis_output", params,
                       partial(compile_trellis_output_aot, **params)))
    for item in shapes:
        name, k, n, side = item[:4]
        groups = GROUPED_SHAPES.get(name)
        if not groups:
            continue
        rows = min(max_rows, GROUPED_MAX_ROWS)
        for codebook in ("mcg", "mul1"):
            params = dict(input_features=k, output_features=n, bits=_bits(item), codebook=codebook,
                          sharded_side=side, rotation_count=groups, max_rows=rows, groups=groups, **core_dtype)
            result.append((f"trellis_{name}_{codebook}{_suffix(item)}_g{groups}", "trellis_linear", params,
                           partial(compile_trellis_linear_aot, **params)))
        params = dict(features=k, input_dtype="bf16", max_rows=rows, groups=groups, **ingress_dtype)
        result.append((f"trellis_input_k{k}_bf16_g{groups}", "trellis_input", params,
                       partial(compile_trellis_input_aot, **params)))
        params = dict(features=n, output_dtype="bf16", max_rows=rows, groups=groups)
        result.append((f"trellis_output_n{n}_bf16_g{groups}", "trellis_output", params,
                       partial(compile_trellis_output_aot, **params)))
    for item in shapes:
        name, k, n, side = item[:4]
        if _bits(item) != 8 or (k, n, side) in FUSED_K8_EXCLUDED:
            continue
        fused_rows = min(max_rows, FUSED_K8_MAX_ROWS)
        fused_odt = "raw_f32" if side == 2 else output_dtype(k, n, side, f32_outputs)
        for codebook in _fused_codebooks(name, shared):
            params = dict(input_features=k, output_features=n, bits=8, codebook=codebook,
                          sharded_side=side, max_rows=fused_rows,
                          input_dtype="bf16", output_dtype=fused_odt)
            result.append((f"trellis_{name}_{codebook}_k8_fused", "trellis_linear_fused", params,
                           partial(compile_trellis_linear_fused_aot, **params)))
            if (k, n, side) in INKLING_TARGET_F32_GEOMETRIES:
                f32_params = dict(params, output_dtype="f32")
                result.append((f"trellis_{name}_{codebook}_k8_fused_f32", "trellis_linear_fused", f32_params,
                               partial(compile_trellis_linear_fused_aot, **f32_params)))
    result.extend(fitq_a8_programs(shapes, shared, families))
    unique = {}
    for entry in result:
        if entry[0] in unique and entry[:3] != unique[entry[0]][:3]:
            raise ValueError(f"conflicting trellis export {entry[0]}")
        unique.setdefault(entry[0], entry)
    return list(unique.values())


def fitq_a8_programs(shapes, shared, families=()):
    """The A8 prefill programs `_a8_policy` names for each FITQ projection."""
    pairs = [(item, _a8_books(item[0], _bits(item), shared)) for item in shapes]
    if not any(books for _, books in pairs):
        return []
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_h128_a8_aot
    result = []
    for item, books in pairs:
        name, k, n, side = item[:4]
        bits = _bits(item)
        for book in books:
            params = dict(input_features=k, output_features=n, bits=bits, codebook=book,
                          sharded_side=side, max_rows=FITQ_A8_MAX_ROWS, input_dtype="bf16")
            result.append((_a8_policy(name, book, bits, shared)["a8_program"], "trellis_linear_fitq_h128_a8", params,
                           partial(compile_trellis_linear_h128_a8_aot, **params)))
    return result


def fitq_extra_families(families, codes):
    """Require at least one active owner per code before adding any programs."""
    unknown = sorted(set(codes) - set(FITQ_EXTRA_CODES))
    if unknown:
        raise ValueError(f"no extra dense FITQ code {', '.join(unknown)}; takes {', '.join(FITQ_EXTRA_CODES)}")
    active = tuple(family for family in families if family in FITQ_EXTRA_FAMILIES)
    if not active:
        raise ValueError(f"extra dense FITQ codes need one of the dense families {', '.join(FITQ_EXTRA_FAMILIES)}")
    unowned = sorted(set(codes).difference(*(fitq_extra_codes(family) for family in active)))
    if unowned:
        raise ValueError(f"extra dense FITQ codes {', '.join(unowned)} have no program in the dense families {', '.join(active)}")
    return active


def fitq_extra_shapes(active, code):
    # Filter before deduplicating so an fq6-only shape (Hy4-flash draft)
    # cannot hide a FITQ projection of the same geometry (NemoChonk attention).
    shapes = {}
    for family in active:
        if code not in fitq_extra_codes(family):
            continue
        for item in shapes_for((family,)):
            if _bits(item) == 6 and not item[0].startswith("hy4f_draft_") and "fitq_q4k6" in _codebooks(item[0]):
                shapes.setdefault(_key(item), item)
    return shapes.values()


def add_fitq_extra_codes(work, family_manifest, families, codes):
    """Append the 16-bit core and the INT8 prefill program of every FITQ core matrix of `families` in each of `codes`
    (names of `FITQ_EXTRA_CODES`), and their row policies. The input and output programs are those of the matrix's fq6
    core. Existing programs and policies keep their bytes."""
    active = fitq_extra_families(families, codes)
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_linear_aot, compile_trellis_linear_h128_a8_aot,
    )
    for code in dict.fromkeys(codes):
        book, bits = FITQ_EXTRA_CODES[code]
        for name, k, n, side in fitq_extra_shapes(active, code):
            stem, a8 = f"trellis_{name}_{book}", _runs_a8(name)
            params = dict(input_features=k, output_features=n, bits=bits, codebook=book, sharded_side=side,
                          rotation_count=1, max_rows=4096, input_dtype="bf16")
            work.append(("dense_trellis_k6", stem, "trellis_linear", params,
                         partial(compile_trellis_linear_aot, **params)))
            if a8:
                params = dict(input_features=k, output_features=n, bits=bits, codebook=book, sharded_side=side,
                              max_rows=FITQ_A8_MAX_ROWS, input_dtype="bf16")
                work.append(("dense_trellis_k6", f"{stem}_a8", "trellis_linear_fitq_h128_a8", params,
                             partial(compile_trellis_linear_h128_a8_aot, **params)))
            family_manifest["row_policies"].append(dict(
                shape=name, input_features=k, output_features=n, sharded_side=side, codebook=book, bits=bits,
                native_program=stem, native_input=_native_input_name(k, book),
                output_program=f"trellis_output_n{n}_{output_dtype(k, n, side)}",
                **({"a8_program": f"{stem}_a8"} if a8 else {})))


# FITQ INT8 decode (#1057): the kernel's row cap, which its scratch offsets follow.
FITQ_A8_DECODE_MAX_ROWS = 64
# Each family's build switch controls its inclusion in the dense geometry list.
FITQ_A8_DECODE_FAMILIES = ("qwen4moe", "glimmer", "nemochonk", "glmf", "hy4f", "glm54", "ling33", "v41_fitq")
FITQ_A8_DECODE_DEFAULT_FAMILIES = FITQ_A8_DECODE_FAMILIES
# An input step resets the arrival counters of one matrix, the widest with its input, and only that matrix's program takes
# the routes that use them. Families are served in this order, those of one group together: a wider matrix of a later one
# leaves the programs of the earlier ones as they are. A new family gets a group of its own at the end (#1258).
A8_DECODE_COUNTER_ORDER = (("qwen4moe", "glimmer", "nemochonk", "glmf", "hy4f"), ("glm54",), ("ling33",), ("v41_fitq",))
# Families whose engine consumes dense INT8 decode *_live twins in default coordinator exports;
# add "qwen4moe" once #881 wires live-row graphs for Qwen4 MoE compact/FITQ2 views, and
# "nemochonk" once NemoChonk bucketed decode graphs wire live-row step headers (part 2 of #1148).
FITQ_A8_DECODE_LIVE_CONSUMERS = ("glimmer", "glm54", "ling33")


# GLM Flash and Ling-3.3 split KDA heads alike. Ling's decay and output gate are BF16, so V runs alone.
KDA_QK_STACKS = (
    ("kda_qk_stack", 4096, (8192, 8192), False),
    ("kda_qk_stack_tp2", 4096, (4096, 4096), False),
)

# Core matrices of one layer that read the same rows and signs: INT8 decode runs them in one launch (#1119, #1148).
# family -> (stack, K, output widths in the engine's row order, whether it takes the routes with arrival counters, which
# need an input step of its own width; the narrow stack doesn't and shares the input step of its K).
A8_DECODE_STACKS = {
    "glimmer": (
        ("qkv_gate", 6656, (4096, 256, 256, 4096), True),
        ("qkv_gate_tp2", 6656, (2048, 128, 128, 2048), True),
    ),
    "qwen4moe": (
        ("shared_gate_up", 2048, (512, 512), False),
        ("qkv_index", 2048, (8192, 512, 512, 640), True),
    ),
    "glmf": (
        # KDA and FFN read the same H-wide rows. MLA q_a -> kv_a uses
        # the shared input step instead, including in the NextN layer.
        *KDA_QK_STACKS,
        ("dense_gate_up_stack", 4096, (12288, 12288), True),
        ("dense_gate_up_stack_tp2", 4096, (6144, 6144), True),
        ("shared_gate_up_stack", 4096, (2048, 2048), False),
        ("shared_gate_up_stack_tp2", 4096, (1024, 1024), False),
    ),
    "hy4f": (
        # The latent down projection reads the shared expert's rows too, but no program stacks three matrices.
        ("dense_gate_up_stack", 3072, (13824, 13824), True),
        ("dense_gate_up_stack_tp2", 3072, (6912, 6912), True),
        ("shared_gate_up_stack", 3072, (1536, 1536), False),
        ("shared_gate_up_stack_tp2", 3072, (768, 768), False),
    ),
    "ling33": (
        *KDA_QK_STACKS,
        ("dense_gate_up_stack", 4096, (10240,) * 2, True),
        ("dense_gate_up_stack_tp2", 4096, (5120,) * 2, True),
        ("shared_gate_up_stack", 4096, (1280,) * 2, False),
        ("shared_gate_up_stack_tp2", 4096, (640,) * 2, False),
    ),
    "glm54": (
        # q_a and kv_a read the same rows too, but kv_a is BF16.
        ("dense_gate_up_stack", 6144, (12288, 12288), True),
        ("dense_gate_up_stack_tp2", 6144, (6144, 6144), True),
        ("shared_gate_up_stack", 6144, (2048, 2048), False),
        ("shared_gate_up_stack_tp2", 6144, (1024, 1024), False),
    ),
    "nemochonk": (
        ("flash_gdp_qkvg", 5632, (5120, 15360, 7680, 2560), True),
        ("flash_gdp_qkvg_tp2", 5632, (2560, 7680, 3840, 1280), True),
        ("nano_gdp_qkvg", 3072, (3072, 9216, 4608, 1536), True),
        ("nano_gdp_qkvg_tp2", 3072, (1536, 4608, 2304, 768), True),
    ),
}
QWEN4MOE_JOINED_ACT = "qwen4moe_shared_act_joined"
# Programs that the engine runs beside a stack's own three (`a8_stack.rs`, `declared_programs`): stack -> their names.
A8_DECODE_STACK_COMPANIONS = {"shared_gate_up": (QWEN4MOE_JOINED_ACT,)}


def _a8_decode_input(k, book):
    return f"trellis_input_k{k}_{book}_a8_decode"


def _a8_decode_stack_core(family, stem, book, bits):
    return f"trellis_{family}_{stem}_{book}{'_k8' if bits == 8 else ''}_a8_decode"


def _a8_decode_stacks(families, live=None):
    """The first family owns the only record for a geometry. A live consumer needs twins under that same name,
    even when the owner (such as GLM Flash for Ling's Q+K) does not use them itself."""
    owners, needed = {}, set()
    for family in families:
        for stack in A8_DECODE_STACKS.get(family, ()):
            _, k, widths, _ = stack
            owners.setdefault((k, widths), (family, stack))
            if live is None or family in live:
                needed.add((k, widths))
    return (entry for shape, entry in owners.items() if shape in needed)


def _a8_decode_keys(families, extra):
    """The geometries and codebooks that INT8 decode of `families` runs: every FITQ matrix that runs in INT8, and
    each fq6 one also in the `extra` (codebook, bits). Family by family: `shapes_for` of several keeps only the first
    one of an equal geometry, which may lack a code (Hy4-flash's fq6-only draft and NemoChonk's plain8 attention)."""
    keys = {(_key(item), book) for family in families for item in shapes_for((family,)) if _runs_a8(item[0])
            for book in _codebooks(item[0], _bits(item)) if _is_fitq_codebook(book)}
    for family in families:
        allowed = {FITQ_EXTRA_CODES[code] for code in fitq_extra_codes(family)}
        for item in shapes_for((family,)):
            if not item[0].startswith("hy4f_draft_") and (_key(item), "fitq_q4k6") in keys:
                keys.update(((*item[1:4], bits), book) for book, bits in extra if (book, bits) in allowed)
    return keys


def fitq_a8_decode_needs(families=FITQ_A8_DECODE_DEFAULT_FAMILIES):
    """What INT8 decode of each family needs of a build, whatever other families it has: family -> its matrices
    [K, N, side, bits, codebook], its stacks [K, output widths, bits, codebook] and the companions of those stacks by
    name. The release check reads it."""
    result = {}
    for family in families:
        keys = {(*key[:3], key[3] if len(key) > 3 else 6, book) for key, book in _a8_decode_keys((family,), ())}
        # Draft programs support fq6 alone. Do not expand them to the body code ladder.
        draft = {(*item[1:4], 6, "fitq_q4k6") for item in shapes_for((family,))
                 if item[0].startswith("hy4f_draft_")}
        keys -= draft
        books = sorted({(bits, book) for *_, bits, book in keys})
        stacks = [(stem, [k, list(widths), bits, book]) for stem, k, widths, _ in A8_DECODE_STACKS.get(family, ())
                  for bits, book in books if all((k, n, 1, bits, book) in keys for n in widths)]
        result[family] = dict(
            matrices=[list(key) for key in sorted(keys)], stacks=[stack for _, stack in stacks],
            companions=sorted({name for stem, _ in stacks for name in A8_DECODE_STACK_COMPANIONS.get(stem, ())}))
        if draft:
            result[family]["draft_matrices"] = [list(key) for key in sorted(draft)]
            # Release checks load these tables without importing CUDA or the
            # pinned package. Probe the build checkout, never the image.
            source = Path(__file__).resolve().parents[3] / "third_party/sparkinfer"
            if _sparkinfer_capabilities_module().supports_fitq2_fq6_rot64_a8_decode(source):
                result[family]["draft_h64"] = ["fitq2_fq6_rot64_decode_k3072_n576_a8" + suffix
                                                for suffix in ("", "_live")]
    return result


def _stack_output_layout(family):
    """Record and compile the same BF16 layout for exact and live stacks."""
    return {"planar": True} if family == "glimmer" else {}


def add_fitq_a8_decode_stacks(work, family_manifest, cores, owners, families):
    """Append one launch per stack of `A8_DECODE_STACKS` and FITQ codebook all its matrices have, and list them in the
    manifest's `a8_decode_stacks`.

    A stacked core reads every matrix through that matrix's own payload and writes their F32 rows side by side; its
    output program does the same with their signs."""
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_input_a8_decode_aot,
        compile_trellis_linear_a8_decode_stacked_aot,
    )
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_stacked_aot

    rows = FITQ_A8_DECODE_MAX_ROWS
    have = {(item[1], item[2], item[3], _bits(item), book) for item, book in cores}
    stacks = family_manifest["a8_decode_stacks"] = []
    for family, (stem, k, widths, counters) in _a8_decode_stacks(families):
        n, output = sum(widths), f"trellis_output_{family}_{stem}"
        books = [(book, bits) for ck, cn, side, bits, book in sorted(have) if (ck, cn, side) == (k, widths[0], 1)
                 and all((k, w, 1, bits, book) in have for w in widths)]
        for book, bits in books:
            core = _a8_decode_stack_core(family, stem, book, bits)
            step = f"trellis_input_{family}_{stem}_{book}_a8_decode" if counters else _a8_decode_input(k, book)
            owner = n if counters else owners[(k, book)]
            if counters:
                params = dict(input_features=k, output_features=n, codebook=book, max_rows=rows)
                work.append(("dense_trellis_k6", step, "trellis_input_fitq_a8_decode", params,
                             partial(compile_trellis_input_a8_decode_aot, **params)))
            params = dict(input_features=k, output_widths=widths, codebook=book, max_rows=rows, counter_owner=counters)
            work.append(("dense_trellis_k6", core, "trellis_linear_fitq_a8_decode_stacked", params,
                         partial(compile_trellis_linear_a8_decode_stacked_aot, **params)))
            stacks.append(dict(stack=stem, input_features=k, output_widths=list(widths), bits=bits, codebook=book,
                               input_program=step, input_owner=owner, core_program=core, output_program=output,
                               **_stack_output_layout(family)))
        if books:
            params = dict(widths=widths, max_rows=rows, **_stack_output_layout(family))
            work.append(("dense_trellis_k6", output, "trellis_output_stacked", params,
                         partial(compile_trellis_output_stacked_aot, **params)))
    if any(stack["stack"] == "shared_gate_up" for stack in stacks):
        from b12x.integration.cuteafd.qwen4moe_split import compile_qwen4moe_shared_act_joined_aot
        work.append(("dense_trellis_k6", QWEN4MOE_JOINED_ACT, QWEN4MOE_JOINED_ACT, {},
                     compile_qwen4moe_shared_act_joined_aot))


def _add_fitq_a8_decode_stacks_live(work, cores, families, live, existing):
    """Append ``*_live`` twins for the stacks of the live consumers in this build (#1147)."""
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_input_a8_decode_aot,
        compile_trellis_linear_a8_decode_stacked_aot,
    )
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_stacked_aot

    rows = FITQ_A8_DECODE_MAX_ROWS
    have = {(item[1], item[2], item[3], _bits(item), book) for item, book in cores}
    joined_needed = False
    for family, (stem, k, widths, counters) in _a8_decode_stacks(families, live):
        n, output = sum(widths), f"trellis_output_{family}_{stem}_live"
        books = [(book, bits) for ck, cn, side, bits, book in sorted(have) if (ck, cn, side) == (k, widths[0], 1)
                 and all((k, w, 1, bits, book) in have for w in widths)]
        for book, bits in books:
            core = f"{_a8_decode_stack_core(family, stem, book, bits)}_live"
            if counters:
                step = f"trellis_input_{family}_{stem}_{book}_a8_decode_live"
                if ("dense_trellis_k6", step) not in existing:
                    existing.add(("dense_trellis_k6", step))
                    params = dict(input_features=k, output_features=n, codebook=book, max_rows=rows, live_rows=True)
                    work.append(("dense_trellis_k6", step, "trellis_input_fitq_a8_decode", params,
                                 partial(compile_trellis_input_a8_decode_aot, **params)))
            if ("dense_trellis_k6", core) not in existing:
                existing.add(("dense_trellis_k6", core))
                params = dict(input_features=k, output_widths=widths, codebook=book, max_rows=rows,
                              counter_owner=counters, live_rows=True)
                work.append(("dense_trellis_k6", core, "trellis_linear_fitq_a8_decode_stacked", params,
                             partial(compile_trellis_linear_a8_decode_stacked_aot, **params)))
        if books:
            if ("dense_trellis_k6", output) not in existing:
                existing.add(("dense_trellis_k6", output))
                params = dict(widths=widths, max_rows=rows, live_rows=True, **_stack_output_layout(family))
                work.append(("dense_trellis_k6", output, "trellis_output_stacked", params,
                             partial(compile_trellis_output_stacked_aot, **params)))
            if stem == "shared_gate_up":
                joined_needed = True
    if joined_needed:
        from b12x.integration.cuteafd.qwen4moe_split import compile_qwen4moe_shared_act_joined_aot
        joined_live = f"{QWEN4MOE_JOINED_ACT}_live"
        if ("dense_trellis_k6", joined_live) not in existing:
            existing.add(("dense_trellis_k6", joined_live))
            work.append(("dense_trellis_k6", joined_live, QWEN4MOE_JOINED_ACT, {"live_rows": True},
                         partial(compile_qwen4moe_shared_act_joined_aot, live_rows=True)))


def add_fitq_a8_decode(work, family_manifest, families, *, a8_families=None, live_families=(), v41_only_codes=()):
    """Append the INT8 decode programs of the FITQ core projections of `a8_families`
    (default `FITQ_A8_DECODE_DEFAULT_FAMILIES`, subset of `FITQ_A8_DECODE_FAMILIES`),
    that run in INT8 (`_runs_a8`), and name them in their row policies.

    One input step per input width and codebook rotates and quantizes the rows; every core of that width reads its
    scratch and writes the exact core's F32 rows, so the policy's output program serves it unchanged. The input step
    resets the arrival counters of the widest output's core, the only one that may use them. Existing programs and
    policies keep their bytes. Matrices that read the same rows get one launch besides (`add_fitq_a8_decode_stacks`).
    The codes of `add_fitq_extra_codes`, if the build has any, get the same programs.

    When ``live_families`` intersects the active dense INT8 families and the pinned SparkInfer tree supports
    ``live_rows`` on the dense INT8 decode kernels (#1147), appends deduplicated ``*_live`` twins after all exact
    dense INT8 decode entries (preserving every exact index and matching each input step's ``output_features`` owner
    and each core's ``counter_owner``).
    """
    _sparkinfer_capabilities_module().require_fitq_a8_decode()
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_input_a8_decode_aot,
        compile_trellis_linear_a8_decode_prequant_aot,
    )

    selected = FITQ_A8_DECODE_DEFAULT_FAMILIES if a8_families is None else tuple(a8_families)
    unknown = sorted(set(selected) - set(FITQ_A8_DECODE_FAMILIES))
    if unknown:
        raise ValueError(
            f"unsupported dense FITQ INT8 decode families: {', '.join(unknown)}; "
            f"takes {', '.join(FITQ_A8_DECODE_FAMILIES)}"
        )
    active = tuple(f for f in families if f in selected)
    shared = shared_codebooks(families)
    policies = {(row["shape"], row["codebook"], row.get("bits", 6)): row for row in family_manifest["row_policies"]}
    extra = [codes for codes in FITQ_EXTRA_CODES.values() if any(policy[1:] == codes for policy in policies)]
    # V4.1 adds its own widths even when the build requested none for other families.
    # Geometry alone cannot distinguish them from GLM Flash TP2 or Ling-3.3 projections.
    private = {FITQ_EXTRA_CODES[code] for code in v41_only_codes}
    common = set(extra) - private

    def decode_keys(consumers):
        keys = _a8_decode_keys(consumers, common)
        if private and "v41_fitq" in consumers:
            keys |= _a8_decode_keys(("v41_fitq",), private)
        return keys

    needed = decode_keys(active)
    cores = [(item, book) for item in shapes_for(tuple(f for f in families if f != "ergo"))
             for book in _codebooks(item[0], _bits(item), shared) if (_key(item), book) in needed]
    cores += [(item, book) for (name, book, bits), row in policies.items() if (book, bits) in extra
              for item in [(name, row["input_features"], row["output_features"], row["sharded_side"], bits)]
              if (_key(item), book) in needed]
    owners = {}
    for group in A8_DECODE_COUNTER_ORDER:
        reserved = decode_keys(tuple(f for f in active if f in group))
        widest = {}
        for item, book in cores:
            if (_key(item), book) in reserved:
                widest[(item[1], book)] = max(item[2], widest.get((item[1], book), 0))
        owners = {**widest, **owners}
    for (k, book), n in sorted(owners.items()):
        params = dict(input_features=k, output_features=n, codebook=book, max_rows=FITQ_A8_DECODE_MAX_ROWS)
        work.append(("dense_trellis_k6", _a8_decode_input(k, book), "trellis_input_fitq_a8_decode", params,
                     partial(compile_trellis_input_a8_decode_aot, **params)))
    for item, book in cores:
        name, k, n, side = item[:4]
        bits = _bits(item)
        policy = policies[(name, book, bits)]
        stem = f"{policy['native_program']}_a8_decode"
        params = dict(input_features=k, output_features=n, bits=bits, codebook=book, sharded_side=side,
                      max_rows=FITQ_A8_DECODE_MAX_ROWS, input_dtype="bf16", counter_owner=owners[(k, book)] == n)
        policy.update(a8_decode_input=_a8_decode_input(k, book), a8_decode_program=stem)
        work.append(("dense_trellis_k6", stem, "trellis_linear_fitq_a8_decode_prequant", params,
                     partial(compile_trellis_linear_a8_decode_prequant_aot, **params)))
    # V4.1 runs single projections. Its private widths cannot supply another family's stacks.
    stack_cores = [(item, book) for item, book in cores if (book, _bits(item)) not in private]
    add_fitq_a8_decode_stacks(work, family_manifest, stack_cores, owners, active)

    live_active = tuple(f for f in active if f in live_families)
    if live_active and _probed("supports_fitq_a8_decode_live"):
        live_needed = decode_keys(live_active)
        live_cores = [(item, book) for item, book in cores if (_key(item), book) in live_needed]
        live_input_keys = sorted({(item[1], book) for item, book in live_cores})
        existing = {(family, suffix) for family, suffix, *_ in work}
        for k, book in live_input_keys:
            step = f"{_a8_decode_input(k, book)}_live"
            if ("dense_trellis_k6", step) not in existing:
                existing.add(("dense_trellis_k6", step))
                params = dict(input_features=k, output_features=owners[(k, book)], codebook=book,
                              max_rows=FITQ_A8_DECODE_MAX_ROWS, live_rows=True)
                work.append(("dense_trellis_k6", step, "trellis_input_fitq_a8_decode", params,
                             partial(compile_trellis_input_a8_decode_aot, **params)))
        for item, book in live_cores:
            name, k, n, side = item[:4]
            bits = _bits(item)
            stem = f"{policies[(name, book, bits)]['native_program']}_a8_decode_live"
            if ("dense_trellis_k6", stem) not in existing:
                existing.add(("dense_trellis_k6", stem))
                params = dict(input_features=k, output_features=n, bits=bits, codebook=book, sharded_side=side,
                              max_rows=FITQ_A8_DECODE_MAX_ROWS, input_dtype="bf16",
                              counter_owner=owners[(k, book)] == n, live_rows=True)
                work.append(("dense_trellis_k6", stem, "trellis_linear_fitq_a8_decode_prequant", params,
                             partial(compile_trellis_linear_a8_decode_prequant_aot, **params)))
        _add_fitq_a8_decode_stacks_live(work, stack_cores, active, live_active, existing)


def bind_fitq_abi(work, family_manifest):
    """Separate fixed FP32 readers from untagged legacy cache entries.

    Older compilers default to FP16 and omit the scale width from geometry.
    Check their signatures before lookup, even on an object-cache hit.
    """
    for index, (family, stem, op, params, compile_program) in enumerate(work):
        if (family == "dense_trellis_k6" and op.startswith("trellis_linear")
                and params.get("codebook", "").startswith("fitq_")):
            if "fitq_srow_bytes" in inspect.signature(compile_program).parameters:
                raise ValueError(f"{stem}: legacy SparkInfer FITQ compiler")
            work[index] = (family, stem, op, dict(params, fitq_abi=1), compile_program)
            family_manifest["fitq_abi"] = 1


def glmf_fused_k8_live_programs(*, families=("glmf",), max_rows=4096, f32_outputs=F32_OUTPUTS):
    """Zero-waste ``*_live`` fused K8 decode programs for GLM 5.3 Flash bucketed graphs (#299).

    Deduplicates against ``shapes_for(families)`` matched by ``_key(item)`` so shared
    geometries (e.g. ``step5_q`` = ``glmf_dense_gate_up``, ``step5_o_tp2`` =
    ``glmf_dense_down_tp2``, ``ernie55f_hca_o`` = ``glmf_kda_o``) emit the exact
    legacy ``fused_program`` stem plus ``_live`` with matching codebooks.
    """
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot

    built = tuple(f for f in families if f != "ergo")
    glmf_keys = {_key(item) for item in shapes_for(("glmf",)) if _bits(item) == 8}
    shared = shared_codebooks(built)
    result = []
    seen = set()
    fused_rows = min(max_rows, FUSED_K8_MAX_ROWS)
    for item in shapes_for(built):
        if _key(item) not in glmf_keys:
            continue
        name, k, n, side = item[:4]
        if _bits(item) != 8 or (k, n, side) in FUSED_K8_EXCLUDED:
            continue
        fused_odt = "raw_f32" if side == 2 else output_dtype(k, n, side, f32_outputs)
        for codebook in _fused_codebooks(name, shared):
            stem = f"trellis_{name}_{codebook}_k8_fused_live"
            if stem in seen:
                continue
            seen.add(stem)
            params = dict(input_features=k, output_features=n, bits=8, codebook=codebook,
                          sharded_side=side, max_rows=fused_rows,
                          input_dtype="bf16", output_dtype=fused_odt, live_rows=True)
            result.append((stem, "trellis_linear_fused", params,
                           partial(compile_trellis_linear_fused_aot, **params)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--only", help="comma-separated program names")
    args = parser.parse_args()
    from export_b12x_dsv4_aot import main as export
    sys.argv = [sys.argv[0], "--geometry", "dense_trellis_k6", "--output-dir", str(args.output_dir)]
    if args.only:
        sys.argv += ["--only", args.only]
    export()


if __name__ == "__main__":
    main()
