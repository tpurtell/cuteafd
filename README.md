<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/cuteafd-logo-color-dark.svg">
    <img src="assets/brand/cuteafd-logo-color.svg" alt="cuteafd" width="480">
  </picture>
</p>

CuteAFD brings frontier-scale open-weights models into the home lab at
data-center speed: one or two RTX PRO 6000 cards run attention while a pool of
DGX Sparks serves the routed experts over RoCE.

- **Attention/FFN disaggregation:** RTX cards run attention and the backbone,
  DGX Sparks hold the routed experts, and activations cross RoCE straight into
  GPU memory.
- **Checkpoints as shipped:** official FP8 and MXFP4, NVIDIA NVFP4 and EXL3
  load from the Hugging Face snapshot itself, with no repacking or side files.
- **Exact prefix cache:** agentic sessions restore the deepest cached prefix
  byte-for-byte instead of recomputing it.
- **Built-in dashboard:** a live console of lanes, pipeline stages and draft
  acceptance, plus a benchmark page with speed, quality and agentic panels.
  [Dashboard](docs/dashboard.md)
- **Images and audio:** bundled vision and audio towers run on a Spark or an
  RTX wherever the planner finds room. [Design](docs/multimodal-design.md)
- **Plan before you serve:** `cuteafd plan` names what a checkpoint needs and
  how it fits your cards, and can copy each host only the shards it reads.
  [Sliced checkpoints](docs/sliced-checkpoints.md)
- **Claude Code and Codex on your model:** Anthropic Messages, OpenAI
  Responses and Realtime APIs with server-side web search, so the CLIs connect
  directly. [Client APIs](docs/client-apis.md)
- **Own your intelligence:** your weights, your hardware, no rate limits.

Prefill reports without `prompt_content: "realistic-v1"` used synthetic filler.
New prefill benchmarks use fixed real code, agent/tool transcripts and technical
prose; their prefill numbers are not directly comparable to the older content.
The basic card now sizes 8K to exactly 8,192 total prompt tokens through the
served tokenizer (chat template included), with exact-length warm-ups. Earlier
approximate-8K results are not directly comparable. Development reports also
record **8K w/tail**: three served prefill units plus 40 tokens (8,296 at
2,752 rows/unit), omitted from card images and README tables.
Decode and agentic-session workloads are unchanged.

## What's new in v10.0.0

- **Four new model families:**
  - **GLM-5.4 (`glm54`):** 106-step looped MLA-DSA architecture with bundled
    vision tower and `Inferact/GLM-5.4-DFlash2` drafting from FITQ 2.0 packages
    (`3.25bpw` main on 1x/2x RTX + 4 Sparks, plus `2bpw` and `K4` 2x RTX
    comparisons), INT8 core/expert prefill and decode, and split card/Spark
    INT8 prefill (`EXPERT_PREFILL_ON_CARD`). [GLM-5.4](docs/models/glm54.md)
  - **Ling-3.3-flash (`ling33`):** 72-layer KDA + compressed-index MLA-DSA
    hybrid with vision/video tower and `inclusionAI/Ling-3.3-flash-dspark`
    drafting, serving FITQ 2.0 (`4bpw` on 1x/2x RTX + 4 Sparks, `2bpw` on 2x
    RTX with local experts) and the original FP8 checkpoint, with exact FP8
    block-scale KDA gates and split prefill.
    [Ling-3.3-flash](docs/models/ling33.md)
  - **Meta Muse-Glimmer 1.5 30B (`muse_glimmer`):** RTX-only dense hybrid
    (TP1 or TP2) serving BF16 and standalone FITQ 2.0 K6 packages with bundled
    vision/video tower, `i8` GQA/SWA KV caches, native `W4A16_NVFP4` DFlash-2
    drafting, and INT8 decode/prefill.
    [Muse-Glimmer](docs/models/muse_glimmer.md)
  - **NemoChonk (`nemochonk`):** Flash 422B and Nano 95B Mistral Tekken v15
    hybrid GDP/DSA MoE family with bundled MTP x3 drafting, serving official
    MXFP4 checkpoints and FITQ 2.0 packages (`Nano 2.8bpw-auto` with `fq6`
    Pixtral vision, ragged `Flash 3.4bpw-no-zeros` main, and `Flash 2.75bpw`
    2x RTX comparison) with INT8 dense/routed decode and multi-turn
    prefix-cache boundaries.
    [NemoChonk](docs/models/nemochonk.md)
- **Hy4.1-flash and FITQ 2.0 across existing families:**
  - **Hy4.1-flash** replaces retired Hy4-flash with FITQ 2.0 `4bpw-cal-v5`
    (1x/2x RTX) and `K4` (1x RTX comparison), native packed `fq6` vision tower,
    and DFly 2.1 drafting (`fq6` H64 `kv_a` and resolved FITQ decode
    precision). [Hy4-flash / Hy4.1-flash](docs/models/hy4_flash.md)
  - **Unified FITQ 2.0 runtime:** native INT8 decode (`EXL3_DECODE=auto`,
    `exact` keeps 16-bit) and arbitrary Spark counts (`1..=8`), adding
    `DeepSeek-V4.1-Flash-1214` FITQ 2.0 (`2.60bpw` and `3.25bpw` with official
    dSpark drafting and bundled vision), `GLM-5.3-Flash-FITQ2-4bpw-auto`, and
    `Qwen4-35B-A3B-FITQ2-K3-cal-v5`.
- **LiquidAI LFM3 drafting:** 1x RTX `LFM3-1.7B-NVFP4` now drafts with
  `LiquidAI/LFM3-1.7B-DFlash2` by default, adding `DECODE_ROWS=128` support
  and drafter-ring prefix snapshots. [LFM3](docs/models/lfm3.md)
- **Universal `thinking_off` API across all 22 active families (#1733):**
  - Mistral/NemoChonk (Tekken v15 and HF templates), Step-5, and MiniMax M3
    now accept all standard thinking-off request spellings
    (`thinking: {type: "disabled"}` or `"disabled"`, `enable_thinking: false`,
    `chat_template_kwargs`, and `reasoning_effort: "none"`) and enter
    JSON/tool constraints directly when thinking is off.
  - Mistral/NemoChonk thinking-off selects `low` effort and appends
    `[THINK][/THINK]` with prefix snapshot boundaries in front of the empty
    think block (and at the last `[INST]` on multi-turn prompts), enabling
    multi-turn prefix reuse, Anthropic Messages without an adaptive-thinking
    override, and `shared_prefix` / `context_load` retained prewarms on strict
    user-ending templates.
- **Shared engine, memory, and matrix cleanup:**
  - Unified `PREFIX_DRAFT` option for drafter-context prefix snapshots (GLM 5.3
    Flash, LFM3, MiMo, Qwen4 MoE), opt-in FITQ 2.0 expert paging
    (`EXPERT_SWAP_BOUNDARY`, default `off`), and split card/Spark INT8 prefill
    (`EXPERT_PREFILL_ON_CARD`).
  - Legacy EXLR8 kernels/configs, Mistral Large 4 / Hy4-flash / Mia V4.1
    2.9bpw / GLM-5.3-Flash MUL1 / Ergo MXFP4 active cards, and MC compact-view
    studies retire from the active matrix (archived reports remain under
    `benchmarks/`); four supplemental comparison cards (`Hy4.1-flash K4`,
    `GLM-5.4 2bpw` and `K4`, and `NemoChonk-Flash 2.75bpw`) publish below the
    main table.

Full notes: [v10.0.0 release](https://github.com/tpurtell/cuteafd/releases/tag/v10.0.0) |
[all releases](https://github.com/tpurtell/cuteafd/releases)

## Models

One basic-profile card per model and quant on this release: the natural minimum
(1× RTX + the fewest Sparks) or maximum (2× RTX + 4 or 6 Sparks). Retired
cards labelled "simulated 5090" ran on an RTX PRO 6000 capped at
31.8 GiB (memory only, not SM count or clocks). Earlier releases and every other
report: [benchmarks](benchmarks/README.md).

V4.1 also supports the StridedPLE byte-preserving Engram storage layout; the
earlier 1017 StridedPLE checkpoint and example configs were retired in favor of
official 1214 while engine serving support remains. When serving StridedPLE from SparkNest, mark
its Engram parts `nest passthrough … always`; through the FUSE daemon, decode
loses a few percent per Engram read.

Variant cards outside the table, on the same release:
[V4.1 Flash, 1× RTX + 4 Sparks](benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-4spark-v41-flash-reference-tp4/card.svg) ·
[V4 Flash, 1× RTX + 4 Sparks](benchmarks/deepseek_v4/2026-10-30-smoke-deepseek-v4-flash-0731-1rtx-4spark-v4-flash-reference-tp4/card.svg) ·
[GLM 5.3 EXLR8 with A8 prefill](benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-a8-max/card.svg) ·
[Qwen 3.8 27B BF16 without MTP](benchmarks/qwen3_5/2026-10-30-smoke-qwen3-8-27b-1rtx-qwen38-27b-bf16-min-nospec/card.svg) ·
[Qwen 3.8 27B FP8 without MTP](benchmarks/qwen3_5/2026-10-30-smoke-qwen3-8-27b-fp8-1rtx-qwen38-27b-fp8-min-nospec/card.svg).
Dense Qwen cards admit 4 concurrent requests (8 for the 9B), so their widest
concurrency point is that limit.

<!-- results:begin -->
<table>
<tr><th>Model · quant</th><th>1× RTX</th><th>2× RTX</th></tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/deepseek_v41.md"><b>DeepSeek V4.1</b></a><br><sub>deepseek-ai/DeepSeek-V4.1-Flash-1214</sub><br><sub>mxfp4-g32</sub></td>
<td width="27%" valign="top"><a href="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-1rtx-3spark-v41-flash-1214-min/card.svg"><img src="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-1rtx-3spark-v41-flash-1214-min/card.svg" alt="deepseek-ai/DeepSeek-V4.1-Flash-1214 on 1× RTX PRO 6000 @ gpu-powerd 425 W + 3× DGX Spark"></a><br><sub>1× RTX + 3× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-2rtx-6spark-v41-flash-1214-max/card.svg"><img src="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-2rtx-6spark-v41-flash-1214-max/card.svg" alt="deepseek-ai/DeepSeek-V4.1-Flash-1214 on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/deepseek_v41.md"><b>DeepSeek V4.1</b></a><br><sub>Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000</sub><br><sub>exl3-k2p5</sub></td>
<td width="27%" valign="top">n/a<br><sub>2x RTX PRO 6000 max card only (Mia 2.9bpw 1x RTX retired for v10)</sub></td>
<td width="27%" valign="top"><a href="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-exl3-2xrtx-pro-6000-2rtx-v41-flash-1214-exl3-max/card.svg"><img src="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-exl3-2xrtx-pro-6000-2rtx-v41-flash-1214-exl3-max/card.svg" alt="Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 on 2× RTX PRO 6000 @ gpu-powerd 430/420 W (250–600)"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/deepseek_v41.md"><b>DeepSeek V4.1</b></a><br><sub>Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw</sub><br><sub>FITQ fq0p75+FITQ fq1+FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5</sub></td>
<td width="27%" valign="top"><a href="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-2-60bpw-1rtx-3spark-v41-flash-1214-fitq2-2-60bpw-min/card.svg"><img src="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-2-60bpw-1rtx-3spark-v41-flash-1214-fitq2-2-60bpw-min/card.svg" alt="Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw on 1× RTX PRO 6000 @ gpu-powerd 425 W + 3× DGX Spark"></a><br><sub>1× RTX + 3× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-2-60bpw-2rtx-6spark-v41-flash-1214-fitq2-2-60bpw-max/card.svg"><img src="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-2-60bpw-2rtx-6spark-v41-flash-1214-fitq2-2-60bpw-max/card.svg" alt="Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw on 2× RTX PRO 6000 @ gpu-powerd 425/425 W (410–435) + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/deepseek_v41.md"><b>DeepSeek V4.1</b></a><br><sub>AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw</sub><br><sub>FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4</sub></td>
<td width="27%" valign="top"><a href="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-3-25bpw-1rtx-3spark-v41-flash-1214-fitq2-3-25bpw-min/card.svg"><img src="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-3-25bpw-1rtx-3spark-v41-flash-1214-fitq2-3-25bpw-min/card.svg" alt="AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw on 1× RTX PRO 6000 @ gpu-powerd 425 W + 3× DGX Spark"></a><br><sub>1× RTX + 3× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-3-25bpw-2rtx-6spark-v41-flash-1214-fitq2-3-25bpw-max/card.svg"><img src="benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-3-25bpw-2rtx-6spark-v41-flash-1214-fitq2-3-25bpw-max/card.svg" alt="AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw on 2× RTX PRO 6000 @ gpu-powerd 425/425 W (400–445) + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/deepseek_v4.md"><b>DeepSeek V4</b></a><br><sub>wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1</sub><br><sub>exl3-k2</sub></td>
<td width="27%" valign="top">n/a<br><sub>—</sub></td>
<td width="27%" valign="top"><a href="benchmarks/deepseek_v4/2026-12-31-smoke-deepseek-v4-pro-0813-exl3-k2-calibrated-v1-2rtx-6spark-v4-pro-exl3-max/card.svg"><img src="benchmarks/deepseek_v4/2026-12-31-smoke-deepseek-v4-pro-0813-exl3-k2-calibrated-v1-2rtx-6spark-v4-pro-exl3-max/card.svg" alt="wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1 on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/kimi_k3.md"><b>Kimi K3</b></a><br><sub>wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC</sub><br><sub>exl3-k2</sub></td>
<td width="27%" valign="top"><a href="benchmarks/kimi_k3/2026-12-31-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k6-compact-min/card.svg"><img src="benchmarks/kimi_k3/2026-12-31-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k6-compact-min/card.svg" alt="wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC on 1× RTX PRO 6000 @ gpu-powerd 455 W (425–600) + 6× DGX Spark"></a><br><sub>1× RTX + 6× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/kimi_k3/2026-12-31-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-k6-compact-max/card.svg"><img src="benchmarks/kimi_k3/2026-12-31-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-k6-compact-max/card.svg" alt="wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC on 2× RTX PRO 6000 @ gpu-powerd 430/420 W (150–600) + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/glm5.md"><b>GLM 5.3</b></a><br><sub>wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC</sub><br><sub>exl3-k4</sub></td>
<td width="27%" valign="top"><a href="benchmarks/glm5/2026-12-31-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k6-compact-min/card.svg"><img src="benchmarks/glm5/2026-12-31-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k6-compact-min/card.svg" alt="wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC on 1× RTX PRO 6000 @ gpu-powerd 470 W (425–600) + 4× DGX Spark"></a><br><sub>1× RTX + 4× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/glm5/2026-12-31-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k6-compact-max/card.svg"><img src="benchmarks/glm5/2026-12-31-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k6-compact-max/card.svg" alt="wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/glm5_flash.md"><b>GLM 5.3 Flash</b></a><br><sub>wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto</sub><br><sub></sub></td>
<td width="27%" valign="top"><a href="benchmarks/glm5_flash/2026-12-31-smoke-glm-5-3-flash-fitq2-4bpw-auto-1rtx-1spark-glm53-flash-fitq2-4bpw-auto-min/card.svg"><img src="benchmarks/glm5_flash/2026-12-31-smoke-glm-5-3-flash-fitq2-4bpw-auto-1rtx-1spark-glm53-flash-fitq2-4bpw-auto-min/card.svg" alt="wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto on 1× RTX PRO 6000 @ gpu-powerd 425 W + 1× DGX Spark"></a><br><sub>1× RTX + 1× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/glm5_flash/2026-12-31-smoke-glm-5-3-flash-fitq2-4bpw-auto-2rtx-glm53-flash-fitq2-4bpw-auto-max/card.svg"><img src="benchmarks/glm5_flash/2026-12-31-smoke-glm-5-3-flash-fitq2-4bpw-auto-2rtx-glm53-flash-fitq2-4bpw-auto-max/card.svg" alt="wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/glm54.md"><b>GLM-5.4</b></a><br><sub>wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw</sub><br><sub>FITQ fq0p5+FITQ fq0p75+FITQ fq1+FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5</sub></td>
<td width="27%" valign="top"><a href="benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-3-25bpw-1rtx-4spark-glm54-fitq2-3-25bpw-min/card.svg"><img src="benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-3-25bpw-1rtx-4spark-glm54-fitq2-3-25bpw-min/card.svg" alt="wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw on 1× RTX PRO 6000 @ gpu-powerd 430 W (425–600) + 4× DGX Spark"></a><br><sub>1× RTX + 4× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-3-25bpw-2rtx-4spark-glm54-fitq2-3-25bpw-max/card.svg"><img src="benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-3-25bpw-2rtx-4spark-glm54-fitq2-3-25bpw-max/card.svg" alt="wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 4× DGX Spark"></a><br><sub>2× RTX + 4× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/ling33.md"><b>Ling-3.3-flash</b></a><br><sub>wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw</sub><br><sub>FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5+FITQ fq5</sub></td>
<td width="27%" valign="top"><a href="benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-4bpw-1rtx-4spark-ling33-fitq2-4bpw-min/card.svg"><img src="benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-4bpw-1rtx-4spark-ling33-fitq2-4bpw-min/card.svg" alt="wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw on 1× RTX PRO 6000 @ gpu-powerd 435 W (425–600) + 4× DGX Spark"></a><br><sub>1× RTX + 4× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-4bpw-2rtx-4spark-ling33-fitq2-4bpw-max/card.svg"><img src="benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-4bpw-2rtx-4spark-ling33-fitq2-4bpw-max/card.svg" alt="wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 4× DGX Spark"></a><br><sub>2× RTX + 4× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/ling33.md"><b>Ling-3.3-flash</b></a><br><sub>wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw</sub><br><sub>FITQ fq0p75+FITQ fq1+FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3</sub></td>
<td width="27%" valign="top">n/a<br><sub>2x RTX only (0 Sparks, local experts)</sub></td>
<td width="27%" valign="top"><a href="benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-2bpw-2rtx-ling33-fitq2-2bpw-max/card.svg"><img src="benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-2bpw-2rtx-ling33-fitq2-2bpw-max/card.svg" alt="wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/hy4_flash.md"><b>Hy4-flash</b></a><br><sub>wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5</sub><br><sub>FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5+FITQ fq5+FITQ fq5p5</sub></td>
<td width="27%" valign="top"><a href="benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-4bpw-cal-v5-1rtx-hy4-1-flash-fitq2-4bpw-min/card.svg"><img src="benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-4bpw-cal-v5-1rtx-hy4-1-flash-fitq2-4bpw-min/card.svg" alt="wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5 on 1× RTX PRO 6000 @ gpu-powerd 475 W (425–600)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top"><a href="benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-4bpw-cal-v5-2rtx-hy4-1-flash-fitq2-4bpw-max/card.svg"><img src="benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-4bpw-cal-v5-2rtx-hy4-1-flash-fitq2-4bpw-max/card.svg" alt="wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5 on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/nemochonk.md"><b>NemoChonk</b></a><br><sub>mistralai/NemoChonk-Flash-422B-A24B-Preview</sub><br><sub>mxfp4-g32</sub></td>
<td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-1rtx-2spark-nemochonk-flash-mxfp4-min/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-1rtx-2spark-nemochonk-flash-mxfp4-min/card.svg" alt="mistralai/NemoChonk-Flash-422B-A24B-Preview on 1× RTX PRO 6000 @ gpu-powerd 430 W (425–600) + 2× DGX Spark"></a><br><sub>1× RTX + 2× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-2rtx-2spark-nemochonk-flash-mxfp4-max/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-2rtx-2spark-nemochonk-flash-mxfp4-max/card.svg" alt="mistralai/NemoChonk-Flash-422B-A24B-Preview on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 2× DGX Spark"></a><br><sub>2× RTX + 2× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/nemochonk.md"><b>NemoChonk</b></a><br><sub>mistralai/NemoChonk-Nano-95B-A7B-Preview</sub><br><sub>mxfp4-g32</sub></td>
<td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-1rtx-nemochonk-nano-mxfp4-min/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-1rtx-nemochonk-nano-mxfp4-min/card.svg" alt="mistralai/NemoChonk-Nano-95B-A7B-Preview on 1× RTX PRO 6000 @ gpu-powerd 450 W (425–600)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-2rtx-nemochonk-nano-mxfp4-max/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-2rtx-nemochonk-nano-mxfp4-max/card.svg" alt="mistralai/NemoChonk-Nano-95B-A7B-Preview on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/nemochonk.md"><b>NemoChonk</b></a><br><sub>wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto</sub><br><sub></sub></td>
<td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-fitq2-2-8bpw-auto-1rtx-nemochonk-nano-fitq2-2-8bpw-min/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-fitq2-2-8bpw-auto-1rtx-nemochonk-nano-fitq2-2-8bpw-min/card.svg" alt="wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto on 1× RTX PRO 6000 @ gpu-powerd 445 W (425–600)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-fitq2-2-8bpw-auto-2rtx-nemochonk-nano-fitq2-2-8bpw-max/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-fitq2-2-8bpw-auto-2rtx-nemochonk-nano-fitq2-2-8bpw-max/card.svg" alt="wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/nemochonk.md"><b>NemoChonk</b></a><br><sub>wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros</sub><br><sub></sub></td>
<td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-3-4bpw-no-zeros-1rtx-2spark-nemochonk-flash-fitq2-3-4bpw-no-zeros-min/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-3-4bpw-no-zeros-1rtx-2spark-nemochonk-flash-fitq2-3-4bpw-no-zeros-min/card.svg" alt="wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros on 1× RTX PRO 6000 @ gpu-powerd 440 W (425–600) + 2× DGX Spark"></a><br><sub>1× RTX + 2× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-3-4bpw-no-zeros-2rtx-nemochonk-flash-fitq2-3-4bpw-no-zeros-max/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-3-4bpw-no-zeros-2rtx-nemochonk-flash-fitq2-3-4bpw-no-zeros-max/card.svg" alt="wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros on 2× RTX PRO 6000 @ gpu-powerd 420/430 W (335–510)"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/mimo_v2.md"><b>MiMo V2</b></a><br><sub>XiaomiMiMo/MiMo-V2.6-Flash-MOPD</sub><br><sub>mxfp4-g32</sub></td>
<td width="27%" valign="top"><a href="benchmarks/mimo_v2/2026-12-31-smoke-mimo-v2-6-flash-mopd-1rtx-2spark-mimo26-flash-min/card.svg"><img src="benchmarks/mimo_v2/2026-12-31-smoke-mimo-v2-6-flash-mopd-1rtx-2spark-mimo26-flash-min/card.svg" alt="XiaomiMiMo/MiMo-V2.6-Flash-MOPD on 1× RTX PRO 6000 @ gpu-powerd 450 W (425–560) + 2× DGX Spark"></a><br><sub>1× RTX + 2× Spark</sub></td>
<td width="27%" valign="top">n/a<br><sub>—</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/mimo_v2.md"><b>MiMo V2</b></a><br><sub>XiaomiMiMo/MiMo-V2.6-Pro-MOPD</sub><br><sub>mxfp4-g32</sub></td>
<td width="27%" valign="top">n/a<br><sub>—</sub></td>
<td width="27%" valign="top"><a href="benchmarks/mimo_v2/2026-12-31-smoke-mimo-v2-6-pro-mopd-2rtx-6spark-mimo-pro-max/card.svg"><img src="benchmarks/mimo_v2/2026-12-31-smoke-mimo-v2-6-pro-mopd-2rtx-6spark-mimo-pro-max/card.svg" alt="XiaomiMiMo/MiMo-V2.6-Pro-MOPD on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/qwen4.md"><b>Qwen 3.8</b></a><br><sub>wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1</sub><br><sub>exl3-k4+exl3-k5</sub></td>
<td width="27%" valign="top"><a href="benchmarks/qwen4/2026-12-31-smoke-qwen3-8-flash-next-exl3-k4-25-v1-1rtx-qwen38-exl3-min/card.svg"><img src="benchmarks/qwen4/2026-12-31-smoke-qwen3-8-flash-next-exl3-k4-25-v1-1rtx-qwen38-exl3-min/card.svg" alt="wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1 on 1× RTX PRO 6000 @ gpu-powerd 465 W (425–600)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top">n/a<br><sub>—</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/qwen4_moe.md"><b>Qwen4 MoE</b></a><br><sub>Qwen/Qwen4-35B-A3B-FP8</sub><br><sub>fp8-block128x128/f32</sub></td>
<td width="27%" valign="top"><a href="benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fp8-1rtx-qwen4-35b-a3b-fp8-min/card.svg"><img src="benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fp8-1rtx-qwen4-35b-a3b-fp8-min/card.svg" alt="Qwen/Qwen4-35B-A3B-FP8 on 1× RTX PRO 6000 @ gpu-powerd 445 W (425–600)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top"><a href="benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fp8-2rtx-qwen4-35b-a3b-fp8-max/card.svg"><img src="benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fp8-2rtx-qwen4-35b-a3b-fp8-max/card.svg" alt="Qwen/Qwen4-35B-A3B-FP8 on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/qwen4_moe.md"><b>Qwen4 MoE</b></a><br><sub>wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5</sub><br><sub></sub></td>
<td width="27%" valign="top"><a href="benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fitq2-k3-cal-v5-1rtx-qwen4-35b-a3b-fitq2-k3-cal-v5-min/card.svg"><img src="benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fitq2-k3-cal-v5-1rtx-qwen4-35b-a3b-fitq2-k3-cal-v5-min/card.svg" alt="wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5 on 1× RTX PRO 6000 @ gpu-powerd 425 W (425–520)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top"><a href="benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fitq2-k3-cal-v5-2rtx-qwen4-35b-a3b-fitq2-k3-cal-v5-max/card.svg"><img src="benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fitq2-k3-cal-v5-2rtx-qwen4-35b-a3b-fitq2-k3-cal-v5-max/card.svg" alt="wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5 on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/muse_spark.md"><b>Muse Spark</b></a><br><sub>wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC</sub><br><sub>exl3-k4</sub></td>
<td width="27%" valign="top"><a href="benchmarks/muse_spark/2026-12-31-smoke-muse-spark-open-exl3-k4-mc-1rtx-4spark-muse-spark-exl3-k4-mc-min/card.svg"><img src="benchmarks/muse_spark/2026-12-31-smoke-muse-spark-open-exl3-k4-mc-1rtx-4spark-muse-spark-exl3-k4-mc-min/card.svg" alt="wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC on 1× RTX PRO 6000 @ gpu-powerd 465 W (425–600) + 4× DGX Spark"></a><br><sub>1× RTX + 4× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/muse_spark/2026-12-31-smoke-muse-spark-open-exl3-k4-mc-2rtx-6spark-muse-mc-k6-compact-max/card.svg"><img src="benchmarks/muse_spark/2026-12-31-smoke-muse-spark-open-exl3-k4-mc-2rtx-6spark-muse-mc-k6-compact-max/card.svg" alt="wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/muse_glimmer.md"><b>Muse-Glimmer</b></a><br><sub>wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6</sub><br><sub></sub></td>
<td width="27%" valign="top"><a href="benchmarks/muse_glimmer/2026-12-31-smoke-muse-glimmer-1-5-30b-fitq2-k6-1rtx-muse-glimmer-1-5-30b-fitq2-k6-min/card.svg"><img src="benchmarks/muse_glimmer/2026-12-31-smoke-muse-glimmer-1-5-30b-fitq2-k6-1rtx-muse-glimmer-1-5-30b-fitq2-k6-min/card.svg" alt="wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6 on 1× RTX PRO 6000 @ gpu-powerd 500 W (425–600)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top"><a href="benchmarks/muse_glimmer/2026-12-31-smoke-muse-glimmer-1-5-30b-fitq2-k6-2rtx-muse-glimmer-1-5-30b-fitq2-k6-max/card.svg"><img src="benchmarks/muse_glimmer/2026-12-31-smoke-muse-glimmer-1-5-30b-fitq2-k6-2rtx-muse-glimmer-1-5-30b-fitq2-k6-max/card.svg" alt="wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6 on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/step5.md"><b>Step-5</b></a><br><sub>wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC</sub><br><sub>exl3-k4+exl3-k6</sub></td>
<td width="27%" valign="top"><a href="benchmarks/step5/2027-01-01-smoke-step-5-preview-exl3-k4-mc-1rtx-3spark-step5-mc-k6-compact-min/card.svg"><img src="benchmarks/step5/2027-01-01-smoke-step-5-preview-exl3-k4-mc-1rtx-3spark-step5-mc-k6-compact-min/card.svg" alt="wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC on 1× RTX PRO 6000 @ gpu-powerd 430 W (425–600) + 3× DGX Spark"></a><br><sub>1× RTX + 3× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/step5/2027-01-01-smoke-step-5-preview-exl3-k4-mc-2rtx-6spark-step5-mc-k6-compact-max/card.svg"><img src="benchmarks/step5/2027-01-01-smoke-step-5-preview-exl3-k4-mc-2rtx-6spark-step5-mc-k6-compact-max/card.svg" alt="wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/minimax_m3.md"><b>MiniMax M3.1 Flash</b></a><br><sub>MiniMaxAI/MiniMax-M3.1-Flash</sub><br><sub>nvfp4-g16-divisor</sub></td>
<td width="27%" valign="top"><a href="benchmarks/minimax_m3/2027-01-01-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/card.svg"><img src="benchmarks/minimax_m3/2027-01-01-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/card.svg" alt="MiniMaxAI/MiniMax-M3.1-Flash on 1× RTX PRO 6000 @ gpu-powerd 445 W (425–495) + 3× DGX Spark"></a><br><sub>1× RTX + 3× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/minimax_m3/2027-01-01-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/card.svg"><img src="benchmarks/minimax_m3/2027-01-01-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/card.svg" alt="MiniMaxAI/MiniMax-M3.1-Flash on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/inkling2.md"><b>Inkling 2 Small</b></a><br><sub>wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC</sub><br><sub>exl3-k4</sub></td>
<td width="27%" valign="top"><a href="benchmarks/inkling2/2026-12-31-smoke-inkling-2-small-exl3-k4-mc-1rtx-4spark-inkling2-exl3-min/card.svg"><img src="benchmarks/inkling2/2026-12-31-smoke-inkling-2-small-exl3-k4-mc-1rtx-4spark-inkling2-exl3-min/card.svg" alt="wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC on 1× RTX PRO 6000 @ gpu-powerd 465 W (370–540) + 4× DGX Spark"></a><br><sub>1× RTX + 4× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/inkling2/2026-12-31-smoke-inkling-2-small-exl3-k4-mc-2rtx-6spark-inkling2-mc-k6-compact-max/card.svg"><img src="benchmarks/inkling2/2026-12-31-smoke-inkling-2-small-exl3-k4-mc-2rtx-6spark-inkling2-mc-k6-compact-max/card.svg" alt="wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/inkling2_mini.md"><b>Inkling 2 Mini</b></a><br><sub>thinkingmachines/Inkling-2-Mini</sub><br><sub>fp8-tensor/ue8m0+nvfp4-g16-amax</sub></td>
<td width="27%" valign="top"><a href="benchmarks/inkling2_mini/2026-12-31-smoke-inkling-2-mini-1rtx-inkling2-mini-1x-rtx/card.svg"><img src="benchmarks/inkling2_mini/2026-12-31-smoke-inkling-2-mini-1rtx-inkling2-mini-1x-rtx/card.svg" alt="thinkingmachines/Inkling-2-Mini on 1× RTX PRO 6000 @ gpu-powerd 440 W (425–600)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top">n/a<br><sub>TP1 only (1x RTX, 0 Sparks)</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/hy4.md"><b>Hy4</b></a><br><sub>wrldsuksgo2mars/Hy4-EXL3-K4-MC</sub><br><sub>exl3-k4</sub></td>
<td width="27%" valign="top"><a href="benchmarks/hy4/2026-12-31-smoke-hy4-exl3-k4-mc-1rtx-4spark-hy4-exl3-min/card.svg"><img src="benchmarks/hy4/2026-12-31-smoke-hy4-exl3-k4-mc-1rtx-4spark-hy4-exl3-min/card.svg" alt="wrldsuksgo2mars/Hy4-EXL3-K4-MC on 1× RTX PRO 6000 @ gpu-powerd 485 W (425–595) + 4× DGX Spark"></a><br><sub>1× RTX + 4× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/hy4/2026-12-31-smoke-hy4-exl3-k4-mc-2rtx-6spark-hy4-exl3-max/card.svg"><img src="benchmarks/hy4/2026-12-31-smoke-hy4-exl3-k4-mc-2rtx-6spark-hy4-exl3-max/card.svg" alt="wrldsuksgo2mars/Hy4-EXL3-K4-MC on 2× RTX PRO 6000 @ gpu-powerd 425/425 W (405–440) + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/ernie55_flash.md"><b>ERNIE 5.5 Flash</b></a><br><sub>wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC</sub><br><sub>exl3-k4</sub></td>
<td width="27%" valign="top"><a href="benchmarks/ernie55_flash/2026-12-31-smoke-ernie-5-5-flash-preview-exl3-k4-mc-1rtx-2spark-ernie55f-mc-k6-compact-min/card.svg"><img src="benchmarks/ernie55_flash/2026-12-31-smoke-ernie-5-5-flash-preview-exl3-k4-mc-1rtx-2spark-ernie55f-mc-k6-compact-min/card.svg" alt="wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC on 1× RTX PRO 6000 @ gpu-powerd 400 W (150–600) + 2× DGX Spark"></a><br><sub>1× RTX + 2× Spark</sub></td>
<td width="27%" valign="top"><a href="benchmarks/ernie55_flash/2026-12-31-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k6-compact-max/card.svg"><img src="benchmarks/ernie55_flash/2026-12-31-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k6-compact-max/card.svg" alt="wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC on 2× RTX PRO 6000 @ gpu-powerd 425/425 W"></a><br><sub>2× RTX</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/lfm3.md"><b>LFM3</b></a><br><sub>LiquidAI/LFM3-1.7B-NVFP4</sub><br><sub></sub></td>
<td width="27%" valign="top"><a href="benchmarks/lfm3/2026-12-31-smoke-lfm3-1-7b-nvfp4-1rtx-lfm3-1-7b-nvfp4-min/card.svg"><img src="benchmarks/lfm3/2026-12-31-smoke-lfm3-1-7b-nvfp4-1rtx-lfm3-1-7b-nvfp4-min/card.svg" alt="LiquidAI/LFM3-1.7B-NVFP4 on 1× RTX PRO 6000 @ gpu-powerd 440 W (425–600)"></a><br><sub>1× RTX</sub></td>
<td width="27%" valign="top">n/a<br><sub>TP1 only (1x RTX, 0 Sparks)</sub></td>
</tr>
<tr>
<td width="19%" valign="top"><a href="docs/models/ergo.md"><b>Ergo</b></a><br><sub>wrldsuksgo2mars/Ergo-EXL3-K4-MC</sub><br><sub>exl3-k4</sub></td>
<td width="27%" valign="top"><a href="benchmarks/ergo/2026-12-31-smoke-ergo-exl3-k4-mc-1rtx-6spark-ergo-mc-k6-compact-min/card.svg"><img src="benchmarks/ergo/2026-12-31-smoke-ergo-exl3-k4-mc-1rtx-6spark-ergo-mc-k6-compact-min/card.svg" alt="wrldsuksgo2mars/Ergo-EXL3-K4-MC on 1× RTX PRO 6000 @ gpu-powerd 505 W (150–600) + 6× DGX Spark"></a><br><sub>1× RTX + 6× Spark</sub><br><sub>⚠ <b>FAILED</b> failed: Logit fidelity (KL 0.0506 over 0.05)</sub></td>
<td width="27%" valign="top"><a href="benchmarks/ergo/2026-12-31-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k6-compact-max/card.svg"><img src="benchmarks/ergo/2026-12-31-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k6-compact-max/card.svg" alt="wrldsuksgo2mars/Ergo-EXL3-K4-MC on 2× RTX PRO 6000 @ gpu-powerd 425/425 W (410–435) + 6× DGX Spark"></a><br><sub>2× RTX + 6× Spark</sub></td>
</tr>
</table>

### Supplemental comparisons

<table>
<tr><th>Model · quant</th><th>Layout</th><th>Card</th></tr>
<tr><td><a href="docs/models/hy4_flash.md"><b>Hy4-flash</b></a><br><sub>wrldsuksgo2mars/Hy4.1-flash-FITQ2-K4</sub><br><sub>vs wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5</sub></td><td>1× RTX</td><td width="27%" valign="top"><a href="benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-k4-1rtx-hy4-1-flash-fitq2-k4-1rtx/card.svg"><img src="benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-k4-1rtx-hy4-1-flash-fitq2-k4-1rtx/card.svg" alt="wrldsuksgo2mars/Hy4.1-flash-FITQ2-K4 on 1× RTX PRO 6000 @ gpu-powerd 460 W (425–600)"></a><br><sub>1× RTX</sub></td></tr>
<tr><td><a href="docs/models/glm54.md"><b>GLM-5.4</b></a><br><sub>wrldsuksgo2mars/GLM-5.4-FITQ2-2bpw</sub><br><sub>vs wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw</sub></td><td>2× RTX + 4× Sparks</td><td width="27%" valign="top"><a href="benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-2bpw-2rtx-4spark-glm54-fitq2-2bpw-max/card.svg"><img src="benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-2bpw-2rtx-4spark-glm54-fitq2-2bpw-max/card.svg" alt="wrldsuksgo2mars/GLM-5.4-FITQ2-2bpw on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 4× DGX Spark"></a><br><sub>2× RTX + 4× Spark</sub></td></tr>
<tr><td><a href="docs/models/glm54.md"><b>GLM-5.4</b></a><br><sub>wrldsuksgo2mars/GLM-5.4-FITQ2-K4</sub><br><sub>vs wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw</sub></td><td>2× RTX + 4× Sparks</td><td width="27%" valign="top"><a href="benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-k4-2rtx-4spark-glm54-fitq2-k4-max/card.svg"><img src="benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-k4-2rtx-4spark-glm54-fitq2-k4-max/card.svg" alt="wrldsuksgo2mars/GLM-5.4-FITQ2-K4 on 2× RTX PRO 6000 @ gpu-powerd 425/425 W + 4× DGX Spark"></a><br><sub>2× RTX + 4× Spark</sub></td></tr>
<tr><td><a href="docs/models/nemochonk.md"><b>NemoChonk</b></a><br><sub>wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw</sub><br><sub>vs wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros</sub></td><td>2× RTX</td><td width="27%" valign="top"><a href="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-2-75bpw-2rtx-nemochonk-flash-fitq2-2-75bpw-max/card.svg"><img src="benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-2-75bpw-2rtx-nemochonk-flash-fitq2-2-75bpw-max/card.svg" alt="wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw on 2× RTX PRO 6000 @ gpu-powerd 425/425 W (410–435)"></a><br><sub>2× RTX</sub></td></tr>
</table>

Each card is one launch of the basic profile: tok/s for C1 decode and concurrent decode with thinking off (each stream its own prompt; earlier cards sent one code prompt to every stream, which shares experts and drafts and reads higher), cold exactly-8,192-token prefill, logit fidelity against the family golden reference, prefix-cache restore exactness and lossless speculation. Older releases, other profiles and every report: [benchmarks](benchmarks/README.md).

### Retired

Last Release-smoke cards for retired configurations; no new measurements. Version: the release whose card set includes this card; hover for the exact build.

<table>
<tr><th>Model</th><th>Config</th><th>Version</th><th>Last card</th></tr>
<tr><td>nvidia/GLM-5.3-NVFP4</td><td><a href="examples/configs/glm53-nvfp4-max.config">glm53-nvfp4-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build 78d27e34a349; commit 78d27e34a349beb3d9e8935d3fbc55a766f432e2; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-15</td><td><a href="benchmarks/glm5/2026-10-15-smoke-glm-5-3-nvfp4-2rtx-6spark-glm53-nvfp4-max/card.svg"><img width="360" src="benchmarks/glm5/2026-10-15-smoke-glm-5-3-nvfp4-2rtx-6spark-glm53-nvfp4-max/card.svg" alt="glm53-nvfp4-max"></a></td></tr>
<tr><td>nvidia/GLM-5.3-Flash-NVFP4</td><td><a href="examples/configs/glm53-flash-nvfp4-max.config">glm53f-nvfp4-max</a><br><sub>2× RTX + 2× Spark</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/glm5_flash/2026-10-14-smoke-glm-5-3-flash-nvfp4-2rtx-2spark-glm53f-nvfp4-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-14-smoke-glm-5-3-flash-nvfp4-2rtx-2spark-glm53f-nvfp4-max/card.svg" alt="glm53f-nvfp4-max"></a></td></tr>
<tr><td>brandonmusic/GLM-5.3-Flash-tr3-4bpw</td><td><a href="examples/configs/glm53-flash-tr3-max.config">glm53f-tr3-max</a><br><sub>2× RTX + 2× Spark</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/glm5_flash/2026-10-14-smoke-glm-5-3-flash-tr3-4bpw-2rtx-2spark-glm53f-tr3-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-14-smoke-glm-5-3-flash-tr3-4bpw-2rtx-2spark-glm53f-tr3-max/card.svg" alt="glm53f-tr3-max"></a></td></tr>
<tr><td>XiaomiMiMo/MiMo-V2.6-Pro-MOPD</td><td><a href="examples/configs/mimo-v26-pro-mxfp4-min.config">mimo-pro-min</a><br><sub>1× RTX + 6× Spark</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/mimo_v2/2026-10-14-smoke-mimo-v2-6-pro-mopd-1rtx-6spark-mimo-pro-min/card.svg"><img width="360" src="benchmarks/mimo_v2/2026-10-14-smoke-mimo-v2-6-pro-mopd-1rtx-6spark-mimo-pro-min/card.svg" alt="mimo-pro-min"></a></td></tr>
<tr><td>XiaomiMiMo/MiMo-V2.6-Flash-MOPD</td><td><a href="examples/configs/mimo-v26-flash-mxfp4-max.config">mimo26-flash-max</a><br><sub>2× RTX + 4× Spark</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/mimo_v2/2026-10-14-smoke-mimo-v2-6-flash-mopd-2rtx-4spark-mimo26-flash-max/card.svg"><img width="360" src="benchmarks/mimo_v2/2026-10-14-smoke-mimo-v2-6-flash-mopd-2rtx-4spark-mimo26-flash-max/card.svg" alt="mimo26-flash-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1</td><td><a href="examples/configs/qwen38-exl3-min.config">qwen38-exl3-max</a><br><sub>2× RTX</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/qwen4/2026-10-14-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-2rtx-qwen38-exl3-max/card.svg"><img width="360" src="benchmarks/qwen4/2026-10-14-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-2rtx-qwen38-exl3-max/card.svg" alt="qwen38-exl3-max"></a></td></tr>
<tr><td>nvidia/Qwen3.8-Flash-Next-NVFP4</td><td><a href="examples/configs/qwen38-nvfp4-min.config">qwen38-nvfp4-max</a><br><sub>2× RTX</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/qwen4/2026-10-14-smoke-qwen3-8-flash-next-nvfp4-2rtx-qwen38-nvfp4-max/card.svg"><img width="360" src="benchmarks/qwen4/2026-10-14-smoke-qwen3-8-flash-next-nvfp4-2rtx-qwen38-nvfp4-max/card.svg" alt="qwen38-nvfp4-max"></a><br><sub>Logit fidelity, informational: top-1 93.72% under 94%</sub></td></tr>
<tr><td>deepseek-ai/DeepSeek-V4-Flash-0731</td><td><a href="examples/configs/deepseek-v4-flash-mxfp4-max.config">v4-flash-max</a><br><sub>2× RTX + 4× Spark</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/deepseek_v4/2026-10-14-smoke-deepseek-v4-flash-0731-2rtx-4spark-v4-flash-max/card.svg"><img width="360" src="benchmarks/deepseek_v4/2026-10-14-smoke-deepseek-v4-flash-0731-2rtx-4spark-v4-flash-max/card.svg" alt="v4-flash-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1</td><td><a href="examples/configs/deepseek-v4-pro-exl3-min.config">v4-pro-exl3-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/deepseek_v4/2026-10-14-smoke-deepseek-v4-pro-0813-exl3-k2-calibrated-v1-1rtx-4spark-v4-pro-exl3-min/card.svg"><img width="360" src="benchmarks/deepseek_v4/2026-10-14-smoke-deepseek-v4-pro-0813-exl3-k2-calibrated-v1-1rtx-4spark-v4-pro-exl3-min/card.svg" alt="v4-pro-exl3-min"></a></td></tr>
<tr><td>zai-org/GLM-5.3-Flash</td><td><a href="examples/configs/glm53-flash-fp8-min.config">glm53f-fp8-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/glm5_flash/2026-10-14-smoke-glm-5-3-flash-1rtx-4spark-glm53f-fp8-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-14-smoke-glm-5-3-flash-1rtx-4spark-glm53f-fp8-min/card.svg" alt="glm53f-fp8-min"></a></td></tr>
<tr><td>zai-org/GLM-5.3-Flash</td><td><a href="examples/configs/glm53-flash-fp8-max.config">glm53f-fp8-max</a><br><sub>2× RTX + 4× Spark</sub></td><td title="build 92ad5b03d029; commit 92ad5b03d0299a72eb2bbab1adf30387ec81f003; Untagged v3 development build; date is the smoke report date.">v3 dev 2026-10-14</td><td><a href="benchmarks/glm5_flash/2026-10-14-smoke-glm-5-3-flash-2rtx-4spark-glm53f-fp8-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-14-smoke-glm-5-3-flash-2rtx-4spark-glm53f-fp8-max/card.svg" alt="glm53f-fp8-max"></a></td></tr>
<tr><td>nvidia/Qwen3.8-Flash-Next-NVFP4</td><td><a href="examples/configs/qwen38-nvfp4-min.config">qwen38-nvfp4-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build v3.0.0-rc5; commit 9f53cc6cc0f3ff56de7cb81d587b3fad77137f4c; Tagged build recorded by the report.">v3.0.0</td><td><a href="benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-min/card.svg"><img width="360" src="benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-min/card.svg" alt="qwen38-nvfp4-min"></a><br><sub>Logit fidelity, informational: top-1 93.93% under 94%; KL 0.0516 over 0.04</sub></td></tr>
<tr><td>nvidia/Qwen3.8-Flash-Next-NVFP4</td><td><a href="examples/configs/qwen38-nvfp4-min.config">qwen38-nvfp4-5090</a><br><sub>simulated 5090 + 2× Spark</sub></td><td title="build v3.0.0-rc4; commit 20082ee7f90395dfd4b6a3f4777f51b081b71db8; Tagged build recorded by the report.">v3.0.0</td><td><a href="benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-5090/card.svg"><img width="360" src="benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-5090/card.svg" alt="qwen38-nvfp4-5090"></a><br><sub>Logit fidelity, informational: top-1 93.93% under 94%; KL 0.0516 over 0.04</sub></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-v1</td><td><a href="examples/configs/glm53-flash-exl3-min.config">glm53f-exl3-v1</a><br><sub>simulated 5090 + 2× Spark</sub></td><td title="build v3.0.0-rc5; commit 9f53cc6cc0f3ff56de7cb81d587b3fad77137f4c; Tagged build recorded by the report.">v3.0.0</td><td><a href="benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-5090/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-5090/card.svg" alt="glm53f-exl3-v1"></a></td></tr>
<tr><td>nvidia/GLM-5.3-NVFP4</td><td><a href="examples/configs/glm53-nvfp4-min.config">glm53-nvfp4-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v4.0.0-rc1; commit 1180724041e5aa1c5d3a460b7bd96c8d0915283e; Release-candidate build recorded by the report. NVFP4 cards retired in v5 (TJ 2026-10-31).">v4.0.0</td><td><a href="benchmarks/glm5/2026-10-30-smoke-glm-5-3-nvfp4-1rtx-4spark-glm53-nvfp4-min/card.svg"><img width="360" src="benchmarks/glm5/2026-10-30-smoke-glm-5-3-nvfp4-1rtx-4spark-glm53-nvfp4-min/card.svg" alt="glm53-nvfp4-min"></a></td></tr>
<tr><td>nvidia/GLM-5.3-Flash-NVFP4</td><td><a href="examples/configs/glm53-flash-nvfp4-min.config">glm53f-nvfp4-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build v4.0.0-rc1; commit 1180724041e5aa1c5d3a460b7bd96c8d0915283e; Release-candidate build recorded by the report. NVFP4 cards retired in v5 (TJ 2026-10-31).">v4.0.0</td><td><a href="benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min/card.svg" alt="glm53f-nvfp4-min"></a></td></tr>
<tr><td>nvidia/GLM-5.3-Flash-NVFP4</td><td><a href="examples/configs/glm53-flash-nvfp4-min.config">glm53f-nvfp4-5090</a><br><sub>simulated 5090 + 2× Spark</sub></td><td title="build v4.0.0-rc1; commit 1180724041e5aa1c5d3a460b7bd96c8d0915283e; Release-candidate build recorded by the report. NVFP4 cards retired in v5 (TJ 2026-10-31).">v4.0.0</td><td><a href="benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-5090/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-5090/card.svg" alt="glm53f-nvfp4-5090"></a></td></tr>
<tr><td>brandonmusic/GLM-5.3-Flash-tr3-4bpw</td><td><a href="examples/configs/glm53-flash-exl3-min.config">glm53f-tr3-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build v4.1.0-rc1; commit a68631d75ec80edd33b986454566df0258ef2d7b; Release-candidate build recorded by the report. Retired in v5 (TJ 2026-11-02).">v4.1.0</td><td><a href="benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min/card.svg" alt="glm53f-tr3-min"></a></td></tr>
<tr><td>brandonmusic/GLM-5.3-Flash-tr3-4bpw</td><td><a href="examples/configs/glm53-flash-exl3-min.config">glm53f-tr3-5090</a><br><sub>simulated 5090 + 2× Spark</sub></td><td title="build v4.1.0-rc1; commit a68631d75ec80edd33b986454566df0258ef2d7b; Release-candidate build recorded by the report. Retired in v5 (TJ 2026-11-02).">v4.1.0</td><td><a href="benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-5090/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-5090/card.svg" alt="glm53f-tr3-5090"></a></td></tr>
<tr><td>stepfun-ai/Step-5-Preview</td><td><a href="examples/configs/step5-fp8-max.config">step5-fp8-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v4.0.0-rc2; commit 55dc4e24276e3e96afbd59d66adc99beb7fdc363; Step-5 FP8 retired in v5 (TJ 2026-10-31)">v4.0.0</td><td><a href="benchmarks/step5/2026-10-30-smoke-step-5-preview-2rtx-6spark-step5-fp8-max/card.svg"><img width="360" src="benchmarks/step5/2026-10-30-smoke-step-5-preview-2rtx-6spark-step5-fp8-max/card.svg" alt="step5-fp8-max"></a></td></tr>
<tr><td>stepfun-ai/Step-5-Preview-NVFP4</td><td><a href="examples/configs/step5-nvfp4-min.config">step5-nvfp4-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v4.0.0-rc2; commit 55dc4e24276e3e96afbd59d66adc99beb7fdc363; Release-candidate build recorded by the report. NVFP4 cards retired in v5 (TJ 2026-10-31).">v4.0.0</td><td><a href="benchmarks/step5/2026-10-30-smoke-step-5-preview-nvfp4-1rtx-4spark-step5-nvfp4-min/card.svg"><img width="360" src="benchmarks/step5/2026-10-30-smoke-step-5-preview-nvfp4-1rtx-4spark-step5-nvfp4-min/card.svg" alt="step5-nvfp4-min"></a></td></tr>
<tr><td>deepseek-ai/DeepSeek-V4.1-Flash-1017</td><td><a href="examples/configs/deepseek-v41-mxfp4-min.config">v41-flash-reference-tp4</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v4.1.0-rc1; commit a68631d75ec80edd33b986454566df0258ef2d7b; Build recorded by the last published Release-smoke report. Retired from the approved v5 card set (2026-11-10).">v4.1.0</td><td><a href="benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-4spark-v41-flash-reference-tp4/card.svg"><img width="360" src="benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-4spark-v41-flash-reference-tp4/card.svg" alt="v41-flash-reference-tp4"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8</td><td><a href="examples/configs/glm53-flash-exl3-min.config">glm53f-exl3-5090</a><br><sub>simulated 5090 + 2× Spark</sub></td><td title="build v4.1.0-rc1; commit a68631d75ec80edd33b986454566df0258ef2d7b; Build recorded by the last published Release-smoke report. Retired from the approved v5 card set (2026-11-10).">v4.1.0</td><td><a href="benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-5090/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-5090/card.svg" alt="glm53f-exl3-5090"></a></td></tr>
<tr><td>deepseek-ai/DeepSeek-V4-Flash-0731</td><td><a href="examples/configs/deepseek-v4-flash-mxfp4-min.config">v4-flash-reference-tp4</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v4.0.0-rc1; commit 1180724041e5aa1c5d3a460b7bd96c8d0915283e; Build recorded by the last published Release-smoke report. Retired from the approved v5 card set (2026-11-10).">v4.0.0</td><td><a href="benchmarks/deepseek_v4/2026-10-30-smoke-deepseek-v4-flash-0731-1rtx-4spark-v4-flash-reference-tp4/card.svg"><img width="360" src="benchmarks/deepseek_v4/2026-10-30-smoke-deepseek-v4-flash-0731-1rtx-4spark-v4-flash-reference-tp4/card.svg" alt="v4-flash-reference-tp4"></a></td></tr>
<tr><td>kindlingai/glm-5.3-exlr8-k2-k3-k4</td><td><a href="examples/configs/glm53-exlr8-max.config">glm53-exlr8-a8-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v4.0.0-rc2; commit 55dc4e24276e3e96afbd59d66adc99beb7fdc363; Build recorded by the last published Release-smoke report. Retired from the approved v5 card set (2026-11-10).">v4.0.0</td><td><a href="benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-a8-max/card.svg"><img width="360" src="benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-a8-max/card.svg" alt="glm53-exlr8-a8-max"></a></td></tr>
<tr><td>Qwen/Qwen3.8-27B</td><td><a href="examples/configs/qwen38-27b-bf16-min.config">qwen38-27b-bf16-min-nospec</a><br><sub>1× RTX</sub></td><td title="build v4.0.0-rc2; commit 55dc4e24276e3e96afbd59d66adc99beb7fdc363; Build recorded by the last published Release-smoke report. Retired from the approved v5 card set (2026-11-10).">v4.0.0</td><td><a href="benchmarks/qwen3_5/2026-10-30-smoke-qwen3-8-27b-1rtx-qwen38-27b-bf16-min-nospec/card.svg"><img width="360" src="benchmarks/qwen3_5/2026-10-30-smoke-qwen3-8-27b-1rtx-qwen38-27b-bf16-min-nospec/card.svg" alt="qwen38-27b-bf16-min-nospec"></a></td></tr>
<tr><td>Qwen/Qwen3.8-27B-FP8</td><td><a href="examples/configs/qwen38-27b-fp8-min.config">qwen38-27b-fp8-min-nospec</a><br><sub>1× RTX</sub></td><td title="build v4.0.0-rc2; commit 55dc4e24276e3e96afbd59d66adc99beb7fdc363; Build recorded by the last published Release-smoke report. Retired from the approved v5 card set (2026-11-10).">v4.0.0</td><td><a href="benchmarks/qwen3_5/2026-10-30-smoke-qwen3-8-27b-fp8-1rtx-qwen38-27b-fp8-min-nospec/card.svg"><img width="360" src="benchmarks/qwen3_5/2026-10-30-smoke-qwen3-8-27b-fp8-1rtx-qwen38-27b-fp8-min-nospec/card.svg" alt="qwen38-27b-fp8-min-nospec"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-EXL3-K4-v1</td><td><a href="examples/configs/glm53-exl3-min.config">glm53-exl3-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired 2026-11-13; replaced by wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC original view (#1906).">v5.0.0</td><td><a href="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/card.svg"><img width="360" src="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/card.svg" alt="glm53-exl3-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-EXL3-K4-v1</td><td><a href="examples/configs/glm53-exl3-max.config">glm53-exl3-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired 2026-11-13; replaced by wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC original view (#1906).">v5.0.0</td><td><a href="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max/card.svg"><img width="360" src="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max/card.svg" alt="glm53-exl3-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-EXL3-K4-Core-K6</td><td><a href="examples/configs/glm53-exl3-k6core-min.config">glm53-exl3-k6core-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired 2026-11-13; replaced by wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC original view (#1906).">v5.0.0</td><td><a href="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exl3-k4-core-k6-1rtx-4spark-glm53-exl3-k6core-min/card.svg"><img width="360" src="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exl3-k4-core-k6-1rtx-4spark-glm53-exl3-k6core-min/card.svg" alt="glm53-exl3-k6core-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-EXL3-K4-Core-K6</td><td><a href="examples/configs/glm53-exl3-k6core-max.config">glm53-exl3-k6core-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired 2026-11-13; replaced by wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC original view (#1906).">v5.0.0</td><td><a href="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exl3-k4-core-k6-2rtx-6spark-glm53-exl3-k6core-max/card.svg"><img width="360" src="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exl3-k4-core-k6-2rtx-6spark-glm53-exl3-k6core-max/card.svg" alt="glm53-exl3-k6core-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Step-5-Preview-EXL3-K4-Core-K6</td><td><a href="examples/configs/step5-exl3-k6core-min.config">step5-exl3-k6core-min</a><br><sub>1× RTX + 3× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired 2026-11-13; replaced by wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC original view (#1906).">v5.0.0</td><td><a href="benchmarks/step5/2026-11-10-smoke-step-5-preview-exl3-k4-core-k6-1rtx-3spark-step5-exl3-k6core-min/card.svg"><img width="360" src="benchmarks/step5/2026-11-10-smoke-step-5-preview-exl3-k4-core-k6-1rtx-3spark-step5-exl3-k6core-min/card.svg" alt="step5-exl3-k6core-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/Step-5-Preview-EXL3-K4-Core-K6</td><td><a href="examples/configs/step5-exl3-k6core-max.config">step5-exl3-k6core-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired 2026-11-13; replaced by wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC original view (#1906).">v5.0.0</td><td><a href="benchmarks/step5/2026-11-10-smoke-step-5-preview-exl3-k4-core-k6-2rtx-6spark-step5-exl3-k6core-max/card.svg"><img width="360" src="benchmarks/step5/2026-11-10-smoke-step-5-preview-exl3-k4-core-k6-2rtx-6spark-step5-exl3-k6core-max/card.svg" alt="step5-exl3-k6core-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-Core-K6</td><td><a href="examples/configs/muse-spark-exl3-min.config">muse-spark-exl3-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Release-candidate build recorded by the report. Last standalone Core-K6 Release smoke; only regular cards retire, not serving support.">v5.0.0</td><td><a href="benchmarks/muse_spark/2026-11-10-smoke-muse-spark-open-exl3-k4-core-k6-1rtx-4spark-muse-spark-exl3-min/card.svg"><img width="360" src="benchmarks/muse_spark/2026-11-10-smoke-muse-spark-open-exl3-k4-core-k6-1rtx-4spark-muse-spark-exl3-min/card.svg" alt="muse-spark-exl3-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-Core-K6</td><td><a href="examples/configs/muse-spark-exl3-max.config">muse-spark-exl3-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Release-candidate build recorded by the report. Last standalone Core-K6 Release smoke; only regular cards retire, not serving support.">v5.0.0</td><td><a href="benchmarks/muse_spark/2026-11-10-smoke-muse-spark-open-exl3-k4-core-k6-2rtx-6spark-muse-spark-exl3-max/card.svg"><img width="360" src="benchmarks/muse_spark/2026-11-10-smoke-muse-spark-open-exl3-k4-core-k6-2rtx-6spark-muse-spark-exl3-max/card.svg" alt="muse-spark-exl3-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-k6-min.config">glm53f-exl3-k6-5090</a><br><sub>simulated 5090 + 4× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; replaced by K4 MC original">v5.0.0</td><td><a href="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k4-core-k6-1rtx-4spark-glm53f-exl3-k6-5090/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k4-core-k6-1rtx-4spark-glm53f-exl3-k6-5090/card.svg" alt="glm53f-exl3-k6-5090"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-k6-min.config">glm53f-exl3-k6-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; replaced by K4 MC original">v5.0.0</td><td><a href="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k4-core-k6-1rtx-2spark-glm53f-exl3-k6-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k4-core-k6-1rtx-2spark-glm53f-exl3-k6-min/card.svg" alt="glm53f-exl3-k6-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-Core-K6</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-k6-max.config">glm53f-exl3-k6-max</a><br><sub>2× RTX</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; replaced by K4 MC original">v5.0.0</td><td><a href="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k4-core-k6-2rtx-glm53f-exl3-k6-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k4-core-k6-2rtx-glm53f-exl3-k6-max/card.svg" alt="glm53f-exl3-k6-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6</td><td><a href="examples/configs/kimi-k3-exl3-k6-min.config">kimi-k3-min</a><br><sub>1× RTX + 6× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired from the v6 card set (2026-11-18); Kimi K3.1 MC carries the family&#39;s 1x card. The archived result used a 110 GiB Spark cap; this recipe now uses measured budgets and an automatic pool.">v5.0.0</td><td><a href="benchmarks/kimi_k3/2026-11-10-smoke-kimi-k3-exl3-k2-core-k6-1rtx-6spark-kimi-k3-min/card.svg"><img width="360" src="benchmarks/kimi_k3/2026-11-10-smoke-kimi-k3-exl3-k2-core-k6-1rtx-6spark-kimi-k3-min/card.svg" alt="kimi-k3-min"></a></td></tr>
<tr><td>kindlingai/glm-5.3-exlr8-k2-k3-k4</td><td><a href="examples/configs/glm53-exlr8-max.config">glm53-exlr8-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired from the v6 card set (2026-11-18); MC original carries the 2x card.">v5.0.0</td><td><a href="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-max/card.svg"><img width="360" src="benchmarks/glm5/2026-11-10-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-max/card.svg" alt="glm53-exlr8-max"></a></td></tr>
<tr><td>kindlingai/glm-5.3-flash-exlr8-k2-k3-k4</td><td><a href="examples/configs/glm53-flash-exlr8-k4-min.config">glmf-exlr8-k4-min</a><br><sub>1× RTX + 1× Spark</sub></td><td title="build v5.0.0-rc2; commit 104d7e32e06e72548d2adce27255b85e41a99568; Retired from the v6 card set (2026-11-18); MC original carries the 1x card.">v5.0.0</td><td><a href="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exlr8-k2-k3-k4-1rtx-1spark-glmf-exlr8-k4-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exlr8-k2-k3-k4-1rtx-1spark-glmf-exlr8-k4-min/card.svg" alt="glmf-exlr8-k4-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8</td><td><a href="examples/configs/glm53-flash-exl3-min.config">glm53f-exl3-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired from the v6 card set (2026-11-18); replaced by GLM-5.3-Flash-EXL3-K3.25-MC original.">v5.0.0</td><td><a href="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-min/card.svg" alt="glm53f-exl3-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8</td><td><a href="examples/configs/glm53-flash-exl3-max.config">glm53f-exl3-max</a><br><sub>2× RTX</sub></td><td title="build v5.0.0-rc1; commit de882488ac83954ac5f589a61652506f730c7176; Retired from the v6 card set (2026-11-18); replaced by GLM-5.3-Flash-EXL3-K3.25-MC original.">v5.0.0</td><td><a href="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-2rtx-glm53f-exl3-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-2rtx-glm53f-exl3-max/card.svg" alt="glm53f-exl3-max"></a></td></tr>
<tr><td>deepseek-ai/DeepSeek-V4.1-Flash-1017</td><td><a href="examples/configs/deepseek-v41-mxfp4-min.config">v41-flash-min</a><br><sub>1× RTX + 3× Spark</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg"><img width="360" src="benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" alt="v41-flash-min"></a></td></tr>
<tr><td>deepseek-ai/DeepSeek-V4.1-Flash-1017</td><td><a href="examples/configs/deepseek-v41-mxfp4-max.config">v41-flash-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg"><img width="360" src="benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" alt="v41-flash-max"></a></td></tr>
<tr><td>deepseek-ai/DeepSeek-V4-Flash-0731</td><td><a href="examples/configs/deepseek-v4-flash-mxfp4-min.config">v4-flash-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/deepseek_v4/2026-11-19-smoke-deepseek-v4-flash-0731-1rtx-2spark-v4-flash-min/card.svg"><img width="360" src="benchmarks/deepseek_v4/2026-11-19-smoke-deepseek-v4-flash-0731-1rtx-2spark-v4-flash-min/card.svg" alt="v4-flash-min"></a></td></tr>
<tr><td>kindlingai/glm-5.3-exlr8-k2-k3-k4</td><td><a href="examples/configs/glm53-exlr8-min.config">glm53-exlr8-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/glm5/2026-11-19-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/card.svg"><img width="360" src="benchmarks/glm5/2026-11-19-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/card.svg" alt="glm53-exlr8-min"></a></td></tr>
<tr><td>kindlingai/glm-5.3-flash-exlr8-k2-k3-k4</td><td><a href="examples/configs/glm53-flash-exlr8-k4-max.config">glmf-exlr8-k4-max</a><br><sub>2× RTX</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/glm5_flash/2026-11-19-smoke-glm-5-3-flash-exlr8-k2-k3-k4-2rtx-glmf-exlr8-k4-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-11-19-smoke-glm-5-3-flash-exlr8-k2-k3-k4-2rtx-glmf-exlr8-k4-max/card.svg" alt="glmf-exlr8-k4-max"></a></td></tr>
<tr><td>thinkingmachines/Inkling-2-Small</td><td><a href="examples/configs/inkling2-nvfp4-min.config">inkling2-nvfp4-min</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/inkling2/2026-11-19-smoke-inkling-2-small-1rtx-4spark-inkling2-nvfp4-min/card.svg"><img width="360" src="benchmarks/inkling2/2026-11-19-smoke-inkling-2-small-1rtx-4spark-inkling2-nvfp4-min/card.svg" alt="inkling2-nvfp4-min"></a></td></tr>
<tr><td>thinkingmachines/Inkling-2-Small-MXFP8</td><td><a href="examples/configs/inkling2-mxfp8-max.config">inkling2-mxfp8-max</a><br><sub>2× RTX + 4× Spark</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/inkling2/2026-11-19-smoke-inkling-2-small-mxfp8-2rtx-4spark-inkling2-mxfp8-max/card.svg"><img width="360" src="benchmarks/inkling2/2026-11-19-smoke-inkling-2-small-mxfp8-2rtx-4spark-inkling2-mxfp8-max/card.svg" alt="inkling2-mxfp8-max"></a></td></tr>
<tr><td>Qwen/Qwen3.5-9B</td><td><a href="examples/configs/qwen35-9b-bf16-min.config">qwen35-9b-bf16-min</a><br><sub>1× RTX</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/qwen3_5/2026-11-19-smoke-qwen3-5-9b-1rtx-qwen35-9b-bf16-min/card.svg"><img width="360" src="benchmarks/qwen3_5/2026-11-19-smoke-qwen3-5-9b-1rtx-qwen35-9b-bf16-min/card.svg" alt="qwen35-9b-bf16-min"></a></td></tr>
<tr><td>Qwen/Qwen3.8-27B</td><td><a href="examples/configs/qwen38-27b-bf16-min.config">qwen38-27b-bf16-min</a><br><sub>1× RTX</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/qwen3_5/2026-11-19-smoke-qwen3-8-27b-1rtx-qwen38-27b-bf16-min/card.svg"><img width="360" src="benchmarks/qwen3_5/2026-11-19-smoke-qwen3-8-27b-1rtx-qwen38-27b-bf16-min/card.svg" alt="qwen38-27b-bf16-min"></a></td></tr>
<tr><td>Qwen/Qwen3.8-27B-FP8</td><td><a href="examples/configs/qwen38-27b-fp8-min.config">qwen38-27b-fp8-min</a><br><sub>1× RTX</sub></td><td title="build v6.0.0-rc1; commit b73a72f268905007412bc374aea36928668fb414; retired for v7 (TJ 2026-11-24)">v6.0.0</td><td><a href="benchmarks/qwen3_5/2026-11-19-smoke-qwen3-8-27b-fp8-1rtx-qwen38-27b-fp8-min/card.svg"><img width="360" src="benchmarks/qwen3_5/2026-11-19-smoke-qwen3-8-27b-fp8-1rtx-qwen38-27b-fp8-min/card.svg" alt="qwen38-27b-fp8-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6</td><td><a href="examples/configs/kimi-k3-exl3-k6-max.config">kimi-k3-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v8.0.0-rc1; commit 17842d85fc6b86bfdc3aee4570be9bc174d0be8b; Retired from the v9 card set (TJ 2026-12-13); Kimi K3.1 carries the family&#39;s cards. Serving support remains.">v8.0.0</td><td><a href="benchmarks/kimi_k3/2026-12-05-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/card.svg"><img width="360" src="benchmarks/kimi_k3/2026-12-05-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/card.svg" alt="kimi-k3-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-min.config">glmf-mc-k8-compact-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build 96e1f48e44f9; commit 96e1f48e44f9ab16d61f7c46716f42a677765a1d; Untagged v9 development build; date is the smoke report date. Retired from the v9 card set (TJ 2026-12-13); K4 MUL1 and K4 FITQ carry GLM 5.3 Flash&#39;s v9 cards. Serving support remains.">v9 dev 2026-12-12</td><td><a href="benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-1rtx-2spark-glmf-mc-k8-compact-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-1rtx-2spark-glmf-mc-k8-compact-min/card.svg" alt="glmf-mc-k8-compact-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-max.config">glmf-mc-k8-compact-max</a><br><sub>2× RTX</sub></td><td title="build 96e1f48e44f9; commit 96e1f48e44f9ab16d61f7c46716f42a677765a1d; Untagged v9 development build; date is the smoke report date. Retired from the v9 card set (TJ 2026-12-13); K4 MUL1 and K4 FITQ carry GLM 5.3 Flash&#39;s v9 cards. Serving support remains.">v9 dev 2026-12-12</td><td><a href="benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/card.svg" alt="glmf-mc-k8-compact-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC</td><td><a href="examples/configs/glm53-flash-exl3-k325-mc-min.config">glmf-k325-mc-k8-compact-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build 9b8aed08f6fd; commit 9b8aed08f6fdf3ec41c76de504a42a5ae75b776c; Untagged v9 development build; date is the smoke report date. Retired from the v9 card set (TJ 2026-12-13); K4 MUL1 and K4 FITQ carry GLM 5.3 Flash&#39;s v9 cards. Serving support remains.">v9 dev 2026-12-11</td><td><a href="benchmarks/glm5_flash/2026-12-11-smoke-glm-5-3-flash-exl3-k3-25-mc-1rtx-2spark-glm53f-k325-mc-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-11-smoke-glm-5-3-flash-exl3-k3-25-mc-1rtx-2spark-glm53f-k325-mc-min/card.svg" alt="glmf-k325-mc-k8-compact-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC</td><td><a href="examples/configs/glm53-flash-exl3-k325-mc-max.config">glmf-k325-mc-k8-compact-max</a><br><sub>2× RTX</sub></td><td title="build 9b8aed08f6fd; commit 9b8aed08f6fdf3ec41c76de504a42a5ae75b776c; Untagged v9 development build; date is the smoke report date. Retired from the v9 card set (TJ 2026-12-13); K4 MUL1 and K4 FITQ carry GLM 5.3 Flash&#39;s v9 cards. Serving support remains.">v9 dev 2026-12-11</td><td><a href="benchmarks/glm5_flash/2026-12-11-smoke-glm-5-3-flash-exl3-k3-25-mc-2rtx-glmf-k325-mc-k8-compact-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-11-smoke-glm-5-3-flash-exl3-k3-25-mc-2rtx-glmf-k325-mc-k8-compact-max/card.svg" alt="glmf-k325-mc-k8-compact-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/DeepSeek-V4.1-Flash-1017-StridedPLE</td><td><a href="examples/configs/v41-flash-strided-min.config">v41-flash-strided-min</a><br><sub>1× RTX + 3× Spark</sub></td><td title="build v8.0.0-rc1; commit 17842d85fc6b86bfdc3aee4570be9bc174d0be8b; Retired from the v9 card set (TJ 2026-12-15); official DeepSeek-V4.1-Flash-1214 carries the family&#39;s v9 cards. Serving support remains.">v8.0.0</td><td><a href="benchmarks/deepseek_v41/2026-12-05-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg"><img width="360" src="benchmarks/deepseek_v41/2026-12-05-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" alt="v41-flash-strided-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/DeepSeek-V4.1-Flash-1017-StridedPLE</td><td><a href="examples/configs/v41-flash-strided-max.config">v41-flash-strided-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v8.0.0-rc1; commit 17842d85fc6b86bfdc3aee4570be9bc174d0be8b; Retired from the v9 card set (TJ 2026-12-15); official DeepSeek-V4.1-Flash-1214 carries the family&#39;s v9 cards. Serving support remains.">v8.0.0</td><td><a href="benchmarks/deepseek_v41/2026-12-04-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg"><img width="360" src="benchmarks/deepseek_v41/2026-12-04-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" alt="v41-flash-strided-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-FITQ</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-fitq-min.config">glmf-mc-fitq-k8-compact-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build ea4934d9671e; commit ea4934d9671e8fb1b22f49f8bfc56db1735b8c37; Untagged v9 development build; date is the smoke report date. Retired from the v9 card set (TJ 2026-12-15); K4 MUL1 and K4 FITQp carry GLM 5.3 Flash&#39;s v9 cards. Checkpoint and configs retired 2026-12-19 (#1007): FITQ 1.0 codes.">v9 dev 2026-12-13</td><td><a href="benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-fitq-1rtx-2spark-glmf-mc-fitq-k8-compact-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-fitq-1rtx-2spark-glmf-mc-fitq-k8-compact-min/card.svg" alt="glmf-mc-fitq-k8-compact-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-FITQ</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-fitq-max.config">glmf-mc-fitq-k8-compact-max</a><br><sub>2× RTX</sub></td><td title="build ea4934d9671e; commit ea4934d9671e8fb1b22f49f8bfc56db1735b8c37; Untagged v9 development build; date is the smoke report date. Retired from the v9 card set (TJ 2026-12-15); K4 MUL1 and K4 FITQp carry GLM 5.3 Flash&#39;s v9 cards. Checkpoint and configs retired 2026-12-19 (#1007): FITQ 1.0 codes.">v9 dev 2026-12-13</td><td><a href="benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-fitq-2rtx-glmf-mc-fitq-k8-compact-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-fitq-2rtx-glmf-mc-fitq-k8-compact-max/card.svg" alt="glmf-mc-fitq-k8-compact-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-FITQp-K4-MC</td><td><a href="examples/configs/glm53-flash-fitqp-k4-mc-min.config">glm53-flash-fitqp-k4-mc-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired 2026-12-20 (#1033, #1030, Ask #327): 4096-wide input rotation; CuteAFD runs 128-wide FITQ input rotations only. Checkpoint configs deleted; report retained as history.">v9.0.0</td><td><a href="benchmarks/glm5_flash/2026-12-17-smoke-glm-5-3-flash-fitqp-k4-mc-1rtx-2spark-glm53-flash-fitqp-k4-mc-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-17-smoke-glm-5-3-flash-fitqp-k4-mc-1rtx-2spark-glm53-flash-fitqp-k4-mc-min/card.svg" alt="glm53-flash-fitqp-k4-mc-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-FITQp-K4-MC</td><td><a href="examples/configs/glm53-flash-fitqp-k4-mc-max.config">glm53-flash-fitqp-k4-mc-max</a><br><sub>2× RTX</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired 2026-12-20 (#1033, #1030, Ask #327): 4096-wide input rotation; CuteAFD runs 128-wide FITQ input rotations only. Checkpoint configs deleted; report retained as history.">v9.0.0</td><td><a href="benchmarks/glm5_flash/2026-12-17-smoke-glm-5-3-flash-fitqp-k4-mc-2rtx-glm53-flash-fitqp-k4-mc-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-17-smoke-glm-5-3-flash-fitqp-k4-mc-2rtx-glm53-flash-fitqp-k4-mc-max/card.svg" alt="glm53-flash-fitqp-k4-mc-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Qwen4-35B-A3B-FITQp-K4-MC</td><td><a href="examples/configs/qwen4-35b-a3b-fitqp-k4-mc-min.config">qwen4-35b-a3b-fitqp-k4-mc-min</a><br><sub>1× RTX</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired 2026-12-20 (#1033, #1030, Ask #327): 2048-wide input rotation; CuteAFD runs 128-wide FITQ input rotations only. Checkpoint configs deleted; report retained as history.">v9.0.0</td><td><a href="benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-1rtx-qwen4-35b-a3b-fitqp-k4-mc-min/card.svg"><img width="360" src="benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-1rtx-qwen4-35b-a3b-fitqp-k4-mc-min/card.svg" alt="qwen4-35b-a3b-fitqp-k4-mc-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/Qwen4-35B-A3B-FITQp-K4-MC</td><td><a href="examples/configs/qwen4-35b-a3b-fitqp-k4-mc-max.config">qwen4-35b-a3b-fitqp-k4-mc-max</a><br><sub>2× RTX</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired 2026-12-20 (#1033, #1030, Ask #327): 2048-wide input rotation; CuteAFD runs 128-wide FITQ input rotations only. Checkpoint configs deleted; report retained as history.">v9.0.0</td><td><a href="benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-2rtx-qwen4-35b-a3b-fitqp-k4-mc-max/card.svg"><img width="360" src="benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-2rtx-qwen4-35b-a3b-fitqp-k4-mc-max/card.svg" alt="qwen4-35b-a3b-fitqp-k4-mc-max"></a></td></tr>
<tr><td>kindlingai/Kimi-K3.1-Pro-exlr8-k1p5</td><td><a href="examples/configs/kimi-k31-exlr8-k1p5-max.config">kimi-k31-exlr8-k1p5-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired 2026-12-26 (#1351, TJ): the 1.5-bit EXLR8 checkpoints leave our storage; Kimi-K3.1-Pro-EXL3-K2-MC carries Kimi K3.1&#39;s cards. Starting configs deleted; report retained as history.">v9.0.0</td><td><a href="benchmarks/kimi_k3/2026-12-16-smoke-kimi-k3-1-pro-exlr8-k1p5-2rtx-6spark-kimi-k31-exlr8-k1p5-max/card.svg"><img width="360" src="benchmarks/kimi_k3/2026-12-16-smoke-kimi-k3-1-pro-exlr8-k1p5-2rtx-6spark-kimi-k31-exlr8-k1p5-max/card.svg" alt="kimi-k31-exlr8-k1p5-max"></a><br><sub>⚠ <b>FAILED</b> failed: Logit fidelity (top-1 88.34% under 90%; KL 0.1494 over 0.08; confident top-1 93.75% under 96%)</sub></td></tr>
<tr><td>wrldsuksgo2mars/Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16</td><td><a href="examples/configs/kimi-k31-mc-exlr8-k1p5-min.config">kimi-k31-mc-exlr8-k1p5-min</a><br><sub>1× RTX + 5× Spark</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired 2026-12-26 (#1351, TJ): the 1.5-bit EXLR8 checkpoints leave our storage; Kimi-K3.1-Pro-EXL3-K2-MC carries Kimi K3.1&#39;s cards. Starting configs deleted; report retained as history.">v9.0.0</td><td><a href="benchmarks/kimi_k3/2026-12-17-smoke-kimi-k3-1-pro-mc-exlr8-k1p5-pmul1x-f16-1rtx-5spark-kimi-k31-mc-exlr8-k1p5-min/card.svg"><img width="360" src="benchmarks/kimi_k3/2026-12-17-smoke-kimi-k3-1-pro-mc-exlr8-k1p5-pmul1x-f16-1rtx-5spark-kimi-k31-mc-exlr8-k1p5-min/card.svg" alt="kimi-k31-mc-exlr8-k1p5-min"></a><br><sub>⚠ <b>FAILED</b> failed: Logit fidelity (top-1 89.32% under 90%; KL 0.1500 over 0.08; confident top-1 94.69% under 96%)</sub></td></tr>
<tr><td>wrldsuksgo2mars/Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16</td><td><a href="examples/configs/kimi-k31-mc-exlr8-k1p5-max.config">kimi-k31-mc-exlr8-k1p5-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired 2026-12-26 (#1351, TJ): the 1.5-bit EXLR8 checkpoints leave our storage; Kimi-K3.1-Pro-EXL3-K2-MC carries Kimi K3.1&#39;s cards. Starting configs deleted; report retained as history.">v9.0.0</td><td><a href="benchmarks/kimi_k3/2026-12-17-smoke-kimi-k3-1-pro-mc-exlr8-k1p5-pmul1x-f16-2rtx-6spark-kimi-k31-mc-exlr8-k1p5-max/card.svg"><img width="360" src="benchmarks/kimi_k3/2026-12-17-smoke-kimi-k3-1-pro-mc-exlr8-k1p5-pmul1x-f16-2rtx-6spark-kimi-k31-mc-exlr8-k1p5-max/card.svg" alt="kimi-k31-mc-exlr8-k1p5-max"></a><br><sub>⚠ <b>FAILED</b> failed: Logit fidelity (top-1 89.32% under 90%; KL 0.1483 over 0.08; confident top-1 94.39% under 96%)</sub></td></tr>
<tr><td>wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC</td><td><a href="examples/configs/hy4-flash-exl3-k4-mc-min.config">hy4-flash-exl3-k4-mc-min</a><br><sub>1× RTX</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired 2026-12-26 (#1347). See Hy4.1-flash for new deployments.">v9.0.0</td><td><a href="benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg"><img width="360" src="benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" alt="hy4-flash-exl3-k4-mc-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC</td><td><a href="examples/configs/hy4-flash-exl3-k4-mc-k6-max.config">hy4-flash-exl3-k4-mc-k6-max</a><br><sub>2× RTX</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired 2026-12-26 (#1347). See Hy4.1-flash for new deployments.">v9.0.0</td><td><a href="benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg"><img width="360" src="benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" alt="hy4-flash-exl3-k4-mc-k6-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC</td><td><a href="examples/configs/hy4-flash-exl3-k4-mc-1rtx-1spark.config">hy4-flash-exl3-k4-mc-1rtx-1spark</a><br><sub>1× RTX + 1× Spark</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired 2026-12-26 (#1347). See Hy4.1-flash for new deployments.">v9.0.0</td><td><a href="benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-1rtx-1spark-hy4-flash-1rtx-1spark/card.svg"><img width="360" src="benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-1rtx-1spark-hy4-flash-1rtx-1spark/card.svg" alt="hy4-flash-exl3-k4-mc-1rtx-1spark"></a></td></tr>
<tr><td>wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC</td><td><a href="examples/configs/hy4-flash-exl3-k4-mc-1rtx-4spark.config">hy4-flash-exl3-k4-mc-1rtx-4spark</a><br><sub>1× RTX + 4× Spark</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired 2026-12-26 (#1347). See Hy4.1-flash for new deployments.">v9.0.0</td><td><a href="benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-4spark-hy4-flash-1rtx-4spark/card.svg"><img width="360" src="benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-4spark-hy4-flash-1rtx-4spark/card.svg" alt="hy4-flash-exl3-k4-mc-1rtx-4spark"></a></td></tr>
<tr><td>wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC</td><td><a href="examples/configs/hy4-flash-exl3-k4-mc-k8-max.config">hy4-flash-exl3-k4-mc-k8-max</a><br><sub>2× RTX</sub></td><td title="build 1e0ab32da801; commit 1e0ab32da8014fceeb3ba1100a98f6c5234232e7; Retired 2026-12-26 (#1347). See Hy4.1-flash for new deployments.">v8 dev 2026-12-04</td><td><a href="benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg"><img width="360" src="benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" alt="hy4-flash-exl3-k4-mc-k8-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC</td><td><a href="examples/configs/hy4-flash-exl3-k4-mc-max.config">hy4-flash-exl3-k4-mc-max</a><br><sub>2× RTX</sub></td><td title="build v7.0.0-rc2; commit 10d3ece3143bd76c2ba40f2e2742972d0e1e04e8; Retired 2026-12-26 (#1347). See Hy4.1-flash for new deployments.">v7.0.0</td><td><a href="benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-mc-original-max/card.svg"><img width="360" src="benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-mc-original-max/card.svg" alt="hy4-flash-exl3-k4-mc-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC</td><td><a href="examples/configs/hy4-flash-exl3-k4-mc-fp8-max.config">hy4-flash-exl3-k4-mc-fp8-max</a><br><sub>2× RTX</sub></td><td title="build v7.0.0-rc3; commit cecf00ebf0ac650240bf3f20211171f512849cb9; Retired 2026-12-26 (#1347). See Hy4.1-flash for new deployments.">v7.0.0</td><td><a href="benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-mc-fp8-compact-max/card.svg"><img width="360" src="benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-mc-fp8-compact-max/card.svg" alt="hy4-flash-exl3-k4-mc-fp8-max"></a></td></tr>
<tr><td>wrldsuksgo2mars/Mistral-Large-4-EXL3-K4</td><td><a href="examples/configs/mistral-large4-exl3-k4-min.config">ml4-exl3-min</a><br><sub>1× RTX + 5× Spark</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired 2026-12-26 (#1370): Mistral Large 4 checkpoints leave local storage (#1343). Engine support remains; starting configs deleted and v9 cards retained as history.">v9.0.0</td><td><a href="benchmarks/mistral_large4/2026-12-16-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/card.svg"><img width="360" src="benchmarks/mistral_large4/2026-12-16-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/card.svg" alt="ml4-exl3-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/Mistral-Large-4-EXL3-K4</td><td><a href="examples/configs/mistral-large4-exl3-k4-max.config">ml4-exl3-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired 2026-12-26 (#1370): Mistral Large 4 checkpoints leave local storage (#1343). Engine support remains; starting configs deleted and v9 cards retained as history.">v9.0.0</td><td><a href="benchmarks/mistral_large4/2026-12-16-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/card.svg"><img width="360" src="benchmarks/mistral_large4/2026-12-16-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/card.svg" alt="ml4-exl3-max"></a></td></tr>
<tr><td>Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw</td><td><a href="examples/configs/v41-flash-1214-exl3-min.config">v41-flash-1214-exl3-min</a><br><sub>1× RTX (31.799999999813735 GiB budget) + 2× Spark</sub></td><td title="build v9.0.0-rc2; commit 4244b62a170191457ad0b1a445f890de8662faa2; Retired from the v10 card set (#1625, TJ): Mia 2.9bpw 2-Spark min card retires (Mia 2x RTX PRO 6000 max card stays alongside FITQ 2.0 2.60bpw/3.25bpw). Starting config deleted; v9 card retained as history.">v9.0.0</td><td><a href="benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-exl3-v3-2-9bpw-1rtx-2spark-v41-flash-1214-exl3-min/card.svg"><img width="360" src="benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-exl3-v3-2-9bpw-1rtx-2spark-v41-flash-1214-exl3-min/card.svg" alt="v41-flash-1214-exl3-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-mul1-k6-min.config">glmf-mc-mul1-k6-min</a><br><sub>1× RTX + 2× Spark</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired from the v10 card set (#1625, TJ): replaced by wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto. Serving support remains.">v9.0.0</td><td><a href="benchmarks/glm5_flash/2026-12-16-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-k6-min/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-16-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-k6-min/card.svg" alt="glmf-mc-mul1-k6-min"></a></td></tr>
<tr><td>wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1</td><td><a href="examples/configs/glm53-flash-exl3-k4-mc-mul1-k6-max.config">glmf-mc-mul1-k6-max</a><br><sub>2× RTX</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired from the v10 card set (#1625, TJ): replaced by wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto. Serving support remains.">v9.0.0</td><td><a href="benchmarks/glm5_flash/2026-12-16-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-k6-max/card.svg"><img width="360" src="benchmarks/glm5_flash/2026-12-16-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-k6-max/card.svg" alt="glmf-mc-mul1-k6-max"></a></td></tr>
<tr><td>Amazon-FMR/Ergo</td><td><a href="examples/configs/ergo-mxfp4-min.config">ergo-mxfp4-min</a><br><sub>1× RTX + 6× Spark</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired from the v10 card set (#1625, TJ): wrldsuksgo2mars/Ergo-EXL3-K4-MC carries Ergo&#39;s v10 cards. Serving support remains.">v9.0.0</td><td><a href="benchmarks/ergo/2026-12-16-smoke-ergo-1rtx-6spark-ergo-mxfp4-min/card.svg"><img width="360" src="benchmarks/ergo/2026-12-16-smoke-ergo-1rtx-6spark-ergo-mxfp4-min/card.svg" alt="ergo-mxfp4-min"></a><br><sub>⚠ <b>FAILED</b> failed: Logit fidelity (KL 0.0929 over 0.05; confident top-1 95.27% under 96%)</sub></td></tr>
<tr><td>Amazon-FMR/Ergo</td><td><a href="examples/configs/ergo-mxfp4-max.config">ergo-mxfp4-max</a><br><sub>2× RTX + 6× Spark</sub></td><td title="build v9.0.0-rc1; commit 3e7e1b9ec158a97fde1c08b2df60bc522811b1f1; Retired from the v10 card set (#1625, TJ): wrldsuksgo2mars/Ergo-EXL3-K4-MC carries Ergo&#39;s v10 cards. Serving support remains.">v9.0.0</td><td><a href="benchmarks/ergo/2026-12-16-smoke-ergo-2rtx-6spark-ergo-mxfp4-max/card.svg"><img width="360" src="benchmarks/ergo/2026-12-16-smoke-ergo-2rtx-6spark-ergo-mxfp4-max/card.svg" alt="ergo-mxfp4-max"></a><br><sub>⚠ <b>FAILED</b> failed: Logit fidelity (KL 0.0866 over 0.05; confident top-1 95.64% under 96%)</sub></td></tr>
</table>

<!-- results:end -->

### Known limits

- **Calibrated NVFP4 quants** (GLM 5.3, GLM 5.3 Flash, Qwen 3.8) report
  fidelity as informational: W4A4 is the checkpoint's own calibrated numerics.
- **Qwen 1× RTX** default cells are text-only. A fixed 262,144-token pool turns
  vision on for EXL3. [Details](docs/models/qwen4.md#known-limits)
- **GLM Flash tr3** vision needs `CHAT_TEMPLATE_FROM=zai-org/GLM-5.3-Flash`;
  without it `VISION=auto` serves text only and says so.
- **GLM 5.3 EXLR8** (work/p0 only, not in a release): with multi-lane prefill,
  prompts beyond about 8K tokens can hang at the coordinator's peer wait
  ([#408](https://github.com/tpurtell/cuteafd/issues/408)). Use
  `CUTEAFD_GLM_PREFILL_LANES=1` in the launch environment for long prompts
  until the fix lands.

### Methodology

Cards measure text C1, warmed C8 aggregate code throughput, cold exactly-8,192-token prefill,
quick fidelity against the family golden reference and exact prefix-cache
restore. They are single launches: compare releases only with matched-prompt
runs. Retired simulated 5090 cards capped memory only; SM count, L2, clocks and
power were not emulated, so their speed is indicative and likely optimistic.
[How releases are measured](docs/release-testing.md) ·
[all reports](benchmarks/README.md)

Family pages hold supported checkpoints, engineering notes and known limits:
[DeepSeek V4.1 Flash](docs/models/deepseek_v41.md),
[DeepSeek V4 Flash/Pro](docs/models/deepseek_v4.md),
[GLM 5.3](docs/models/glm5.md), [GLM 5.3 Flash](docs/models/glm5_flash.md),
[GLM-5.4](docs/models/glm54.md),
[Ling-3.3-flash](docs/models/ling33.md) (FITQ 2.0 2 and 4 bits per weight, qualified for v10; v9.0.0 release images predate it),
[MiMo V2 Flash / V2.6 Pro](docs/models/mimo_v2.md),
[Qwen 3.8 Flash Next](docs/models/qwen4.md),
[Qwen4-35B-A3B](docs/models/qwen4_moe.md), [dense Qwen](docs/models/qwen3_5.md),
[Kimi K3 and K3.1](docs/models/kimi_k3.md), [Amazon Ergo](docs/models/ergo.md),
[LFM3](docs/models/lfm3.md), [Mistral Large 4](docs/models/mistral_large4.md),
[Step-5](docs/models/step5.md), [Muse Spark](docs/models/muse_spark.md),
[Muse-Glimmer](docs/models/muse_glimmer.md),
[MiniMax M3](docs/models/minimax_m3.md), [Inkling 2](docs/models/inkling2.md),
[Inkling 2 Mini](docs/models/inkling2_mini.md), [Hy4](docs/models/hy4.md),
[Hy4.1-flash](docs/models/hy4_flash.md#hy41-flash), [ERNIE 5.5 Flash](docs/models/ernie55_flash.md). Every launch key and CLI option,
with defaults and per-family support: [Options](docs/options.md).

## Storage

The checkpoints behind these numbers were served from
[SparkNest](https://github.com/tpurtell/sparknest), a distributed model store
across the cluster: hosts with a sealed local copy of a shard read it at NVMe
speed, others stream it over RoCE at about 5 GB/s. It is a separate project and
not required; any standard Hugging Face cache layout works.

## Host and fabric tuning

Optional; the same run commands work tuned or not, tuning just makes it faster.
Run as root on each host (`--role coordinator` on the RTX host, `--role
spark` on each Spark); every step has `--dry-run`.

| Step | Command | What it does |
|---|---|---|
| Host | `scripts/host/tune.sh install` | Performance governor, shallow CPU idle only (coordinator), swap off, no proactive compaction. Applies now and at every boot; `uninstall` removes the boot unit. |
| Tools | `scripts/host/tune.sh fabric-lossless tools` | Adds NVIDIA's signed DOCA apt repo, pinned so only `mlnx-tools` (`mlnx_qos`) installs from it. |
| NICs | `scripts/host/tune.sh fabric-lossless apply` | ConnectX: DSCP trust, DSCP 26 (RoCE) → priority 3 with PFC and its own buffer, CNP DSCP 48 → priority 6, global pause off. Saves the original state first. |
| Switch | `/import` [`mikrotik-crs8xx-roce-lossless.rsc`](scripts/fabric/mikrotik-crs8xx-roce-lossless.rsc) | MikroTik CRS8xx: lossless RoCE class 3, strict CNP class 6, DSCP trust on the fabric ports; everything else stays lossy. Edit the port list for your cabling. |

`fabric-lossless check` shows the NIC state, and `rollback` (plus
[`mikrotik-crs8xx-roce-rollback.rsc`](scripts/fabric/mikrotik-crs8xx-roce-rollback.rsc))
restores the saved originals. Details: [Host tuning](docs/host-tuning.md).

## Quick start

1. `cuteafd plan MODEL` (any Hugging Face model id or local snapshot
   directory) reports what the checkpoint needs — tensors, formats, shapes,
   and which kernels are missing — before you touch a GPU. Add `--layout
   --rtx 1|2 --pool-tokens 0` for per-device weights, cache admission,
   workspaces and Spark ranks. `--gpu-memory-cap 31.8GiB` sets the total
   per-GPU ceiling for plan, serve and golden (default: the full device); the
   reserve and KV target/min/max keys are in [docs/options.md](docs/options.md).
   `--coordinator-weight-budget-gib` caps only resident weights. It defaults
   to the coordinator capacity, including any `--gpu-memory-cap` limit.
   V4 Flash/Pro workspace formulas use the
   matching image manifest (`--workspace-manifest PROGRAMS.json`). The
   image also supplies EXL3 allocation manifests; when exporting metadata,
   keep their `exl3/` tree alongside `PROGRAMS.json`.
   V4 Flash native TP2, V4.1 native TP4 and Qwen local EXL3 K4.25 layouts are
   calibrated on one RTX PRO 6000 after 8K prefill and C4; unmeasured layouts
   stay estimates. Offline auto can differ slightly from runtime admission,
   which samples concrete CUDA owners before allocating the pool.
2. Pick or adapt a config under [`examples/configs/`](examples/configs/) or
   edit `cuteafd.config` for your own topology (coordinator GPUs, Spark
   ranks, TP/EP layout). Every launch key, its default and which families
   accept it: [Options](docs/options.md). `POOL_TOKENS=auto` selects planner
   admission for V4, V4.1 and Qwen; the engine spelling is `--pool-tokens 0`.
   V4.1 keeps its existing pool policy when this option is omitted.
3. `./run.sh` launches the release images named in the config,
   `ghcr.io/tpurtell/cuteafd-coordinator` on the RTX host and
   `ghcr.io/tpurtell/cuteafd-spark-expert` on each Spark; `docker pull`
   them on those hosts first (`./run.sh` does not pull). `./wip.sh --slot S --role both`
   plus `./run.sh --wip S --restart` is the faster loop while iterating.

V4.1's vocabulary head defaults to `V41_FP8_HEAD=packed`, an exact 12-bit copy
of the BF16 target weights; dSpark reads its approximate coarse plane. `all`,
`draft` and `off` are in [Options](docs/options.md). A checkpoint with an EXL3
head runs it as stored.

## Working on it

[`AGENTS.md`](AGENTS.md) is the standing guide for agents and collaborators
working on CuteAFD. The roadmap up to v7.0.0 is in [`PLAN.md`](https://github.com/tpurtell/cuteafd/blob/v7.0.0/PLAN.md).
[WIP hardware cards](docs/wip-cards.md) runs candidate builds through the
release card matrix. [Usage history and console access](docs/usage-and-console-access.md)
covers request accounting, the `/usage` dashboard and the console unlock secret.
**The full request log is on by default: prompts, model outputs and media are
stored in plain text on the serving host for 24 hours** (turn it off on
`/usage` settings or with `USAGE=off`).

## Building from source

Initialize the pinned submodules with `git submodule update --init --recursive`.
The shared toolchain image is published as `ghcr.io/tpurtell/cuteafd-dev` for
amd64 and arm64: choose an immutable `tc-<hash>` tag (or digest) for repeatable
builds; `latest` follows dev toolchain updates. Set `COORDINATOR_DOCKER_DEV` and
`SPARK_EXPERT_DOCKER_DEV` in your config to that reference. WIP and release builds
pull registry references when absent; local image names remain the default.

The image contains no SparkInfer: consumers verify the checkout's tree lock
and import its mounted submodule. A kernel pin change does not require rebuilding
the toolchain. Rebuild with `scripts/build/build-dev-images.sh --dry-run` first,
then without `--dry-run`; `--publish --spark-hosts rhea` publishes only the dev
package and preserves existing local campaign tags. Serialize actual builds
with the exclusive `peerswarm resource` build lock and the Spark build host's lock.

Compiler caches are off by default. `CUTEAFD_KACHE=1` uses the image's kache for
C/C++ and Rust; `CUTEAFD_KACHE_SPARK=1` enables it on Spark builds.
`CUTEAFD_SCCACHE_CUDA=1` independently selects sccache for CUDA. Cache directories
are host NVMe bind mounts under `peerswarm.state/caches/{kache,sccache}/<arch>`, not
image layers. `CUTEAFD_KACHE_MAX_SIZE` (e.g. `150GiB`) caps the kache store; by
default it is a quarter of the cache filesystem's free space, clamped to
30–200 GiB, computed on the Docker host. Read-only source/JIT smoke: run
`scripts/build/smoke-b12x-readonly.py --source /source --jit` inside a matching
architecture's dev container with `/source:ro`, writable `HOME` and cache roots,
and NVIDIA driver libraries (no GPU device is needed).
