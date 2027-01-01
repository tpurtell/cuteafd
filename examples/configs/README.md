# CUTEAFD example configurations

These files are **opt-in, standalone `--config` files**. They overlay the
launcher defaults in `scripts/lib/release-common.sh` (DeepSeek V4.1) and
`scripts/launch/run-family.sh` (every other family); every key they do not
name keeps its default. A key the launched family never reads is a hard error
(`unused configuration key`, exit 2). Every key, its default, allowed values
and the families that accept it are in [Options](../../docs/options.md).
The files are never selected automatically and they do not change
`cuteafd.config`, the release images or the default serving selection.

Select one explicitly:

```bash
./run.sh --config examples/configs/glm53-exl3-k4-mc-min.config --dry-run
```

## Starting configs per family

One file per v2.0.0 release card: `<model>-<quant>-<min|max>.config`, on the
natural minimum (1 RTX + the fewest Sparks it fits) and the maximum
(2 RTX + 4 or 6 Sparks). Each names the checkpoint revision, speculator,
drafter, KV pool, media and expert placement the card ran with, so starting
from one reproduces the published card, except that V4.1 MXFP4 max now uses
six Sparks and keeps its four-Spark release layout as a reference.
Replace the `REPLACE-ME-spark-N` hosts
and the `192.0.2.N` (RFC 5737 documentation) RoCE addresses with your own,
download the checkpoint and its drafter, then `--dry-run` and `--restart`.
Cards and quality findings are in the main README and each family doc.

| Model · quant | Min | Max | Speculator | `POOL_TOKENS` |
| --- | --- | --- | --- | --- |
| [DeepSeek V4.1 Flash 1214 · MXFP4](../../docs/models/deepseek_v41.md) (official, `ENGRAM_PLACEMENT=auto`: `local` / `mmap classic` on min, `spark` on max) | [1 RTX + 3 Spark](v41-flash-1214-min.config) | [2 RTX + 6 Spark](v41-flash-1214-max.config) | `dspark` | `auto` (exception, below) |
| DeepSeek V4.1 Flash 1214 · EXL3 (Mia-AiLab; also needs the official 1214 checkpoint for the Engram tables; 2.9 bpw 1x RTX min retired for v10) | retired (v10, `#1625`) | [2 RTX, 0 Spark](v41-flash-1214-exl3-max.config) | `dspark` | `auto` |
| [DeepSeek V4 Flash · MXFP4](../../docs/models/deepseek_v4.md) | [1 RTX + 2 Spark](deepseek-v4-flash-mxfp4-min.config) | [2 RTX + 4 Spark](deepseek-v4-flash-mxfp4-max.config) | `dspark` | `auto` |
| [DeepSeek V4 Pro · EXL3 K2](../../docs/models/deepseek_v4.md) | [1 RTX + 4 Spark](deepseek-v4-pro-exl3-min.config) | [2 RTX + 6 Spark](deepseek-v4-pro-exl3-max.config) | `dspark` | `auto` |
| [GLM 5.3 Flash · FP8](../../docs/models/glm5_flash.md) | [1 RTX + 4 Spark](glm53-flash-fp8-min.config) | [2 RTX + 4 Spark](glm53-flash-fp8-max.config) | `dflash2` `incoai/GLM-5.3-Flash-DFlash2` | `auto` |
| [GLM 5.3 Flash · EXL3 K4 MC MUL1, original core](../../docs/models/glm5_flash.md) | [1 RTX + 2 Spark](glm53-flash-exl3-k4-mc-mul1-min.config) | [2 RTX, 0 Spark](glm53-flash-exl3-k4-mc-mul1-max.config) | `dflash2` `incoai/GLM-5.3-Flash-DFlash2` | `auto` |
| [MiMo V2.6 Flash MOPD · MXFP4](../../docs/models/mimo_v2.md) | [1 RTX + 2 Spark](mimo-v26-flash-mxfp4-min.config) | [2 RTX + 4 Spark](mimo-v26-flash-mxfp4-max.config) | `dflash2` (bundled `dflash/`) | `auto` |
| [MiMo V2.6 Pro MOPD · MXFP4](../../docs/models/mimo_v2.md) | [1 RTX + 6 Spark](mimo-v26-pro-mxfp4-min.config) | [2 RTX + 6 Spark](mimo-v26-pro-mxfp4-max.config) | `dflash2` (bundled `dflash/`) | `auto` |
| [Qwen 3.8 Flash Next · EXL3 K4.25 (`K4.25-v1`)](../../docs/models/qwen4.md) | [1 RTX, local experts](qwen38-exl3-min.config) | n/a (fits one RTX) | `mtp`, depth 3 | `auto` |
| [Qwen 3.8 Flash Next · NVFP4](../../docs/models/qwen4.md) | [1 RTX, local experts](qwen38-nvfp4-min.config) | n/a (fits one RTX) | `mtp`, depth 3 | `auto` |

⚠ The NVFP4 V4.1 cards fail the calibrated confident-top-1 fidelity check;
prefer the official MXFP4 release.

The speculator and pool keys repeat the launcher's bare defaults for the
family: dropping them gives the same launch, and
`scripts/tests/test_example_configs.py` keeps the two in step. The one named
exception is V4.1's `POOL_TOKENS=auto`: its cards ran with it, while V4.1's
release loader leaves the key empty when absent (the launch then resolves
auto). V4.1 launches through `run-family.sh` like every family (#82); roadmap
step S5 unifies this default with the other families'.

## Newly published checkpoints

These pinned recipes run on the release images.
Layouts, speculators and image keys match their earlier Core-K6 examples; this
is not a claim that the restored original core has the same memory or speed.
`CORE_VIEW=original` is explicit in each config. GLM Flash, GLM 5.3 and Step-5
MCs also offer `k8-compact` and `k6-compact`,
but not whole-core `fp8-compact`. The standalone GLM K4-v1, GLM/Step/Muse
Core-K6 and GLM Flash K3.25-Core-FP8 recipes were deleted with their
checkpoints (#637); `CORE_VIEW=k6-compact` on these MC files gives the K6 core.

| Model | Config | Layout |
| --- | --- | --- |
| [GLM 5.3 Flash, EXL3 K3.25 MC](../../docs/models/glm5_flash.md) | [min](glm53-flash-exl3-k325-mc-min.config) · [max](glm53-flash-exl3-k325-mc-max.config) | 1 RTX + 2 Spark / 2 RTX, no Sparks; DFlash2; replaces the plain K3.25-Core-FP8 card in v6 |
| [GLM 5.3, EXL3 K4 MC](../../docs/models/glm5.md) | [min](glm53-exl3-k4-mc-min.config) · [max](glm53-exl3-k4-mc-max.config) | 1 RTX + 4 Spark / 2 RTX + 6 Spark; DFlash2 |
| [Step-5-Preview, EXL3 K4 MC](../../docs/models/step5.md) | [min](step5-exl3-k4-mc-min.config) · [max](step5-exl3-k4-mc-max.config) | 1 RTX + 3 Spark / 2 RTX + 6 Spark; native MTP3 |

## Families under qualification

NemoChonk Nano, NemoChonk Flash, Ling-3.3-flash (`#1403`) and GLM-5.4 (`#1730`) serve without `--wip` on v10 builds
(`v9.0.0` release images predate them). Step-5-Preview FP8 requires a `./wip.sh` slot built with its
expert packages (`--wip SLOT`). The release images serve the remaining recipes.
Each recipe lists its speculator and placement choices.

| Model · quant | Config | Layout |
| --- | --- | --- |
| [NemoChonk Nano · MXFP4](../../docs/models/nemochonk.md) | [min](nemochonk-nano-mxfp4-min.config) / [max (1 RTX C64)](nemochonk-nano-mxfp4-max.config) / [2 RTX](nemochonk-nano-mxfp4-2rtx.config) | 1 RTX (C16 / C64) or 2 RTX, 0 Sparks |
| [NemoChonk Nano · FITQ 2.0 (2.80 bpw)](../../docs/models/nemochonk.md) | [min](nemochonk-nano-fitq2-2.8bpw-min.config) / [max](nemochonk-nano-fitq2-2.8bpw-max.config) | 1 / 2 RTX, 0 Sparks, local experts, bundled MTP3 and `fq6` Pixtral vision (`VISION=auto`), v10 card pending (`#1740`) |
| [NemoChonk Flash · MXFP4](../../docs/models/nemochonk.md) | [min](nemochonk-flash-mxfp4-min.config) / [max](nemochonk-flash-mxfp4-max.config) | 1 / 2 RTX, both with 2 Sparks, C16 / C64 qualification |
| [GLM 5.3 Flash · FITQ 2.0, 4bpw-auto](../../docs/models/glm5_flash.md) | [min](glm53-flash-fitq2-4bpw-auto-min.config) / [max](glm53-flash-fitq2-4bpw-auto-max.config) | 1 RTX + 1 Spark / 2 RTX, 0 Sparks; replaces EXL3-K4-MC-MUL1 in v10 release cards (`#1625`) |
| Qwen4-35B-A3B · official per-expert FP8 (#267) | [min](qwen4-35b-a3b-fp8-min.config) · [max](qwen4-35b-a3b-fp8-max.config) · [1 RTX + 1 Spark](qwen4-35b-a3b-fp8-1rtx-1spark.config) · [1 RTX + 6 Sparks](qwen4-35b-a3b-fp8-1rtx-6spark.config) | v9 qualification on the release images (a WIP slot needs `CUTEAFD_WIP_QWEN4_MOE_AOT=ON`); 1 RTX local (min), 2 RTX whole-layer local (max), 1 RTX + 1 Spark 0-onboard (`RTX_EXPERT_LAYERS=0`, retired one-time v9 RTX-vs-Spark expert comparison; serving support remains), and 1 RTX + 6 Sparks 0-onboard wide TP6 (`RTX_EXPERT_LAYERS=0`); BF16 core, native W8A8 FP8 experts, FP8 GQA KV, automatic pool, media off, min and max default to the external DFlash2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2`. Both Spark examples default to native MTP depth 3 (qualified for 1–6 Sparks with the same settings, #557). Set `SPECULATOR=mtp` to use native MTP locally. The 1-RTX decode-graph working set calibrated at 134/138 MiB (#324; 2-RTX and Spark censuses pending), while the draft configs retain `DECODE_GRAPHS=off` pending live serving qualification and placement-input re-attestation |
| [Qwen4-35B-A3B · FITQ 2.0 K3-cal-v5](../../docs/models/qwen4_moe.md) | [min](qwen4-35b-a3b-fitq2-k3-cal-v5-min.config) / [max](qwen4-35b-a3b-fitq2-k3-cal-v5-max.config) | 1 / 2 RTX, local experts |
| [LiquidAI LFM3-1.7B · native ModelOpt NVFP4](../../docs/models/lfm3.md) (#201/#202) | [min (1 RTX TP1)](lfm3-1.7b-nvfp4-min.config) · [max (2 RTX TP2)](lfm3-1.7b-nvfp4-max.config) | Serving from release builds, v9 1× RTX TP1 card pending (`2× RTX` n/a in the release matrix): 1 RTX (TP1) or 2 RTX (TP2 heads), 0 Sparks; short conv + gated sliding/full GQA + ModelOpt W4A4 FFN, automatic pool, media off; min drafts with `LiquidAI/LFM3-1.7B-DFlash2` by default, max serves without a drafter ([why](../../docs/models/lfm3.md#speculation)); BF16-teacher fidelity is Info (calibrated W4A4), and `GQA_KV_CACHE=i4` is below the 0.93 top-1 tier |
| Amazon Ergo · native MXFP4 | [min](ergo-mxfp4-min.config) · [max](ergo-mxfp4-max.config) | Serving from release builds ([what has been measured](../../docs/models/ergo.md#what-has-been-measured)): 1 RTX + 6 Sparks (min) and 2 RTX + 6 Sparks (max); native MXFP4 experts, automatic pool/embedding/onboarding, `i8` full/SWA KV default (`fp8`/`bf16` selectable), media off, `Amazon-FMR/Ergo-dspark` drafter on |
| Amazon Ergo · EXL3 K4 MUL1 MC | [min](ergo-exl3-k4-mc-min.config) · [max](ergo-exl3-k4-mc-max.config) | Serving from release builds ([what has been measured](../../docs/models/ergo.md#what-has-been-measured)): K6 compact core on 1 RTX + 6 Sparks (min) and 2 RTX + 6 Sparks (max); EXL3 K4 MUL1 experts, automatic pool/embedding/onboarding, `i8` full/SWA KV default (`fp8`/`bf16` selectable), media off, `Amazon-FMR/Ergo-dspark` drafter on |
| [Hy4 · EXL3 K4 MUL1 MC](../../docs/models/hy4.md) (#2550) | [min](hy4-exl3-k4-mc-min.config) · [k6 max](hy4-exl3-k4-mc-k6-max.config) · [k8 max](hy4-exl3-k4-mc-k8-max.config) · [max](hy4-exl3-k4-mc-max.config) · [fp8 max](hy4-exl3-k4-mc-fp8-max.config) | v9 cards: K6 compact on 1 RTX + 4 Sparks (min) and 2 RTX + 6 Sparks (k6 max; v7/v8 cards used k8 max); the original/K6/FP8 comparison on 2 RTX + 6 Sparks is retired. MUL1 direct MoE, automatic pool, bundled DFly2 (`SPECULATOR=auto`) and 40-layer ViT (`VISION=auto`) |
| [Ling-3.3-flash · FITQ 2.0, 2 bpw](../../docs/models/ling33.md#start-it) | [min](ling33-fitq2-2bpw-min.config) / [max](ling33-fitq2-2bpw-max.config) | 2 RTX alone (`min`) / 2 RTX + 2 Sparks (`max`). `min` qualified on the pinned `#1403` package ([results](../../docs/models/ling33.md#v10-hardware-qualification-2026-12-31-1403): official `standard-v2` fidelity PASS, `dSpark` lossless 10/10, `fp8` KV default, `C=64` & `DECODE_ROWS=128`, v10 card pending `#1625`); `max` ran earlier on the pre-FP8-gate package and is not on a v10 card (`v9.0.0` release images predate Ling-3.3) |
| [Ling-3.3-flash · FITQ 2.0, 4 bpw](../../docs/models/ling33.md#start-it) | [min](ling33-fitq2-4bpw-min.config) / [max](ling33-fitq2-4bpw-max.config) | 1 RTX + 4 Sparks (`min`) / 2 RTX + 4 Sparks (`max`). `min` qualified on the pinned `#1403` package ([results](../../docs/models/ling33.md#v10-hardware-qualification-2026-12-31-1403): `129/129` gated `ling33-golden`, official `standard-v2` fidelity PASS, `dSpark` lossless 10/10, Spark-hosted image + video, 1-RTX `DECODE_GRAPHS=on` W1 capture `208.0 MiB` / `0` steady-state captures); `max` ran earlier on the pre-FP8-gate package and gets its pinned receipt from the v10 release card (`#1625`; `v9.0.0` release images predate Ling-3.3) |
| [GLM-5.4 · FITQ 2.0, 2bpw](../../docs/models/glm54.md#start-it) | [1 RTX + 2 Sparks](glm54-fitq2-2bpw-min.config) · [2 RTX + 4 Sparks](glm54-fitq2-2bpw-max.config) | Awaiting qualification. Requires a build newer than v9.0.0 |
| [GLM-5.4 · FITQ 2.0, 3.25bpw](../../docs/models/glm54.md#start-it) | [1 RTX + 4 Sparks](glm54-fitq2-3.25bpw-1rtx-4spark.config) · [2 RTX + 4 Sparks](glm54-fitq2-3.25bpw-max.config) | Awaiting qualification. Requires a build newer than v9.0.0 |
| [GLM-5.4 · FITQ 2.0, experts at 4 bits](../../docs/models/glm54.md#start-it) (#1210) | [max](glm54-fitq2-k4-max.config) · [1 RTX + 4 Sparks](glm54-fitq2-k4-1rtx-4spark.config) | 2 RTX + 4 Sparks (max), tested with text and images, where one of nine image requests got no answer (#1421) and the full quality test has not run, or 1 RTX + 4 Sparks, tested with text and images, where it passed the [full quality test](../../docs/models/glm54.md); [its speed](../../docs/models/glm54.md#speed) was measured with a build of GLM-5.4 alone. Needs a build newer than v9.0.0 |
| [Hy4.1-flash · FITQ 2.0, 4 bpw (`cal-v5`) / K4](../../docs/models/hy4_flash.md#hy41-flash) (#1237, #1602, #1625) | [4bpw min](hy4.1-flash-fitq2-4bpw-min.config) · [4bpw max](hy4.1-flash-fitq2-4bpw-max.config) · [4bpw 1 RTX + 1 Spark](hy4.1-flash-fitq2-4bpw-1rtx-1spark.config) · [K4 1 RTX](hy4.1-flash-fitq2-k4-min.config) | 4bpw (`cal-v5`) tested on 1 RTX with text and native `fq6` vision; two RTX, Spark, and K4 1 RTX supplemental layouts are untested. Needs a build newer than v9.0.0 (`CUTEAFD_WIP_FITQ_DENSE_CODES=fq5p5` for targeted WIP slots) |
| Inkling 2 Small · native MXFP8 (#1930) | [min](inkling2-mxfp8-min.config) · [max](inkling2-mxfp8-max.config) | 1 RTX + 6 Sparks (min); 2 RTX + 4 Sparks (max, needs #2316); BF16 core, native W8A8 experts, automatic pool; media/speculation off |
| Inkling 2 Small · official mixed NVFP4/MXFP8 (#1930) | [min](inkling2-nvfp4-min.config) | 1 RTX + 4 Sparks; automatic pool; media/speculation off |
| Inkling 2 Small · EXL3 K4 MC original (#1930) | [min](inkling2-exl3-min.config) · [max](inkling2-exl3-max.config) | 1 RTX + 4 Sparks (min); 2 RTX + 4 Sparks (max, needs #2316); original BF16 core, automatic pool; media/speculation off |
| [Inkling 2 Mini · official mixed NVFP4/MXFP8](../../docs/models/inkling2_mini.md) (#2701) | [1 RTX](inkling2-mini-1x-rtx.config) | 1 RTX + 0 Sparks (TP1 local); looped 24-layer (48-visit) backbone, bundled dSpark drafter, bundled PE-Lang vision (`VISION=auto`), automatic pool |
| MiniMax M3.1 Flash · native NVFP4 (#1856) | [min](minimax-m31-flash-nvfp4-min.config) · [max candidate](minimax-m31-flash-nvfp4-max.config) | 1 RTX + 3 Sparks (speculation off); max candidate 2 RTX Heads + 6 Sparks (dSpark); native MXFP8 core, auto pool, media off |
| Kimi K3.1 Pro · EXL3 K2 MC (#1777) | [min](kimi-k31-exl3-k2-mc-min.config) · [max](kimi-k31-exl3-k2-mc-max.config) | 1 RTX + 6 Sparks with the stored K6 compact core (min) / 2 RTX + 6 Sparks with the original BF16 core (max); automatic pool/onboarding, DSpark |
| Retired Kimi K3 · EXL3 K2 + K6 core (#1178) | [min](kimi-k3-exl3-k6-min.config) · [max](kimi-k3-exl3-k6-max.config) | Kept for historical release cards; for new runs use Kimi K3.1 Pro. Serving support remains: 1 RTX + 6 Spark (measured Spark budgets) / 2 RTX + 6 Spark; native K6 core, automatic pool and placement, DFlash2 |
| Step-5-Preview · FP8 (#274) | [max](step5-fp8-max.config) | 2 RTX + 6 Spark |
| Muse Spark · EXL3 K4 MC, original BF16 core | [min](muse-spark-exl3-k4-mc-min.config) · [max](muse-spark-exl3-k4-mc-max.config) | Separate MC reference cards: 1 RTX + 4 Spark / 2 RTX + 6 Spark; original default, K8/K6 overrides (`CORE_VIEW=k6-compact` replaces the retired standalone Core-K6) |
| [Muse-Glimmer-1.5-30B · BF16](../../docs/models/muse_glimmer.md) | [min (1 RTX TP1)](muse-glimmer-1.5-30b-bf16-min.config) · [max (2 RTX TP2)](muse-glimmer-1.5-30b-bf16-max.config) | WIP qualification (`--wip SLOT`), 0 Sparks; 52L dense hybrid (39 SWA-2048 RoPE + 13 full NoPE GQA, SwiGLU), bundled 50L vision/video on local RTX (`VISION=auto`, `rtx:0` default or `rtx:1` on TP2, `AUDIO=off`), Stage B SparkInfer D128 attention + bucketed decode graphs (`DECODE_GRAPH_BUCKETS=auto` → `on` on 1× RTX, `off` on 2× RTX until `#1086`), `i8`/`i8` KV default, automatic pool/host cache, native `W4A16_NVFP4` DFlash-2 drafter (`SPECULATOR=dflash2`, `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd`; `TP2_DFLASH=off` default on 2× RTX; `SPECULATOR=off` disables; combined Stage B + DFlash-2 1× RTX live qualification + post-Wave-117 requalification passed with BF16 C1 `2.95×` / C16 `0.86×` tracked in `#1113`; Gate C vision parity `#1078` + TP2 `#1086` pending) |
| [Muse-Glimmer-1.5-30B · FITQ2-K6 dense](../../docs/models/muse_glimmer.md) | [min (1 RTX TP1)](muse-glimmer-1.5-30b-fitq2-k6-min.config) · [max (2 RTX TP2)](muse-glimmer-1.5-30b-fitq2-k6-max.config) | WIP qualification (`--wip SLOT` with FITQ2-K6 dense + `nvfp4_w4a16` programs, pinned to published revision `dddc184f`), 0 Sparks; 416 `fq6` linear projections + 1,020 native BF16 tensors (including vision/video tower on local RTX, `rtx:0` default or `rtx:1` on TP2), Stage B SparkInfer D128 attention + bucketed decode graphs (`DECODE_GRAPH_BUCKETS=auto` → `on` on 1× RTX, `off` on 2× RTX until `#1086`), `EXL3_PREFILL=auto` (`int8` prefill) + `EXL3_DECODE=auto` (`exact` default, opt-in `int8` on exact-row graphs), `i8`/`i8` KV default, automatic pool/host cache, native `W4A16_NVFP4` DFlash-2 drafter (`SPECULATOR=dflash2`, `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd`; `TP2_DFLASH=off` default on 2× RTX; `SPECULATOR=off` disables; combined Stage B + DFlash-2 1× RTX live qualification + post-Wave-117 requalification passed, with matched locked `425 W` FITQ2-K6 C1 `1.64×` / C8 `0.87×` / C16 `0.68×` tracked in `#1113`; TP2 `#1086` pending) |

Explicit opt-in qualification (matching WIP role required): [Inkling 2 Mini BMS](inkling2-mini-bms-qual.config).

## Spark tensor parallelism

Every Spark rank holds a tensor-parallel slice of every routed expert of its
layers; there are no replicated expert groups. The planner picks the Spark
count (`SPARK_COUNT` or `SPARK_HOSTS` only bounds it) and every rank count in
a family's package range runs on the one canonical Spark wire.

The Spark image is universal: it carries every native expert TP role its
build exported and advertises them in the `io.cuteafd.spark_tp_roles` label.
`run.sh` requires the role the planned deployment needs on every rank and
refuses before any service is stopped or replaced.

## DeepSeek V4.1 StridedPLE

StridedPLE packs each Engram row as 256 FP8 bytes followed by eight scale bytes.
`MAPPED_SCALE_PRELOAD_GIB` preloads both complete interleaved tables, across all
parts, when their full payload fits the cap and available host memory. Smaller
caps leave them mapped: there is no separate scale-only preload. `ENGRAM_WARM`
warms the complete mapped interleaved table. The original
checkpoint and its main release card remain unchanged.


### ERNIE 5.5 Flash text serving

The K6/i8 bundled dSpark starting configurations use the measured graph reserve
and pool-first auto onboarding. Use the checkout’s matching release image pair
(or an ERNIE-capable WIP slot before the release is published):
[min: 1 RTX + 2 Sparks](ernie55-flash-exl3-k4-mc-min.config),
[max: 2 RTX, 0 Sparks](ernie55-flash-exl3-k4-mc-max.config).
The retained host tier is on (`HOST_CACHE_BYTES=auto`) alongside decode graphs.
Replace the example Spark host/address values for the minimum layout.
Their cards and archived v8 max-card core-view comparison (retired from the active v9 multi-core views table) are on the
[ERNIE 5.5 Flash page](../../docs/models/ernie55_flash.md).
