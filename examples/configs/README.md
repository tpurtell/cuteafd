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
| [DeepSeek V4.1 Flash · MXFP4](../../docs/models/deepseek_v41.md) | [1 RTX + 3 Spark (TP3)](deepseek-v41-mxfp4-min.config) | [2 RTX + 6 Spark](deepseek-v41-mxfp4-max.config) | `DSPARK=on` | `auto` (exception, below) |
| DeepSeek V4.1 Flash · MXFP4, release-only FP8/FP8 replies | - | [2 RTX + 6 Spark](deepseek-v41-mxfp4-max-fp8-reply.config) | `dspark` | `auto` |
| DeepSeek V4.1 Flash · MXFP4, release-only NVFP4/NVFP4 replies | - | [2 RTX + 6 Spark](deepseek-v41-mxfp4-max-nvfp4-reply.config) | `dspark` | `auto` |
| DeepSeek V4.1 Flash · StridedPLE (byte-identical FP8 Engram) | [1 RTX + 3 Spark](v41-flash-strided-min.config) | [2 RTX + 6 Spark](v41-flash-strided-max.config) | `dspark` | `auto` |
| DeepSeek V4.1 Flash 1214 · MXFP4 (official, `ENGRAM_PLACEMENT=auto`: `local` / `mmap classic` on min, `spark` on max) | [1 RTX + 3 Spark](v41-flash-1214-min.config) | [2 RTX + 6 Spark](v41-flash-1214-max.config) | `dspark` | `auto` |
| DeepSeek V4.1 Flash 1214 · EXL3 (Mia-AiLab; also needs the official 1214 checkpoint for the Engram tables) | [1 RTX + 2 Spark](v41-flash-1214-exl3-min.config) | [2 RTX, 0 Spark](v41-flash-1214-exl3-max.config) | `dspark` | `auto` |
| [DeepSeek V4 Flash · MXFP4](../../docs/models/deepseek_v4.md) | [1 RTX + 2 Spark](deepseek-v4-flash-mxfp4-min.config) | [2 RTX + 4 Spark](deepseek-v4-flash-mxfp4-max.config) | `dspark` | `auto` |
| [DeepSeek V4 Pro · EXL3 K2](../../docs/models/deepseek_v4.md) | [1 RTX + 4 Spark](deepseek-v4-pro-exl3-min.config) | [2 RTX + 6 Spark](deepseek-v4-pro-exl3-max.config) | `dspark` | `auto` |
| [GLM 5.3 Flash · FP8](../../docs/models/glm5_flash.md) | [1 RTX + 4 Spark](glm53-flash-fp8-min.config) | [2 RTX + 4 Spark](glm53-flash-fp8-max.config) | `dflash2` `incoai/GLM-5.3-Flash-DFlash2` | `auto` |
| [GLM 5.3 Flash · EXL3 K4 MC, K6 compact core](../../docs/models/glm5_flash.md) | [1 RTX + 2 Spark](glm53-flash-exl3-k4-mc-k6-min.config) | [2 RTX, 0 Spark](glm53-flash-exl3-k4-mc-k6-max.config) | `dflash2` `incoai/GLM-5.3-Flash-DFlash2` | `auto` |
| [GLM 5.3 Flash · EXL3 K4 MC, original core](../../docs/models/glm5_flash.md) | [1 RTX + 2 Spark](glm53-flash-exl3-k4-mc-min.config) | [2 RTX, 0 Spark](glm53-flash-exl3-k4-mc-max.config) | `dflash2` `incoai/GLM-5.3-Flash-DFlash2` | `auto` |
| [GLM 5.3 Flash · EXL3 K4 MC MUL1, original core](../../docs/models/glm5_flash.md) | [1 RTX + 2 Spark](glm53-flash-exl3-k4-mc-mul1-min.config) | [2 RTX, 0 Spark](glm53-flash-exl3-k4-mc-mul1-max.config) | `dflash2` `incoai/GLM-5.3-Flash-DFlash2` | `auto` |
| [GLM 5.3 Flash · EXL3 K4 MC FITQ, original core](../../docs/models/glm5_flash.md) | [1 RTX + 2 Spark](glm53-flash-exl3-k4-mc-fitq-min.config) | [2 RTX, 0 Spark](glm53-flash-exl3-k4-mc-fitq-max.config) | `dflash2` `incoai/GLM-5.3-Flash-DFlash2` | `auto` |
| [GLM 5.3 Flash · FITQp K4 MC, original core](../../docs/models/glm5_flash.md) | [1 RTX + 2 Spark](glm53-flash-fitqp-k4-mc-min.config) | [2 RTX, 0 Spark](glm53-flash-fitqp-k4-mc-max.config) | `dflash2` `incoai/GLM-5.3-Flash-DFlash2` | `auto` |
| [MiMo V2.6 Flash MOPD · MXFP4](../../docs/models/mimo_v2.md) | [1 RTX + 2 Spark](mimo-v26-flash-mxfp4-min.config) | [2 RTX + 4 Spark](mimo-v26-flash-mxfp4-max.config) | `dflash2` (bundled `dflash/`) | `auto` |
| [MiMo V2.6 Pro MOPD · MXFP4](../../docs/models/mimo_v2.md) | [1 RTX + 6 Spark](mimo-v26-pro-mxfp4-min.config) | [2 RTX + 6 Spark](mimo-v26-pro-mxfp4-max.config) | `dflash2` (bundled `dflash/`) | `auto` |
| [Qwen 3.8 Flash Next · EXL3 K4.25](../../docs/models/qwen4.md) | [1 RTX, local experts](qwen38-exl3-min.config) | n/a (fits one RTX) | `mtp`, depth 3 | `auto` |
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
`CORE_VIEW=original` is explicit in each config. Mistral is a plain checkpoint;
GLM Flash, GLM 5.3 and Step-5 MCs also offer `k8-compact` and `k6-compact`,
but not whole-core `fp8-compact`. The standalone GLM K4-v1, GLM/Step/Muse
Core-K6 and GLM Flash K3.25-Core-FP8 recipes were deleted with their
checkpoints (#637); `CORE_VIEW=k6-compact` on these MC files gives the K6 core.

| Model | Config | Layout |
| --- | --- | --- |
| [Mistral Large 4, EXL3 K4 + original mixed FP8/BF16 core](../../docs/models/mistral_large4.md) | [min](mistral-large4-exl3-k4-min.config) · [max](mistral-large4-exl3-k4-max.config) | 1 RTX + 5 Spark / 2 RTX + 6 Spark; bundled dSpark |
| [GLM 5.3 Flash, EXL3 K4 MC](../../docs/models/glm5_flash.md) | [min](glm53-flash-exl3-k4-mc-min.config) · [max](glm53-flash-exl3-k4-mc-max.config) | 1 RTX + 2 Spark / 2 RTX, no Sparks; DFlash2 |
| [GLM 5.3 Flash, EXL3 K3.25 MC](../../docs/models/glm5_flash.md) | [min](glm53-flash-exl3-k325-mc-min.config) · [max](glm53-flash-exl3-k325-mc-max.config) | 1 RTX + 2 Spark / 2 RTX, no Sparks; DFlash2; replaces the plain K3.25-Core-FP8 card in v6 |
| [GLM 5.3, EXL3 K4 MC](../../docs/models/glm5.md) | [min](glm53-exl3-k4-mc-min.config) · [max](glm53-exl3-k4-mc-max.config) | 1 RTX + 4 Spark / 2 RTX + 6 Spark; DFlash2 |
| [Step-5-Preview, EXL3 K4 MC](../../docs/models/step5.md) | [min](step5-exl3-k4-mc-min.config) · [max](step5-exl3-k4-mc-max.config) | 1 RTX + 3 Spark / 2 RTX + 6 Spark; native MTP3 |

## Families under qualification

The release images serve these recipes, except those whose expert package they do not include: Qwen4-35B-A3B MCG-K4, MCG-K2,
MUL1-K2 and FITQ-K2P5, and Step-5-Preview FP8. Those need a `./wip.sh` slot
built with the package (`--wip SLOT`). Speculator and placement choices are
listed per recipe.

| Model · quant | Config | Layout |
| --- | --- | --- |
| Qwen4-35B-A3B · official per-expert FP8 (#267) | [min](qwen4-35b-a3b-fp8-min.config) · [max](qwen4-35b-a3b-fp8-max.config) · [1 RTX + 1 Spark](qwen4-35b-a3b-fp8-1rtx-1spark.config) · [1 RTX + 6 Sparks](qwen4-35b-a3b-fp8-1rtx-6spark.config) | v9 qualification on the release images (a WIP slot needs `CUTEAFD_WIP_QWEN4_MOE_AOT=ON`); 1 RTX local (min), 2 RTX whole-layer local (max), 1 RTX + 1 Spark 0-onboard (`RTX_EXPERT_LAYERS=0`, retired one-time v9 RTX-vs-Spark expert comparison; serving support remains), and 1 RTX + 6 Sparks 0-onboard wide TP6 (`RTX_EXPERT_LAYERS=0`); BF16 core, native W8A8 FP8 experts, FP8 GQA KV, automatic pool, media off, min and max default to the external DFlash2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2`. Both Spark examples default to native MTP depth 3 (qualified for 1–6 Sparks with the same settings, #557). Set `SPECULATOR=mtp` to use native MTP locally. The 1-RTX decode-graph working set calibrated at 134/138 MiB (#324; 2-RTX and Spark censuses pending), while the draft configs retain `DECODE_GRAPHS=off` pending live serving qualification and placement-input re-attestation |
| [Qwen4-35B-A3B · EXL3 K4 MC](../../docs/models/qwen4_moe.md) (#610) | MCG [min](qwen4-35b-a3b-exl3-k4-mc-min.config) · [max](qwen4-35b-a3b-exl3-k4-mc-max.config) · MUL1 [min](qwen4-35b-a3b-exl3-k4-mc-mul1-min.config) · [max](qwen4-35b-a3b-exl3-k4-mc-mul1-max.config) · FITQp [min](qwen4-35b-a3b-fitqp-k4-mc-min.config) · [max](qwen4-35b-a3b-fitqp-k4-mc-max.config) | v9 qualification (MCG and MUL1 without a revision pin, `FAMILY=qwen4_moe`; FITQp pinned); the release images serve MUL1 and FITQp, MCG needs a WIP slot; a WIP slot also needs the routed package (`CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES=qwen4moe:exl3-k45`, `-k45-mul1` or `-k46-fitq`); 1 RTX local (min) and 2 RTX whole-layer local (max); `CORE_VIEW=original` BF16 core (v9 release cards target `CORE_VIEW=k6-compact` on MUL1 and FITQp, with a 4-view `1x RTX` study on MUL1), K4 EXL3 experts, FITQp routed int8 prefill by default, FP8 GQA KV, automatic pool, media off, default speculator (external DFlash2; no native MTP: the engine has no path for the MTP experts), `DECODE_GRAPHS=off` |
| [Qwen4-35B-A3B · EXL3 K4 MC, Spark experts](../../docs/models/qwen4_moe.md) (#614) | MCG [1 RTX + 2 Sparks](qwen4-35b-a3b-exl3-k4-mc-1rtx-2spark.config) · [2 RTX + 4 Sparks](qwen4-35b-a3b-exl3-k4-mc-2rtx-4spark.config) · MUL1 [1 RTX + 1 Spark (K6)](qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-1spark.config) · [1 RTX + 2 Sparks](qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-2spark.config) · [2 RTX + 4 Sparks](qwen4-35b-a3b-exl3-k4-mc-mul1-2rtx-4spark.config) · FITQp [1 RTX + 1 Spark (K6)](qwen4-35b-a3b-fitqp-k4-mc-1rtx-1spark.config) · [1 RTX + 2 Sparks](qwen4-35b-a3b-fitqp-k4-mc-1rtx-2spark.config) · [2 RTX + 4 Sparks](qwen4-35b-a3b-fitqp-k4-mc-2rtx-4spark.config) | v9 qualification of the published MC quants (pinned); the release images serve MUL1 and FITQp, MCG needs a WIP slot; a WIP slot scopes the routed package on the coordinator and the Spark image from the config; every routed layer on the Sparks (`RTX_EXPERT_LAYERS=0`) at the even worlds of the `exl3-qwen4moe` Spark package (1, 2 or 4: no compact storage); 1 RTX + 1 Spark configs run `CORE_VIEW=k6-compact` (from the retired one-time v9 RTX-vs-Spark expert comparison; serving support remains), while 2/4-Spark recipes keep `CORE_VIEW=original`; 2 RTX uses whole-layer attention; FITQp routed int8 prefill by default on the Sparks too, FP8 GQA KV, automatic pool, media off, `SPECULATOR=off` (no native MTP: the engine has no path for the MTP experts; DFlash2 unqualified with Spark experts), `DECODE_GRAPHS=off` |
| [Qwen4-35B-A3B · K2/K3 MC](../../docs/models/qwen4_moe.md) (#619) | MCG-K2 [min](qwen4-35b-a3b-mcg-k2-mc-min.config) · [max](qwen4-35b-a3b-mcg-k2-mc-max.config) · MUL1-K2 [min](qwen4-35b-a3b-mul1-k2-mc-min.config) · [max](qwen4-35b-a3b-mul1-k2-mc-max.config) · FITQp-K2 [min](qwen4-35b-a3b-fitqp-k2-mc-min.config) · [max](qwen4-35b-a3b-fitqp-k2-mc-max.config) · FITQp-K3 [min](qwen4-35b-a3b-fitqp-k3-mc-min.config) · [max](qwen4-35b-a3b-fitqp-k3-mc-max.config) · [1 RTX + 1 Spark (K6)](qwen4-35b-a3b-fitqp-k3-mc-1rtx-1spark.config) · FITQ-K2P5 (#631) [min](qwen4-35b-a3b-fitq-k2p5-mc-min.config) · [max](qwen4-35b-a3b-fitq-k2p5-mc-max.config) | As the K4 MC drafts above, with K2 MCG/MUL1, FITQp K2/K3 or FITQ t2p5 (2.5 bpw) routed experts; the release images serve FITQp K2/K3, the others need a WIP slot; a WIP slot scopes the routed package from the checkpoint's declared width and codes (`qwen4moe:exl3-k23`, `-k23-mul1`, `-k23q3-fitq` or `-k2p53-fitq`; one FITQp package serves K2 and K3, with INT8 prefill exports like FITQp K4; the t2p5/t3 package is cooperative A16 only, so `EXL3_PREFILL=int8` is refused); `FITQp-K3-MC` targets `k6-compact` min/max cards while its one-time v9 1 RTX + 1 Spark (`RTX_EXPERT_LAYERS=0`) comparison card is retired from the current matrix (#735; serving support remains; `qwen4moe:exl3-k23q3-fitq` admits even Spark worlds 1, 2 or 4 with no compact storage, #830); MCG/MUL1 K2 and FITQ t2p5 remain RTX-only (#630, #631) |
| [LiquidAI LFM3-1.7B · native ModelOpt NVFP4](../../docs/models/lfm3.md) (#201/#202) | [min (1 RTX TP1)](lfm3-1.7b-nvfp4-min.config) · [max (2 RTX TP2)](lfm3-1.7b-nvfp4-max.config) | Serving from release builds, v9 1× RTX TP1 card pending (`2× RTX` n/a in the release matrix): 1 RTX (TP1) or 2 RTX (TP2 heads), 0 Sparks; short conv + gated sliding/full GQA + ModelOpt W4A4 FFN, automatic pool, media/speculation off (no-speculator Gate 4 exemption); BF16-teacher fidelity is Info (calibrated W4A4), and `GQA_KV_CACHE=i4` is below the 0.93 top-1 tier |
| Amazon Ergo · native MXFP4 | [min](ergo-mxfp4-min.config) · [max](ergo-mxfp4-max.config) | Serving from release builds ([what has been measured](../../docs/models/ergo.md#what-has-been-measured)): 1 RTX + 6 Sparks (min) and 2 RTX + 6 Sparks (max); native MXFP4 experts, automatic pool/embedding/onboarding, `i8` full/SWA KV default (`fp8`/`bf16` selectable), media off, `Amazon-FMR/Ergo-dspark` drafter on |
| Amazon Ergo · EXL3 K4 MUL1 MC | [min](ergo-exl3-k4-mc-min.config) · [max](ergo-exl3-k4-mc-max.config) | Serving from release builds ([what has been measured](../../docs/models/ergo.md#what-has-been-measured)): K6 compact core on 1 RTX + 6 Sparks (min) and 2 RTX + 6 Sparks (max); EXL3 K4 MUL1 experts, automatic pool/embedding/onboarding, `i8` full/SWA KV default (`fp8`/`bf16` selectable), media off, `Amazon-FMR/Ergo-dspark` drafter on |
| [Hy4 · EXL3 K4 MUL1 MC](../../docs/models/hy4.md) (#2550) | [min](hy4-exl3-k4-mc-min.config) · [k6 max](hy4-exl3-k4-mc-k6-max.config) · [k8 max](hy4-exl3-k4-mc-k8-max.config) · [max](hy4-exl3-k4-mc-max.config) · [fp8 max](hy4-exl3-k4-mc-fp8-max.config) | v9 cards: K6 compact on 1 RTX + 4 Sparks (min) and 2 RTX + 6 Sparks (k6 max; v7/v8 cards used k8 max); the original/K6/FP8 comparison on 2 RTX + 6 Sparks is retired. MUL1 direct MoE, automatic pool, bundled DFly2 (`SPECULATOR=auto`) and 40-layer ViT (`VISION=auto`) |
| Hy4-flash · EXL3 K4 MUL1 MC (#2478) | [min](hy4-flash-exl3-k4-mc-min.config) · [k6 max](hy4-flash-exl3-k4-mc-k6-max.config) · [k8 max](hy4-flash-exl3-k4-mc-k8-max.config) · [max](hy4-flash-exl3-k4-mc-max.config) · [fp8 max](hy4-flash-exl3-k4-mc-fp8-max.config) · [1 RTX + 1 Spark](hy4-flash-exl3-k4-mc-1rtx-1spark.config) · [1 RTX + 4 Sparks](hy4-flash-exl3-k4-mc-1rtx-4spark.config) | Cards: K6 compact on 1 RTX / 2 RTX local (k6 max) and 1 RTX + 1/4 Sparks (v7/v8 cards used k8-compact); the original/K6/FP8 comparison on 2 RTX local is retired. MUL1 LatentMoE, automatic pool, media/speculation off |
| Inkling 2 Small · native MXFP8 (#1930) | [min](inkling2-mxfp8-min.config) · [max](inkling2-mxfp8-max.config) | 1 RTX + 6 Sparks (min); 2 RTX + 4 Sparks (max, needs #2316); BF16 core, native W8A8 experts, automatic pool; media/speculation off |
| Inkling 2 Small · official mixed NVFP4/MXFP8 (#1930) | [min](inkling2-nvfp4-min.config) | 1 RTX + 4 Sparks; automatic pool; media/speculation off |
| Inkling 2 Small · EXL3 K4 MC original (#1930) | [min](inkling2-exl3-min.config) · [max](inkling2-exl3-max.config) | 1 RTX + 4 Sparks (min); 2 RTX + 4 Sparks (max, needs #2316); original BF16 core, automatic pool; media/speculation off |
| [Inkling 2 Mini · official mixed NVFP4/MXFP8](../../docs/models/inkling2_mini.md) (#2701) | [1 RTX](inkling2-mini-1x-rtx.config) | 1 RTX + 0 Sparks (TP1 local); looped 24-layer (48-visit) backbone, bundled dSpark drafter, bundled PE-Lang vision (`VISION=auto`), automatic pool |
| MiniMax M3.1 Flash · native NVFP4 (#1856) | [min](minimax-m31-flash-nvfp4-min.config) · [max candidate](minimax-m31-flash-nvfp4-max.config) | 1 RTX + 3 Sparks (speculation off); max candidate 2 RTX Heads + 6 Sparks (dSpark); native MXFP8 core, auto pool, media off |
| Kimi K3.1 Pro · EXL3 K2 MC (#1777) | [min](kimi-k31-exl3-k2-mc-min.config) · [max](kimi-k31-exl3-k2-mc-max.config) | 1 RTX + 6 Sparks with the stored K6 compact core (min) / 2 RTX + 6 Sparks with the original BF16 core (max); automatic pool/onboarding, DSpark |
| [Kimi K3.1 Pro · EXLR8 v4 K1.5 (official & MC)](../../docs/models/kimi_k3.md) (#323/#396) | official [max](kimi-k31-exlr8-k1p5-max.config) · MC K6 [min](kimi-k31-mc-exlr8-k1p5-min.config) · [max](kimi-k31-mc-exlr8-k1p5-max.config) | Official `EXLR8_MANIFEST=k1p5` (BF16 dense core + K2 shared experts + K1.5 pmul1x-f16 routed experts; 2 RTX + 6 Sparks only, as the 86.4 GiB BF16+K2 core exceeds 1 RTX); MC+K1.5 (`CORE_VIEW=k6-compact`) on 1 RTX + 5 Sparks (min, natural minimum under 108 GiB Spark cap) and 2 RTX + 6 Sparks (max); automatic pool/onboarding, DSpark |
| Kimi K3 · EXL3 K2 + K6 core (#1178) | [min](kimi-k3-exl3-k6-min.config) · [max](kimi-k3-exl3-k6-max.config) | Retired from v9 card set (serving support remains): 1 RTX + 6 Spark (measured Spark budgets) / 2 RTX + 6 Spark; native K6 core, automatic pool and placement, DFlash2 |
| Step-5-Preview · FP8 (#274) | [max](step5-fp8-max.config) | 2 RTX + 6 Spark |
| Muse Spark · EXL3 K4 MC, original BF16 core | [min](muse-spark-exl3-k4-mc-min.config) · [max](muse-spark-exl3-k4-mc-max.config) | Separate MC reference cards: 1 RTX + 4 Spark / 2 RTX + 6 Spark; original default, K8/K6 overrides (`CORE_VIEW=k6-compact` replaces the retired standalone Core-K6) |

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
