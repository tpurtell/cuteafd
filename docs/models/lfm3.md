# LiquidAI LFM3

`lfm3` (`Lfm3ForCausalLM`) serves `LiquidAI/LFM3-1.7B-NVFP4` (revision
`cfe4b5eabe33e828256f760f72c0af600ceff0ad`) on RTX GPUs only: one RTX (TP1)
or two RTX with heads split (TP2), with no Spark role. The checkpoint is a
hybrid of short causal convolutions and gated GQA attention (full layers plus
a 256-token sliding window), with ModelOpt NVFP4 W4A4 dense FFNs. There is no
media tower and no speculator, so `SPECULATOR` stays `off`.

**Status: release exports are included; serving is not yet promoted.**
Complete release builds carry the LFM3 coordinator programs
(`CUTEAFD_RELEASE_LFM3_AOT=ON`). The family stays Planned until the 2-RTX
hardware qualification and the long-context qualification are done. Until
then, launch it from a matching WIP slot. Options and limits:
[options](../options.md).

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000, no Sparks (TP1) | [Min](../../examples/configs/lfm3-1.7b-nvfp4-min.config) |
| 2 RTX PRO 6000, no Sparks (TP2 heads) | [Max](../../examples/configs/lfm3-1.7b-nvfp4-max.config) |

## KV formats

Full attention takes `GQA_KV_CACHE=fp8` (default), `bf16`, `i8`, `i8:i4` or
`i4`. The sliding window takes `SWA_KV_CACHE=fp8` (default), `bf16` or `i8`.
`ATTENTION_PRECISION` accepts only `bf16`: there is no FP8 attention tier.

## Quality semantics

Fidelity is scored against the BF16 teacher `LiquidAI/LFM3-1.7B`. The
checkpoint's FFNs run calibrated ModelOpt W4A4, so absolute BF16-teacher
fidelity is reported as Info (`calibrated W4A4`) on cards and is not a
pass/fail gate. This applies to every KV pair: even `bf16`/`bf16` KV misses
the default `confident_top1 >= 0.98` tripwire, so the raw fidelity verdict
fails all five pairs.

1× RTX PRO 6000, full tier, 64 windows, 23,303 generated rows (decode path):

| GQA / SWA KV | Top-1 | Top-3 | Confident top-1 | KL |
| --- | ---: | ---: | ---: | ---: |
| `fp8` / `fp8` (default) | 93.26% | 99.44% | 97.47% | 0.04648 |
| `bf16` / `bf16` | 93.14% | 99.46% | 97.36% | 0.04418 |
| `i8` / `i8` | 93.24% | 99.49% | 97.60% | 0.04373 |
| `i8:i4` / `i8` | 93.16% | 99.39% | 97.37% | 0.04714 |
| `i4` / `i8` | 92.78% | 99.39% | 97.15% | 0.04970 |

The NVFP4 precision tier sets top-1 at 0.93 or higher and KL at 0.05 or lower.
`fp8`, `i8` and `i8:i4` full-attention KV match the `bf16` control. `i4`/`i8`
is 0.36 points below `bf16`/`bf16` and falls under the 0.93 top-1 tier, so
cards keep the `fp8`/`fp8` default and treat `i4` as a capacity option with a
measured quality cost. The 2-RTX (TP2) layout has no fidelity measurement yet.
