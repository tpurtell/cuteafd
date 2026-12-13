# Ergo

Amazon Ergo (`ergo`) runs from two checkpoints:

- the vendor MXFP4 release `Amazon-FMR/Ergo` (pinned revision
  `746d7568105afa62f08e88f7632cef007897e1be`), served as published: W4A4
  MXFP4 routed experts and FP8 KV;
- `wrldsuksgo2mars/Ergo-EXL3-K4-MC` (pinned revision
  `d3406adb334406347a1360670d5501c3f89fb84d`), EXL3 K4 MUL1 routed experts
  (W4A16) with four multi-core dense views (`original`, `k8-compact`,
  `k6-compact` and load-time `fp8-compact`). It carries the reply-reference
  sidecar (`reply-ref-00001-of-00001.safetensors`, see
  [MC checkpoints](../mc-checkpoints.md#reply-reference-sidecar)), computed
  once from `Amazon-FMR/Ergo-bf16`. The vendor MXFP4 release has none.

Ergo is a WIP family: launch it from an Ergo-capable `./wip.sh` slot
(`--wip SLOT`). The planner keeps it `Planned`, so a release image refuses it.

## Architecture

64 layers, hidden size 8192, vocabulary 262144 (untied embedding and native
vocabulary head program), 1,048,576-token maximum context:

- **Attention:** GQA with 64 query and 8 KV heads of 128; every fourth layer
  is global (paged full-layer KV), the rest use a 512-token sliding window
  (per-sequence rings). RoPE tables are F32.
- **FFN / MoE:** layer 0 is a dense ReLU² FFN (`I=32768`); layers 1..63 route
  256 experts top-8 (sigmoid router, ungated ReLU², `I=4096`) plus a shared
  expert (`I=8192`), with an F32 per-expert output norm.
- **Spark experts:** tensor-parallel intermediate slices with per-expert
  partial replies combined on the coordinator. MXFP4 supports Spark
  TP4 and TP6; EXL3 supports TP1, 2, 4, 6, 7 and 8.
- **Reply bytes:** the per-expert norm runs on the coordinator, so a Spark
  cannot sum its eight routed experts: each of the 63 MoE layers returns
  `ranks x 8` records of 8192 values per token. In BF16 (16,384 bytes a
  record) that is 49.5 MB per token on six Sparks, which is what bounds 8K
  prefill. `SPARK_PREFILL_REPLY_FORMAT` and `SPARK_DECODE_REPLY_FORMAT` select
  `bf16`, `fp8` (8,448 bytes, E4M3 with a power-of-two scale per 32), `nvfp4`
  (4,624 bytes) or `i8` (8,576 bytes). Ergo's `nvfp4` is the row-scaled record
  (`cuteafd_core::nvfp4_row`): NVFP4 blocks plus one power-of-two scale per
  record, because plain NVFP4 loses rows whose values fall under its E4M3
  scale floor. `i8` is the integer KV record applied to a reply: unsigned
  8-bit codes with one FP16 scale and one zero point per 64 values
  (`cuteafd_core::i8_row`); no other family has it. EXL3 experts write all
  four; MXFP4 experts write `bf16`, `fp8` and `i8`.
- **Reply defaults:** prefill replies are `i8` on EXL3 and MXFP4 experts;
  decode replies are `bf16`. An explicit format always wins.
  Measured on `ergo-mc-k8-compact-min` (1 RTX PRO 6000 + 6 Sparks,
  2026-12-10), Standard-v2 paired against BF16 replies and 8K prefill
  interleaved over three repeats:

  | Reply | Phase | ΔKL | KL upper95 | Top-1 loss | Extra-opt gate | 8K prefill tok/s |
  | --- | --- | --- | --- | --- | --- | --- |
  | `bf16` | — | — | — | — | — | 505 |
  | `i8` | prefill | −0.0007 | 0.0024 | +0.0012 | pass | 605 (1.20x) |
  | `i8` | decode | −0.0003 | 0.0027 | +0.0018 | pass | — |
  | `fp8` | prefill | +0.0011 | 0.0035 | +0.0038 | pass | — |
  | `fp8` | decode | +0.0028 | 0.0058 | +0.0034 | fail (KL upper95) | — |
  | `nvfp4` | both | +0.020 to +0.026 | 0.026 to 0.031 | — | fail | 797 (1.58x) |

  Decode stays `bf16` until an `i8` decode A/B at C1 and C8 shows it is not
  slower.
- **MXFP4 `i8` prefill default (TJ's decision #214, fails the gate):** on
  `ergo-mxfp4-min` (2026-12-11, same method) `i8` prefill replies raise 8K
  prefill from 545 to 816 tok/s (1.50x, median of three interleaved pairs)
  but **fail** the extra-optimization gate against BF16 replies:

  | Reply | Phase | ΔKL | KL upper95 | Top-1 loss | Extra-opt gate | 8K prefill tok/s |
  | --- | --- | --- | --- | --- | --- | --- |
  | `bf16` | — | — | — | — | — | 545 |
  | `i8` | prefill | +0.0041 | 0.0084 | −0.0008 | fail (ΔKL, KL upper95) | 816 (1.50x) |
  | `i8` | decode | +0.0013 | 0.0066 | −0.0055 | fail (KL upper95) | — |

  TJ chose the speed over the gate, so `i8` is the MXFP4 prefill default
  anyway; set `SPARK_PREFILL_REPLY_FORMAT=bf16` to opt out and keep BF16
  fidelity. The kernel's records match the shared codec (error 1.04x the
  codec's on the same BF16 reply), so the loss is the format's, not a kernel
  defect. Spec-lossless sets pass 10/10 at C1 and C8 with `i8` prefill
  replies.
- No media towers (`VISION=off`, `AUDIO=off`).

## Speculation

Ergo drafts by default (`SPECULATOR=dspark`; `SPECULATOR=off` serves
without it) with the external `Amazon-FMR/Ergo-dspark` block
drafter (pinned revision `dd6ea892381880c614a3b6167efb37ebd6dc781f`): five
layers, eight-token blocks with a confidence head, reading the target's
joined residual after layers 1, 16, 31, 46 and 61. The whole drafter runs on
the RTX that holds the vocabulary head (the TP1 RTX, or GPU1 of a TP2 pair),
borrowing the target's own vocabulary head for draft logits. Draft K/V lives
in pages of the shared KV pool at absolute positions, attended through the
checkpoint's 32,768-token window; the exact prefix cache captures and restores
those pages with each target snapshot. `DRAFT_KV_CACHE` picks the page format
(`fp8` default, `bf16`, `i8`); the drafter body projections are FP8 by default
(`SPECULATOR_FP8` unset, `auto` or `on`) and `SPECULATOR_FP8=off` keeps the
checkpoint BF16 body. Launches refuse a layout whose drafter owners do not fit
rather than serve without it, and a missing drafter checkpoint fails the launch
with its download command.

Measured on the min cards (1 RTX PRO 6000 + 6 Sparks, `CONCURRENCY=64`, 2026-12-10, outputs
byte-identical with drafts on and off, strict lossless at 64 and 128 rows):
MXFP4 22.8 -> 41.6 tok/s at C1 (1.82x), 63.0 -> 79.5 at C4, 111.9 -> 118.2
at C16; EXL3-K4-MC `k8-compact` 16.1 -> 21.0 at C1 (1.30x), 31.8 -> 38.0
at C4, 67.7 -> 72.5 at C16. The drafter's weights and pages take about 40% of
the min cards' KV pool (MXFP4 1.08M -> 0.65M tokens). On the max card the
drafter's 6.5 GB on GPU1 leaves room for fewer onboarded expert layers (8 -> 3),
so C1 gains 1.17x and 8K prefill loses about 6%. These figures are for the BF16
body. The FP8 body (2026-12-11, `k8-compact` min, three interleaved pairs with an
A/A arm, strict lossless 10/10 in every launch) cuts the drafter from 6.47 to
4.84 ms per C1 cycle with unchanged acceptance (0.48). It measured C1 21.9 vs 20.7
tok/s, flat at C4/C16, and grows the KV pool 1.17M -> 1.23M tokens.

## Layouts and cards

`./run.sh` admits a layout only when it fits and has native Spark expert
ranks; a layout with every routed layer on the RTX GPUs stays sizing-only.
The cards run through `scripts/bench/wip-cards.py` from the in-repo gate kit
([matrix-ergo.json](../../scripts/bench/kits/gate/matrix-ergo.json)):

| Card | Layout | Starting config |
| --- | --- | --- |
| `ergo-mxfp4-min` | vendor MXFP4, 1 RTX PRO 6000 + 6 Sparks | [Min](../../examples/configs/ergo-mxfp4-min.config) |
| `ergo-mxfp4-max` | vendor MXFP4, 2 RTX PRO 6000 + 6 Sparks | [Max](../../examples/configs/ergo-mxfp4-max.config) |
| `ergo-mc-k8-compact-min` | EXL3-K4-MC `k8-compact`, 1 RTX + 6 Sparks | [Min](../../examples/configs/ergo-exl3-k4-mc-min.config) |
| `ergo-mc-k8-compact-max` | EXL3-K4-MC `k8-compact`, 2 RTX + 6 Sparks | [Max](../../examples/configs/ergo-exl3-k4-mc-max.config) |
| `ergo-mc-original-max`, `ergo-mc-k6-compact-max`, `ergo-mc-fp8-compact-max` | the other `CORE_VIEW`s on the max layout | [Max](../../examples/configs/ergo-exl3-k4-mc-max.config) with `CORE_VIEW` set |

MXFP4 has no 1 RTX + 4 Spark fit and no TP5 recipe, so its natural minimum
is six Sparks; the v9 card set schedules both min and max for vendor MXFP4 and
EXL3-K4-MC.

## Quality

Fidelity is the shared generated-row verdict against the sealed BF16 Ergo
reference. Measured numbers are the quants' real quality under the W4A4
rule: the eager serving witnesses scored generated top-1 0.927 / compact KL
0.096 (MXFP4) and 0.951 / 0.058 (EXL3-K4-MC, `original`) on the Quick tier,
both under the MXFP4 mid-tier bar. A CPU emulation of the engine arithmetic
reproduces the long-window error, and MXFP4 weight-only with BF16
activations still scores KL 0.098, so most of the gap is the quantized
weights.

See [Amazon Ergo](../options.md#amazon-ergo) for accepted launch keys and
defaults.

## Changelog

| Release | Date | Changes | Basic eval |
| --- | --- | --- | --- |
| v9 | pending | WIP launch through `./run.sh` and the gate kit cards | pending |
