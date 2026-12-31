# Ergo

Amazon Ergo (`ergo`) runs from two checkpoints:

- the vendor MXFP4 release `Amazon-FMR/Ergo` (pinned revision
  `746d7568105afa62f08e88f7632cef007897e1be`), served as published: MXFP4
  routed experts with 8-bit activations (W4A8, `ERGO_EXPERT_ACTIVATIONS=a8`;
  `a4` opts in to W4A4) and `i8` KV by default (`fp8` and `bf16` remain
  selectable);
- `wrldsuksgo2mars/Ergo-EXL3-K4-MC` (pinned revision
  `d3406adb334406347a1360670d5501c3f89fb84d`), EXL3 K4 MUL1 routed experts
  (W4A16) with four multi-core dense views (`original`, `k8-compact`,
  `k6-compact` and load-time `fp8-compact`). It carries the reply-reference
  sidecar (`reply-ref-00001-of-00001.safetensors`, see
  [MC checkpoints](../mc-checkpoints.md#reply-reference-sidecar)), computed
  once from `Amazon-FMR/Ergo-bf16`. The vendor MXFP4 release has none.

Release images serve both through `./run.sh` on one or two RTX, at every core view, wherever the layout fits: MXFP4 on
four or six Sparks, EXL3 on one, two, four, six, seven or eight. Only the `grouped` EXL3 backend needs six Sparks; the
other counts use `rank`, whose programs are in the same image. A layout without Sparks is planned for size only and does
not launch. Where a result is missing for a layout, the launch prints an `[UNQUALIFIED_WORK]` line that names it
([What has been measured](#what-has-been-measured)).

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
  TP4 and TP6; EXL3 supports TP1, 2, 4, 6, 7 and 8, with the grouped backend
  (`ERGO_SPARK_EXL3=grouped`) by default at TP6.
- **Reply bytes:** the per-expert norm runs on the coordinator, so a Spark
  cannot sum its eight routed experts: each of the 63 MoE layers returns
  `ranks x 8` records of 8192 values per token. In BF16 (16,384 bytes a
  record) that is 49.5 MB per token on six Sparks, which is what bounds 8K
  prefill. `SPARK_PREFILL_REPLY_FORMAT` and `SPARK_DECODE_REPLY_FORMAT` select
  `bf16`, `fp8` (8,448 bytes, E4M3 with a power-of-two scale per 32), `nvfp4`
  (4,624 bytes), `i8` (8,576 bytes) or `i6` (6,416 bytes). Ergo's `nvfp4` is the row-scaled record
  (`cuteafd_core::nvfp4_row`): NVFP4 blocks plus one power-of-two scale per
  record, because plain NVFP4 loses rows whose values fall under its E4M3
  scale floor. `i8` is the integer KV record applied to a reply: unsigned
  8-bit codes with one FP16 scale and one zero point per 64 values
  (`cuteafd_core::i8_row`); no other family has it. `i6` is signed 6-bit codes
  scaled per record (`cuteafd_core::i6_row`). EXL3 experts write all five;
  MXFP4 experts write `bf16`, `fp8` and `i8`.
- **Reply defaults:** EXL3 prefill replies are `i6` with
  `SPARK_REPLY_TRANSFORM=mean` when the package carries its `reply_ref` sidecar,
  as the published one does, and `i8` without it. A copy outside the Hub or
  SparkNest cache, or one whose sidecar file is missing or incomplete, serves
  `i8`, and the log says why. MXFP4 prefill replies are
  `i8`; decode replies are `bf16`. An explicit format always wins, and plain
  `i6` prefill needs `SPARK_REPLY_TRANSFORM=off`.
- **EXL3 `i6` with `mean` (operator decision 2026-12-15):** each record is sent
  against the mean direction of its expert's output on that rank, so six bits
  cover only the difference. Full tier on `ergo-mc-k8-compact-min` (2026-12-14, 64
  windows, 21,695 generated rows, one launch per arm, limit 0.005 for every figure):

  | Grouped `i6` with `mean` against | ΔKL | KL upper95 | Top-1 loss | Top-1 upper95 |
  | --- | --- | --- | --- | --- |
  | grouped `i8` | +0.0013 | 0.0043 | +0.0010 | 0.0032 |
  | `rank` `i8` | +0.0029 | 0.0059 (over) | +0.0022 | 0.00498 |

  The second comparison misses the KL limit. The operator made it the default
  knowing that; `SPARK_PREFILL_REPLY_FORMAT=i8` opts out. These are prefill
  replies only. On the same card it raises 8K prefill from 1,807 to 2,309
  tok/s (1.28x, one pair, #18093); decode is unchanged.
- **EXL3 formats against BF16:**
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
  slower. Before #838 the decode section was scored through prefill replies,
  so the decode rows here and below do not measure the decode format. On the
  decode path, Standard-v2 with every key at its default (`i6` with `mean`
  prefill, `bf16` decode; 2026-12-15, one launch) scores the decode section at
  generated KL 0.062, top-1 93.4% (11,000 rows) and the prefill section at
  0.056, 94.3%.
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
- **KV cache default (`i8`, #521):** `GQA_KV_CACHE` and `SWA_KV_CACHE` default
  to `i8` (`2,144` B/token per layer on 1 RTX, `1,072` B/rank on 2 RTX), with
  `fp8` (`2,112`/`1,056` B/token) and `bf16` selectable independently and
  4-bit KV (`i4`/`i8:i4`/BMS) refused. Measured in one matched paired run on
  `Ergo-EXL3-K4-MC` (`CORE_VIEW=k6-compact`, 1 RTX PRO 6000 + 6 Sparks,
  `ERGO_SPARK_EXL3=grouped`, default `i6` with `mean` prefill and `bf16`
  decode replies, `SPECULATOR=dspark`, pinned `POOL_TOKENS=1,376,256`,
  2026-12-15, post-#838 decode scorer, zero missing/non-finite rows):

  | Section (generated rows) | `fp8` KL / top-1 / conf top-1 | `i8` KL / top-1 / conf top-1 | Paired `i8 − fp8` ΔKL (upper95) | Paired `i8` top-1 loss (McNemar p) |
  | --- | --- | --- | ---: | ---: |
  | decode (11,000 rows, `bf16` replies) | 0.0630 / 93.97% / 95.86% (fail) | 0.0579 / 93.87% / 95.81% (fail) | −0.0050 (−0.0028) | +0.0010 (p = 0.67) |
  | prefill (10,695 rows, `i6+mean` replies) | 0.0603 / 94.12% / 95.82% (fail) | **0.0445 / 94.96% / 96.52% (pass)** | −0.0158 (−0.0109) | −0.0084 (p = 5.8e-5) |

  `i8` beats `fp8` on both paths beyond the 0.005 margin (`fp8` against `i8`
  fails paired non-inferiority on decode ΔKL +0.0050 / upper95 +0.0073 and
  prefill ΔKL +0.0158 / upper95 +0.0212, top-1 loss +0.0084): `i8` improves
  decode KL without bringing decode inside the absolute bars (decode still
  fails KL ≤ 0.05 and confident top-1 ≥ 96% in both arms: 0.0579 / 95.81% for
  `i8` and 0.0630 / 95.86% for `fp8`), while bringing Standard-v2 prefill
  inside every absolute bar (KL ≤ 0.05, top-1 ≥ 93%, confident top-1 ≥ 96%,
  top-3 99.84%). Both arms pass `other_bytes = 0` at `Ready` (`59,202` vs
  `59,889 MiB` RTX KV at `1,376,256` tokens). Under `POOL_TOKENS=auto`
  (planner total capacity on 1 RTX + 6 Sparks), `i8` reduces the pool by 1.18%
  with `dspark` (`1,461,056` → `1,443,776` on `k6-compact`; `1,343,744` →
  `1,328,128`, −1.16% on `k8-compact`) and 1.52% without a drafter
  (`2,066,304` → `2,034,944`). In the same run's speed smoke
  (`CUTEAFD_BENCH_NONCE_SEED=52112151`, identical prompt hashes, zero captures,
  zero thermal slowdown), cold 8K prefill (`8192`, clean windows in both arms:
  CPU PSI 3.6%/2.5%, `sw_power_cap` 3.0/2.0 s) is 2,304.3 → 2,267.4 tok/s
  (−1.6%, `8K w/tail` 2,176.8 → 2,131.5, −2.1%); decode C1/C8/C16 measured
  42.2/110.2/149.1 (`fp8`, C8/C16 contaminated at 31–33% CPU PSI) vs
  45.3/120.6/163.5 tok/s (`i8`, clean 0.1–3.3% PSI; output text differs across
  KV formats, so decode tok/s is not strictly like-for-like). Only
  `Ergo-EXL3-K4-MC` (`k6-compact`) on 1 RTX + 6 Sparks was measured here;
  flipping the default to `i8` also applies to the vendor MXFP4 checkpoint and
  2 RTX topologies, which were not measured in this run.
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
| `ergo-mc-k6-compact-min` | EXL3-K4-MC `k6-compact`, 1 RTX + 6 Sparks | [Min](../../examples/configs/ergo-exl3-k4-mc-min.config) |
| `ergo-mc-k6-compact-max` | EXL3-K4-MC `k6-compact`, 2 RTX + 6 Sparks | [Max](../../examples/configs/ergo-exl3-k4-mc-max.config) |
| `ergo-mc-original-max`, `ergo-mc-k8-compact-max`, `ergo-mc-fp8-compact-max` | the other `CORE_VIEW`s on the max layout (retired from the active multi-core views matrix) | [Max](../../examples/configs/ergo-exl3-k4-mc-max.config) with `CORE_VIEW` set |

MXFP4 has no 1 RTX + 4 Spark fit and no TP5 recipe, so its natural minimum
is six Sparks; the v9 card set schedules both min and max for vendor MXFP4 and
EXL3-K4-MC. The 4-view `2× RTX + 6 Sparks` multi-core comparison on
`Ergo-EXL3-K4-MC` is retired from the active published matrix (#1008); all four
`CORE_VIEW`s remain supported, and the archived v9 view reports stay in the
[benchmarks index](../../benchmarks/README.md#ergo).

## What has been measured

All on six Sparks, with `bf16` decode replies and `fp8` rows sent to the experts. MXFP4 ran with
`ERGO_EXPERT_ACTIVATIONS=a8` and EXL3 with `ERGO_SPARK_EXL3=grouped`, except where the table names another value.

| Settings | Fidelity | Drafts equal plain decoding (ten prompts) | Prefix cache |
|---|---|---|---|
| Today's defaults: `i8` KV; prefill replies `i8` on MXFP4, `i6` with `mean` on EXL3 | MXFP4 and `k6-compact` on 1 and 2 RTX | the same layouts | MXFP4 on 1 and 2 RTX; `k6-compact` on 1 RTX |
| `fp8` KV, EXL3 `i6` with `mean` prefill replies | `k8-compact` and `k6-compact` on 1 RTX | not measured | not measured |
| `fp8` KV, `i8` prefill replies | MXFP4 and `k8-compact` on 1 and 2 RTX; the other core views on 2 RTX | the same layouts | the same layouts, except `original` |
| `fp8` KV, `bf16` prefill replies | MXFP4 and `k8-compact` on 1 RTX | not measured | `k8-compact` on 1 RTX |
| `fp8` KV, `bf16` prefill replies, `a4` | MXFP4 on 1 RTX | the same layout | the same layout |
| `fp8` KV, `i8` or `bf16` prefill replies, `rank` | `k8-compact` on 1 and 2 RTX | the same layouts | `k8-compact` on 2 RTX |

Everything else lacks at least one of the three and runs with a warning. That includes every other decode reply format
and `ERGO_EXPERT_INPUT=bf16`. Prefill speed is measured up to 64K tokens.

The warnings do not look at the drafter's own settings. Every result with a drafter used `DRAFT_KV_CACHE=fp8`, and those
from 2026-12-12 on also the FP8 drafter body. `DRAFT_KV_CACHE=bf16` or `i8` and `SPECULATOR_FP8=off` are not measured at
today's defaults.

The results for today's defaults are from 2026-12-16. Two checks cover the prefix cache. The first compares restored
rows with the saved ones byte for byte, and it ran on all four layouts. It passes on three. For `k6-compact` on 2
RTX every row it compared is identical, but the reply after the prompt restore had only one row, so no decode step
was compared there. That counts as not measured, and the launch warns. The second,
`scripts/qualify/qualify-prefix-cache.py`, sends repeated prompts, follow-up turns and cancelled requests and looks
for leaked pages. It passes for both checkpoints on 1 RTX and has not been run on 2 RTX.

In that second check, every repeated prompt got the same reply as without a cache, and every follow-up turn got a
different one. Its last 26 or 27 tokens were not cached and prefilled in a short step. Why that changes the reply on
Ergo has not been looked into.

How a prompt is cut into prefill steps made no difference on 1 RTX: for both checkpoints, the 513 rows compared at
the end of a 1,751-token prompt are byte-identical in one step, in steps of 512 and in three waves.

Measured is not the same as within the limit. Against the KL limit of 0.05, only `k6-compact` on 2 RTX passes:

| Today's defaults | KL | Top-1 |
|---|---|---|
| MXFP4, 1 RTX | 0.0929 | 93.8% |
| MXFP4, 2 RTX | 0.0866 | 94.3% |
| `k6-compact`, 1 RTX | 0.0506 | 94.6% |
| `k6-compact`, 2 RTX | 0.0475 | 95.2% |

All four pass the top-1 limit of 93%. MXFP4 also misses the 96% limit for confident top-1 (95.3% and 95.6%). These
numbers are published as the quants' own quality, like the earlier ones below.

## Quality

Fidelity is the shared generated-row verdict against the sealed BF16 Ergo
reference (Quick tier: 2,204 generated rows, KL bar 0.05, top-1 bar 93%). The
v9 cards (2026-12-13, the defaults of that day: W4A8 MXFP4, grouped EXL3 Spark
experts, `i8` prefill and `bf16` decode replies, FP8 KV, dSpark) pass the
top-1 bar and miss the KL bar. The two MXFP4 cards (95.6% min, 95.2% max) and
the EXL3 `original` view (95.9%) also miss the 96% confident top-1 limit. The
numbers are published as the quants' measured quality:

| Card | KL | Top-1 | C1 code | C16 | 8K prefill | Prefill median (range) | 32K prefill |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ergo-mxfp4-min` | 0.089 | 94.0% | 42.2 | 82.3 | 838 | 835 (763 to 946) | 869 |
| `ergo-mxfp4-max` | 0.095 | 93.6% | 43.3 | 82.6 | 869 | 831 (808 to 870) | 865 |
| `ergo-mc-k8-compact-min` | 0.060 | 94.5% | 48.6 | 93.7 | 985 | 851 (816 to 1,216) | 1,012 |
| `ergo-mc-k8-compact-max` | 0.057 | 94.9% | 43.6 | 98.5 | 879 | 860 (840 to 879) | 871 |
| `ergo-mc-original-max` | 0.063 | 94.8% | 43.5 | 92.5 | 860 | 852 (828 to 861) | 855 |
| `ergo-mc-k6-compact-max` | 0.060 | 95.0% | 46.4 | 99.3 | 868 | 867 (836 to 882) | 868 |
| `ergo-mc-fp8-compact-max` | 0.060 | 94.9% | 44.0 | 92.3 | 882 | 864 (851 to 882) | 873 |

Speeds are tok/s from one launch per card. The median and range cover the 17
uncached prompts of 8K tokens or more in that launch. The 985 and 1,012 on
`ergo-mc-k8-compact-min` are fast runs, not a faster layout: the same 8K prompt
also ran at 841 there. Why some runs are faster is not known.

The EXL3 C1 difference comes from the drafts, not the layout. The two layouts
write different text, and on the code prompt min commits 3.81 tokens per draft
cycle against 3.17 on max. Max has the shorter cycle (72 against 78 ms) and is
faster with drafts off (27.1 against 25.8 tok/s).

The four core views measure the same quality to within 0.007 KL, so the KL
miss comes mainly from the shared routed experts. They differ in speed
with drafts off: `k6-compact` 28.0, `k8-compact` 27.1, `original` 26.5 and
`fp8-compact` 22.8 tok/s at C1. `fp8-compact` takes about 44 ms per step
against 35 to 38 ms for the others, in both of its launches.

Every card passes the speculation lossless set 10/10, and every row compared
after a prefix-cache restore is byte-identical. On `original` the prompt-end
reply gave one row to compare instead of two, so its cache check reads as
information, not as a pass.

The `Drafter` line on these cards was corrected after the runs. They first
printed `none`, because the Ergo server does not yet report its drafter to the
benchmark, although dSpark was loaded and drafting. The corrected line (GPU and
planned bytes, including draft K/V) comes from each launch's own log. No
measured number changed.

See [Amazon Ergo](../options.md#amazon-ergo) for accepted launch keys and
defaults.

## Changelog

| Release | Date | Changes | Basic eval |
| --- | --- | --- | --- |
| v9 | 2026-12-16 | Release images serve both checkpoints through `./run.sh` | <a href="../../benchmarks/ergo/2026-12-16-smoke-ergo-1rtx-6spark-ergo-mxfp4-min/report.svg"><img src="../../benchmarks/ergo/2026-12-16-smoke-ergo-1rtx-6spark-ergo-mxfp4-min/card.svg" width="360" alt="Ergo (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-16-smoke-ergo-2rtx-6spark-ergo-mxfp4-max/report.svg"><img src="../../benchmarks/ergo/2026-12-16-smoke-ergo-2rtx-6spark-ergo-mxfp4-max/card.svg" width="360" alt="Ergo (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-16-smoke-ergo-exl3-k4-mc-1rtx-6spark-ergo-mc-k6-compact-min/report.svg"><img src="../../benchmarks/ergo/2026-12-16-smoke-ergo-exl3-k4-mc-1rtx-6spark-ergo-mc-k6-compact-min/card.svg" width="360" alt="Ergo-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-16-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k6-compact-max/report.svg"><img src="../../benchmarks/ergo/2026-12-16-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k6-compact-max/card.svg" width="360" alt="Ergo-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/ergo/2026-12-31-smoke-ergo-exl3-k4-mc-1rtx-6spark-ergo-mc-k6-compact-min/report.svg"><img src="../../benchmarks/ergo/2026-12-31-smoke-ergo-exl3-k4-mc-1rtx-6spark-ergo-mc-k6-compact-min/card.svg" width="360" alt="Ergo-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-31-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k6-compact-max/report.svg"><img src="../../benchmarks/ergo/2026-12-31-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k6-compact-max/card.svg" width="360" alt="Ergo-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| dev | 2026-12-13 | First Ergo cards: vendor MXFP4 (W4A8) and EXL3-K4-MC `k8-compact`, each on 1 and 2 RTX + 6 Sparks, and the other three EXL3 core views on 2 RTX + 6 Sparks. All seven miss the Quick KL bar; MXFP4 and the `original` view also miss the confident top-1 limit (see [Quality](#quality)). | <a href="../../benchmarks/ergo/2026-12-13-smoke-ergo-1rtx-6spark-ergo-mxfp4-min/report.svg"><img src="../../benchmarks/ergo/2026-12-13-smoke-ergo-1rtx-6spark-ergo-mxfp4-min/card.svg" width="360" alt="Ergo (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-13-smoke-ergo-2rtx-6spark-ergo-mxfp4-max/report.svg"><img src="../../benchmarks/ergo/2026-12-13-smoke-ergo-2rtx-6spark-ergo-mxfp4-max/card.svg" width="360" alt="Ergo (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-1rtx-6spark-ergo-mc-k8-compact-min/report.svg"><img src="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-1rtx-6spark-ergo-mc-k8-compact-min/card.svg" width="360" alt="Ergo-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k8-compact-max/report.svg"><img src="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k8-compact-max/card.svg" width="360" alt="Ergo-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-original-max/report.svg"><img src="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-original-max/card.svg" width="360" alt="Ergo-EXL3-K4-MC (original) (2× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k6-compact-max/report.svg"><img src="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-k6-compact-max/card.svg" width="360" alt="Ergo-EXL3-K4-MC (k6-compact) (2× RTX)"></a> <a href="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-fp8-compact-max/report.svg"><img src="../../benchmarks/ergo/2026-12-13-smoke-ergo-exl3-k4-mc-2rtx-6spark-ergo-mc-fp8-compact-max/card.svg" width="360" alt="Ergo-EXL3-K4-MC (fp8-compact) (2× RTX)"></a> |
