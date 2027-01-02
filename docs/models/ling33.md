# Ling-3.3-flash

`inclusionAI/Ling-3.3-flash` (`model_type` `bailing_moe_v3_vl`, text part `bailing_hybrid`, family `ling33`,
`cuteafd serve-ling33`), from FITQ 2.0 packages or from the original FP8 checkpoint.

**Status, 2026-12-31.** Qualified for serving on `dev` (`RuntimeStatus::Serving`, `#1403`, no `--wip` required on builds carrying
Ling-3.3; `v9.0.0` release images predate this family, and final locked v10 release-smoke cards are pending `#1625`).

- **Pinned FITQ 2.0 packages (`2bpw @ f78b2e2ac20f`, `4bpw @ d2cce50ec4e5`) and `dSpark @ 75169994ab63`** passed full v10 hardware
  qualification with every option at its default: drafter, vision/video tower, prefix cache and automatic KV pool
  ([results](#v10-hardware-qualification-2026-12-31-1403)).
- **[Quality](#quality-against-the-original):** both pinned packages **PASS** official `standard-v2` fidelity `verdict()` on both decode
  and prefill paths against `wrldsuksgo2mars/cuteafd-fidelity @ 050aa7a54658` (`ling33-flash-v2_20261230_own-text-fp8-f32`).
- **The original FP8 checkpoint** has run on [2 RTX + 4 Sparks](#the-original-checkpoint-on-2-rtx-and-4-sparks).

Every number on this page says whether it was measured, calculated by the planner or read from the checkpoint.

## The model

Read from the original's `config.json` and tensor index, revision `dc830a57e4d00d675978946b7a48f33115a6af6c`:

- 72 layers: 63 with KDA, a linear attention with a recurrent state, and 9 with MLA (layers 7, 15, 23 and so on to 71).
- The MLA layers have a sparse index. It keeps one key for every 4 tokens and selects 512 of these blocks, so 2,048 tokens.
- Layers 0 to 3 are dense, 4 to 71 have experts: 8 of 512 per token, and one shared expert. The experts of layers 64 to 71
  cut their activations off at 10, so they need programs of their own.
- Context of 1,048,576 tokens, vocabulary of 157,184.
- Images and video: a tower of 27 layers. There is no audio.
- The original is an FP8 checkpoint of 566.65 GB. It has no draft layer. The drafter `inclusionAI/Ling-3.3-flash-dspark` is a
  checkpoint of its own, 12.86 GB.

Ling-3.2-flash (retired) had the same `model_type`. Ling-3.3 is identified by `index_compress_ratio > 1`, and Ling-3.2 configs are refused.

## Packages

| Package | On disk | Use |
| --- | --- | --- |
| [FITQ 2.0, 4 bits per weight](https://huggingface.co/wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw/tree/d2cce50ec4e5444227e3de2d3407719bfbc4fdba) | 267.085 GiB | closer to the original; needs Sparks |
| [FITQ 2.0, 2 bits per weight](https://huggingface.co/wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw/tree/f78b2e2ac20f2be625be2769e4263cfcb3ee728c) | 137.389 GiB | fits on two RTX without a Spark |

Some runs below used a third package, **the quick 2-bit encoding** (152.2 GB, not published). It served only to test the engine
before the packages were ready. Its answers and its quality don't stand for the published packages.

- The number of bits can differ from layer to layer, between the experts of a layer, and between an expert's two matrices (`gate_up` and `down`).
  The head has 8 bits. The vision matrices have 6 bits and are decoded to BF16 when they are loaded.
- `f_proj` and `g_proj` of the 63 KDA layers are stored as in the original, in FP8 with block scales (`block_float` in the manifest, feature
  `exact_block_float`; #1666), and run with the FP8 programs of the original. They take 4.23 GB on the cards.
- **The packages until 30 December 2026** had the same two matrices in BF16, 8.46 GB: `1c0a68c9df5c` with 4 bits and `b905f8354be8` with 2 bits.
  Only the first three weight files and the files that describe them differ. The older revisions still run. Earlier exploratory runs from
  27–30 December 2026 used those earlier packages unless a row names `d2cce50ec4e5` or `f78b2e2ac20f`; the 2026-12-31 `#1403` v10 hardware
  qualification section and official `standard-v2` fidelity table below use the pinned FP8-gate packages (`f78b2e2ac20f` and `d2cce50ec4e5`)
  with `dSpark @ 75169994ab63`.
- A package needs `cuteafd.json` with its source beside FITQ's own files, and `base_model: inclusionAI/Ling-3.3-flash` with
  `base_model_relation: quantized` in its `README.md`. The quality test refuses it otherwise.

## Layouts

1 or 2 RTX PRO 6000, alone or with 1 to 8 Sparks (automatic Spark selection keeps the default counts 1, 2 or 4; set `SPARK_COUNT` explicitly for 3, 5, 6, 7 or 8).

What `cuteafd plan` calculates for the published packages with 16 requests at once, `VISION=auto` and every other option at its
default (31 December 2026, commit `19ddc144bd`). **Calculated, not measured**; "layers" are the expert layers on the cards, of 68:

| Package | Layout | With [the drafter](#the-drafter), the default: layers, KV pool in tokens | `SPECULATOR=off`: layers, KV pool in tokens |
| --- | --- | --- | --- |
| 2 bits | 2 RTX | 68, 3,318,272 | 68, 5,235,712 |
| 2 bits | 2 RTX + 1 Spark | 67, 3,273,472 | 67, 5,639,168 |
| 2 bits | 2 RTX + 2 Sparks | 67, 3,272,704 | 67, 5,617,920 |
| 2 bits | 2 RTX + 4 Sparks | 67, 3,272,704 | 67, 5,578,240 |
| 2 bits | 1 RTX | does not fit | does not fit |
| 2 bits | 1 RTX + 1 Spark | 30, 2,333,184 | 36, 2,213,376 |
| 2 bits | 1 RTX + 2 Sparks | 30, 2,321,920 | 36, 2,202,368 |
| 2 bits | 1 RTX + 4 Sparks | 30, 2,299,392 | 36, 2,179,840 |
| 4 bits | 1 or 2 RTX without Sparks | does not fit | does not fit |
| 4 bits | 1 RTX + 1 Spark | does not fit | does not fit |
| 4 bits | 2 RTX + 1 Spark | does not fit | 40, 2,545,920 |
| 4 bits | 1 RTX + 2 Sparks | 15, 2,249,984 | 18, 2,532,864 |
| 4 bits | 1 RTX + 4 Sparks | 15, 2,227,712 | 18, 2,510,080 |
| 4 bits | 2 RTX + 2 Sparks | 36, 2,511,872 | 40, 2,525,440 |
| 4 bits | 2 RTX + 4 Sparks | 36, 2,511,872 | 40, 2,484,992 |

- With the packages until 30 December, six of these have [started with these defaults](#starts-with-every-option-at-its-default): 2 bits
  on 2 RTX alone and with 2 Sparks, 4 bits on 1 or 2 RTX with 2 or 4 Sparks. The four example configs are among them. A server measures its cards before it plans, so its pool was
  up to 0.3% larger than the plan.
- **Not started yet with a published package:** 2 bits on 1 RTX + 1 Spark and on 2 RTX with 1 or 4 Sparks, and 4 bits on 2 RTX + 1 Spark.
- Any count from 1 to 8 Sparks is accepted via `tp = gcd(N, 10)` and `ep = N / tp` (for example 3 -> EP3xTP1, 5 -> EP1xTP5, 6 -> EP3xTP2, 7 -> EP7xTP1, 8 -> EP4xTP2). Automatic selection without `SPARK_COUNT` stays on the default auto counts 1, 2 or 4; naming 3, 5, 6, 7 or 8 explicitly runs and emits an `[UNQUALIFIED_WORK]` warning until measured.
- 4 Sparks keep two contiguous halves (`0..256` and `256..512`, EP2xTP2), with each pair splitting every expert in half. Counts with `ep >= 3` interleave experts across groups (`e % ep`). 2 Sparks have half of every expert each.
- With two cards, both share the KDA heads and the MLPs, and each MLA layer lies whole on one of them (`ATTENTION_PLACEMENT=layers`,
  the only placement there). The first card has 5 of the 9, the embedding and the head. With the drafter and without Sparks it has 7
  of the 9, because the drafter takes room on the second card: [the drafter](#the-drafter).
- `RTX_EXPERT_LAYERS=auto` puts as many expert layers on the cards as fit, from layer 4 upwards. With `all` no Spark is started.

## The original FP8 checkpoint

`serve-ling33` also takes the snapshot of `inclusionAI/Ling-3.3-flash` itself, 566.65 GB. It is meant as the reference for the quality of the
packages, and for those with enough Sparks. **It has run in one layout, 2 RTX + 4 Sparks:** [results](#the-original-checkpoint-on-2-rtx-and-4-sparks).
Every other layout is only planned.

- No tensor is converted: the FP8 matrices run with the checkpoint's own scales, everything else in its BF16 or FP32.
- It needs its own programs in the build slot: the FP8 matrices of the core, and the expert packages `fp8-ling33` (layers 4 to 63) and
  `fp8-ling33_post10` (64 to 71) for the cards and, by number of Sparks, for the Sparks.
- It runs with 1 to 8 Sparks if they have the memory. Every Spark has a part of every expert. Where the 10 blocks of 128 rows
  don't divide evenly, as with 4 Sparks, the larger parts change from layer to layer.

What `cuteafd plan` calculates with every option at its default except where the table says so (29 December 2026, commit `f7a9eff61b`,
not measured), with the memory that our Sparks have free when idle. The Spark's memory is for a checkpoint that is read through the mount; a push
from SparkNest takes up to 0.6 GiB less while loading:

| Layout | With the drafter: layers on the cards, KV pool in tokens, most used on a Spark | `SPECULATOR=off`: the same |
| --- | --- | --- |
| 2 RTX + 4 Sparks | 17, 2,252,800, 100.5 GiB | 19, 2,415,360, 97.4 GiB |
| 2 RTX + 5 Sparks | 17, 2,252,032, 81.3 GiB | 19, 2,394,880, 78.3 GiB |
| 2 RTX + 6 Sparks | 17, 2,252,032, 69.3 GiB | 19, 2,375,168, 66.3 GiB |
| 1 RTX + 5 Sparks | 5, 3,321,088, 99.5 GiB | 7, 2,845,440, 96.5 GiB |
| 1 RTX + 6 Sparks | 5, 3,310,080, 84.5 GiB | 7, 2,834,432, 81.4 GiB |
| 1 RTX + 4 Sparks | does not fit | 8, 1,284,352, 116.3 GiB: only just fits, and not with a pool of 2,097,152 |
| 2 RTX + 3 Sparks | does not fit: the start names the Spark and what it lacks | does not fit |

- **The limit of weights per card (`--coordinator-weight-budget-gib`) decides how many layers two cards take.** `cuteafd plan` and the launcher
  use the memory of the card, 94.97 GiB, and so does a `serve-ling33` that is started by hand.
- A smaller KV pool leaves room for one more layer: 20 on two cards with 1,048,576 tokens and without the drafter.
- [The drafter](#the-drafter) has run with this checkpoint too: [results](#the-original-checkpoint-on-2-rtx-and-4-sparks).
- The cards run one of the two expert packages, so they can't hold layers of both groups. `RTX_EXPERT_LAYERS` with more than
  60 layers is refused, which no layout has room for anyway. That is so for the vendor's `config.json`; the lists in it that clamp
  layers could also be set otherwise.
- `EXL3_PREFILL` and `EXL3_DECODE` choose the arithmetic of a FITQ package and are refused here.

## Memory

Calculated from the shapes, with the default formats, over all cards together:

| What | Bytes |
| --- | --- |
| KV of one token, `fp8` | 5,904 for the records of the 9 MLA layers and 297 for their index: 6.1 GiB for 1,048,576 tokens |
| State of one running request, however long its text is | 273.5 MB with `f32`, 141.4 MB with `bf16` |
| One snapshot of the prefix cache | the same again, and the KV of its tokens |

So this model needs little KV per token, but every request and every snapshot has a large fixed part. `CONCURRENCY` and
`--kda-state` change it.

## Start it

Choose a [qualification config](../../examples/configs/README.md#families-under-qualification) and make its pinned
snapshot available before building. For example, on two RTX without Sparks, run

```sh
config=examples/configs/ling33-fitq2-2bpw-min.config
./wip.sh --slot ling33 --role coordinator --config "$config"
./run.sh --config "$config" --wip ling33
```

For Spark layouts, replace the hostnames and lane addresses and build with `--role both`.

The snapshots are not downloaded by the launcher. The launcher drafts with [the drafter](#the-drafter), so its checkpoint must be there
too; `SPECULATOR=off` serves without it:

```sh
nest hf download wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw --revision f78b2e2ac20f2be625be2769e4263cfcb3ee728c
nest hf download wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw --revision d2cce50ec4e5444227e3de2d3407719bfbc4fdba
nest hf download inclusionAI/Ling-3.3-flash-dspark --revision 75169994ab632375fed7c84011b090390ab04abc
```

[options.md](../options.md#ling-33-flash-serving) lists all options with their defaults.

## What differs from other models

| Setting | Here |
| --- | --- |
| `SPECULATOR` | `dspark`, also for `auto`: [the drafter](#the-drafter). `off` serves without it |
| `DRAFT_KV_CACHE` | `fp8` (default), `bf16`, `i8`: the drafter's rings, whatever `MLA_KV_CACHE` is |
| `DECODE_GRAPHS` | `off` by default. `on` and `auto` run the decode steps as CUDA graphs: [measured](#decode-graphs) on two RTX (1 to 2% faster in one pair without Sparks; nearly the same speed with 4 Sparks) and on [one RTX + 4 Sparks](#v10-hardware-qualification-2026-12-31-1403) (W1 capture `208.0 MiB` arena, `0` steady-state captures) |
| `VISION` | `auto` places the bundled tower on a Spark if possible, then tries an RTX card. If neither fits, or with `off`, the server accepts text only |
| `MLA_KV_CACHE` | `fp8` (default, confirmed by [paired A-B-A vs `i8`](#v10-hardware-qualification-2026-12-31-1403)), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8`, `i4m`, `i4m:i8`. The block formats `i4m` and `i4m:i8` have [run on two RTX](#block-formats-for-the-kv-records); their quality and speed were not measured. They need `DECODE_GRAPHS=off` or `auto`, `PREFILL_WAVES=1` and at most 64 `DECODE_ROWS` |
| `--kda-state` | `f32` (default) or `bf16`, for the recurrent states |
| `EXL3_PREFILL`, `EXL3_DECODE` | INT8 in the core and the experts. `exact` runs both in 16 bits. `core:exact` in prefill and `core:exact,rtx:int8` in decode run only the core in 16 bits |
| `PREFIX_PARTIAL` | `off`. A request goes on from a stored one only where a snapshot was taken, because the recurrent states exist only there |
| `EMBEDDING` | `gpu` |
| `DECODE_ROWS` | 64 by default, up to 128 with enough requests at once (`DECODE_ROWS=128` verified on 2 RTX with `dSpark`: `10/10` lossless and `938.98` agg tok/s live stress) |
| `PREFILL_WAVES` | 3 with Sparks, 1 without. The launcher takes 1 to 3, a `serve-ling33` started by hand up to 4 |
| `PREFIX_POINT_BOUNDARIES` | `0`. `auto` also keeps a snapshot in front of the first user message: [measured](#prefix-cache-and-shared-start) |

## The drafter

`inclusionAI/Ling-3.3-flash-dspark` proposes up to 5 tokens for each request, and the model checks them in its next step.
It is on by default for every layout and checkpoint of this model, and `SPECULATOR=off` turns it off.
[options.md](../options.md#the-drafter-of-ling-33-flash) says what it keeps, what it costs and what a snapshot holds of it.
On two RTX with the 2-bit test package, one pass took 2.4 ms for one request and 8.6 ms for 16 at once (one run, 28 December 2026, #1514).

Measured with the published 4-bit package and two Sparks on 28 and 29 December 2026, commit `e316867da2`: INT8, a KV pool of 1,048,576
tokens, no prefix cache, no vision, no decode graphs. In each of these jobs one start with and one without the drafter ran right after each
other. With 16 requests every client sent its next one at once, for 90 s. All requests together, in tokens per second:

| Layout | Requests at once | Without drafter | With drafter | Jobs |
| --- | --- | --- | --- | --- |
| 2 RTX | 16 | 192.9 | 257.9 (+34%) | #41178 |
| 1 RTX | 1: maths / code / chat | 32.9 / 33.0 / 32.8 | 74.0 / 66.7 / 50.2 | #41189 |
| 1 RTX | 16 | 121.8 | 175.9 (+44%) | #41189 |

The cards held 37 instead of 41 expert layers on two RTX and 16 instead of 19 on one.

Two earlier jobs with the same package on two RTX and two Sparks are **observations from different conditions, not a comparison**: they ran
hours apart on a busy machine (load average 68 and 72), and the answers had other lengths.

| Requests at once | #40476, without drafter | #40588, with drafter |
| --- | --- | --- |
| 1: maths / code / chat | 44.8 / 44.1 / 45.6 | 103.0 / 94.1 / 73.0 |
| 12, one batch | 158.4 (7,339 tokens) | 194.0 (7,398 tokens) |

The original checkpoint on 2 RTX and 4 Sparks wrote one long answer with 49.9 tokens/s with the drafter and 38.1 without it, one run each
([below](#the-original-checkpoint-on-2-rtx-and-4-sparks)).

Measured with the published 2-bit package on two RTX without Sparks on 29 December 2026, commit `d05d777358`, 425 W per card, job #41528:
every option at its default (INT8, prefix cache, image tower on a card, no decode graphs), `CONCURRENCY=40` for the last row, and one start
with and one without the drafter for 1 and 16 requests and for 40. Answers of up to 300 tokens without thinking, one run each, while the
machine was busy with other work. All requests together, in tokens per second:

| Requests at once | Without drafter | With drafter |
| --- | --- | --- |
| 1: maths / code / chat | 58.7 / 61.1 / 59.5 | 219.8 / 251.5 / 110.3 |
| 16 | 541.8 | 569.6 |
| 40 | 764.0 | 675.8 (-12%) |

At 16 requests the two starts wrote almost the same number of tokens (4,539 without and 4,535 with the drafter), but not the same
answers, so the difference is only a hint. The 40 requests were one batch of short answers, the same with and without the drafter,
and faster without it. With this package a queue that stays full was not measured; `SPECULATOR=off` is worth a try there.
These answers are shorter than those of the 4-bit package above and to other questions, so the tables don't compare the packages.

The three example configs with Sparks were measured with the same questions and settings on 29 December 2026, commit `d05d777358`, 425 W per card:
every option at its default, `CONCURRENCY=16`, and one start with and one without the drafter right after each other in each job. Answers of up
to 300 tokens, one run each, while the machine was busy with other work (load average 29 to 57 before the jobs). All requests together, in
tokens per second:

| Config, job | Requests at once | Without drafter | With drafter | Expert layers on the cards, without / with |
| --- | --- | --- | --- | --- |
| `ling33-fitq2-4bpw-min`, 1 RTX + 4 Sparks, #41608 | 1: maths / code / chat | 34.8 / 35.6 / 36.8 | 100.6 / 112.1 / 61.7 | 17 / 14 |
| | 16 | 189.9 | 236.5 | 17 / 14 |
| `ling33-fitq2-4bpw-max`, 2 RTX + 4 Sparks, #41610 | 1: maths / code / chat | 43.8 / 47.1 / 46.8 | 124.9 / 155.7 / 85.3 | 39 / 35 |
| | 16 | 269.8 | 319.2 | 39 / 35 |
| `ling33-fitq2-2bpw-max`, 2 RTX + 2 Sparks, #41611 | 1: maths / code / chat | 49.2 / 51.2 / 60.8 | 209.2 / 242.2 / 114.2 | 67 / 67 |
| | 16 | 532.4 | 568.9 | 67 / 67 |

These are the rates of one pair of starts for each config, **not the effect of the drafter alone**. What else differed:

- With 4 Sparks, the expert layers on the cards and all texts, also those of single requests. In #41610 the chat answer had 219 tokens
  without and 298 with the drafter.
- With 2 Sparks (#41611), the KV pool: 5,008,640 tokens without and 2,505,472 with the drafter. The layers and the three single texts were the same.
- With 16 requests at once, all 16 texts in each of the three pairs, and the tokens written: 4,574 and 4,642 in #41608, 4,563 and 4,638 in #41610,
  4,537 and 4,461 in #41611, without and with the drafter.

The configs differ in package and layout, so they can't be compared with each other either.

**Not measured with the drafter:** the 2-bit package on one RTX with Sparks, the 4-bit package with more than 16 requests at once, the 2-bit
package with more than 40, or with more than 16 with Sparks, and the 2-bit package with a queue that stays full.

What it costs in expert layers and KV pool is in the table under [Layouts](#layouts). With the 2-bit package on two RTX without Sparks,
the drafter takes the pool from about 5.2 to 3.3 million tokens. `SPECULATOR=off` brings it back. That is for 16 requests at once; with 48
the drafter leaves 2,255,104, and with 64 still 573,696. (With the package until 30 December it was 707,840 with 48, and from 53 on
this layout was refused with the drafter.)

A start is refused if a card uses more than its plan has charged. What the driver itself takes was measured in 137 starts from 26 to
29 December 2026: up to 8 MiB on one RTX, and on two up to 22 MiB without decode graphs and 24 with them. The plan keeps 16 MiB on one RTX without
graphs and 52 MiB on each card otherwise.

Planned for the published 2-bit package on two RTX without Sparks, 16 requests at once and the image tower on the first card (31 December
2026, commit `19ddc144bd`):

| | Without drafter | With drafter, `fp8` rings |
| --- | --- | --- |
| First card at its peak | 94.26 GiB | 94.26 GiB, 0.10 of it for the exchange with the drafter |
| Second card at its peak | 89.98 GiB | 91.33 GiB, 12.24 of it for the drafter |
| MLA layers on the cards | 5 and 4 | 7 and 2 |
| KV pool | 5,235,712 tokens | 3,318,272 tokens |

The experts stay divided evenly between the cards. The pool ends where one card is full, so the second card keeps only the
MLA layers 15 and 47 with their part of the pool. A plan of 28 December for the 2-bit test package without images showed what that
gains: 3,249,664 tokens with 7 and 2, 1,983,488 with 5 and 4. Without images the published package now gets 3,684,352.

7 and 2 is slightly slower than 5 and 4. Measured on 28 December 2026 with the 2-bit test package (jobs #39891 and #39981,
four starts with 7 and 2, three with 5 and 4, medians of the starts):

| | 5 and 4 | 7 and 2 |
| --- | --- | --- |
| Prefill of 22,000 tokens | 164.1 µs a token | 166.8 (+1.7%) |
| Decode, 1 request | 20.36 ms a round | 20.51 (+0.7%) |
| Decode, 16 requests, runs with 3,994 tokens of answers | 43.8 ms a round (8 runs) | 43.9 (4 runs) |
| Decode, 16 requests, runs with 3,921 tokens of answers | 47.5 ms a round (1 run) | 47.5 (6 runs) |

A round is one step in which the model checks the drafter's tokens. The texts of 16 requests at once vary between runs of the
same build, and the shorter set takes fewer but longer rounds, so the two sets are listed apart. Over all runs of 16 the median
round is 4.8% longer with 7 and 2, because more of those runs gave the shorter set. Where the extra time in prefill comes from
is not known.

A launch with Sparks keeps 5 and 4 with a drafter too: several prefill units are in flight there, and what 7 and 2 would cost
them has not been measured. On one RTX without Sparks the 2-bit package doesn't fit, without or with the drafter (59.4 and
71.6 GiB are missing while it loads).

## Check of a launch

`cuteafd ling33-golden` takes the engine options of `serve-ling33` and compares the launch with itself: several requests at once
against each alone, decode steps of 1, 8 and `DECODE_ROWS` rows, prefill units in flight against one after the other, reused slots,
rejected drafts, and requests that go on from a snapshot. It needs no reference and says nothing about how good the answers are.

With INT8 prefill, a prompt that is cut into other units, or packed with others, gets other logits. The check reports that and doesn't
fail. The 16-bit programs give the same bits only in units of up to 129 rows, so with `EXL3_PREFILL=exact` the check compares units of
that size and reports longer ones. With `i4m` and `i4m:i8` it only reports a prompt in two calls, because the last page of a call is
read before it has its final form.

## Quality against the original

`cuteafd bench fidelity run` compares a running server with the original on fixed texts, as for the other models. It reports KL and
how often both have the same top token.

```bash
cuteafd bench fidelity run --url http://127.0.0.1:8000 --arm ling33-2bit --tier standard --dump-dir DIR/standard --out standard.json
```

- `DIR` is the server's `PROBE_DUMP_ROOT`.
- `standard` scores 32 decode windows and 32 prefill windows (16,384 rows each) against the official family reference dataset
  `wrldsuksgo2mars/cuteafd-fidelity @ 050aa7a54658173bac5afe672bda524f599d4736` (`ling33-flash-v2_20261230_own-text-fp8-f32`,
  root `inclusionAI/Ling-3.3-flash @ dc830a57e4d00d675978946b7a48f33115a6af6c`). `quick` scores 8 decode windows.
- In prefill, a prompt is loaded in units of the usual size, and the scored rows follow in calls of 64 rows, or of
  `DECODE_ROWS` if that is more. So the test runs the prefill programs, but not at their largest size.
- The reference is the FP8 original computed in FP32, because there is no BF16 release.

**Official `standard-v2` `verdict()` results (2026-12-31, commit `ab9bb1beba`, `#1403`):** both pinned packages **PASS** decode and
prefill (`missing=0`, `non_finite=0`, `reasons=[]`, `scoring_policy=calibrated-generated`; context rows informational):

| Package (Layout) | Path | Policy Tier | Verdict | Gen Rows | Gen KL (limit) | Gen Top-1 (limit) | Gen Conf Top-1 (limit) | Gen Top-3 (limit) | Gen NLL / Ref | Ctx Rows | Ctx KL | Ctx Top-1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2bpw @ f78b2e2ac20f` (2 RTX) | Decode | `<3 bpw` | **PASS** | 11,177 | **0.040505** (≤0.08) | **94.77%** (≥90%) | **96.77%** (10,610 pos, ≥96%) | **99.72%** (≥97%) | 0.1793 / 0.1379 | 5,207 | 0.328379 | 85.02% |
| `2bpw @ f78b2e2ac20f` (2 RTX) | Prefill | `<3 bpw` | **PASS** | 10,806 | **0.043511** (≤0.08) | **94.32%** (≥90%) | **96.71%** (10,204 pos, ≥96%) | **99.66%** (≥97%) | 0.1890 / 0.1451 | 5,578 | 0.236243 | 85.66% |
| `4bpw @ d2cce50ec4e5` (1 RTX + 4 Sparks) | Decode | `3 to <4 bpw` | **PASS** | 11,177 | **0.011218** (≤0.06) | **97.35%** (≥93%) | **98.79%** (10,610 pos, ≥96%) | **99.96%** (≥97%) | 0.1468 / 0.1379 | 5,207 | 0.206418 | 88.82% |
| `4bpw @ d2cce50ec4e5` (1 RTX + 4 Sparks) | Prefill | `3 to <4 bpw` | **PASS** | 10,806 | **0.011058** (≤0.06) | **97.14%** (≥93%) | **98.68%** (10,204 pos, ≥96%) | **99.95%** (≥97%) | 0.1504 / 0.1451 | 5,578 | 0.116212 | 90.32% |

Earlier pre-publication checks (28–31 December 2026) ran against a **provisional** reference of 64 local texts that the model did not write
(27,107 scored rows, computed from the original in FP32), without the drafter and in INT8 unless the row says otherwise:

| Package | Path | Same top token | KL | Same top token where the reference is sure | Reference's token in the top 3 |
| --- | --- | --- | --- | --- | --- |
| 2 bits, 2 RTX | decode | 93.61% | 0.0412 | 98.17% | 99.28% |
| 2 bits, 2 RTX | prefill | 93.67% | 0.0412 | 98.14% | 99.34% |
| 2 bits, 2 RTX | prefill in 16 bits | 93.78% | 0.0414 | 98.18% | 99.36% |
| 2 bits, `f78b2e2ac20f`, 2 RTX | decode | 93.62% | 0.0412 | 98.13% | 99.35% |
| 2 bits, `f78b2e2ac20f`, 2 RTX | prefill | 93.67% | 0.0412 | 98.14% | 99.34% |
| Limits set before the run, 2 bits | | 90% | 0.08 | 98% | 99% |
| 4 bits, 2 RTX + 2 Sparks | decode | 96.60% | 0.0130 | 99.44% | 99.81% |
| 4 bits, 2 RTX + 2 Sparks | prefill | 96.61% | 0.0130 | 99.39% | 99.85% |
| Limits set before the run, 4 bits | | 93% | 0.06 | 98% | 99% |

- Jobs #39776 (2 bits, commit `2929ff49a7`) and #40476 (4 bits, commit `e316867da2`). The two runs had other layouts and other builds, but the
  same texts and the same reference.
- Both packages stayed within all limits. The 2-bit package held the one for sure tokens only narrowly.
- With 2 bits, code came out best (KL 0.021 in decode), long contexts worst (0.061). The text with the lowest share of
  same top tokens had 86.5% in decode, 85.4% in INT8 prefill and 87.5% in 16-bit prefill with 2 bits, and 92.4% in decode and in prefill with
  4 bits.
- INT8 and 16-bit prefill differ by about 0.1 point here.
- **These are no published quality scores.** They show that packages and engine work as intended, they don't compare with other models, and
  they don't qualify a package against the family's own reference.

- The two `f78b2e2ac20f` rows are from job #43230, 31 December 2026, commit `92db23302f`. The package with BF16 gates ran with the same build and
  settings on the same day (#43157) and gave the numbers of #39776 again. In prefill the new
  package gave the same KL in every row. In decode, over the texts with a 95% range: KL 0.0000 (-0.0006 to +0.0006), same top token
  +0.02 points (-0.14 to +0.18). Of 23,022 sure rows, 83 are right only with the new package and 93 only with the old one.

The original checkpoint was compared with the same texts: [97.3% and 0.0085 in decode](#the-original-checkpoint-on-2-rtx-and-4-sparks).

## What has run on hardware

Layouts that have run. "Defaults" means through `run.sh` with every option at its default:

| Checkpoint | Layout | What ran |
| --- | --- | --- |
| 2 bits, `f78b2e2ac20f` | 2 RTX | **v10 qualification (`#1403`):** defaults, official `standard-v2` fidelity, `spec_lossless_set` 10/10, live gateway/prefix-cache torture, paired A-B-A KV (`fp8` vs `i8`), `CONCURRENCY=64`, `DECODE_ROWS=128`; self-test with drafter (127/127) |
| 2 bits, `f78b2e2ac20f` | 1 RTX + 2 Sparks | self-test: all 129 compared cases equal, without and with the drafter; speed |
| 4 bits, `d2cce50ec4e5` | 1 RTX + 4 Sparks | **v10 qualification (`#1403`):** `ling33-golden` w/ `dSpark` (129/129 gated PASS), defaults, official `standard-v2` fidelity, `spec_lossless_set` 10/10, Spark-hosted image + video smoke, C1/4/8/16 + 8K prefill, 1-RTX `DECODE_GRAPHS=on` W1 capture (`208.0 MiB`, `0` steady-state captures) |
| 4 bits, `d2cce50ec4e5` | 1 RTX + 2 Sparks | speed |
| 2 bits (pre-FP8-gate) | 2 RTX + 2 Sparks | defaults, drafter |
| 2 bits (pre-FP8-gate) | 1 RTX + 2 Sparks | self-test, speed and loading, without the drafter |
| 2 bits (pre-FP8-gate) | 1 RTX + 4 Sparks | loading, eight requests and the prefix cache, without the drafter |
| 4 bits (pre-FP8-gate) | 1 RTX + 2 Sparks | defaults, loading, drafter, expert paging |
| 4 bits (pre-FP8-gate) | 2 RTX + 2 Sparks | defaults, quality, drafter |
| 4 bits (pre-FP8-gate) | 2 RTX + 4 Sparks | defaults, drafter, graphs |
| Original FP8 | 2 RTX + 4 Sparks | [see below](#the-original-checkpoint-on-2-rtx-and-4-sparks) |
| 2-bit test package | 2 RTX; 1 RTX + 1, 2 or 4 Sparks; 2 RTX + 4 Sparks | [with Sparks](#with-sparks), [graphs](#decode-graphs), [block formats](#block-formats-for-the-kv-records) |

### v10 hardware qualification (2026-12-31, #1403)

Measured on commit `ab9bb1bebaddfabe984fbcbcd5d39b0b3a2a3480` (clean worktree) with pinned packages `2bpw @ f78b2e2ac20f`,
`4bpw @ d2cce50ec4e5`, and `dSpark @ 75169994ab63`. Across every run: **0 new NVRM Xids**, **`other_bytes == 0`** on every
memory reconciliation record on every GPU and Spark, and **0 errors** in server logs (one benign `WARN` in `job1/armA/server.log`
during `engine-byte-exact` when a 1-token prefill probe truncated at `<tool_call>` with `reason="closing tag missing"`; all gateway
and tool cases passed). Final locked v10 release-smoke cards remain pending `#1625`.

#### 2bpw on 2× RTX PRO 6000 (0 Sparks, `ling33-fitq2-2bpw-min.config`)

- **Default start (`MLA_KV_CACHE=fp8`, `SPECULATOR=auto`, `VISION=auto`, `DECODE_GRAPHS=off`):** ready in `40s` (clean host) / `55s`;
  weight push `148.42 GB` main in `8.09s` (`18.36 GB/s` agg) + `12.86 GB` `dSpark` in `1.62s` (`7.95 GB/s`); 68/68 expert layers on
  2× RTX, vision on GPU 0, `dSpark` on GPU 1 (`13.28 GB`); KV pool **`3,320,832` tokens** (`51,888` pages × 64); `other_bytes == 0`.
- **Lossless speculation (`spec_lossless_set`):** **PASS 10/10** (bitwise token IDs and row hashes identical across all 10 cases).
- **Live gateway & prefix-cache qualification:** byte-exact replay `8/8` + `7/7` Ling-3.3 replay checks PASS; gateway replay & realtime
  conformance PASS; exact `1,048,576` / `1,048,577` HTTP 400 context-limit refusal, mid-prefill/decode cancel (3/3 each), and 4× stalled-reader
  backpressure (4/4 HTTP 200, 0 leaks) PASS; 60-request prefix-cache torture PASS (`17` parked mid-prefill cancels, `81` host restores /
  `22.6 GB`, `175` device + `52` host evictions, `0` lost/dead marks or restore failures).
- **Paired A-B-A KV comparison (`fp8-1 -> i8 -> fp8-2`, `dSpark` on, quiet host on `i8` and `fp8-2` at `425 W`):**

| Metric | `fp8-1` (A1) | `i8` (B) | `fp8-2` (A2, quiet) | `i8` vs A-B-A Mean | `i8` vs Quiet `fp8-2` |
| --- | ---: | ---: | ---: | ---: | ---: |
| KV pool | 3,320,832 tok | 3,245,312 tok | 3,320,832 tok | **-2.27%** | **-2.27%** |
| Quick fidelity (8 win / 2,157 gen) | **PASS** (KL `0.074418`, top1 `92.26%`, conf `96.07%`, top3 `99.17%`) | **FAIL** (KL `0.073912`, top1 `91.66%`, conf **`95.57% < 96.0%`**, top3 `99.12%`) | **PASS** (identical to A1) | `-0.50 pp` conf_top1 (FAIL) | `-0.50 pp` conf_top1 (FAIL) |
| `C=1` code / prose / json (tok/s) | 197.66 / 87.65 / 231.87 | 201.42 / 101.90 / 234.58 | 202.83 / 107.92 / 252.63 | +0.59% / +4.21% / -3.17% | -0.70% / -5.58% / -7.14% |
| `C=4` agg (per-stream med) | 274.23 (94.58) | 317.52 (92.79) | 285.36 (96.26) | +13.48% (-2.76% med) | +11.27% (-3.60% med) |
| `C=8` agg (per-stream med) | 451.45 (65.48) | 431.23 (62.37) | 473.42 (68.12) | **-6.75%** (-6.63% med) | **-8.91%** (-8.44% med) |
| `C=16` agg (per-stream med) | 614.99 (44.77) | 612.82 (42.97) | 638.31 (45.63) | **-2.21%** (-4.93% med) | **-3.99%** (-5.83% med) |
| `8K` prefill / `8K w/tail` (tok/s) | 5,951.33 / 5,771.95 | 5,900.62 / 5,777.38 | 5,778.42 / 5,649.84 | +0.61% / +1.16% | +2.11% / +2.26% |

  This confirms **`MLA_KV_CACHE=fp8`** as the shipping default (`+2.27%` larger KV pool, passed the quick fidelity check where `i8`
  missed `95.57%` vs `96.0%` on that single run, and faster at `C=8` outside the A1/A2 spread; `C=16` aggregate falls within the
  `615.0`–`638.3` A1/A2 spread with higher per-stream median on `fp8`).
- **`CONCURRENCY=64` (`SPECULATOR=off`):** PASS — ready `38s`, KV `3,332,352` tokens (`52,068` pages), `C=1` `57.95` → `C=2` `115.09` →
  `C=4` `218.91` → `C=8` `368.10` → `C=16` `545.42` → `C=32` `789.26` → **`C=64` `1,012.92` agg tok/s** (`16.18` per-req, `1,135.3 ms`
  TTFT, `0` errors); `8K prefill` `5,833.0` tok/s.
- **`DECODE_ROWS=128` (`CONCURRENCY=32`, `SPECULATOR=auto`):** PASS — ready `44s`, KV `2,782,976` tokens (`43,484` pages), `spec_lossless_set`
  **10/10 PASS**, live `C=24` × 96 tok stress `24/24` HTTP 200 (**`938.98` agg tok/s**, `21` steps in bucket `128` including `11` at exact
  `128` rows and `6` in bucket `96`).

#### 4bpw on 1× RTX PRO 6000 + 4 Sparks (`ling33-fitq2-4bpw-min.config`)

- **`ling33-golden` with `dSpark`:** **PASS — `129/129` gated PASS** (`137` total: `0` gated failures, `7` expected non-gated prefill
  split/pack KDA FP32 non-associativity rows, `1` skipped by design for mid-snapshot KDA restart).
- **Default start (`MLA_KV_CACHE=fp8`, `SPECULATOR=auto`, `VISION=auto`, `DECODE_GRAPHS=off`):** ready in `73s`, SparkNest group push
  `~287.3 GB` in `7.994s` (`~35.9 GB/s` cluster aggregate; `7.03`–`7.06 GB/s` per Spark, `55.83`–`55.84 GB` each; coordinator `63.95 GB`
  main + `12.86 GB` `dSpark` in `1.75s`), `15` expert layers on RTX + `53` across 4 Sparks, KV pool **`2,228,992` tokens** (`34,828` pages),
  Spark-hosted vision encoder (`admitted_bytes=1,695,081,800`, `media_loaded=true`), `other_bytes == 0` across all 15 reconcile records.
- **Spark-hosted image + video smoke:** **PASS** — still image `4729` (`2.10s`), exact repeat cache hit (`cached=216`, `1.68s`), MP4 video
  `Green` (`2.34s`; `encode_ms_p50=29.3 ms`, `p99=159.1 ms`, `0` timeouts/collisions).
- **Lossless speculation & serving throughput (`dSpark` on, `DECODE_GRAPHS=off`):** `spec_lossless_set` **10/10 PASS**; quick quality gate
  PASS (`KL = 0.017738`, `top1 = 96.06%`, `conf_top1 = 98.49%`, `top3 = 99.81%`); `C=1` code **`112.35`** / prose **`63.46`** / json
  **`127.56`** tok/s; `C=4` **`142.80`** (`41.25` med), `C=8` **`176.58`** (`26.40` med), `C=16` **`247.95`** (`18.23` med) agg tok/s;
  `8K prefill` **`5,850.66`** tok/s (`1.400s` TTFT), `8K w/tail` **`5,506.38`** tok/s.
- **1-RTX `DECODE_GRAPHS=on` W1 capture:** **PASS** — ready in `66s`, `1,386` execs / `27,839` nodes captured into **`208.0 MiB`**
  (`reserve = 538.0 MiB`, `soft_limit = 498.0 MiB`, `other_bytes == 0`), live `C=4` smoke `4/4` HTTP 200 (**`212.08` agg tok/s**),
  **`0` steady-state captures** (`1,950` verify hits, `0` misses/captures/eager runs/evictions).

### Starts with every option at its default

Six starts through `run.sh` on 29 December 2026, commit `d05d777358`, 16 requests at once: drafter, `VISION=auto`, prefix cache and automatic pool. All
answered text questions and a question about a picture correctly, took a repeated question from the prefix cache, and kept the cards within the plan.

| | 2 bits, 2 RTX (#41528) | 4 bits, 1 RTX + 2 Sparks (#41531) | 4 bits, 2 RTX + 2 Sparks (#41536) |
| --- | --- | --- | --- |
| Expert layers on the cards | 68 | 14 | 35 |
| KV pool, tokens | 2,882,560 | 2,152,448 | 2,540,544 |
| Time until ready, with push | 54 s | 87 s | 67 s |
| Image tower | first card | a Spark | a Spark |
| Proposed tokens accepted | 453 of 715 | 549 of 813 | 400 of 605 |
| Cards when ready, used of allowed | 94.84 of 94.87 and 93.25 of 93.35 GiB | 94.86 of 94.87 GiB | 86.94 of 86.98 and 94.76 of 94.87 GiB |

The three example configs with Sparks, unchanged except for hosts, addresses, card numbers, port and names:

| | `ling33-fitq2-4bpw-min`, 1 RTX + 4 Sparks (#41608) | `ling33-fitq2-4bpw-max`, 2 RTX + 4 Sparks (#41610) | `ling33-fitq2-2bpw-max`, 2 RTX + 2 Sparks (#41611) |
| --- | --- | --- | --- |
| Expert layers on the cards | 14 | 35 | 67 |
| KV pool, tokens | 2,127,872 | 2,540,544 | 2,505,472 |
| Time until ready, with push | 100 s | 85 s | 63 s |
| Image tower | a Spark | a Spark | a Spark |
| Proposed tokens accepted | 635 of 911 | 532 of 844 | 452 of 709 |
| Cards when ready, used of allowed | 94.86 of 94.87 GiB | 87.07 of 87.11 and 94.77 of 94.87 GiB | 86.90 of 86.94 and 94.77 of 94.87 GiB |
| Available on each Spark when ready | 59.2 to 61.3 GiB | 80.1 to 81.7 GiB | 110.4 and 112.1 GiB |

- On 1 RTX + 2 Sparks with 4 bits, 4.6 and 7.4 GiB of the Sparks' memory were still free. It is the tightest of the six layouts.
- It was not checked whether the weights were already in a sender's memory, so the times until ready are no cold loading times.
- **A Spark's reading at the start is no exact check of the plan.** It is how far the free main memory fell while the experts were loaded, and
  is compared with the bytes of the experts and their buffers. It leaves out the display memory that a Spark lends to its experts, up to
  2.0 GiB. It includes program code and the driver's tables, for which the plan keeps a separate reserve, and whatever else changed on that
  Spark in the meantime. How far a reading is off in total is not known. #41531 reported 106.20 and 105.78 of 106.52 GiB. In #41611 the single
  expert layer was too small to use the display memory, and one Spark read 1.03 of 0.99 GiB with and 1.10 without the drafter, the other
  0.90 and 0.69 with the same buffers.

### When texts repeat

Tested with the three single questions of the speed test (maths, code, chat) and its 16 parallel ones, only in the layouts named here:

- **One request at a time gave the same text whenever the expert layers on the cards were the same.** The three answers were identical with and
  without the drafter on 2 RTX + 2 Sparks with 2 bits (67 layers both times, #41611), between two identical starts on 2 RTX + 4 Sparks with 4 bits,
  and with and without decode graphs there (35 layers, #41610). Other questions and layouts were not tested for this.
- **With other layers on the cards the texts can differ.** With Sparks the drafter's memory can move expert layers from the cards to the
  Sparks. With 4 bits and 4 Sparks none of the three answers was the same with the drafter as without it (14 and 17 layers in #41608, 35 and 39 in
  #41610). A start without the drafter but with `RTX_EXPERT_LAYERS=14` and the same pool gave all three texts of the start with it (#41612).
- **Answers to requests that run at the same time can differ even between identical starts.** INT8 prefill packs the prompts that are waiting
  at that moment into one unit, and a prompt's logits depend on [what else is in its unit](#check-of-a-launch). Each prompt still reads only its
  own text and KV records. Of 16 parallel answers, none was the same in two identical starts (#41610), none with and without the drafter at 67
  layers (#41611), and all 16 in #41612 against #41608.

### Speed of the 2-bit package without the drafter

`SPECULATOR=off`, INT8, no decode graphs, a KV pool of 1,048,576 tokens, answers of 256 tokens at temperature 0, commit `e316867da2`, 28 and 29 December
2026. Tokens per second for each request, and for all together:

| Requests at once | 2 RTX (#41078, #41135, #41162) | 1 RTX + 2 Sparks (#41121) |
| --- | --- | --- |
| 1 | 61.5 | 41.9 |
| 8 | 45.0, together 360 | 22.1, together 177 |
| 16 | 36.2, together 580 | 15.8, together 251 |

The numbers under [the drafter](#the-drafter) come from other questions and other settings, so don't subtract one table from the other.

### Gates in FP8 against gates in BF16

The packages until 30 December 2026 (`f_proj` and `g_proj` in BF16) against today's, 1 RTX + 2 Sparks with the drafter, commit `92db23302f`: INT8, a KV
pool of 1,048,576 tokens, no prefix cache, no vision, no decode graphs, the questions of #41189. All requests together, in tokens per
second, the mean where a phase ran undisturbed in two starts:

| Package, job | Expert layers on the card | 1: maths / code / chat | 8 at once | 16 at once |
| --- | --- | --- | --- | --- |
| 2 bits, `b905f8354be8`, #43243 | 31 | 116.8 / 94.6 / 77.0 | 246.8 | 310.9 |
| 2 bits, `f78b2e2ac20f`, #43243 | 33 | 120.2 / 90.3 / 80.7 | 259.5 (+5.1%) | 326.6 (+5.0%) |
| 4 bits, `1c0a68c9df5c`, #43338 | 16 | disturbed | 141.2 | 180.0 |
| 4 bits, `d2cce50ec4e5`, #43338 | 17 | 72.8 / 64.6 / 54.5 | 142.7 (+1.0%) | 182.1 (+1.2%) |
| 4 bits, `1c0a68c9df5c`, #43426 | 16 | 74.8 / 67.3 / 50.5 | not run | 177.0 |
| 4 bits, `d2cce50ec4e5`, #43426 | 17 | 72.7 / 64.5 / 54.4 | 143.8 | 184.1 (+4.0%) |

- The difference is that of **the package and the one or two more expert layers that then fit on the card**, not of the FP8 programs
  alone. One card worked and the second stood idle.
- **2 bits:** four starts in the order old, new, new, old. Two starts of the same package were at most 1.6% apart with 8 and 16 requests.
- **4 bits:** the two jobs ran on different pairs of Sparks, so old and new are compared only within a job. #43338 had the same four
  starts; #43426 repeated what other work had disturbed, in the order old, new, old. The gain is small, and with 16 requests it rests on
  one undisturbed start of each package in each job: the new package was 1.2% faster in one and 4.0% in the other.
- A phase with more than 10% CPU pressure on the machine is left out: one of the 2-bit job, six of #43338 and one of #43426, which was
  repeated in the same start.
- The single requests are not a like-for-like comparison: the texts are sampled and differ between the packages, and the drafter's
  hits with them (code, old and new: 3.40 and 2.91 tokens a round with 2 bits, 3.46 and 3.06 with 4).

### Loading the published packages

For each Spark, or for each card if there are no Sparks. Files in one copy, spread over an NVMe drive of the machine with the cards and six Sparks, SparkNest
0.11.1, caches emptied before the start, 28 December 2026 (#41609: 29 December), one start for each number. How fast a push is depends on what else the sending machine
does, so the load average before the start is given where it was recorded:

| Package and layout | Way | Kept | Speed | Ready after | Job, commit |
| --- | --- | --- | --- | --- | --- |
| 2 bits, 2 RTX | push | 76 GB a card | 8.2 and 8.4 GB/s, load 44 | 30 s | #39776, `2929ff49a7` |
| 2 bits, 1 RTX + 2 Sparks | push | 38 GB | 4.4 GB/s, load 34 | not recorded | #40006, `aa5d72d987` |
| 2 bits, 1 RTX + 2 Sparks | mount | 38 GB, 62 GB read | 2.0 GB/s | not recorded | #39804, `34ea7de688` |
| 2 bits, 1 RTX + 4 Sparks | push | 19 GB | 2.8 to 2.9 GB/s, load 5; 2.3 GB/s, load 98 | not recorded | #41188 and #40428, `e316867da2` |
| 2 bits, 1 RTX + 4 Sparks | mount | 19 GB, 31 GB read | 1.2 GB/s | not recorded | #39805, `34ea7de688` |
| 4 bits, 1 RTX + 2 Sparks | push | 105 GB | 4.4 and 4.6 GB/s | 70 and 59 s | #40445 and #41151, `e316867da2` |
| 4 bits, 1 RTX + 2 Sparks | mount | 105 GB, 172 GB read | 1.8 GB/s | 106 s | #40445, `e316867da2` |
| 4 bits, 1 RTX + 4 Sparks | push | 52 GB | 3.6 GB/s, load 55 | 65 s | #41609, `d05d777358` |
| 4 bits, 1 RTX + 4 Sparks | mount | 52 GB, 86 GB read | 1.6 to 1.7 GB/s, load 45 | 81 s | #41609, `d05d777358` |

- The goals are 3 GB/s for each Spark with push and 2 GB/s from the mount. Push reaches its goal with 2 Sparks, and with 4 Sparks for the
  4-bit package; the 2-bit package just misses it there. The mount just misses its goal with 2 Sparks
  and clearly with 4.
- During one of these starts (#40445, push), one memory reading of a Spark was above what the start compares it with: 97.94 of 97.67 GiB. The repeat
  (#41151) stayed below it. [What such a reading leaves out](#starts-with-every-option-at-its-default).
- #41609 ran without the drafter and without images, with a KV pool of 1,048,576 tokens and 19 expert layers on the card.

### Decode graphs

`DECODE_GRAPHS=on` with the 2-bit test package on two RTX without Sparks, INT8, 27 to 29 December 2026:

| What | Result |
| --- | --- |
| Same numbers as without graphs | bit for bit with 1, 4, 8, 16, 32, 48 and 64 rows (#38752, `34da47663e`) |
| Speed without the drafter, one start each | 61.5 against 60.4 tokens/s for one request (+1.7%), 617.9 against 613.8 for 16 (+0.7%) (#38753, `34da47663e`) |
| Work of the CPU in one step | 10.0 instead of 19.4 ms (#38753) |
| Memory without the drafter | at most 144 MiB on a card; the plan now reserves 576 (#38962) |
| Memory with the drafter | 212 and 210 of 576 MiB for 1,491 and 1,470 graphs. None was recorded while serving (#39314) |
| With images, video and the shared start | works (#41049, `e316867da2`) |

The gain is small, for 16 requests within what one pair of starts can show, and comes from a single pair.

With Sparks: the published 4-bit package on 2 RTX + 4 Sparks, every other option at its default and so with the drafter, 35 expert layers on the
cards both times, 29 December 2026, commit `d05d777358`, 425 W per card, #41610. One start with and one without graphs, right after each other:

| | Graphs off | Graphs on |
| --- | --- | --- |
| 1 request: maths / code / chat, tokens/s | 124.2 / 153.5 / 86.8 | 124.3 / 151.4 / 87.1 |
| 16 requests at once, together | 311.5 tokens/s | 313.1 tokens/s |
| KV pool, tokens | 2,540,544 | 2,320,640 |
| Time until ready | 100 s | 118 s |
| Memory of the 3,423 graphs | none | 236 and 230 of the 576 MiB reserved on each card |

The three single texts were the same in both starts, but all 16 parallel answers differed (4,557 tokens without and 4,588 with graphs), so the
rates for 16 requests are not like for like. The start times are one reading each on a busy machine. The smaller pool comes from the memory that
the plan reserves for graphs. This pair shows no reason to turn graphs on, so they stay off by default. On 1× RTX + 4 Sparks (`4bpw @ d2cce50ec4e5`
with `dSpark`), W1 prewarm captured `1,386` execs / `27,839` nodes in `208.0 MiB` (`0` steady-state captures, `other_bytes == 0`;
[details](#v10-hardware-qualification-2026-12-31-1403)).

With the published 2-bit package and dSpark on 2 RTX without Sparks (v10.0.0, #45616), both cards kept their planned graph limits.
Each run completed 24 concurrent requests of 96 tokens with no verify graph misses or captures. All sizes below are in MiB.

| `DECODE_ROWS` | Peak graph memory, RTX 0 / RTX 1 | Soft limit per card | Reserve per card | Verify steps at exactly that row count |
| --- | --- | --- | --- | --- |
| 64 | 218 / 200 | 536 | 588 | 32 |
| 96 | 250 / 232 | 792 | 844 | 23 |

The 128-row check (#43739) ran with graphs off.

### Prefix cache and shared start

- With the published 4-bit package on 1 RTX + 2 Sparks, a repeated question of 3,368 tokens came completely from the cache, and a second turn reused
  3,368 of 3,402. Same text as without the cache (#40445, #41151). The 2-bit package on 1 RTX + 4 Sparks did the same (#40107).
- `PREFIX_POINT_BOUNDARIES=auto` also keeps a snapshot in front of the first user message, so a new conversation with the same system prompt
  reuses it. Measured with the 2-bit test package on two RTX: a second session took 12,311 of 12,337 tokens from the cache, and its first token
  came after 0.05 instead of 2.08 s (#41049, `e316867da2`). The first session lost nothing measurable (#38753). The default is still `0`.

### Block formats for the KV records

`MLA_KV_CACHE=i4m` and `i4m:i8` with the 2-bit test package on two RTX, without graphs, 27 December 2026, commit `0bc3eac3a1` (#38962): the self-test passed 127 of
127 cases with each. With `i4m`, 14 of 14 chat requests were answered, with all 6 expected words. **Not measured:** their quality, their speed, one
RTX, Sparks and long contexts.

### Images and video

With the 2-bit test package on two RTX (#38753, #41049) and the pinned 2-bit package on two RTX (`#1403`): still images were read correctly,
exact repeat images hit cache, and video was answered correctly. With the vision tower hosted on a Spark, still images passed across all Spark
default starts and both still images (`4729`, plus exact repeat cache hit) and MP4 video (`Green`) passed on 1× RTX + 4 Sparks with
`4bpw @ d2cce50ec4e5` ([results](#v10-hardware-qualification-2026-12-31-1403)).

### With Sparks

Runs of 27 December 2026 with **the 2-bit test package** (142 GiB), INT8 in prefill and decode, no drafter, no decode graphs.
34 of the 68 expert layers were on the cards, 38 to 71 on the Sparks. With two cards that was set by hand, because the server's own choice
leaves only one layer to 4 Sparks. The runs with 1 and 2 Sparks are of commit `34da47663e`, those with 4 of `34ea7de688`, which adds the
contiguous expert halves (EP2xTP2) of 4 Sparks. The machine that sent the package was busy with other work.

| | 1 RTX + 1 Spark | 1 RTX + 2 Sparks | 1 RTX + 4 Sparks | 2 RTX + 4 Sparks |
| --- | --- | --- | --- | --- |
| Self-test `ling33-golden`, compared cases that are equal | not run | 129 of 129 | 129 of 129 | 129 of 129 |
| Diagnostic against the FP32 reference: same most likely token in 64 rows, mean KL | not compared | 54, 0.103 | 56, 0.080 | not compared |
| Answers, and going on from the prefix cache | not run | yes | yes | yes |
| Memory of a Spark when ready, measured and charged | 69.6 of 70.4 GiB | 34.1 of 35.6 GiB | 16.1 of 17.9 GiB | 16.1 of 17.9 GiB |

- The diagnostic takes the last 64 prefill rows of one fixed prompt of 211 tokens. Its KL covers only the tokens that are in both top-1024
  sets, renormalized over them. It can show a fault in the engine, but only [generated rows](#quality-against-the-original) count for quality.
- 4 Sparks are two pairs with contiguous halves of the experts each (`0..256` and `256..512`). If all experts of a row lie in one pair, the first expert layer on the Sparks
  gives the same bits as with 2 Sparks.
- With 2 Sparks and 16-bit prefill, the same diagnostic gave 56 rows and 0.066.
- One start through `run.sh` with 1 RTX + 2 Sparks and `VISION=auto` had the image tower on a Spark. Three requests with pictures (two
  halves in two colours, twice, and a number) were answered correctly.

Loading was also timed in these runs, with SparkNest 0.11.0 and all files on one drive. Those times are replaced by the ones of
[the published packages](#loading-the-published-packages).

**Prefill units in flight** (#1446), for 1 RTX with FP8 key/value records. Cold prompts of ordinary text with 8,192 / 16,384 rows, one start
for each setting, median of 5 runs in rows per second:

| Units | 1 Spark | 2 Sparks | 4 Sparks |
| --- | --- | --- | --- |
| 1 x 4,096 | 2,773 / 2,754 | 3,140 / 3,134 | 3,616 / 3,652 |
| 2 x 4,096 | **3,844 / 3,838** | 4,481 / 4,465 | 4,580 / 4,512 |
| 3 x 2,752, the default with Sparks | 3,626 / 3,637 | **4,749 / 4,803** | **5,296 / 5,196** |
| 4 x 2,048 | 3,329 / 3,322 | 4,449 / 4,434 | 5,119 / 5,049 |

3 units were the best setting with 2 and 4 Sparks. With 1 Spark, 2 units were 6% faster. 3 stays the default with Sparks, unless
`PREFILL_WAVES` sets another number. Without Sparks, and with the block formats `i4m` and `i4m:i8`, it's 1.

### The original checkpoint on 2 RTX and 4 Sparks

Two jobs of 28 December 2026, commit `92757ea73c`, SparkInfer `1269efe2`: 20 expert layers on the cards and 48 on the Sparks, 4 requests at
once, a KV pool of 1,048,576 tokens, a weight limit of 94.97 GiB per card. No drafter, no decode graphs, no prefix cache, no vision.

| What | Result |
| --- | --- |
| Self-test `ling33-golden` | pushed: all 49 compared cases equal bit for bit. Mounted: 50 of 50, one of them that its outputs are those of the pushed start |
| Memory when ready | 92.25 GiB on the first card and 88.79 GiB on the second. The plan allowed 92.33 and 88.88 GiB |
| Time until ready | 98 to 101 s with push |
| Speed | 36 tokens/s for one request, 24.4 for each of four |
| Answers | 7 questions one by one and 4 at once in English, German and Chinese: all readable, all ended by themselves, every expected word there. In the first job one of them was cut off at its limit of 512 tokens |

Distance from the vendor's checkpoint computed in FP32, over 27,107 generated rows of 64 texts:

| Path | Same top token | KL | Same top token where the reference is sure | Reference's token in the top 3 |
| --- | --- | --- | --- | --- |
| Decode | 97.29% | 0.0085 | 99.57% | 99.90% |
| Prefill | 97.24% | 0.0091 | 99.46% | 99.89% |

**The reference texts are provisional: they are not the model's own answers.** So these numbers show that the engine computes the checkpoint
closely, but they are no published quality score, and they don't compare with other models.

Loading, for each Spark, with the 567 GB in one copy, spread over an NVMe drive of the machine with the cards and six Sparks (SparkNest 0.11.0).
Each Spark kept 96.7 GB. The machine with the cards was busy with other work:

| Route | Speed for each Spark | All four together |
| --- | --- | --- |
| Push | 2.57 to 2.67, 2.98 to 3.01 and 3.12 to 3.23 GB/s in three starts | 10.3 to 12.5 GB/s |
| Mount | 1.22 to 1.38 GB/s. Each Spark read 157 to 185 GB from the other hosts to keep 96.7 | 4.9 GB/s |

The mounted start missed the goal of 2 GB/s.

**With the drafter**, on the same day and in the same layout, commit `9ed83e218c`, SparkInfer `f515da0d`, 16 sequences and the plan's own pool and layers:

- 17 expert layers on the cards instead of 19. 1,291 of 2,047 proposed tokens were accepted. In one long answer the first proposed token was
  right in 129 of 192 rounds (67%), with 49.9 tokens/s, and 38.1 without the drafter and with 19 layers on the cards: one run each, no benchmark.
- The texts are the same with and without the drafter at the same placement; `auto` puts fewer expert layers on the cards with the drafter,
  and that can change the wording.
- One start through `run.sh` with the drafter and `VISION=auto` had the image tower on a Spark. Two texts and one picture with a question
  were answered correctly. A picture without a question was described correctly in the thought, which then reached the limit of 1,024 tokens.

**What has not run with this checkpoint:** any other layout, among them every one with 1 RTX or with more than 4 Sparks; layers 64 to 71 on a card;
a hit in the prefix cache and its restores; video; decode graphs; more than 16 requests at once; key/value records other than `fp8`.

The run with the drafter above still sent the drafter's rows through the model's head. Since #1501 the drafter's own head program reads the
checkpoint's BF16 head directly. It has run in one start with 2 RTX and 4 Sparks (29 December 2026, commit `b7cb1b64c0`): the texts of 8 of 8
single requests were identical to those of the start without the drafter.

The same start answered 16 different requests at once: every answer was readable, ended by itself and had the expected word. Their texts were not
compared with another run.

### Expert paging

`EXPERT_SWAP_BOUNDARY=static` (with and without `dSpark`) and `EXPERT_SWAP_BOUNDARY=on` (without `dSpark`) were
qualified on hardware on 30 December 2026 (#1571) with the published 4-bit package (`1c0a68c9df5c`) and drafter
(`75169994ab63`) on `1 RTX PRO 6000 + 2 Sparks`, `POOL_TOKENS=2,097,152`, `CONCURRENCY=8`, FP8 MLA KV, FP32 KDA
state, `DECODE_GRAPHS=auto`, SparkNest push, Spark commit `c5332314765f` (one run per arm: #42040 `off` ran on
coordinator commit `c5332314765f` with a different 2-Spark pair, while #42175 `static` / `on` / `static` + `dSpark`
and #42242 matched-budget `static` control ran on coordinator commit `af3ea9be6eb4`):

| Arm | Placement on RTX | Decode graphs (start -> end) | `C1` tok/s | `C4` agg tok/s | `C8` agg tok/s | 17.6K prefill tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `off` | 18 whole layers | 889 -> 889 | 33.08 | 74.80 | 98.08 | 3,055.5 |
| `static` | 10 pinned + 58 partial (3,417 experts, 60.84 GB) | 945 -> 945 | 33.03 | 71.83 | 95.81 | 3,081.1 |
| `on` | 10 pinned + 58 partial (3,412 experts, 60.80 GB) | 945 -> 945 | 33.10 | 87.01 | 117.48 | 3,102.6 |
| `static` + `dSpark` | 10 pinned + 58 partial (1,802 experts, 47.81 GB) | 1,421 -> 1,421 | 68.52 | 114.57 | 135.41 | — |

- Each arm is a single run; every arm reconciled with `other_bytes=0` on all 3 devices and 0 steady-state graph captures.
- Within `#42175` (same coordinator commit and Spark pair), `on` improved `C4` by `+21.1%` (`+21%`) and `C8` by
  `+22.6%` (`+23%`) over `static`; compared across the two jobs (`#42175` `on` vs `#42040` `off`), `C4` was `+16.3%`
  and `C8` was `+19.8%`. `on` committed 11,257 RDMA expert swaps with 0 link/starved/stalled failures, 0 quarantined
  slots, and 0 step-boundary stalls (`hit_rate=0.3433`, peak `0.3524`).
- Both 17.6K-token prompt needles passed in `off`, `static`, and `on`, and default thinking sanity passed in `on`.
- Strict `spec == decode` bitwise invariance for `static` + `dSpark` passed on a matched-budget `static` control
  (#42242, identical 1,802 cached experts and `47,806,549,776 B` arena): `4/4` (`C1`) and `8/8` (`C8`) byte-identical
  (`C4` differed, probably because HTTP arrival split prefill `1+3` vs packed `4`).
- **`on` with `dSpark`, 2-bit package: drafting changes no bit** (30 December 2026, #1651, 1 RTX + 2 Sparks, `VISION=off` and every
  other option at its default, INT8, 11,824 experts on the card). Every row that a draft step kept was decoded again without the drafter, on the expert
  map of that step. All 1,024 rows and all state were equal in every bit, over 242 steps with one or four requests, prompts of 40 to
  9,000 tokens and 3,540 swaps; 662 of 1,726 proposed tokens were kept (`ling33-golden --map-lossless`, #42854). Decoded once more
  after the next swaps, 13 of 16 requests gave other bits, so the check does see a changed map. Two runs with `on` may therefore
  give different texts. Speed was not measured.
- **`on` with `dSpark`, 4-bit package: the same result** (30 December 2026, #1659, same options, 1,569 experts on the card). All 1,024
  rows and all state were equal in every bit, over 223 steps and 3,095 swaps; 676 of 1,657 proposed tokens were kept (#42916). After the
  next swaps, 15 of 16 requests gave other bits. Speed was not measured.
- **Layers whose every expert is in the cache:** the card runs such a layer alone, in prefill and in decode, as it does with layers of
  `RTX_EXPERT_LAYERS` (#1775). It takes part in no swap. Prefill on the card needs a larger expert workspace there, and the plan reserves
  it only if it completes a layer that way. Otherwise every layer leaves at least one expert to the Sparks. `cuteafd plan --layout` and the
  log of the start say which of the two it is, its bytes and the complete layers. Neither FITQ 2.0 package completes a layer on one
  card: the cache gives every layer about as many experts. With 2 Sparks and 16 requests it has room for 29% of the 2-bit package's
  experts with the drafter and 39% without it, and for 59% with a pool of 65,536 tokens and one request.
- **Prefill of partly cached layers:** the Sparks compute all of it, and the card uses its experts of these layers in decode only. With
  the test switch [`EXPERT_PREFILL_ON_CARD=all`](../options.md) the card computes the prefill rows of the experts it holds, in INT8, and
  the Sparks the rest (#1685). The card's part and the shared expert are added in FP32 and rounded to BF16, and then the Sparks' part
  is added, as in decode. The switch takes card memory from the expert cache for the prefill programs of both activations and for one
  result of `PREFILL_ROWS` rows per prefill wave. It works on one card. On 1 RTX + 2 Sparks drafting on a changing expert map equals
  serial decode with it (`ling33-golden --map-lossless`, both packages), and the same prefill twice gives the same bits. Against the
  default the results differ about as much as with whole layers on the card. With the 4-bit package and `static` one prompt of 75,000
  tokens ran at about 4,170 instead of 3,970 tokens/s (5%). These runs were too short to heat
  the card up; NemoChonk lost speed only [under sustained prefill](nemochonk.md#expert-paging). How good the answers are has not been
  measured on a large set of texts.
- **Still emits `[UNQUALIFIED_WORK]`:** every other number of cards or Sparks.

### Distance from an FP32 reference

On a 21-token prompt with exact prefill, Ling-3.3-flash's hidden states differ from an FP32 reference by 3.8e-3 after layer 0 and
about 0.19 after the last layer (mean KL 0.026). FP32 with independent noise of 3.8e-3 per layer ends at a similar distance (0.18,
mean KL 0.027), and no single layer stands out.

### What is tested

As of 2026-12-31:

| Part | Tested on the CPU | On hardware |
| --- | --- | --- |
| Engine on 1 and 2 RTX, with stand-in kernels | order of the programs, buffers, rows and states | 2 RTX (`2bpw`): yes, up to `CONCURRENCY=64` and `DECODE_ROWS=128`. 1 RTX (`4bpw`): yes, with Sparks. See above |
| Memory plan | every layout above, against what the engine allocates | `other_bytes == 0` on every GPU and Spark across all `#1403` v10 qualification arms (2 RTX and 1 RTX + 4 Sparks) |
| Loading | the 2-bit package from the mount: experts in all of its 8 codes, core matrices in all 10, the head, the embedding, one `kv_a` and three vision matrices arrive as the converter's own reader decodes them | by push (`~35.9 GB/s` cluster agg on 1 RTX + 4 Sparks, `18.36 GB/s` on 2 RTX) and from the mount: yes |
| The original FP8 checkpoint | with small weights: what every card gets, by mount and by push, byte for byte; the order of the programs, their inputs and the sum of two cards. With the real sizes: plan, admission, and what a push sends to the cards and to 4 and 5 Sparks | 2 RTX + 4 Sparks: yes, by push and from the mount, see above. No other layout |
| Experts on Sparks | plan, admission and start against stand-in workers; the worker's own plan of the 2-bit package for 1, 2 and 4 Sparks | yes, with 1, 2 and 4 Sparks, see above |
| Expert paging (`EXPERT_SWAP_BOUNDARY`) | plan, admission, masked decode and unmasked prefill waves, prefill split between the card and the Sparks with `EXPERT_PREFILL_ON_CARD=all`, push pricing, `other_bytes=0` reconciliation, and warning matrix across 1..8 Sparks and `dSpark` | 4-bit package on 1 RTX + 2 Sparks (`static`, `static` + `dSpark`, `on` without `dSpark`); both packages on 1 RTX + 2 Sparks (`on` + `dSpark`, exactness only): [see above](#expert-paging). Other Spark counts emit `[UNQUALIFIED_WORK]` |
| Prefix cache on the cards and in main memory | snapshots, restores, eviction | yes: self-test restores, repeated questions/second turns, and 60-request host-offload/eviction torture PASS (`#1403`) |
| Self-test `ling33-golden` | all cases | `129/129` gated PASS on 1 RTX + 4 Sparks (`4bpw @ d2cce50ec4e5` with `dSpark`, `#1403`), and `127/127` / `129/129` on 2 RTX and 1 RTX + 2 Sparks (`2bpw @ f78b2e2ac20f`) |
| Rows scored for the quality test, in decode and prefill | every row once, at its position, by the right programs | **PASS** official `standard-v2` `verdict()` on both `2bpw @ f78b2e2ac20f` and `4bpw @ d2cce50ec4e5` against `wrldsuksgo2mars/cuteafd-fidelity @ 050aa7a54658` |
| Text answers & gateway | chat format, tool calls, constraints | yes: byte-exact replay (`8/8` + `7/7`), gateway replay, realtime conformance, context limits, and cancel/backpressure PASS (`#1403`) |
| Images and video | The server accepts still images and video with the tower loaded. CPU tests compared a paired clip against the original processor and vision tower | still images and video verified with tower on both RTX and Spark (`#1403`) |
| Decode graphs | every row bucket against steps without graphs, on one card and on two, with the programs of the CPU stand-in | 1 RTX + 4 Sparks (`208.0 MiB` W1 capture, `0` steady-state captures) and 2 RTX without Sparks and with 4: yes, [see above](#decode-graphs). Off by default |
| Drafter | rings and positions, rejected proposals, a request at the end of its context, snapshots that keep the rings, and the plan against what the server allocates on 1 and 2 RTX; all with stand-in kernels | `spec_lossless_set` `10/10` PASS on both 2 RTX (`2bpw`, `DECODE_ROWS=64` & `128`) and 1 RTX + 4 Sparks (`4bpw`), plus 2 RTX + 2 Sparks and 2 RTX + 4 Sparks (4bpw & original FP8): [the drafter](#the-drafter) |

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-4bpw-1rtx-4spark-ling33-fitq2-4bpw-min/report.svg"><img src="../../benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-4bpw-1rtx-4spark-ling33-fitq2-4bpw-min/card.svg" width="360" alt="Ling-3.3-flash-FITQ2-4bpw (FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5+FITQ fq5) (1× RTX)"></a> <a href="../../benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-4bpw-2rtx-4spark-ling33-fitq2-4bpw-max/report.svg"><img src="../../benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-4bpw-2rtx-4spark-ling33-fitq2-4bpw-max/card.svg" width="360" alt="Ling-3.3-flash-FITQ2-4bpw (FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5+FITQ fq5) (2× RTX)"></a> <a href="../../benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-2bpw-2rtx-ling33-fitq2-2bpw-max/report.svg"><img src="../../benchmarks/ling33/2026-12-31-smoke-ling-3-3-flash-fitq2-2bpw-2rtx-ling33-fitq2-2bpw-max/card.svg" width="360" alt="Ling-3.3-flash-FITQ2-2bpw (FITQ fq0p75+FITQ fq1+FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3) (2× RTX)"></a> |
