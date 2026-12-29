# Ling-3.3-flash

`inclusionAI/Ling-3.3-flash` (`model_type` `bailing_moe_v3_vl`, text part `bailing_hybrid`, family `ling33`,
`cuteafd serve-ling33`), from FITQ 2.0 packages or from the original FP8 checkpoint.

**Status, 2026-12-29.** Both published FITQ 2.0 packages have served text in development builds.
[Quality checks](#quality-against-the-original) used a provisional reference. Release qualification is pending.
**The original checkpoint has run on 2 RTX + 4 Sparks**, from [a push and from the mount](#the-original-checkpoint-on-2-rtx-and-4-sparks).
The other numbers on this page are read from the checkpoint or calculated by the planner, and each section says which.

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

| Package | Weights | State on 2026-12-28 |
| --- | --- | --- |
| [FITQ 2.0, 4 bits per weight](https://huggingface.co/wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw/tree/1c0a68c9df5c4274242aeceb5a975e1be661dd67) | 271.022 GiB on disk | Published, awaiting qualification |
| [FITQ 2.0, 2 bits per weight](https://huggingface.co/wrldsuksgo2mars/Ling-3.3-flash-FITQ2-2bpw/tree/b905f8354be8aada1c3989eeaea73f4137f017ef) | 141.326 GiB on disk | Published, awaiting qualification |
| FITQ 2.0, 2 bits, quick encoding for the first start | 152.2 GB, the folder on disk | encoded; only for tests of the engine. Its answers and its speed don't stand for the published packages |

- The code can differ from layer to layer, between the experts of a layer, and between an expert's two matrices (`gate_up` and `down`).
  The head has 8 bits. The vision matrices have 6 bits and are decoded to BF16 when they are loaded.
- A package needs `cuteafd.json` with its source beside FITQ's own files, and `base_model: inclusionAI/Ling-3.3-flash` with
  `base_model_relation: quantized` in its `README.md`. The quality test refuses it otherwise.

## Layouts

1 or 2 RTX PRO 6000, alone or with 1, 2 or 4 Sparks.

What `cuteafd plan` calculates for the 152.2 GB package with 2 bits, 16 requests at once, no vision, no drafter and every other option at its
default (calculated on 27 December 2026 at 8e16cd73c6, not measured):

| Layout | Expert layers on the cards, of 68 | KV pool, tokens |
| --- | --- | --- |
| 2 RTX | 68 | 4,473,600 |
| 2 RTX + 1 Spark | 67 | 4,877,056 |
| 2 RTX + 2 Sparks | 67 | 4,856,576 |
| 2 RTX + 4 Sparks | 67 | 4,816,640 |
| 1 RTX | does not fit | |
| 1 RTX + 1 Spark | 34 | 2,172,160 |
| 1 RTX + 2 Sparks | 34 | 2,160,896 |
| 1 RTX + 4 Sparks | 34 | 2,138,880 |

Two cards hold this package without a Spark. These estimates apply only to the quick encoding. The published 4-bit package has run on two RTX with two Sparks.

- Other numbers of Sparks are refused. With 6, neither the 512 experts nor their 1,280 rows can be divided evenly.
- 4 Sparks work as two groups with half of the experts each, and the two Sparks of a group have half of every expert. 2 Sparks
  have half of every expert each.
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

What `cuteafd plan` calculates without the drafter and with every other option at its default (28 December 2026, not measured), with the memory that our Sparks have free
when idle. The last column is for a checkpoint that is read through the mount; a push from SparkNest takes up to 0.6 GiB less while loading:

| Layout | Expert layers on the cards, of 68 | KV pool, tokens | Most used on a Spark |
| --- | --- | --- | --- |
| 2 RTX + 4 Sparks | 19 | 2,425,600 | 97.4 GiB |
| 2 RTX + 5 Sparks | 19 | 2,404,608 | 78.3 GiB |
| 2 RTX + 6 Sparks | 19 | 2,384,640 | 66.3 GiB |
| 1 RTX + 5 Sparks | 7 | 2,846,208 | 96.5 GiB |
| 1 RTX + 6 Sparks | 7 | 2,835,200 | 81.4 GiB |
| 1 RTX + 4 Sparks | 8 | 1,284,864 | 116.3 GiB: only just fits, and not with a pool of 2,097,152 |
| 2 RTX + 3 Sparks | does not fit: the start names the Spark and what it lacks | | |

- **The limit of weights per card (`--coordinator-weight-budget-gib`) decides how many layers two cards take.** `cuteafd plan` and the launcher
  use the memory of the card, 94.97 GiB, and so does a `serve-ling33` that is started by hand.
- A smaller KV pool leaves room for one more layer: 20 on two cards with 1,048,576 tokens.
- [The drafter](#the-drafter) runs with this checkpoint too: [results](#the-original-checkpoint-on-2-rtx-and-4-sparks). It takes the same memory of its
  card as with a FITQ package, so with it the plan has 17 layers on two cards (100.5 GiB on each of 4 Sparks) and 5 on one with 5 or 6 Sparks.
  1 RTX + 4 Sparks doesn't fit with it: that layout needs `SPECULATOR=off`.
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
The launcher drafts with [the drafter](#the-drafter), so its checkpoint must be there too:
`nest hf download inclusionAI/Ling-3.3-flash-dspark --revision 75169994ab632375fed7c84011b090390ab04abc`. `SPECULATOR=off` serves
without it.

[options.md](../options.md#ling-33-flash-serving) lists all options with their defaults.

## What differs from other models

| Setting | Here |
| --- | --- |
| `SPECULATOR` | `dspark`, also for `auto`: [the drafter](#the-drafter). `off` serves without it |
| `DRAFT_KV_CACHE` | `fp8` (default), `bf16`, `i8`: the drafter's rings, whatever `MLA_KV_CACHE` is |
| `DECODE_GRAPHS` | `off` by default. `on` and `auto` run the decode steps as CUDA graphs: planned and tested on the CPU only, not yet run on a card |
| `VISION` | `auto` places the bundled tower on a Spark if possible, then tries an RTX card. If neither fits, or with `off`, the server accepts text only |
| `MLA_KV_CACHE` | `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8`, `i4m`, `i4m:i8`. The block formats `i4m` and `i4m:i8` have not yet run on hardware. They need `DECODE_GRAPHS=off` or `auto`, `PREFILL_WAVES=1` and at most 64 `DECODE_ROWS` |
| `--kda-state` | `f32` (default) or `bf16`, for the recurrent states |
| `EXL3_PREFILL`, `EXL3_DECODE` | INT8 in the core and the experts. `exact` runs both in 16 bits. `core:exact` in prefill and `core:exact,rtx:int8` in decode run only the core in 16 bits |
| `PREFIX_PARTIAL` | `off`. A request goes on from a stored one only where a snapshot was taken, because the recurrent states exist only there |
| `EMBEDDING` | `gpu` |
| `DECODE_ROWS` | 64 by default, up to 128 with enough requests at once |

## The drafter

`inclusionAI/Ling-3.3-flash-dspark` proposes up to 5 tokens for each request, and the model checks them in its next step.
It is on by default for every layout and checkpoint of this model, and `SPECULATOR=off` turns it off.
[options.md](../options.md#the-drafter-of-ling-33-flash) says what it keeps, what it costs and what a snapshot holds of it.
On two RTX with the 2-bit test package, one pass took 2.4 ms for one request and 8.6 ms for 16 at once (one run, 28 December 2026, #1514).

Measured with the published 4-bit package and two Sparks on 28 and 29 December 2026, commit `e316867da2`: INT8, a KV pool of 1,048,576
tokens, no prefix cache, no vision, no decode graphs, one start with and one without the drafter for each row. All requests together,
in tokens per second:

| Layout | Requests at once | Without drafter | With drafter | Jobs |
| --- | --- | --- | --- | --- |
| 2 RTX | 1: maths / code / chat | 44.8 / 44.1 / 45.6 | 103.0 / 94.1 / 73.0 | #40476, #40588 |
| 2 RTX | 12 | 158.4 | 194.0 (+23%) | #40476, #40588 |
| 2 RTX | 16 | 192.9 | 257.9 (+34%) | #41178 |
| 1 RTX | 1: maths / code / chat | 32.9 / 33.0 / 32.8 | 74.0 / 66.7 / 50.2 | #41189 |
| 1 RTX | 16 | 121.8 | 175.9 (+44%) | #41189 |

The cards held 37 instead of 41 expert layers on two RTX and 16 instead of 19 on one. The original checkpoint on 2 RTX and 4 Sparks wrote
one long answer with 49.9 tokens/s instead of 38.1 ([below](#the-original-checkpoint-on-2-rtx-and-4-sparks)).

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
and faster without it. A queue that stays full was not measured; `SPECULATOR=off` is worth a try there. These answers are shorter than those of the table above and to other questions, so the two
tables don't compare the packages.

**Not measured:** the 2-bit package with Sparks, one RTX with 4 Sparks, the 4-bit package with more than 16 requests at once, more than 40
with any package, and a queue that stays full.

What it costs with every option at its default, planned at commit `7e2089c301` with the published packages and `VISION=auto`, not measured:

| Package and layout | Expert layers on the cards, without and with | KV pool in tokens, without and with |
| --- | --- | --- |
| 4 bits, 1 RTX + 2 Sparks | 17, 14 | 2,467,840, 2,147,840 |
| 4 bits, 1 RTX + 4 Sparks | 17, 14 | 2,445,312, 2,125,312 |
| 4 bits, 2 RTX + 2 Sparks | 39, 35 | 2,540,800, 2,534,144 |
| 4 bits, 2 RTX + 4 Sparks | 39, 35 | 2,500,352, 2,534,144 |
| 2 bits, 2 RTX | 68, 68 | 4,617,472, 2,876,416 |
| 2 bits, 2 RTX + 2 Sparks | 67, 67 | 5,000,448, 2,499,072 |

With the 2-bit package on two RTX without Sparks, the drafter takes the pool from about 4.6 to 2.9 million tokens. `SPECULATOR=off`
brings it back. That is for 16 requests at once; with 48 the drafter leaves 0.7 million. From `CONCURRENCY=53` on this layout starts
only with `SPECULATOR=off`, and the refusal says so.

A start is refused if a card uses more than its plan has charged. What the driver itself takes was measured in 137 starts from 26 to
29 December 2026: up to 8 MiB on one RTX and 24 MiB on two. The plan keeps 16 and 52 MiB for it.

Planned with the 2-bit test package on two RTX without Sparks and 16 requests at once (28 December 2026; the published
2-bit package gives the same with the drafter and 512 tokens less without it):

| | Without drafter | With drafter, `fp8` rings |
| --- | --- | --- |
| First card when ready | 94.26 GiB | 94.26 GiB, 0.10 of it for the exchange with the drafter |
| Second card when ready | 88.79 GiB | 93.19 GiB, 12.24 of it for the drafter |
| MLA layers on the cards | 5 and 4 | 7 and 2 |
| KV pool | 4,628,224 tokens | 3,249,664 tokens |

The experts stay divided evenly between the cards. The pool ends where one card is full, so the second card keeps only the
MLA layers 15 and 47 with their part of the pool. With 5 and 4 layers the pool would be 1,983,488 tokens, and 8.9 GiB of
the first card would stay unused.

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
them has not been measured. On one RTX without Sparks the 2-bit package doesn't fit, with or without the drafter (59.3 and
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
- `standard` scores one half of the texts in decode steps and the other half in prefill calls. `quick` scores fewer texts, in decode steps only.
- **It can't run yet: the reference of the original is not published.** Until then the command stops with "no published fidelity
  dataset". `--tier full` takes a reference from a local file and scores all its texts, with `--score-path decode` or `prefill`.
- In prefill, a prompt is loaded in units of the usual size, and the scored rows follow in calls of 64 rows, or of
  `DECODE_ROWS` if that is more. So the test runs the prefill programs, but not at their largest size.
- The reference is the FP8 original computed in FP32, because there is no BF16 release.

The published 2-bit package ran on two RTX alone (#39776) and the 4-bit package on two RTX and two Sparks
(#40476). Both runs compared decode and prefill on 27,107 generated rows from 64 local texts.
The reference was provisional. Neither run qualifies the package against the family dataset.

The original checkpoint itself has been compared with a **provisional** reference: [see below](#the-original-checkpoint-on-2-rtx-and-4-sparks).

## What has run on hardware

### The first answers

One run of the server on 27 December 2026, commit `1ec08acc19`: **the quickly encoded 2-bit package**, 2 RTX PRO 6000 without Sparks, all
68 expert layers on the cards, INT8 in prefill and decode, 4 requests at once, a KV pool of 1,048,576 tokens. **No drafter, no decode
graphs, no prefix cache.** These are first numbers of one run with few and short answers, not a benchmark:

| What | Result |
| --- | --- |
| Memory when ready | 81.45 GiB on the first card and 78.28 GiB on the second. The plan allowed 81.51 and 78.35 GiB |
| Time until ready | 100 s with push, while the machine was busy with other work |
| Speed, one request at a time | 38.2 tokens/s (611 tokens) |
| Speed, four requests at once | 39.7 tokens/s for each request (375 tokens in total) |
| Answers | 7 questions one by one and 4 at once, in English, German and Chinese: all readable, all ended by themselves. The 6 with an expected word contained it |
| The same question twice | the same text |
| Four at once against alone | 2 of 4 the same text. With INT8 prefill they don't have to be |

The speed says little about the finished model: the drafter is missing, and decode graphs were off.

### With Sparks

Runs of 27 December 2026 with **the quickly encoded 2-bit package** (142 GiB), INT8 in prefill and decode, no drafter, no decode graphs.
34 of the 68 expert layers were on the cards, 38 to 71 on the Sparks. With two cards that was set by hand, because the server's own choice
leaves only one layer to 4 Sparks. The runs with 1 and 2 Sparks are of commit `34da47663e`, those with 4 of `34ea7de688`, which adds the
expert halves of 4 Sparks. The machine that sent the package was busy with other work.

| | 1 RTX + 1 Spark | 1 RTX + 2 Sparks | 1 RTX + 4 Sparks | 2 RTX + 4 Sparks |
| --- | --- | --- | --- | --- |
| Self-test `ling33-golden`, compared cases that are equal | not run | 129 of 129 | 129 of 129 | 129 of 129 |
| Diagnostic against the FP32 reference: same most likely token in 64 rows, mean KL | not compared | 54, 0.103 | 56, 0.080 | not compared |
| Answers, and going on from the prefix cache | not run | yes | yes | yes |
| Memory of a Spark when ready, measured and charged | 69.6 of 70.4 GiB | 34.1 of 35.6 GiB | 16.1 of 17.9 GiB | 16.1 of 17.9 GiB |

- The diagnostic takes the last 64 prefill rows of one fixed prompt of 211 tokens. Its KL covers only the tokens that are in both top-1024
  sets, renormalized over them. It can show a fault in the engine, but only [generated rows](#quality-against-the-original) count for quality.
- 4 Sparks are two pairs with half of the experts each. If all experts of a row lie in one pair, the first expert layer on the Sparks
  gives the same bits as with 2 Sparks.
- With 2 Sparks and 16-bit prefill, the same diagnostic gave 56 rows and 0.066.
- One start through `run.sh` with 1 RTX + 2 Sparks and `VISION=auto` had the image tower on a Spark. Three requests with pictures (two
  halves in two colours, twice, and a number) were answered correctly.

Loading, for each Spark, with SparkNest 0.11.0 and all files on one NVMe drive of one host:

| Route | Layout | Kept by each Spark | Speed for each Spark |
| --- | --- | --- | --- |
| Push, cold | 1 RTX + 2 Sparks | 38 GB | 0.59, 0.67 and 0.78 GB/s in three starts |
| Mount, cold | 1 RTX + 2 Sparks | 38 GB | 1.4 GB/s; it read 62 GB to keep 38 |
| Push, 3% of the package still in the sender's memory | 1 RTX + 4 Sparks | 19 GB | 0.33 GB/s |

A push sends the card its 77 GB at the same time. The goals of 3 GB/s pushed and 2 GB/s mounted were missed. The drive was busy for less than
half of the time during the pushes, so it isn't the limit. The push is to be measured again with SparkNest 0.11.1 (#1432).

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
  right in 129 of 192 rounds (67%), with 49.9 tokens/s against 38.1 without the drafter: one run each, no benchmark.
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

### Distance from an FP32 reference

On a 21-token prompt with exact prefill, Ling-3.3-flash's hidden states differ from an FP32 reference by 3.8e-3 after layer 0 and
about 0.19 after the last layer (mean KL 0.026). FP32 with independent noise of 3.8e-3 per layer ends at a similar distance (0.18,
mean KL 0.027), and no single layer stands out.

### What is tested

As of 2026-12-28. With the quickly encoded 2-bit package, except for the row of the original checkpoint:

| Part | Tested on the CPU | On hardware |
| --- | --- | --- |
| Engine on 1 and 2 RTX, with stand-in kernels | order of the programs, buffers, rows and states | 2 RTX: yes. 1 RTX: yes, with Sparks. See above |
| Memory plan | every layout above, against what the engine allocates | yes, the cards and the Sparks stayed within the plan |
| Loading | the 2-bit package from the mount: experts in all of its 8 codes, core matrices in all 10, the head, the embedding, one `kv_a` and three vision matrices arrive as the converter's own reader decodes them | by push and from the mount: yes |
| The original FP8 checkpoint | with small weights: what every card gets, by mount and by push, byte for byte; the order of the programs, their inputs and the sum of two cards. With the real sizes: plan, admission, and what a push sends to the cards and to 4 and 5 Sparks | 2 RTX + 4 Sparks: yes, by push and from the mount, see above. No other layout |
| Experts on Sparks | plan, admission and start against stand-in workers; the worker's own plan of the 2-bit package for 1, 2 and 4 Sparks | yes, with 1, 2 and 4 Sparks, see above. Not yet compared with a card: layers 64 to 71, whose activation is limited |
| Prefix cache on the cards and in main memory | snapshots, restores, eviction | yes: the restores of the self-test, and a repeated question and a second turn on the server |
| Self-test `ling33-golden` | all cases | INT8, with prefix cache, 1 RTX + 2 or 4 Sparks and 2 RTX + 4 Sparks: all 129 compared cases equal bit for bit. 16-bit prefill: 29 of 34, because the check compared units of more than 129 rows. The check is corrected and hasn't run again |
| Rows scored for the quality test, in decode and prefill | every row once, at its position, by the right programs | both published packages with a provisional reference |
| Text answers | the chat format | yes, see above |
| Images and video | The server accepts still images and video with the tower loaded. CPU tests compared a paired clip against the original processor and vision tower | pictures: yes, see above. Video: not yet |
| Decode graphs | every row bucket against steps without graphs, on one card and on two, with the programs of the CPU stand-in | not yet; off by default |
| Drafter | rings and positions, rejected proposals, a request at the end of its context, snapshots that keep the rings, and the plan against what the server allocates on 1 and 2 RTX; all with stand-in kernels | 1 and 2 RTX with two Sparks and the 4-bit package, 2 RTX + 4 Sparks with the original checkpoint: [the drafter](#the-drafter) |
