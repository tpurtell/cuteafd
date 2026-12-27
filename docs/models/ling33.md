# Ling-3.3-flash

`inclusionAI/Ling-3.3-flash` (`model_type` `bailing_moe_v3_vl`, text part `bailing_hybrid`, family `ling33`,
`cuteafd serve-ling33`), from FITQ 2.0 packages or from the original FP8 checkpoint.

**Status, 2026-12-27: first text answers on two RTX, from a quickly encoded 2-bit package that is only for tests of the engine.** That run had
no drafter, no decode graphs, no prefix cache and no Spark: [what has run on hardware](#what-has-run-on-hardware). The quality has
not been measured, and no package has been published. **The original checkpoint is planned and tested on the CPU only.** The other numbers on this page are read from the checkpoint or calculated by the
planner, and each section says which.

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

Ling-3.2-flash has the same `model_type`. The two are told apart by `index_compress_ratio`, which only Ling-3.3 sets above 1.

## Packages

| Package | Weights | State on 2026-12-27 |
| --- | --- | --- |
| FITQ 2.0, 4 bits per weight | 287.2 GB, calculated by the converter's bit plan | being encoded |
| FITQ 2.0, 2 bits per weight | 147.7 GB, calculated by the converter's bit plan | being encoded in the same run |
| FITQ 2.0, 2 bits, quick encoding for the first start | 152.2 GB, the folder on disk | encoded; only for tests of the engine. Its answers and its speed don't stand for the published packages |

- The code can differ from layer to layer, between the experts of a layer, and between an expert's two matrices (`gate_up` and `down`).
  The head has 8 bits. The vision matrices have 6 bits and are decoded to BF16 when they are loaded.
- A package needs `cuteafd.json` with its source beside FITQ's own files, and `base_model: inclusionAI/Ling-3.3-flash` with
  `base_model_relation: quantized` in its `README.md`. The quality test refuses it otherwise.

## Layouts

1 or 2 RTX PRO 6000, alone or with 1, 2 or 4 Sparks.

What `cuteafd plan` calculates for the 152.2 GB package with 2 bits, 16 requests at once, no vision and every other option at its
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

Two cards hold this package without a Spark. The package with 4 bits has no numbers yet, because it isn't finished.

- Other numbers of Sparks are refused. With 6, neither the 512 experts nor their 1,280 rows can be divided evenly.
- 4 Sparks work as two groups with half of the experts each, and the two Sparks of a group have half of every expert. 2 Sparks
  have half of every expert each.
- With two cards, both share the KDA heads and the MLPs, and each MLA layer lies whole on one of them (`ATTENTION_PLACEMENT=layers`,
  the only placement there). The first card has 5 of the 9, the embedding and the head.
- `RTX_EXPERT_LAYERS=auto` puts as many expert layers on the cards as fit, from layer 4 upwards. With `all` no Spark is started.

## The original FP8 checkpoint

`serve-ling33` also takes the snapshot of `inclusionAI/Ling-3.3-flash` itself, 566.65 GB. It is meant as the reference for the quality of the
packages, and for those with enough Sparks. **Planned and tested on the CPU: it has not run on a card or a Spark yet.**

- No tensor is converted: the FP8 matrices run with the checkpoint's own scales, everything else in its BF16 or FP32.
- It needs its own programs in the build slot: the FP8 matrices of the core, and the expert packages `fp8-ling33` (layers 4 to 63) and
  `fp8-ling33_post10` (64 to 71) for the cards and, by number of Sparks, for the Sparks.
- It runs with 1 to 8 Sparks if they have the memory. Every Spark has a part of every expert. Where the 10 blocks of 128 rows
  don't divide evenly, as with 4 Sparks, the larger parts change from layer to layer.

What the planner calculates with every option at its default (27 December 2026, not measured). It takes 115 GiB for each Spark. The
last column is for a checkpoint that is read through the mount; a push from SparkNest takes up to 0.6 GiB less while loading:

| Layout | Expert layers on the cards, of 68 | Most used on a Spark |
| --- | --- | --- |
| 2 RTX + 4 Sparks | 18 | 99.5 GiB |
| 2 RTX + 6 Sparks | 18 | 67.9 GiB |
| 1 RTX + 5 Sparks | 8, or 7 with a KV pool of 2,097,152 tokens | 96.7 GiB |
| 1 RTX + 6 Sparks | 8, or 7 with a KV pool of 2,097,152 tokens | 81.6 GiB |
| 1 RTX + 4 Sparks | does not fit: the start names the Spark and what it lacks | |

- **What stops at 18 layers on two cards is not their free memory but the limit of 80 GiB of weights per card.**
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

There is no example config yet, because no package is published. The model runs from a build slot. The launcher asks
for no drafter unless `SPECULATOR=dspark` is set, which the server refuses until it has one.

[options.md](../options.md#ling-33-flash-serving) lists all options with their defaults.

## What differs from other models

| Setting | Here |
| --- | --- |
| `SPECULATOR` | `off`, also for `auto`. The server has no drafter yet |
| `DECODE_GRAPHS` | `off` by default. `on` and `auto` run the decode steps as CUDA graphs: planned and tested on the CPU only, not yet run on a card |
| `VISION` | `auto` places the bundled tower on a Spark if possible, then tries an RTX card. If neither fits, or with `off`, the server accepts text only |
| `MLA_KV_CACHE` | `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8`, `i4m`, `i4m:i8`. The block formats `i4m` and `i4m:i8` have not yet run on hardware. They need `DECODE_GRAPHS=off` or `auto`, `PREFILL_WAVES=1` and at most 64 `DECODE_ROWS` |
| `--kda-state` | `f32` (default) or `bf16`, for the recurrent states |
| `EXL3_PREFILL`, `EXL3_DECODE` | INT8 in the core and the experts. `exact` runs both in 16 bits. `core:exact` in prefill and `core:exact,rtx:int8` in decode run only the core in 16 bits |
| `PREFIX_PARTIAL` | `off`. A request goes on from a stored one only where a snapshot was taken, because the recurrent states exist only there |
| `EMBEDDING` | `gpu` |
| `DECODE_ROWS` | 64 by default, up to 128 with enough requests at once |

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

| Package | Layout | Decode: KL, same top token | Prefill: KL, same top token |
| --- | --- | --- | --- |
| 4 bits | | not measured | not measured |
| 2 bits | | not measured | not measured |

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

### Distance from an FP32 reference

On a 21-token prompt with exact prefill, Ling-3.3-flash's hidden states differ from an FP32 reference by 3.8e-3 after layer 0 and
about 0.19 after the last layer (mean KL 0.026). FP32 with independent noise of 3.8e-3 per layer ends at a similar distance (0.18,
mean KL 0.027), and no single layer stands out.

### What is tested

As of 2026-12-27. "Cards" is always the quickly encoded 2-bit package on two RTX:

| Part | Tested on the CPU | On cards |
| --- | --- | --- |
| Engine on 1 and 2 RTX, with stand-in kernels | order of the programs, buffers, rows and states | 2 RTX: yes, see above. 1 RTX: not yet |
| Memory plan | every layout above, against what the engine allocates | yes, both cards stayed within the plan |
| Loading | the 2-bit package from the mount: experts in all of its 8 codes, core matrices in all 10, the head, the embedding, one `kv_a` and three vision matrices arrive as the converter's own reader decodes them | by push: yes. From the mount: not yet |
| The original FP8 checkpoint | with small weights: what every card gets, by mount and by push, byte for byte; the order of the programs, their inputs and the sum of two cards. With the real sizes: plan, admission, and what a push sends to the cards and to 4 and 5 Sparks | not yet, neither cards nor Sparks |
| Experts on Sparks | plan, admission and start against stand-in workers; the worker's own plan of the 2-bit package for 1, 2 and 4 Sparks | not yet |
| Prefix cache on the cards and in main memory | snapshots, restores, eviction | not yet: a memory-pressure guard on the machine ended the self-test from outside, just before the restores |
| Self-test `ling33-golden` | all cases | INT8, without prefix cache: all 29 compared cases equal bit for bit. 16-bit prefill: 29 of 34, because the check compared units of more than 129 rows. The check is corrected and hasn't run again |
| Rows scored for the quality test, in decode and prefill | every row once, at its position, by the right programs | not yet |
| Text answers | the chat format | yes, see above |
| Images and video | The server accepts still images and video with the tower loaded. CPU tests compared a paired clip against the original processor and vision tower | No image or video requests tested on cards yet |
| Decode graphs | every row bucket against steps without graphs, on one card and on two, with the programs of the CPU stand-in | not yet; off by default |
| Drafter | not built into the server | |
