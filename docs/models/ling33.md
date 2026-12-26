# Ling-3.3-flash

`inclusionAI/Ling-3.3-flash` (`model_type` `bailing_moe_v3_vl`, text part `bailing_hybrid`, family `ling33`,
`cuteafd serve-ling33`), from FITQ 2.0 packages only.

**Status, 2026-12-27: written and tested on the CPU, not yet run on a card.** The server answers text requests in tests with stand-in
kernels. No speed and no quality has been measured, and no package has been published. Numbers on this page are read from the
checkpoint or calculated by the planner, and each section says which. [What has run on hardware](#what-has-run-on-hardware)
has the place for the first results.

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
| FITQ 2.0, 2 bits, quick encoding for the first start | 152.2 GB, the folder on disk | encoded; only for tests of the engine, its answers say nothing about quality |

- The code can differ from layer to layer, between the experts of a layer, and between an expert's two matrices (`gate_up` and `down`).
  The head has 8 bits. The vision matrices have 6 bits and are decoded to BF16 when they are loaded.
- The original FP8 checkpoint can't be served yet; it is planned for later.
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

There is no example config yet, because no package is published. The model runs from a build slot. These two settings are
needed, because the launcher's defaults ask for the drafter and for decode graphs, which the server refuses until it has them:

```bash
SPECULATOR=off
DECODE_GRAPHS=off
```

[options.md](../options.md#ling-33-flash-serving) lists all options with their defaults.

## What differs from other models

| Setting | Here |
| --- | --- |
| `SPECULATOR` | `off`. The server has no drafter yet |
| `DECODE_GRAPHS` | `off` |
| `VISION` | `auto` and `off` both serve text only, and requests with images are refused |
| `MLA_KV_CACHE` | `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8`. The block formats `i4m` and `i4m:i8` are refused |
| `--kda-state` | `f32` (default) or `bf16`, for the recurrent states |
| `EXL3_PREFILL`, `EXL3_DECODE` | INT8 in the core and the experts. The core can run in 16 bits (`core:exact`, and `core:exact,rtx:int8` in decode), the experts can't |
| `PREFIX_PARTIAL` | `off`. A request goes on from a stored one only where a snapshot was taken, because the recurrent states exist only there |
| `EMBEDDING` | `gpu` |
| `DECODE_ROWS` | 64 by default, up to 128 with enough requests at once |

## Check of a launch

`cuteafd ling33-golden` takes the engine options of `serve-ling33` and compares the launch with itself: several requests at once
against each alone, decode steps of 1, 8 and `DECODE_ROWS` rows, prefill units in flight against one after the other, reused slots,
rejected drafts, and requests that go on from a snapshot. It needs no reference and says nothing about how good the answers are.

With INT8 prefill, a prompt that is cut into other units can differ in the last bits. The check reports that and doesn't fail.

## Quality against the original

`cuteafd bench fidelity run` compares a running server with the original on fixed texts, as for the other models. It reports KL and
how often both have the same top token.

```bash
cuteafd bench fidelity run --url http://127.0.0.1:8000 --arm ling33-2bit --tier standard --dump-dir DIR/standard --out standard.json
```

- `DIR` is the server's `PROBE_DUMP_ROOT`.
- `standard` scores every text twice, in decode steps and in prefill calls. `quick` scores fewer texts, in decode steps only.
- **It can't run yet: the reference of the original is not published.** Until then the command stops with "no published fidelity
  dataset". `--tier full` takes a reference from a local file.
- In prefill, a prompt is loaded in units of the usual size, and the scored rows follow in calls of 64 rows, or of
  `DECODE_ROWS` if that is more. So the test runs the prefill programs, but not at their largest size.
- The reference is the FP8 original computed in FP32, because there is no BF16 release.

| Package | Layout | Decode: KL, same top token | Prefill: KL, same top token |
| --- | --- | --- | --- |
| 4 bits | | not measured | not measured |
| 2 bits | | not measured | not measured |

## What has run on hardware

As of 2026-12-27, nothing of the engine. The tests so far run on the CPU:

| Part | Tested on the CPU | On cards |
| --- | --- | --- |
| Engine on 1 and 2 RTX, with stand-in kernels | order of the programs, buffers, rows and states | not yet |
| Memory plan | every layout above, against what the engine allocates | not yet. To be filled in: memory in use against the plan |
| Loading | the 2-bit package from the mount: experts in all of its 8 codes, core matrices in all 10, the head, the embedding, one `kv_a` and three vision matrices arrive as the converter's own reader decodes them | not yet. To be filled in: seconds until ready, from the mount and by push |
| Experts on Sparks | plan, admission and start against stand-in workers; the worker's own plan of the 2-bit package for 1, 2 and 4 Sparks | not yet |
| Prefix cache on the cards and in main memory | snapshots, restores, eviction | not yet |
| Self-test `ling33-golden` | all cases | not yet. To be filled in: passed cases |
| Rows scored for the quality test, in decode and prefill | every row once, at its position, by the right programs | not yet |
| Text answers | the chat format | not yet. To be filled in: answers, speed |
| Images, video, drafter, decode graphs | not built into the server | |
