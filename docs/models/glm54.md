# GLM-5.4

`zai-org/GLM-5.4` (`model_type` `glm_loop`, family `glm54`, `cuteafd serve-glm54`), from FITQ 2.0 packages only.

**Status, 2026-12-24: not served on hardware yet.** Launch planning, the start and the engine's bookkeeping are tested
without a card. The kernels have card tests, and the engine has been compared with the reference on one RTX PRO 6000
with a small model of random weights. No package of the full model exists yet, so there are no speed or quality
numbers. [What has run on hardware](#what-has-run-on-hardware) says exactly how far each part is.

## The model

- 78 layers, of which 26 to 53 run twice, so a step goes through 106 layers. Weights and experts of the two passes are
  the same; keys and values are not.
- In the second pass a row attends to what the first pass selected and, beyond that, to its own last 128 rows.
- Attention is MLA with a sparse index (2,048 rows), positions are three-dimensional for images, 1M tokens of context.
- Experts: layers 3 to 77, 8 of 256 per token.
- Images: a 24-layer tower, 16 to 8,000 tokens per image. Video is refused.

## Checkpoints

FITQ 2.0 packages with a 6-bit (or plain 8-bit) core. The original BF16 checkpoint and the official MXFP8 one are
refused by name. The packages hold the vision tower; the drafter is a checkpoint of its own.

## Layouts

1 or 2 RTX PRO 6000 with 2 or 4 Sparks. These are the planner's numbers with FP8 KV, a 6-bit core and default settings,
**calculated, not measured**:

| Layout | Experts | KV pool, tokens | Expert layers on the cards |
| --- | --- | --- | --- |
| 1 RTX + 2 Sparks | 3 bits | 763,840 | 9 |
| 1 RTX + 2 Sparks | 4 bits | refused: each Spark lacks memory | |
| 1 RTX + 4 Sparks | 4 bits | 1,418,688 | 0 |
| 2 RTX + 2 Sparks | 4 bits | 815,360 | 25 |
| 2 RTX + 4 Sparks | 4 bits | 2,133,248 | 11 |

- One request can use at most the whole pool. On 1 RTX + 2 Sparks that is less than the 1M context.
- 0, 1, 3 and more than 4 Sparks are refused. The message says what helps: the package with 3-bit experts, 4 Sparks or
  a second RTX card.
- The pool comes first, up to 2M tokens; expert layers take what is left on the cards. The looped layers go first,
  because each of them saves two round trips to the Sparks per step. `RTX_EXPERT_LAYERS` sets their number.
- Two cards split the context (`ATTENTION_PLACEMENT=context`); `heads` and `layers` are refused.

## Start it

Example configs, all with a 6-bit core. The package names are placeholders until the packages are published:

| Experts | Min | Max |
| --- | --- | --- |
| 3 bits | [1 RTX + 2 Sparks](../../examples/configs/glm54-fitq2-3bpw-min.config) | [2 RTX + 4 Sparks](../../examples/configs/glm54-fitq2-3bpw-max.config) |
| 4 bits | [1 RTX + 4 Sparks](../../examples/configs/glm54-fitq2-4bpw-min.config) | [2 RTX + 4 Sparks](../../examples/configs/glm54-fitq2-4bpw-max.config) |

GLM-5.4 isn't qualified yet, so it starts from a build slot only, and `./run.sh` without `--wip` refuses it:

```bash
./wip.sh --slot SLOT --config examples/configs/glm54-fitq2-3bpw-min.config
./run.sh --config examples/configs/glm54-fitq2-3bpw-min.config --wip SLOT --dry-run
./run.sh --config examples/configs/glm54-fitq2-3bpw-min.config --wip SLOT
```

## Precision

The core and the experts run in INT8, in prefill and in decode. `EXL3_PREFILL=core:exact` and
`EXL3_DECODE=core:exact,rtx:int8` run the core of that phase in 16 bits. The experts have no 16-bit programs: asking for
them is refused. The head always runs in 16 bits. The server never goes back to 16 bits by itself, and logs at start
what each phase runs:

```text
GLM-5.4 activations in prefill: dense core INT8, routed experts INT8; LM head 16 bits
GLM-5.4 activations in decode: dense core INT8, routed experts INT8; LM head 16 bits
```

**Replies of the Sparks** are BF16. `SPARK_DECODE_REPLY_FORMAT=fp8` or `nvfp4` compresses those of decode, with release
builds only; neither has been measured. NVFP4 cuts off values above 2,688, FP8 does not. Replies of prefill can't be
compressed, because INT8 prefill adds the experts up inside its own program: `SPARK_PREFILL_REPLY_FORMAT=fp8` or `nvfp4`
is refused.

## KV and prefix cache

- `MLA_KV_CACHE`: `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8`. The block formats `i4m` and `i4m:i8` are
  refused.
- A request goes on from a stored one only where a snapshot was taken, because the second pass keeps just its last
  rows. `PREFIX_PARTIAL=on` is refused. Snapshots are taken at the end of the prompt and of the answer, and in front of
  the last two messages (`PREFIX_POINT_BOUNDARIES=2`, the default of `run.sh`). The first of those two is the end of a
  shared system prompt, so another question behind it doesn't compute it again.
- A snapshot takes 3.5 MB on one card with FP8 KV. `PREFIX_CACHE_MARK_MIB` limits those on the cards.

## Drafter

`Inferact/GLM-5.4-DFlash2` in revision `428b793910c9be5b32fe2113d88fd7c65943a44d`, seven tokens per draft, on by
default. With two cards it runs on the second one. `SPECULATOR=off` turns it off. The package's own draft layer isn't
used, and `TP2_DFLASH=on` is refused.

## Limits

| Setting | Limit |
| --- | --- |
| `DECODE_ROWS` | 64, the default |
| `DECODE_GRAPHS` | `off`: there are none yet |
| `EMBEDDING` | `gpu` |
| `EXPERT_USAGE`, `L2_PREFETCH` | not supported |
| `PREFILL_PACKING` | one card only; two cards run each prompt on its own |

## Check of a launch

`cuteafd glm54-golden` takes the engine options of `serve-glm54` and compares the launch with itself, bit for bit:
four requests together against each one alone, one row per decode step against 8 and 64, one prefill unit in flight
against all of them, the end of the 128-row window, and a request against its continuation from a snapshot on the card
and from the host. Beside the logits it compares the records and index keys of the first pass and the window of the
second. It needs no reference; how good the answers are is the fidelity bench's question.

A prompt that is cut into other prefill units can differ in the last bits, because INT8 prefill rounds differently in
units of another size. The check reports that and doesn't fail.

## What has run on hardware

As of 2026-12-24:

| Part | Card tests |
| --- | --- |
| Attention, index and loop programs | RTX PRO 6000 and Spark |
| Core and expert programs in INT8 | RTX PRO 6000 and Spark |
| Engine against the reference, small model, BF16 matrices and stand-in experts | one RTX PRO 6000 |
| Decode attention on an RTX 5090 (170 SMs, 24 programs of its own) | never |
| Core in 16 bits | 36 of its programs never |
| Two RTX cards, compressed replies of the Sparks | not yet |
| The server with a package of the full model | not yet |
