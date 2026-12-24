# GLM-5.4

`zai-org/GLM-5.4` (`model_type` `glm_loop`, family `glm54`, `cuteafd serve-glm54`), from FITQ 2.0 packages only.

**Status, 2026-12-24: started and answered on hardware, but only with a package whose weights are all zero.** That shows
loading, memory and connections, not right answers. The engine has been compared with the reference on one RTX PRO 6000
with a small model of random weights. No package with the real weights exists yet, so there are no speed or quality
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

## Precision

The core and the experts run in INT8, in prefill and in decode. `EXL3_PREFILL=core:exact` and
`EXL3_DECODE=core:exact,rtx:int8` run the core of that phase in 16 bits. The experts have no 16-bit programs: asking for
them is refused. The head always runs in 16 bits. The server never goes back to 16 bits by itself, and logs at start
what each phase runs:

```text
GLM-5.4 activations in prefill: dense core INT8, routed experts INT8; LM head 16 bits
GLM-5.4 activations in decode: dense core INT8, routed experts INT8; LM head 16 bits
```

**Speed of INT8 decode depends on the build.** With other models in the build, as in a release, these matrices take
another route through the same kernel than in a build of GLM-5.4 alone: the attention output (two cards: 6 bits at every
row count, 8 bits up to 16 and from 49 rows; one card: 8 bits from 49 rows), and from 17 rows (6 bits) or 49 rows (8 bits)
the dense layers' down projection and, on one card, `q_b`. The kernel is built to give the same bits on every route.
What it costs is not measured yet (#1258), so say which build a speed was measured with.

**Replies of the Sparks** are BF16. `SPARK_DECODE_REPLY_FORMAT=fp8` or `nvfp4` compresses those of decode, with release
builds only. Tests of the expert programs on 2 and 4 Sparks, with made-up rows, compared the summed replies with BF16
ones: a row differs by at most 2.7% of its length with FP8, and by at most 14.6% with NVFP4, which cuts off values above
2,688. Their effect on the speed and the answers of a server hasn't been measured. Replies of prefill can't be
compressed, because INT8 prefill adds the experts up inside its own program: `SPARK_PREFILL_REPLY_FORMAT=fp8` or `nvfp4`
is refused.

## KV and prefix cache

- `MLA_KV_CACHE`: `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8`, and the block formats `i4m` and `i4m:i8`.
  The block formats need one RTX, `DECODE_GRAPHS=off` and `PREFILL_WAVES=1`, which is their default. Everything else is
  refused at the start. They have run on a card with a small model, not yet with GLM-5.4's weights.
- A request goes on from a stored one only where a snapshot was taken, because the second pass keeps just its last
  rows. `PREFIX_PARTIAL=on` is refused. Snapshots are taken at the end of the prompt and of the answer, and in front of
  the last two messages (`PREFIX_POINT_BOUNDARIES=2`, the default of `run.sh`). The first of those two is the end of a
  shared system prompt, so another question behind it doesn't compute it again.
- A snapshot takes 3.5 MB on one card with FP8 KV. `PREFIX_CACHE_MARK_MIB` limits those on the cards.
- The host cache is on: `HOST_CACHE_BYTES=auto` takes what the served contexts can fill, in whole chunks of 256 MiB,
  but at most a quarter of the host's memory, or of the container's limit, and at most 32 GiB. The smallest size is
  512 MiB, and `0` turns it off; then snapshots stay on the cards only. With it, every stored conversation gets the
  window of the second pass from there, also if all its pages are still on the card.
- With one card, four Sparks, 4 bits and images, the coordinator needs this much host memory by its plan, beside the 8 GiB
  that stay free: 13.6 GiB in a container of 40 GiB, where `auto` is 10 GiB and holds three conversations of 50,000
  tokens; 36.8 GiB with `HOST_CACHE_BYTES=32GiB`, which fits a container of 64 GiB. No server has started with 64 yet.

## Drafter

`Inferact/GLM-5.4-DFlash2` in revision `428b793910c9be5b32fe2113d88fd7c65943a44d`, seven tokens per draft, on by
default. With two cards it runs on the second one. `SPECULATOR=off` turns it off. The package's own draft layer isn't
used, and `TP2_DFLASH=on` is refused.

## Use of the experts

`EXPERT_USAGE=on` (default) counts which experts the rows of each layer go to, on the cards and on the Sparks, for the
console's `/experts` page and `/v1/stats`. The layers are the 78 physical ones, because an expert's weights exist once per
physical layer: the looped layers 26 to 53 count both passes in one row, so they have twice as many rows as the others.
The shared counters have no place to keep the passes apart. Rows of rejected drafts count, the server's first step
doesn't. The counters take 0.6 MiB on the first card and about 20 MiB on the host; `off` leaves them out of the plan and
the server.

## Limits

| Setting | Limit |
| --- | --- |
| `DECODE_ROWS` | 64, the default |
| `DECODE_GRAPHS` | `off`; `on` runs decode steps as CUDA graphs. What they gain is not measured yet |
| `EMBEDDING` | `gpu` |
| `L2_PREFETCH` | not supported |
| `PREFILL_PACKING` | one card only; two cards run each prompt on its own |

## Check of a launch

`cuteafd glm54-golden` takes the engine options of `serve-glm54` and compares the launch with itself, bit for bit:
four requests together against each one alone, one row per decode step against 8 and 64, one prefill unit in flight
against all of them, the end of the 128-row window, and a request against its continuation from a snapshot on the card
and from the host. Beside the logits it compares the records and index keys of the first pass and the window of the
second. It needs no reference; how good the answers are is the fidelity bench's question.

A prompt that is cut into other prefill units can differ in the last bits, because INT8 prefill rounds differently in
units of another size. The check reports that and doesn't fail.

## Which tokens the index selects

Only prompts of more than 2,048 tokens choose. A wrong choice in the second pass hardly moves the answers: with a test
prompt of 3,177 tokens it changes the log probabilities by at most 0.13, which is what rounding does as well. So the
server can write its lists to files, and a script compares them with the reference's:

```bash
CUTEAFD_DIAG_SELECTION_DUMP=/abs/empty/dir CUTEAFD_DIAG_SELECTION_DUMP_FROM=2048 ./run.sh --wip SLOT   # mount the folder
scripts/bench/glm54_selection_compare.py compare /abs/empty/dir REFERENCE.npz LIMITS.json
```

[options.md](../options.md) says what the files hold. The variable is off by default, and then nothing is read back and
nothing allocated. It needs `DECODE_GRAPHS=off`, the default, and works on one card and on two, in prefill and in decode,
with drafts on. Send one request at a time, because the files don't say whose row it is.

The script checks three things for every row that has to choose:

- A list of the first pass, and of the layers in front of the loop and behind it, is the reference's, up to rounding. The
  reference's scores come from `python/reference/families/glm54/selection.py`, on the CPU.
- A list of the second pass is exactly the one that the first pass has selected for this layer, and the last 128 rows.
  This needs no reference.
- All 49 files are there, each with the right source, and every row is in each of them.

**What rounding explains.** The server keeps the index's keys and queries in FP8, so its scores differ a little, and
tokens next to the cut change places. The limits come from the reference alone, before any server has written a list: it
ran with FP8 keys and queries as the server has them, and with 0.5 to 1% noise on the inputs of the INT8 matrices and 3 to 4%
on the FP8 keys and values. Misses are counted against those of a list drawn by chance, because just past 2,048 tokens
all lists are nearly the same. For the test prompt (1,132 rows, three layers with weights):

| List | Matching tokens, all rows | Worst row | Misses against chance, all rows | Worst row |
| --- | --- | --- | --- | --- |
| The reference with the server's rounding | 98.5 to 99.3% | 94.9% | 0.03 to 0.07 | 0.20 |
| Allowed (twice that) | | | 0.15 | 0.39 |
| List of the row before, of another layer, or one token off | 79.6 to 80.4% | 58.6% | 0.98 to 1.00 | |

One wrong row is noticed from about position 2,115 on; between 2,048 and there only many of them are.

**Status, 2026-12-25:** tested on the CPU only, with the real engine on stand-in kernels: one card with `fp8` and `i4m` KV, two
cards with `fp8`. No server has written its lists yet.

## What has run on hardware

As of 2026-12-24:

| Part | Card tests |
| --- | --- |
| Attention, index and loop programs | RTX PRO 6000 and Spark |
| Core and expert programs in INT8 | RTX PRO 6000 and Spark |
| Engine against the reference, small model, BF16 matrices and stand-in experts | one RTX PRO 6000 |
| Decode attention on an RTX 5090 (170 SMs, 24 programs of its own) | never |
| Core in 16 bits | 36 of its programs never |
| Small model going on from a snapshot on the cards, decode steps as CUDA graphs, FP8 and BF16 KV | one and two RTX PRO 6000: the same bits as without |
| Small model going on from the host cache | one and two RTX PRO 6000: the same bits, and missing parts are noticed. One card in every KV format, two cards in `fp8` and `i4:i8` |
| Compressed replies of the Sparks | expert programs on 2 and 4 Sparks with made-up rows; never in a server |
| The server on one RTX PRO 6000 and two Sparks, 3-bit package of the full size, all weights zero, images off | loads, answers prompts of up to 12,013 tokens and four requests at once; every device within 0.7 GiB of its plan |
| The server on one RTX PRO 6000 and four Sparks, 4-bit package of the full size, all weights zero, images on, 40 GiB container with 10 GiB of host cache | loads with the vision tower on a Spark, answers a prompt of 12,013 tokens, one with an image, and one that goes on from the host cache; the card within 0.1 GiB of its plan, the Sparks within 0.6 GiB by their free memory |
| The server on two RTX PRO 6000 and four Sparks, 4-bit package of the full size, all weights zero, images on, host cache off | loads with the vision tower on a Spark, answers a prompt of 12,013 tokens, one with an image, and one that goes on from a snapshot on the cards; both cards within 0.1 GiB of their plan. Several requests at once: not yet |
| The server with the real weights | not yet |
