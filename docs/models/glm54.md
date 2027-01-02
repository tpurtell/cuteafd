# GLM-5.4

`zai-org/GLM-5.4` (`model_type` `glm_loop`, family `glm54`, `cuteafd serve-glm54`), from FITQ 2.0 packages only.

**Status, 2026-12-29** The [2bpw and 3.25bpw examples](#start-it) await qualification.
The K4 examples use 4-bit experts on one or two RTX PRO 6000 cards with four Sparks.
The quality test passed on one card and has yet to run on two. On two cards, one of nine image requests
received no answer (#1421). All 3-bit measurements below are historical results for a retired package.

**Quality** against the BF16 reference, generated tokens only, default settings (FP8 KV, INT8 in prefill and decode).
The limits, at least 93% and a KL of at most 0.06 (3 bits) or 0.05 (4 bits), were set before the runs:

| Package and layout | Phase | Generated tokens | Same top token | KL | |
| --- | --- | --- | --- | --- | --- |
| 3 bits, 1 RTX + 2 Sparks | decode | 12,169 in 31 texts | 95.1% | 0.031 | passed |
| 3 bits, 1 RTX + 2 Sparks | prefill | 10,287 in 30 texts | 94.5% | 0.036 | passed |
| 4 bits, 1 RTX + 4 Sparks | decode | 12,169 in 31 texts | 96.2% | 0.019 | passed |
| 4 bits, 1 RTX + 4 Sparks | prefill | 10,287 in 30 texts | 96.0% | 0.021 | passed |

An earlier quick check over 3,745 generated tokens gave 96.1% and 0.026 with 3 bits, 96.6% and 0.016 with 4 bits. It
covers fewer texts, so its numbers don't compare with these.

The engine has also been compared with the reference on one RTX PRO 6000 with a small model of random weights.
[What has run on hardware](#what-has-run-on-hardware) says exactly how far each part is.

## The model

- 78 layers, of which 26 to 53 run twice, so a step goes through 106 layers. Weights and experts of the two passes are
  the same; keys and values are not.
- In the second pass a row attends to what the first pass selected and, beyond that, to its own last 128 rows.
- Attention is MLA with a sparse index (2,048 rows), positions are three-dimensional for images, 1M tokens of context.
- Experts: layers 3 to 77, 8 of 256 per token.
- Images: a 24-layer tower, 16 to 8,000 tokens per image. Video is refused.

## Checkpoints

FITQ 2.0 packages with a 6-bit (`fq6`) or plain 8-bit (`plain8`) core on default builds. Other `rot_out=128` dense-core
codes (`fq0p5` through `fq5p5`) are opt-in via [`CUTEAFD_FITQ_DENSE_CODES`](../options.md#fitq-dense-core-codes)
(`fq0p5` through `fq1p75` are CPU-tested and offline-AOT-verified so far, not yet GPU-qualified in CuteAFD; stock
`fitq v2.0.1` `rot_out=1` `head`/`vision` packages and TP2 BF16 `shared_experts.down_proj` remain separate gaps). The
original BF16 checkpoint and the official MXFP8 one are refused by name. The packages hold the vision tower; the drafter
is a checkpoint of its own.

Ordinary snapshots load from the mount. In a SparkNest namespace the main checkpoint requires group push.
The push path needs one or two RTX cards and at least one routed layer assigned to the Sparks. Startup stops
if the group cannot form or commit, without retrying through the mount. Measured from one NVMe host:

| Package and layout | Way | Ready after | Experts per Spark |
| --- | --- | --- | --- |
| 3 bits, 1 RTX + 2 Sparks | push | 115 to 174 s; the slower ones beside other jobs on the NVMe host | 120.9 GB in 61 to 100 s |
| 3 bits, 1 RTX + 2 Sparks | mount | 131 to 138 s; 198 s beside other jobs on the NVMe host | 120.9 GB in 78 to 86 s; 113 and 131 s beside those jobs |
| 4 bits, 1 RTX + 4 Sparks | push | 198 to 231 s; 317 s while builds overloaded the NVMe host | 91.9 GB in 137 s (the start of 213 s) |
| 3 bits, 2 RTX + 4 Sparks | push | 174 s | 55.4 GB |
| 4 bits, 2 RTX + 4 Sparks | push | 193 s | 78.4 GB |

Loading onto two RTX cards through the mount has not been measured.

## Layouts

1 or 2 RTX PRO 6000 with 1 to 8 Sparks (2 or 4 Sparks are selected automatically when `SPARK_COUNT` is unset; 1, 3, 5, 6, 7 and 8 run via `tp = gcd(N, 16), ep = N / tp` when named explicitly with `SPARK_COUNT` and emit `[UNQUALIFIED_WORK]` until measured; memory admission sets the minimum for a given package). These are the planner's numbers for the 4-bit package with FP8 KV, a 6-bit core and default settings
(29 December 2026, commit `f7a9eff61b`), **calculated, not measured**:

| Layout | KV pool, tokens | Expert layers on the cards |
| --- | --- | --- |
| 1 RTX + 2 Sparks | refused: each Spark lacks memory | |
| 1 RTX + 4 Sparks | 1,422,528 | 0 |
| 2 RTX + 2 Sparks | 832,000 | 25 |
| 2 RTX + 4 Sparks | 2,150,272 | 11 |

- The runs on two cards described on this page were made while the plan charged 12 MiB per card for the driver. It now charges
  20 MiB there.
- 2 RTX + 2 Sparks is tight: the plan leaves 0.8 GB on a Spark while it loads. It has no example config and has not been started.
- The engine accepts 1 to 8 Sparks (2 or 4 are selected automatically when `SPARK_COUNT` is unset; 1, 3, 5, 6, 7 and 8 require explicit `SPARK_COUNT` and emit `[UNQUALIFIED_WORK]` until measured). Memory admission refuses counts that cannot fit the package (for example, 1 RTX + 1 or 2 Sparks for the 4-bit package); use more Sparks or a second RTX card.
- The pool comes first, up to 2M tokens; expert layers take what is left on the cards. The looped layers go first,
  because each of them saves two round trips to the Sparks per step. `RTX_EXPERT_LAYERS` sets their number; the pool then
  gets what is left. With it, 9 layers on 1 RTX + 4 Sparks leave a pool of 604,032 tokens
  and, calculated from the speeds below, save at most about a tenth of a step with four rows.
- Two cards split the context (`ATTENTION_PLACEMENT=context`); `heads` and `layers` are refused.

## Speed

Measured on 2026-12-26 and 27, once per layout, with a **build of GLM-5.4 alone**; a build with other models can differ
([why](#precision)). Default settings (FP8 KV, INT8, drafter and images on):

| | 3 bits, 1 RTX + 2 Sparks | 3 bits, 1 RTX + 4 Sparks | 4 bits, 1 RTX + 4 Sparks | 3 bits, 2 RTX + 4 Sparks | 4 bits, 2 RTX + 4 Sparks |
| --- | --- | --- | --- | --- | --- |
| One request: code | 28.5 tok/s | 48.6 tok/s | 42.1 tok/s | 60.6 tok/s | 50.5 tok/s |
| One request: prose | 25.5 tok/s | 34.3 tok/s | 32.0 tok/s | 36.2 tok/s | 30.5 tok/s |
| One request: JSON | 42.0 tok/s | 64.4 tok/s | 53.3 tok/s | 71.4 tok/s | 55.2 tok/s |
| 4 / 8 / 16 requests together | 43.4 / 61.7 / 80.5 tok/s | 73.6 / 96.3 / 123.2 tok/s | 54.8 / 75.7 / 97.0 tok/s | 77.4 / 102.8 / 128.3 tok/s | 60.6 / 77.4 / 95.4 tok/s |
| Prefill of 8K tokens | 1,948 tok/s | 2,405 tok/s | 2,159 tok/s | 2,662 tok/s | 2,681 tok/s |
| Time of a decode step, one request | 34.3 ms + 14.0 ms per row | 33.9 ms + 8.0 ms per row | 30.4 ms + 11.5 ms per row | 30.5 ms + 7.3 ms per row | 34.9 ms + 10.3 ms per row |

- To compare layouts, take the step times. The answers differ a little between layouts, and with them how many drafted
  tokens are accepted, which changes tok/s.
- The rows of a step are one plus the drafted tokens. The step times are fitted over 46, 9, 9, 3 and
  3 requests, so the last two are rougher.
- The card's power limit was 425 to 535 W in the first column and 425 W in the others, except for the later prefill runs
  in the second, where it rose to 600 W; the first of them ran at 425 W and reached 2,395 tok/s. On two cards the limit
  of each was between 350 and 490 W.
- A second run of the third column on 2026-12-27, at 425 to 600 W, gave the same decode speeds within 2% and 2,427 tok/s
  of prefill.

## Start it

The K4 examples use default settings and pin the
[4-bit package](https://huggingface.co/wrldsuksgo2mars/GLM-5.4-FITQ2-K4) to revision
`56c2f29778262b091d4d3301fa5a3486037de7a3`.

The [2bpw package](https://huggingface.co/wrldsuksgo2mars/GLM-5.4-FITQ2-2bpw) is pinned to `7ca84673ccba6d65e125d8b5fe0998dc9a3d120e`.

The [3.25bpw package](https://huggingface.co/wrldsuksgo2mars/GLM-5.4-FITQ2-3.25bpw) is pinned to `7b071cf34c70d23d9783f1adf40b6d1cd6ce5970`.

| Package | Layout | Config |
| --- | --- | --- |
| GLM-5.4-FITQ2-2bpw | 1 RTX + 2 Sparks | [min](../../examples/configs/glm54-fitq2-2bpw-min.config) |
| GLM-5.4-FITQ2-2bpw | 2 RTX + 4 Sparks | [max](../../examples/configs/glm54-fitq2-2bpw-max.config) |
| GLM-5.4-FITQ2-3.25bpw | 1 RTX + 4 Sparks | [1rtx-4spark](../../examples/configs/glm54-fitq2-3.25bpw-1rtx-4spark.config) |
| GLM-5.4-FITQ2-3.25bpw | 2 RTX + 4 Sparks | [max](../../examples/configs/glm54-fitq2-3.25bpw-max.config) |
| `GLM-5.4-FITQ2-K4`, experts at 4 bits | 2 RTX + 4 Sparks | [max](../../examples/configs/glm54-fitq2-k4-max.config) |
| `GLM-5.4-FITQ2-K4`, experts at 4 bits | 1 RTX + 4 Sparks | [1 RTX + 4 Sparks](../../examples/configs/glm54-fitq2-k4-1rtx-4spark.config) |

Release images from v10.0.0 on serve these configs with `./run.sh --config FILE`. v9.0.0 and older images refuse GLM-5.4. For a build
from the source tree, `wip.sh` reads the package to choose the expert programs, so the package has to be downloaded first:

```bash
./wip.sh --slot SLOT --role both --config examples/configs/glm54-fitq2-k4-1rtx-4spark.config
./run.sh --config examples/configs/glm54-fitq2-k4-1rtx-4spark.config --wip SLOT --dry-run
./run.sh --config examples/configs/glm54-fitq2-k4-1rtx-4spark.config --wip SLOT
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

**Speed of INT8 decode depends on the build.** With other models in the build, as in a release, these matrices take
another route through the same kernel than in a build of GLM-5.4 alone: the attention output (two cards: 6 bits at every
row count, 8 bits up to 16 and from 49 rows; one card: 8 bits from 49 rows), and from 17 rows (6 bits) or 49 rows (8 bits)
the dense layers' down projection and, on one card, `q_b`. The kernel is built to give the same bits on every route.
In a [single-rank TP2 projection microbenchmark](../release-testing.md#int8-decode-and-build-scope), the GLM-5.4-only
route was faster at 6 bits and slower at 8 bits for 1 and 16 rows. Record the build when reporting decode speed.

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
  rows. `PREFIX_PARTIAL=on` is refused. Snapshots are taken at the end of the prompt and of the answer, in front of the
  first user message if at least 1,024 tokens of tools and system prompt come before it, and in front of the start of the
  answer (`PREFIX_POINT_BOUNDARIES=auto`, the default, is the same as `1`; `0` turns both off). Another question behind
  the same system prompt reuses it. In a 3-bit test on one RTX and two Sparks with `auto`
  (#38409), a second session took 2.1 s instead of 7.4 s, and the first prompt with a new system prompt about 0.5 s
  longer. TJ decided on the numbers with two message boundaries (2.1 s instead of 7.3 s, 0.56 s longer) that it is on by
  default (Ask #428); [options.md](../options.md) says how both were measured and what was not.
- `PREFIX_POINT_BOUNDARIES=2` adds a snapshot in front of the last message. It helps if a long document stands in an
  earlier message and only the last question changes; recorded Claude Code sessions gained nothing from it.
- A snapshot takes 3.5 MB on one card with FP8 KV. `PREFIX_CACHE_MARK_MIB` limits those on the cards.
- The host cache is on: `HOST_CACHE_BYTES=auto` takes what the served contexts can fill, in whole chunks of 256 MiB,
  but at most a quarter of the host's memory, or of the container's limit, and at most 32 GiB. The smallest size is
  512 MiB, and `0` turns it off; then snapshots stay on the cards only. With it, every stored conversation gets the
  window of the second pass from there, also if all its pages are still on the card.
- With one card, four Sparks, 4 bits and images, the coordinator needs this much host memory by its plan, beside the 8 GiB
  that stay free: 13.6 GiB in a container of 40 GiB, where `auto` is 10 GiB and holds three conversations of 50,000
  tokens; 36.8 GiB with `HOST_CACHE_BYTES=32GiB`, which fits a container of 64 GiB. The 3-bit package has run on 1 RTX + 2
  Sparks in a container of 64 GiB, with `auto`, which is 16 GiB there. No server has started with `32GiB` yet.

**Tested on 2026-12-26** with the 3-bit package on 1 RTX + 2 Sparks, `PREFIX_POINT_BOUNDARIES=2` and
`scripts/qualify/qualify-prefix-cache.py`: four conversations of three turns (4,262 to 4,693 prompt tokens), then 60
requests at random, 36 of them cancelled. No problem: the same prompt again came whole from the cache with the same answer,
every next turn reused the prompt before it, and nothing leaked. All 60 cache hits since the server's start came from the host cache.

Compared with a server without a cache, all 12 turns and all 9 random requests that were compared gave another text. The
first turns were the same request on both servers; the later ones carry the differing answers along. The tool only
reports this. The cache cuts a prompt into other units, and units of another size run other programs
([what a cut changes](#what-a-cut-changes)); these replies were not traced to their cuts one by one. Neither kind of
unit is closer to the original.
Not run with this tool: the 4-bit package, two RTX cards, and other KV formats than FP8.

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

## Expert paging

`EXPERT_SWAP_BOUNDARY=static` or `on` ([options.md](../options.md)) keeps single experts of the Sparks' layers on the card, for
one RTX with 1 to 8 Sparks (`on`: 1, 2, 4 or 8). The looped layers get theirs first, because each of their experts serves two
passes per step. The default is `off`. With `on` and the drafter, on 1 RTX + 2 Sparks (2 bits) and 1 RTX + 4 Sparks (3.25 bits),
every row that a draft step kept equalled plain decode on the expert map of that step, while swaps changed the map
(`glm54-golden --map-lossless`, #1568). Its qualification isn't finished, so every start says `[UNQUALIFIED_WORK]`.

If the cache holds every expert of a layer, the card runs that layer alone, in prefill and in decode, as it does with layers
of `RTX_EXPERT_LAYERS` (#1775). Such a layer takes part in no swap. Prefill on the card needs a larger expert workspace there,
and the plan reserves it only if it completes a layer that way. Otherwise every layer leaves at least one expert to the
Sparks. `cuteafd plan --layout` and the log of the start say which of the two it is, its bytes and the complete layers.

By default the Sparks compute the whole prefill of the other layers, and the card uses its experts in decode only. With the test
switch `EXPERT_PREFILL_ON_CARD=all` the card computes the prefill rows of the experts it holds, in INT8, and the Sparks the
rest (#1685). The card's part and the shared expert are added in FP32 and rounded to BF16, and then the Sparks' part is added,
as in decode. A looped layer splits in both passes, and by the same experts: a prefill call, with all its units and passes, is
one step for the swaps of `on`. The switch takes card memory from the expert cache for the prefill programs and for one result
of `PREFILL_ROWS` rows per prefill wave; if that does not fit, the start has no expert paging. With `POOL_TOKENS=auto` on one
RTX the KV pool takes the free card memory, no expert is cached, and the switch brings nothing.

Measured with `static` on the 2-bit package, 1 RTX + 2 Sparks, with a fixed pool of 262,144 tokens and the same 3,626 experts
on the card in both starts. The rows are 768 tokens that the model wrote itself after three prompts of 6,982 to 13,237 tokens,
prefilled:

| Against `none` | KL | Same top token |
| --- | ---: | ---: |
| `all` | 0.0154 | 96.2% |
| `EXPERT_SWAP_BOUNDARY=off` with 21 whole layers on the card | 0.0096 | 97.3% |

Card and Sparks add the same products in another order, so `all` does not give the bits of `none`; two starts with `all` do
give the same bits. 768 rows show that nothing is grossly wrong, and are too few to judge quality.

`all` is a test switch, and here it makes prefill slower. Measured with the 2-bit package on 1 RTX + 2 Sparks, with
`EXPERT_SWAP_BOUNDARY=static`, a fixed KV pool of 262,144 tokens, and the expert cache at the size the start chose: 6,352
experts on the card with `none`, 6,293 with `all`. Two starts each, in the order `none`, `all`, `all`, `none`; mean, and the
lowest and highest start in brackets, in tokens per second:

| | `none` | `all` | Difference |
| --- | ---: | ---: | ---: |
| Prefill, 8K prompt (median of 6) | 2,340 (2,328 to 2,352) | 2,218 (2,214 to 2,222) | -5% |
| Prefill, 64K prompt (median of 2) | 2,191 (2,165 to 2,218) | 1,830 (1,830 to 1,831) | -16% |
| Prefill, three 16K prompts beside 1 running request | 2,098 (2,096 to 2,099) | 1,895 (1,880 to 1,910) | -10% |
| Decode of that request meanwhile (estimate) | 5.9 (5.9 to 5.9) | 5.5 (5.3 to 5.7) | -7% |
| Prefill, three 16K prompts beside 8 running requests | 2,038 (2,029 to 2,047) | 1,791 (1,783 to 1,798) | -12% |
| Decode of the 8 together meanwhile (estimate) | 15.6 (15.6 to 15.6) | 16.6 (16.4 to 16.8) | +6% |
| Decode of 1 request (estimate) | 44.6 (one start) | 43.9 (43.9 to 44.0) | -1.5% |
| Decode of 8 requests together (estimate) | 113.3 (one start) | 116.8 (116.0 to 117.6) | +3% |

Prefill is the prompt's tokens divided by the time to the first token. The rows with 16K prompts use three prompts of about
16K tokens, one after another. The decode rows are estimates: the test kept only the length of each piece of streamed text, and
spread a request's token count over its text by length. It did not compare the output of `none` and `all`. The last two rows also
rest on one start with `none`. The other does not count, because the host's CPU was under pressure; it gave 43.3 and 111.4. So
they do not show whether `all` changes the speed of decode. These are not figures of the default setup: that has no expert
paging, and with `POOL_TOKENS=auto` no expert would be cached here.

## Limits

| Setting | Limit |
| --- | --- |
| `DECODE_ROWS` | up to 128, or 64 with `i4m` KV; the default is 64 |
| `DECODE_GRAPHS` | `off`; `on` runs decode steps as CUDA graphs. Their effect on speed is inconclusive. One pair of starts with the 3-bit package on one RTX and two Sparks (#38425), on against off: 31.50 against 31.52 tok/s with one request at a time, as the average of code, prose and JSON; 80.8 against 79.5 tok/s with 16 together, where the card's power limit averaged 513 against 550 W, more apart than the 5% allowed beforehand. 13 fixed requests gave the same answers. Other layouts are not measured. That run reserved 342 MiB on the card. See [current reserves](../options.md#glm-54-serving) |
| `EMBEDDING` | `gpu` |
| `L2_PREFETCH` | omit this key. The launcher rejects even `off` |
| `PREFILL_PACKING` | one card only; two cards run each prompt on its own |

## Check of a launch

`cuteafd glm54-golden` takes the engine options of `serve-glm54` and compares the launch with itself, bit for bit:
four requests together against each one alone, one row per decode step against 8 and 64, one prefill unit in flight
against all of them, the end of the 128-row window, and a request against its continuation from a snapshot on the card
and from the host. Beside the logits it compares the records and index keys of the first pass and the window of the
second. It needs no reference; how good the answers are is the fidelity bench's question.

**A prompt that is cut into other prefill units gives other logits**, and by more than the last bits. The check reports
such cuts and doesn't fail on them. Each call runs its last 40 rows as a unit of their own, so in the two-call runs the
40 rows before the cut are in a small unit and in the one-call run in a large one. A prompt of 96 tokens cut at row 31
gives the same bits.

**The largest difference in a logit says nothing about the answer.** The check compares the last 40 rows of the prompt,
and how far they move depends on the tokens in `--tokens`. In one start per package (2 January 2027, 2 bits on 1 RTX + 2
Sparks, 3.25 bits on 1 RTX + 4 Sparks), a prompt of 8,296 tokens was cut at rows 4,096 and 4,127:

| The 40 rows | Package | Largest difference in a logit | KL | Same top token |
| --- | --- | --- | --- | --- |
| the built-in made-up tokens | 2 bits | 0.8 and 0.7 | 0.002 and 0.003 | 95% and 90% |
| | 3.25 bits | 0.9 and 1.0 | 0.003 and 0.002 | 100% and 98% |
| Python code in the prompt of a coding agent | 2 bits | 23.8 and 26.0 | 9.1 and 9.6 | 28% and 23% |
| | 3.25 bits | 22.3 and 21.0 | 8.1 and 7.3 | 18% and 13% |

**Inside a prompt GLM-5.4 is confident, and in each run of another token.** In the code above, the one call gives its top
token a median probability of 0.6. In none of the 40 rows is that the next token of the text; often it is a word of the
task, such as "month", "December" or "tests". After a cut the model is about as confident, but in 75% (2 bits) and 85%
(3.25 bits) of the rows of another token. There is no pattern by line ends, indentation or repeated tokens. On the made-up
tokens no token gets more than 2.5%, so the KL stays small. The original doesn't predict prompts well either: in the
standard quality test its loss is 3.6 to 4.0 there and 0.3 on its own answers.

No reply is sampled from those rows, and the answer behind them is stable: closed with a user question and the start of the
answer, the same 8,296 tokens gave answers with a KL of 0.002 and the same top token in 99.3% and 100% of the rows, however
the prompt was cut ([more](#what-a-cut-changes)). The check's line gives the KL and how many rows keep their top token, too.

### What a cut changes

Measured with the 3-bit package on 1 RTX + 2 Sparks, FP8 KV, INT8 in the core and the experts (2026-12-27).

**A cut doesn't change what a row attends to.** A prompt of 3,226 tokens cut every 64 rows, every 37 rows, or at row 31
and then every 64 gave the same bits in all 65 logits rows that were compared, and the index lists passed their
[hard checks](#which-tokens-the-index-selects) for every cut. The same request on a second launch with the same placement
gave the same rows, too.

**The size of a unit chooses the programs**, and they round differently:

- The experts run the INT8 decode programs in units of up to 64 rows and the INT8 prefill programs in larger ones. Both
  use one scale per row and 128 columns, but they don't give a row the same INT8 values: the decode programs rotate the
  input in FP32 and divide exactly, the prefill programs rotate in FP16 and multiply by an FP16 reciprocal, and on the
  Sparks they keep the result of `gate_proj` in 10 bits.
- The dense core adds up the same products in another order in a small unit.
- On one card, units of 209, 233 and 1,129 rows at the end of a prompt gave the same results; taking 105, 128 or 256 rows
  out of a large unit changed them.

**Both are equally close to the original.** On the same 10,287 generated rows of 30 texts of the
standard quality test, with the text before them prefilled in units of 2,752 rows either way:

| The 512 scored rows run | KL to the original | Same token as the original |
| --- | --- | --- |
| in steps of 64 rows (decode programs) | 0.0351 | 94.60% |
| as one unit (prefill programs) | 0.0361 | 94.55% |

The decode programs are closer by 0.0011 in KL; over the texts the 95% interval runs from 0.0026 closer to 0.0004
farther. That is inside the 0.005 that the standard test allows an option to cost.

**The wording can differ.** Between the two, on 5,431 generated rows of 12 of these texts, the mean KL is 0.0086, about a
quarter of the distance to the original. Half of the rows differ by less than 0.0002, one in twenty by more than 0.046,
and 2.8% choose another token. At temperature 0 a reply can therefore part from the other one within its first tokens:
with the prompt above in one large unit instead of 64-row units it did so at its fourth token, in two large units at its
second.

**With the 2-bit and the 3.25-bit package** (2 January 2027, 1 RTX + 2 and 1 RTX + 4 Sparks, all experts on the
Sparks): ten texts of 4,838 to 11,302 tokens that the original model wrote, prefilled in one call, in two calls cut in the
middle, and with the 512 rows before the compared ones in 64-row units, as after a hit in the prefix cache. Against the
one call, over the last 192 rows of each answer:

| 1,920 rows of answers | KL | Same top token | Same where it leads by more than 3 |
| --- | --- | --- | --- |
| 2 bits | 0.012 to 0.013 | 97.2% to 97.6% | all of 1,328 |
| 3.25 bits | 0.011 to 0.012 | 97.6% to 97.8% | all of 1,331 |

- No way to cut is the better one: the loss on the real text moved by at most 0.005, and every 95% interval over the
  texts holds zero.
- The largest difference in a logit was 175 with 2 bits and 59 with 3.25 bits, at tokens with a log probability of -14
  and lower.
- A text of 3,226 tokens wholly in 64-row units and wholly in 37-row units gave the same results with both packages.
- **With 2 bits, single rows can tip over.** At 3 of 6,289 places, those of the next table included, the 2-bit package gave
  52% to 96% to another token in some runs and at most 9% in most others: a repeated "is", a wrong closing quote, and
  `read` instead of `read_file` as the name of a tool. One place came out with a 105-row unit, two with 64-row units, so a
  cut decides when it shows and doesn't cause it. The 3.25-bit package was sure of the right token at the first two places
  in every run; the third wasn't run with it. Three places are too few for a rate.
- One of these rows lifted the 2-bit KL over the first 192 rows of the answers to 0.022, above the 0.02 that was set as
  the limit before the run; without it, it is 0.017.

**The start of an answer behind an agent's prompt, 2 bits** (2 January 2027, 1 RTX + 2 Sparks): nine prompts of 723 to
9,003 tokens with tool definitions, code and tool results, and the answers that the package gives at temperature 0 after
one call, 22 to 101 tokens each. Against the one call:

| The prompt is cut | KL, first 40 rows | KL, all 529 rows | Same top token, all rows |
| --- | --- | --- | --- |
| in the middle, and 31 rows later | 0.005 and 0.007 | 0.004 and 0.006 | 98.7% and 98.9% |
| 200, 50 or 7 rows before its end | 0.005 | 0.003 to 0.004 | 99.1% to 99.6% |
| every 64 rows over its last 512 (eight prompts, 480 rows) | 0.012 | 0.008 | 99.2% |

Every row whose top token leads by more than 3 kept it, in all 2,346 comparisons.

**The same request can get another reply**

- on a server with the prefix cache and on one without, because the cache cuts a prompt where it takes snapshots and where
  a stored conversation ends ([its test](#kv-and-prefix-cache) shows how often);
- after a hit in the prefix cache, when only the rest of the prompt is prefilled, in a small unit;
- with another `PREFILL_ROWS`, or when it is packed beside other short prompts.

A request and its continuation from a snapshot give the same bits as a cold run in the same units.

Not measured: many texts whose whole prompt is prefilled in 64-row units against 2,752-row units, prefill programs
of 1,024 rows and more against each other (by the kernels' source they give the same bits), answers of the 4-bit
package, and two cards.

## Which tokens the index selects

Only prompts of more than 2,048 tokens choose. A wrong choice in the second pass hardly moves the answers: with a test
prompt of 3,177 tokens it changes the log probabilities by at most 0.13, which is what rounding does as well. So the
server can write its lists to files, and a script compares them with the reference's:

```bash
CUTEAFD_DIAG_SELECTION_DUMP=/abs/empty/dir CUTEAFD_DIAG_SELECTION_DUMP_FROM=2048 ./run.sh --wip SLOT   # mount the folder
scripts/bench/glm54_selection_compare.py mark /abs/empty/dir > MARK.json                                # before every request
scripts/bench/glm54_selection_compare.py compare /abs/empty/dir REFERENCE.npz --inputs same --since MARK.json --tokens TOKENS.json
```

[options.md](../options.md) says what the files hold. The variable is off by default, and then nothing is read back and
nothing allocated. It needs `DECODE_GRAPHS=off`, the default, and works on one card and on two, in prefill and in decode,
with drafts on. Send one request at a time, because the files don't say whose row it is.

**Every request needs a mark of its own**, made while the server has nothing else to do. The files are only ever added to, and
a row that was run again, as after a rejected draft, counts as it was run last; without a fresh mark that could be another
request's row. After a hit in the prefix cache, or when a cancelled request is asked again, `--from` has to be the first
position that the request has computed itself, if that is above 2,048.

**A list is only compared with a reference for the same input.** Rows without one are reported as not compared, neither right nor
wrong, and the result is then incomplete (exit 2):

- Drafts of the request's last step, because no later step shows which of them were accepted. Ask for a few tokens more than the
  text has, and there are none. In every other step the next one shows it: accepted drafts are compared, and rejected ones
  count as they were run again. `CUTEAFD_DIAG_SELECTION_DUMP_FROM` also cuts inside of a step, so if a request's last step is a decode step
  that begins right there, its first row may be a draft as well, and none of its rows is compared.
- Rows from the first token on where the server's answer differs from the reference's text. `--tokens` is a JSON list of the request's
  tokens, prompt and answer. The files don't hold them, so without it the script assumes the same text and says so.

**Hard checks** need no reference, allow no difference and always decide:

- All 49 files are there, each with the right source, and every row that has to choose is in each of them.
- All layers have run the same rows in the same steps, repeated ones too, and the steps are those of one request that
  begins at `--from`: no gap, no step missing, nothing taken back but drafts.
- Every row names 2,048 tokens, each once and none behind the row. A row before that names all of its tokens.
- A list of the second pass is exactly the one that the first pass has selected for this layer, and the last 128 rows.

**Misses** are the reference's tokens that a list does not have, counted against those of a list drawn by chance, because just
past 2,048 tokens all lists are nearly the same. The reference's scores come from `python/reference/families/glm54/selection.py`,
on the CPU. What a server may miss depends on what its indexers get, so there are two cases, and `--inputs` says which:

- `same`: the server computes with the reference's own values, as with the package of known tokens. Only rounding is left: the
  index's keys and queries are FP8, so tokens next to the cut change places. The limit comes from the reference alone, before
  any server had written a list. It ran with FP8 keys and queries as the server has them, and with 0.5 to 1% noise on the inputs of
  the INT8 matrices and 3 to 4% on the FP8 keys and values:

  | List (text of 3,177 tokens, three layers with weights) | Matching tokens, all rows | Worst row | Misses, all rows | Worst row |
  | --- | --- | --- | --- | --- |
  | The reference with the server's rounding | 98.5 to 99.3% | 94.9% | 0.03 to 0.07 | 0.20 |
  | Allowed (twice that) | | | 0.147 | 0.390 |
  | List of the row before, of another layer, or one token off | 79.6 to 80.4% | 58.6% | 0.98 to 1.00 | |

  One wrong row is noticed from about position 2,115 on; between 2,048 and there only many of them are.
- `quantized`: a package made from the real weights. The layers in front of an indexer are quantized and the reference's are not,
  which moves its input, and nobody has measured how far. The misses are printed and decide nothing. For orientation, the
  reference with FP8 keys and queries, and with noise on the input of all 21 indexers (text of 3,226 tokens):

  | Noise, as a share of the row's rms | none | 3% | 10% | 20% | 40% |
  | --- | --- | --- | --- | --- | --- |
  | Misses over all rows, best to worst layer | 0.02 to 0.05 | 0.02 to 0.05 | 0.03 to 0.06 | 0.04 to 0.07 | 0.07 to 0.13 |

  The lists of the row before miss 0.11 to 0.39 there, those of the nearest other layer 0.23 to 0.85. So a limit that lets 40%
  pass would let a wrong list pass, and it is not known that less is enough.

With `quantized`, a wrong list goes unnoticed if it is as long as it should be, names no later token and is shared by both passes: the
lists of two indexers swapped, or those of the row before. The package of known tokens is what shows these.

**The reference's scores for the real weights** are recalculated on the CPU from the inputs that the reference run has stored. Of
24,738 rows (21 indexers, 1,178 rows each) 24,735 select exactly what that run selected; in three rows one token differs. Such
a swap counts as rounding if the FP32 gap of the two tokens is no larger than the larger FP32 error of the two, measured
against FP64, and if FP64 makes the same choice or its gap is within that error, too:

| Logical layer, position | Gap in FP32 | FP32 error of the two tokens | Gap in FP64 | FP64 chooses | Rounding |
| --- | --- | --- | --- | --- | --- |
| 22, 2,106 | 3.05e-5 | 9.1e-6 and 1.85e-4 | 1.63e-4 | as stored | yes |
| 82, 2,824 | 0 | 1.17e-5 and 1.92e-5 | 3.08e-5 | as stored | not by this rule: the gap in FP64 is larger than either error |
| 98, 3,186 | 1.4e-6 | 3.30e-5 and 3.9e-6 | 2.77e-5 | as stored | yes |

Layer 82 does not meet the rule, and the rule stays as it is: this row is an exception, one token of one row. The reason that the
scores are used all the same is that between the two tokens FP64 chooses the stored one in all three rows. So there the
stored selection, which is what a server is compared with, is right, and only the recalculation in FP32 went the other way. That
is said of these three pairs, not of every token next to a cut: in FP64 the stored selection of these layers differs in 2, 1 and 1 rows.

The first limits for this were a gap of about 1e-6, once absolute and once relative to the row's largest score. Both were too
tight: the two tokens of layer 22 have scores of -143, where one FP32 step is already 1.5e-5.

**Status, 2026-12-25:** a server on two RTX PRO 6000 and four Sparks, with the package of known tokens, has written its lists for a prompt of
3,177 tokens and for a request that goes on from the prefix cache. In the 11 lists with a reference (three indexers with weights, and the eight layers
of the second pass that share two of them), in prefill and in 40 decode rows of each answer:

| Request | Misses, all rows, best to worst layer | Worst row | Allowed |
| --- | --- | --- | --- |
| Prompt and answer, 1,169 rows | 0.034 to 0.082 | 0.193 | 0.147 and 0.390 |
| Continuation from the cache, 52 rows | 0.032 to 0.080 | 0.111 | 0.147 and 0.390 |

All 28 layers of the second pass have exactly the first pass's list and the last 128 rows. The answers are the same tokens as without the dump. In each
answer 5 of 48 tokens are not the reference's best one, by at most 0.418 in log probability; the limit of 0.45 was set before the run, but after
these gaps were known from an earlier start. Decode rows are compared with the reference for the server's own answer.

Not shown by this: the indexers of the other 18 layers, which have no weights in that package, one card, `i4m` KV on a server, and the real
weights. One card with `fp8` and `i4m` and two cards with `fp8` are tested on the CPU, with the real engine on stand-in kernels.

## What has run on hardware

As of 2026-12-27:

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
| The server on two RTX PRO 6000 and four Sparks, 4-bit package with known tokens (weights in three layers), prompts past 2,048 tokens | selects the reference's tokens up to rounding, in both passes, in prefill and decode and from the prefix cache ([numbers](#which-tokens-the-index-selects)) |
| The server on one RTX PRO 6000 and two Sparks, 3-bit package with the real weights | by push and through the mount with the same bits for seven fixed requests; the same output with and without the drafter in 10 of 10 cases; `glm54-golden`, 36 of 36 checks that decide ([its cuts](#check-of-a-launch) are only reported); the [full quality test](#glm-54) in prefill and decode; the [prefix cache](#kv-and-prefix-cache); nine of nine image requests with the tower on the card, among them a picture across the end of a prefill unit (row 2,752), two pictures with a second question from the cache, another picture under the same text (nothing reused), one of 8,000 tokens, and a video refused by name; the card at 94.54 of 94.55 GiB planned, at least 434 MiB free; [speed](#speed) with a build of GLM-5.4 alone |
| The server on one RTX PRO 6000 and four Sparks, 3-bit package with the real weights | by push; only its [speed](#speed) was measured, with a build of GLM-5.4 alone |
| The server on one RTX PRO 6000 and four Sparks, 4-bit package with the real weights | by push; the same output with and without the drafter in 10 of 10 cases; the [full quality test](#glm-54) in prefill and decode; the card at 94.48 of 94.56 GiB planned, at least 505 MiB free; with images off six of six answers right; with images on its [speed](#speed) with a build of GLM-5.4 alone, a prompt of 7,017 tokens with a second question from the prefix cache, and two questions about an image, all four right |
| The server on two RTX PRO 6000 and four Sparks, 4-bit package with the real weights | by push, vision tower on a Spark; answers: 5 of 6 passed the check (the sixth, a function, runs correctly, but the check counted its draft in the thinking as repetition); a prompt of 7,017 tokens with a second question from the prefix cache and two questions about an image, all four right; 8 of 9 image requests, one without an answer after 6,000 tokens, cause open (#1421); [speed](#speed); the cards at 94.81 of 94.87 and 94.06 of 94.13 GiB planned, at least 169 MiB free. Not run: the quality test, `glm54-golden`, the drafter against none, `qualify-prefix-cache.py` |
| The server on two RTX PRO 6000 and four Sparks, 3-bit package with the real weights | the same with the same results, without the nine image requests; the cards at 94.80 of 94.87 and 94.06 of 94.13 GiB planned, at least 173 MiB free |
| What the driver takes on a card while loading, real weights | one card: measured 8 to 12 MiB, charged 12. Each of two cards: measured 12 MiB with 3 bits and 16 MiB with 4 bits, charged 20 since this change; the runs themselves were still planned with 12 |

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-3-25bpw-1rtx-4spark-glm54-fitq2-3-25bpw-min/report.svg"><img src="../../benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-3-25bpw-1rtx-4spark-glm54-fitq2-3-25bpw-min/card.svg" width="360" alt="GLM-5.4-FITQ2-3.25bpw (FITQ fq0p5+FITQ fq0p75+FITQ fq1+FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5) (1× RTX)"></a> <a href="../../benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-3-25bpw-2rtx-4spark-glm54-fitq2-3-25bpw-max/report.svg"><img src="../../benchmarks/glm54/2026-12-31-smoke-glm-5-4-fitq2-3-25bpw-2rtx-4spark-glm54-fitq2-3-25bpw-max/card.svg" width="360" alt="GLM-5.4-FITQ2-3.25bpw (FITQ fq0p5+FITQ fq0p75+FITQ fq1+FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5) (2× RTX)"></a> |
