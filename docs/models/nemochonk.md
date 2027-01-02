# NemoChonk text qualification

## Nano

The [min](../../examples/configs/nemochonk-nano-mxfp4-min.config),
[max](../../examples/configs/nemochonk-nano-mxfp4-max.config), and
[2 RTX](../../examples/configs/nemochonk-nano-mxfp4-2rtx.config) recipes pin
`mistralai/NemoChonk-Nano-95B-A7B-Preview` to
`734979ee6f2e51b194a223139ce58b00f7a6dde2`. Min and max use one 96 GB RTX PRO
6000 Blackwell and local MXFP4 experts (16 sequences / 64 decode rows and 64
sequences / 128 decode rows respectively); `2rtx` runs two RTX cards with local
experts for the v10 2× RTX release card. The FITQ 2.0 2.8bpw
[min](../../examples/configs/nemochonk-nano-fitq2-2.8bpw-min.config) and
[max](../../examples/configs/nemochonk-nano-fitq2-2.8bpw-max.config) recipes pin
`wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto` to
`d9014ea143c2160c2828ef3272be6edfbad21106` on 1 or 2 RTX cards (0 Sparks, local
Slot Class X experts, bundled MTP3, and `fq6` Pixtral vision). Published v10
release cards are listed in the changelog below.

Use the original consolidated snapshot with `params.json`,
`consolidated.safetensors.index.json`, the indexed shards and `tekken.json`.
Quantized packages use `tekken.json` too, even with a `tokenizer.json` and a chat template beside it. The efforts are
`low`, `high` (default) and `max`; a direct chat request with another one gets a 400 that names them.
A coordinator build must include the Nano SM120 programs and the
`fp8-nemochonk_nano` expert package.

The Standard-v2 fidelity reference is `nemochonk-nano-v2_20261230_own-text-mxfp4-f32` in
`wrldsuksgo2mars/cuteafd-fidelity` at `e6414089b5373c2cecf4fa58aa7a637b5831d686`: own text from the original
MXFP4 checkpoint, logits from PyTorch at F32. The engine with the original checkpoint on one RTX card, scored
on 2026-12-30, agreed with it on 97.98% (decode) and 98.09% (prefill) of the answer rows, with a KL of 0.004.

## Flash

The [min](../../examples/configs/nemochonk-flash-mxfp4-min.config) and
[max](../../examples/configs/nemochonk-flash-mxfp4-max.config) qualification
recipes pin `mistralai/NemoChonk-Flash-422B-A24B-Preview` to
`418b84aa0a1f4c912fe220f544f515a44b259389`. Min targets one RTX with
16 sequences and 64 decode rows. Max targets two RTX with 64 sequences and
128 decode rows. Both require two Sparks. Replace the placeholder hosts
and RoCE addresses for a manual launch. Check that the coordinator and Spark workers carry
`fp8-nemochonk_flash` and that the coordinator includes the matching Flash
SM120 programs. Published v10 release cards are listed in the changelog below.

For the v10 FITQ 2.0 Flash cards (`wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros`
main and the `2.75bpw` 2× RTX comparison), note
that the `3.4bpw-no-zeros` package uses `fq4p5`, `fq5`, and `fq5p5` in the dense core.
Complete release builds derived via `scripts/build/release-scope.py` already
export all `FITQ_DENSE_CODES` (including `fq4p5;fq5;fq5p5`) when `NEMOCHONK_AOT=ON`;
targeted WIP builds require `CUTEAFD_WIP_FITQ_DENSE_CODES="fq4p5;fq5;fq5p5"`
(or `CUTEAFD_FITQ_DENSE_CODES="fq4p5;fq5;fq5p5"`).

## Shared settings

The recipes use the original BF16 core, FP8 trunk DSA cache, BF16 draft
cache. Auto speculation selects three MTP steps when the
checkpoint contains the weights. Keep `PREFIX_PARTIAL=off` for exact GDP
frontiers. Regular SM120 coordinator builds export NemoChonk's dense-core
INT8 decode programs by default (`nemochonk` in `CUTEAFD_FITQ_A8_DECODE`, `#1221`), and the routed INT8
decode programs of Nano and Flash with them (`nemochonk_nano`, `nemochonk_flash`), as SM121 Spark builds do. At runtime, native
FITQ 2.0 checkpoints use `EXL3_DECODE=auto` to select INT8 for the dense core and for the routed
experts, on the RTX cards and on Sparks, trunk and MTP drafter. The planner
checks both parts separately and explains any fallback to 16 bits. Use `EXL3_DECODE=exact` to run both parts at 16 bits.
The routed INT8 decode programs have now run and passed live smoke and `PREFILL_PACKING=exact` batch-equality checks on
two RTX cards (the 3.4-bit ragged Flash package), while Sparks and formal fidelity qualification remain open; launches
that use them still emit `[UNQUALIFIED_WORK]` warnings until the measured table records passed card and Spark runs.

On two RTX cards every DSA attention layer sits whole on one card, half of them on each. The MTP drafter lies on the
second card, so without Sparks the planner moves attention layers with their KV to the first card when that gives a
larger KV pool. The plan and the server log name the split. Without the drafter the halves stay as they are.
This holds for every NemoChonk with MTP on two cards without Sparks: the plan of the original Nano (32 requests, FP8 KV)
moves one of eight layers and grows from 16.9M to 20.4M pool tokens, or to 19.3M with images. Nano has not run live this way.

The prefix cache also takes a snapshot in front of the first user message (tools and system prompt of 1,024 tokens or
more), so that a new conversation with the same beginning goes on from there. Measured on 2026-12-27 with the 2.75-bit
Flash package on 2 RTX without Sparks, MTP and INT8 decode, prompts of about 11,500 tokens with 9,300 in front of the
first user message: a second conversation started in 19% of the cold time (0.45 instead of 2.33 s), with the same results
as a cold run. The first one with a new beginning took 0.7% (15 ms) longer; both are medians of 5 pairs. Nano, one RTX,
Sparks and prompts with images take the same path but have not been measured. `PREFIX_POINT_BOUNDARIES=0` turns it off.

- `core:int8` selects only the dense core, including the four stacked GDP projections
  and DSA input reuse, on one or two RTX cards with or without Sparks.
- `rtx:int8` selects only the routed experts, on one or two RTX cards with or without Sparks,
  with a FITQ 2.0 MTP drafter as well.
- `int8` requires both parts. All three INT8 selections support up to 128 decode rows
  in stripes of at most 64.

The routed experts of a FITQ 2.0 checkpoint prefill in INT8 under `EXL3_PREFILL=auto`, on the RTX cards and on
Sparks, when the build has the INT8 prefill programs (`m<capacity>-a8`, for prefill steps above 128 rows) and the
package has 128-wide activation blocks. Otherwise `auto` prefills at 16 bits; a build with only some of the programs
is refused. `EXL3_PREFILL=exact` prefills at 16 bits and `EXL3_PREFILL=rtx:int8` asks for INT8 or refuses the launch.
An INT8 launch does not load the 16-bit prefill programs. On native FITQ 2.0 checkpoints with `a8_block_size` omitted or 128,
RTX attention and dense feed-forward projections, including `shared_experts.w1` and `shared_experts.w2`,
default to INT8 even on short prefill steps. Missing dense `a8_program` entries stop an `auto` launch.
Rebuild with dense A8 programs or set `EXL3_PREFILL=core:exact`. The output head
stays at 16 bits and the MTP drafter uses decode programs. Use `core:int8,rtx:exact` to isolate dense INT8.
The planner sizes 16-bit scratch for decode and verification only when dense prefill runs in INT8 (see
[FITQ INT8 prefill](../options.md#fitq-int8-prefill)). The INT8 prefill programs have not run NemoChonk's experts on
hardware yet, so a launch that uses them warns until one run on the cards and one on Sparks have passed. With routed
INT8 decode and `PREFILL_ROWS=64`, every prefill step runs the INT8 decode programs.

At load, an INT8 prefill launch checks each expert layer: every expert must have the same input signs (one `sign_in`
record for the layer), and the layer's scales must fit the 32-bit sums. A layer that fails stops the start with a
message that names it; `EXL3_PREFILL=exact` runs such a package.

See [launch options](../options.md#nemochonk-nano) and
[FITQ INT8 decode](../options.md#fitq-int8-decode).

## Expert paging

By default (`EXPERT_SWAP_BOUNDARY=off`) the RTX card holds whole expert layers and the Sparks hold the rest. `static` fills
the same card memory with an even share of every layer: at the first start in the order of the expert numbers, later with the
experts that earlier servers used most ([options.md](../options.md)). It keeps them until it ends, and it gains also without
knowing which experts are busy, because the card and the Sparks share the work of every layer. `on` starts the same way and
then swaps experts between steps, following the requests.

Which one to use, from the measurements below:

- `static` is the safe choice. It was faster than `off` or about equal in every row, except for a single request on 4 Sparks
  without MTP (5% slower).
- `on` is faster than `static` with 8 or 16 requests at once on 2 Sparks, and on 4 Sparks with MTP.
- `on` is the wrong choice for a single request, and on 4 Sparks without MTP, where `static` was faster in every decode row.
  The cause has not been measured yet (#1648).

Measured on 30 December 2026 (#1575) with the published 2.75-bit Flash package (`6a2e33b5684d`), one RTX PRO 6000, 16
sequences, 64 decode rows, FP8 trunk KV, INT8 prefill and decode, and default thinking, on commit `909bb0639017`. Tokens per
second, one run per cell, all arms of a table in one job. Within a table the arms have the same KV pool and the same card
memory for experts to within 0.1%.

**2 Sparks**

| | MTP `off` | MTP `static` | MTP `on` | no MTP `off` | no MTP `static` | no MTP `on` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 request, coding | 101 | 122 | 118 | 76 | 76 | 67 |
| 8 requests, coding | 237 | 275 | 400 | 220 | 263 | 327 |
| 16 requests, coding | 331 | 386 | 534 | 300 | 361 | 524 |
| 16 requests, half coding, half other subjects | 312 | 352 | 494 | 279 | 342 | 494 |
| 8 requests right after a change of subject | 239 * | 280 * | 323 * | 226 | 276 | 311 |
| 16 requests right after a change of subject | 353 * | 395 * | 511 * | 320 | 388 | 532 |
| Prefill of one prompt of 14,965 tokens | 5,085 | 5,729 | 5,774 | 5,139 | 5,797 | 5,917 |

\* From an earlier job on `29d6f5b7fb5c`, whose server had not seen these questions before.

**4 Sparks**

| | MTP `off` | MTP `static` | MTP `on` | no MTP `off` | no MTP `static` | no MTP `on` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 request, coding | 130 | 133 | 116 | 80 | 76 | 64 |
| 8 requests, coding | 346 | 415 | 463 | 314 | 411 | 337 |
| 16 requests, coding | 478 | 594 | 683 | 446 | 582 | 521 |
| 16 requests, half coding, half other subjects | 453 | 541 | 638 | 408 | 546 | 515 |
| 8 requests right after a change of subject | 359 | 422 | 436 | 323 | 424 | 368 |
| 16 requests right after a change of subject | 497 | 632 | 642 | 456 | 631 | 574 |
| Prefill of one prompt of 14,965 tokens | 6,425 | 7,981 | 8,222 | 6,377 | 8,104 | 7,979 |

| | Experts on the card, `off` / `static` / `on` | KV pool, tokens |
| --- | --- | ---: |
| MTP, 2 and 4 Sparks | 13 whole layers / 6,600 / 6,595 experts, about 50.8 GB | 2,351,296 / 2,339,584 |
| No MTP, 2 and 4 Sparks | 15 whole layers / 7,623 / 7,618 or 7,619 experts, about 58.6 GB | 2,363,264 / 2,355,264 |

Both MTP on 2 Sparks and no MTP on 4 Sparks were measured a second time with the arms in reverse order, on other commits. The
order of the three settings was the same with 8 and 16 coding requests, and each figure there was within 4% of the first.

The coding rows are different technical questions in English. The other subjects are history, literature, medicine and
ecology in six languages. No row is recorded user traffic, and the gain of `on` depends on how alike the requests are.

- On 2 Sparks with MTP, `on` starts at the speed of `static` and reaches its own after about 25 seconds of load. An idle
  minute costs nothing. After a change of subject it needs about 15 seconds to adapt.
- A start takes about 35 seconds instead of 18 (2 Sparks, MTP).
- Layers with partial residency prefill on the Sparks, in INT8. The card runs only decode and MTP verification for them,
  unless the test switch [`EXPERT_PREFILL_ON_CARD=all`](../options.md) gives it a share of their prefill. No row here was
  measured with it. It speeds up single short prompts and can slow down sustained prefill, so it is not the default.
- Drafting changes no result, on 2 and on 4 Sparks. With `static`, drafting and plain decode gave the same logits in every
  bit in 11 self-test cases and for 10 prompts through the server. With `on`, each step was compared with
  plain decode on the expert map of that step: all 1,260 rows were equal in every bit over 351 rounds and more than 6,000
  swaps (`nemochonk-golden --map-lossless`). Two runs with `on` may still give different texts, because their swaps happen
  at different times.
- In every arm 20 of 20 arithmetic questions were right, no graph was captured after the start, and `other_bytes` was 0 on
  the card and all Sparks. `off` and `static` each found 24 of 24 codes in six documents of about 15,000 tokens.
- In one run (4 Sparks, no MTP) two expert transfers took 70 ms instead of less than 20. The server dropped four swaps and
  went on; no request failed. No other run dropped a swap.
- When one of 2 Spark workers was killed during swaps (on `29d6f5b7fb5c`), all 8 running requests ended with an error that
  names the Spark, and new requests got a 503. The server has to be started again.

Nano (no FITQ 2.0 package was at hand), other Spark counts and 16-bit expert programs have not been measured with paging.
Launches with Nano or another Spark count warn.

The 3.4-bit package stores 15 of its 36 expert layers compactly. With one RTX and INT8 routed decode and prefill,
`static` and `on` can cache individual experts from all 36 layers. Compact slots group experts by width and projection
codes. Each Spark keeps its complete share. Selecting 16-bit routed decode or prefill keeps compact layers whole.
Compact paging carries an `[UNQUALIFIED_WORK]` warning. Its throughput has not been measured.

The table below predates compact paging. Only the 21 full-width layers were paged. The first 15 stayed on the Sparks
unless `RTX_EXPERT_LAYERS=15` pinned them on the card with a fixed `POOL_TOKENS`.

Measured on 30 December 2026 (#1646) with the 3.4-bit package without zeros (`a659b4786b26`) on one RTX PRO 6000 and 2 Sparks,
in the same setup as above, on commit `0ce676f17906`, which has the swap rules of #1648. Tokens per second; `off` and `on` are
means of two runs in opposite order, the others one run:

| | MTP `off` | MTP `static` | MTP `on` | MTP `on`, 15 layers whole on the card | no MTP `off` | no MTP `static` | no MTP `on` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 request, coding | 86 | 94 | 91 | 90 | 65 | 70 | 66 |
| 8 requests, coding | 219 | 239 | 284 | 233 | 196 | 234 | 260 |
| 16 requests, coding | 299 | 333 | 418 | 320 | 275 | 297 | 351 |
| 16 requests, half coding, half other subjects | 278 | 296 | 360 | 285 | 254 | 292 | 339 |
| 8 requests right after a change of subject | 225 | 232 | 245 | 223 | 200 | 228 | 236 |
| 16 requests right after a change of subject | 299 | 331 | 383 | 320 | 280 | 305 | 361 |

| | Experts on the card, `off` / `static` / `on` | KV pool, tokens |
| --- | --- | ---: |
| MTP | 16 whole layers / 4,539 / 4,534 experts, about 45.0 GB | 2,307,648 |
| MTP, 15 layers whole on the card | - / - / 15 whole layers and 539 experts, 45.3 GB | 2,271,872 |
| No MTP | 18 whole layers / 5,601 / 5,595 experts, about 55.5 GB | 2,549,888 |

- The power limit of the card differed between arms, because another job ran on the second card. The card reported a power cap
  in 5 of the seconds sampled, one sample a second, and in none of an `on` arm; mean clocks were within about 1%.
- Drafting changes no result here either: `static` and `off` gave the same logits in every bit with and without drafts, and
  with `on` all 1,260 rows were equal on the expert map of their step, with the compact layers on the Sparks and on the card.
- `off` and `on` each found 24 of 24 codes in six documents of about 15,000 tokens and had 20 of 20 arithmetic questions right.
- In two of the `on` runs the server gave up 8 and 9 expert pulls because a transfer took longer than 20 ms. No request failed.

These measurements cover two Sparks and exclude long-prompt prefill.

## Images

Every checkpoint brings its own image tower: 30 Pixtral layers of width 2048, patches of 14 pixels, one row per 2 x 2
patches, images up to 1540 pixels a side. `VISION=auto` places it as described under [media](../options.md#media).

The tower's settings come only from `vision_encoder` in `params.json`, also for FITQ 2.0 packages, whose `config.json`
does not have them. A missing file or key stops the start with its name.

FITQ 2.0 can mix BF16 and `fq6` across the 213 Pixtral matrices. Each `fq6` projection keeps its packed weights
on the device and uses 8-bit activations (input rotation 128, no output rotation). The Flash 3.4 bpw no-zeros
tower needs 1.22 GiB for weights, versus 3.16 GiB for the BF16 tower, plus the same workspace. Norms and the patch
convolution stay BF16. The loader names any tensor with an unsupported code or rotation. The `[IMG_BREAK]` and
`[IMG_END]` rows come from the BF16 or `int8row` token embedding.

Packed vision requires both the `pixtral` and `fitq2_nemochonk` AOT groups. Older slots missing the latter refuse
these packages with `VISION=auto`. Rebuild with `CUTEAFD_WIP_VISION_ATTENTION_AOT=ON` and
`CUTEAFD_WIP_FITQ2_VISION_AOT=ON`, or use `VISION=off` for text only. Live Nano vision verification awaits
the Nano FITQ 2.0 checkpoint (#1660).

## Shared gates

Run [the gate recipes](../../scripts/bench/kits/gate/matrix-nemochonk.json)
through [wip-cards](../wip-cards.md) with matched prompts on the same hardware for each comparison.
Inspect baseline `cache_exact` and `spec_lossless`, all ten
`spec_lossless_set` cases, `structured` and `tool_eval`. The max recipe runs
the concurrency ladder. Each pass must include a successful C64
`distinct-v2` batch with 64 resolved sequences and 128 decode rows. Thinking-off
selects `low` effort and appends `[THINK][/THINK]` after `[/INST]` with a
prefix snapshot boundary in front of the empty block (and at the last `[INST]`
on multi-turn prompts), so `context_load` and Messages requests without an
explicit `thinking` field run directly without an adaptive-thinking override.
Check Responses and Messages separately on the gateway.

Run [qualify-prefix-cache.py](../../scripts/qualify/qualify-prefix-cache.py)
in `reference` mode with `PREFIX_CACHE_ENTRIES=0`, then `check` with the same
model, prompts and generation settings on a fresh server with
`PREFIX_CACHE_ENTRIES=20`. Set `HOST_CACHE_BYTES=0` in both runs to isolate
device restores. Check whole-prompt hits, repeated replies, turn reuse and
idle page and mark counts after cancellation. Differences from cache-off
replies are informational.

For Nano prefill invariance, use the same sealed coordinator slot in both arms.
Set `SLOT` to `INSTANCE:SLOT` and `PROMPTS` to the absolute path of the
checkpoint's reference prompts JSON. Include a prompt longer than 3072
tokens to exercise a full three-wave span and a tail.

```bash
python3 scripts/bench/golden-run.py --task nano-waves --family nemochonk \
  --model mistralai/NemoChonk-Nano-95B-A7B-Preview@734979ee6f2e51b194a223139ce58b00f7a6dde2 \
  --rdma --gpus 1 --arm "one=$SLOT" --arm "three=$SLOT" \
  --arm-arg one:--prefill-waves=1 --arm-arg three:--prefill-waves=3 \
  --compare-logits one:three --require-identical -- \
  --host-cache-bytes 0 --snapshot '{snapshot}' --prompts-json "$PROMPTS" --max-new-tokens 8 --prefill-rows 1024 --dump-dir '{out}/dump'
```

Require matching generated and draft logits plus the `logits-sha256.json`
receipt. It hashes the final prefill logits, GDP state, DSA KV and indexer,
and active MTP frontier, KV, indexer and pending sidecar before drafting.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-1rtx-2spark-nemochonk-flash-mxfp4-min/report.svg"><img src="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-1rtx-2spark-nemochonk-flash-mxfp4-min/card.svg" width="360" alt="NemoChonk-Flash-422B-A24B-Preview (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-2rtx-2spark-nemochonk-flash-mxfp4-max/report.svg"><img src="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-2rtx-2spark-nemochonk-flash-mxfp4-max/card.svg" width="360" alt="NemoChonk-Flash-422B-A24B-Preview (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-1rtx-nemochonk-nano-mxfp4-min/report.svg"><img src="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-1rtx-nemochonk-nano-mxfp4-min/card.svg" width="360" alt="NemoChonk-Nano-95B-A7B-Preview (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-2rtx-nemochonk-nano-mxfp4-max/report.svg"><img src="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-2rtx-nemochonk-nano-mxfp4-max/card.svg" width="360" alt="NemoChonk-Nano-95B-A7B-Preview (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-fitq2-2-8bpw-auto-1rtx-nemochonk-nano-fitq2-2-8bpw-min/report.svg"><img src="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-fitq2-2-8bpw-auto-1rtx-nemochonk-nano-fitq2-2-8bpw-min/card.svg" width="360" alt="NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto (1× RTX)"></a> <a href="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-fitq2-2-8bpw-auto-2rtx-nemochonk-nano-fitq2-2-8bpw-max/report.svg"><img src="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-nano-95b-a7b-preview-fitq2-2-8bpw-auto-2rtx-nemochonk-nano-fitq2-2-8bpw-max/card.svg" width="360" alt="NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto (2× RTX)"></a> <a href="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-3-4bpw-no-zeros-1rtx-2spark-nemochonk-flash-fitq2-3-4bpw-no-zeros-min/report.svg"><img src="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-3-4bpw-no-zeros-1rtx-2spark-nemochonk-flash-fitq2-3-4bpw-no-zeros-min/card.svg" width="360" alt="NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros (1× RTX)"></a> <a href="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-3-4bpw-no-zeros-2rtx-nemochonk-flash-fitq2-3-4bpw-no-zeros-max/report.svg"><img src="../../benchmarks/nemochonk/2027-01-01-smoke-nemochonk-flash-422b-a24b-preview-fitq2-3-4bpw-no-zeros-2rtx-nemochonk-flash-fitq2-3-4bpw-no-zeros-max/card.svg" width="360" alt="NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros (2× RTX)"></a> |
