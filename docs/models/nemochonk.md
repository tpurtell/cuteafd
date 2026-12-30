# NemoChonk text qualification

## Nano

The [min](../../examples/configs/nemochonk-nano-mxfp4-min.config),
[max](../../examples/configs/nemochonk-nano-mxfp4-max.config), and
[2 RTX](../../examples/configs/nemochonk-nano-mxfp4-2rtx.config) recipes pin
`mistralai/NemoChonk-Nano-95B-A7B-Preview` to
`734979ee6f2e51b194a223139ce58b00f7a6dde2`. Min and max use one 96 GB RTX PRO
6000 Blackwell and local MXFP4 experts (16 sequences / 64 decode rows and 64
sequences / 128 decode rows respectively); `2rtx` runs two RTX cards with local
experts for the v10 2× RTX release card. Release cards are pending.

Use the original consolidated snapshot with `params.json`,
`consolidated.safetensors.index.json`, the indexed shards and `tekken.json`.
Quantized packages use `tekken.json` too, even with a `tokenizer.json` and a chat template beside it. The efforts are
`low`, `high` (default) and `max`; a direct chat request with another one gets a 400 that names them.
A coordinator build must include the Nano SM120 programs and the
`fp8-nemochonk_nano` expert package. Confirm both before running a WIP slot.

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
and RoCE addresses for a manual launch. Check that both WIP roles carry
`fp8-nemochonk_flash` and that the coordinator includes the matching Flash
SM120 programs. Live qualification and release cards are pending.

For the v10 FITQ 2.0 Flash cards (`wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros`
main and the `3.4bpw-empirically-alive` and `2.75bpw` 2× RTX comparisons), note
that both `3.4bpw` packages use `fq4p5`, `fq5`, and `fq5p5` in the dense core.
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
two RTX cards (both 3.4-bit ragged Flash packages), while Sparks and formal fidelity qualification remain open; launches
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

## Images

Every checkpoint brings its own image tower: 30 Pixtral layers of width 2048, patches of 14 pixels, one row per 2 x 2
patches, images up to 1540 pixels a side. `VISION=auto` places it as described under [media](../options.md#media).

The tower's settings come only from `vision_encoder` in `params.json`, also for FITQ 2.0 packages, whose `config.json`
does not have them. A missing file or key stops the start with its name.

The tower runs in BF16. A FITQ 2.0 package may store any of its 213 matrices as `fq6` (input rotation 128, no output
rotation) and the others as BF16, in any mix. The packed ones are decoded to BF16 while loading, so the tower needs the
same memory as the original: 3.16 GiB for Flash, plus the workspace. Norms and the patch convolution must be BF16. Any
other code or rotation is refused with the tensor's name. The `[IMG_BREAK]` and `[IMG_END]` rows of an image come from
the token embedding, stored as BF16 or as `int8row`.

## Shared gates

Run [the gate recipes](../../scripts/bench/kits/gate/matrix-nemochonk.json)
through [wip-cards](../wip-cards.md) with matched prompts on the same hardware for each comparison.
Inspect baseline `cache_exact` and `spec_lossless`, all ten
`spec_lossless_set` cases, `structured` and `tool_eval`. The max recipe runs
the concurrency ladder. Each pass must include a successful C64
`distinct-v2` batch with 64 resolved sequences and 128 decode rows. The `context_load` prewarm ends in an assistant
message, which Tekken v15 rejects. Check Responses and Messages separately
on the gateway. Request adaptive thinking on Messages because this model
always reasons.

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
