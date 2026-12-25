# Hy4-flash

The v7/v8 Release-smoke checkpoint is `wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC`
with EXL3 K4 MUL1 routed experts and host-resident FP8 Engram tables. The v9
cards and starting configs use automatic KV sizing and `CORE_VIEW=k6-compact`
(v7/v8 cards used `k8-compact`). With bundled vision
support, `VISION=auto` admits the tower whenever the KV pool still meets
`KV_MIN_TOKENS`.

A FITQ 2.0 package of Hy4-flash stores its Engram tables in BF16 and may store its vision tower encoded; the
engine runs neither. A package that also carries [FP8 tables](../mc-checkpoints.md#fp8-engram-tables-in-a-fitq-20-package)
needs no other checkpoint; if its tower is encoded, it serves text only. For a package without them,
both come from a second checkpoint, by default the one above
(`ENGRAM_MODEL_ID`, `ENGRAM_MODEL_REVISION`), which must be downloaded too. It must be made from the same original
checkpoint and revision as the package; any other is refused by name, and so is `ENGRAM_PLACEMENT=spark` with it.
The FP8 tables are 61.5 GiB of page cache either way. How to start such a package:
[FITQ 2.0 package](#fitq-20-package).

On two RTX GPUs, `ATTENTION_PLACEMENT=auto` (default) resolves to mixed
placement through the family resolver: ContextSplit (`context`) on the 12
MLA/DSA layers (parity-owned KV/index pages with no DSA KV replication, ~2.0×
KV pool capacity) and head-split on the 30 SWA-512 layers. Explicit
`ATTENTION_PLACEMENT=heads` opts into replicated-KV head-split across all
layers for BF16/FP8 KV; single-GPU layouts keep whole layers.

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000, no Sparks | [Min](../../examples/configs/hy4-flash-exl3-k4-mc-min.config) |
| 2 RTX PRO 6000, no Sparks | [Max (K6)](../../examples/configs/hy4-flash-exl3-k4-mc-k6-max.config) · [Max (K8)](../../examples/configs/hy4-flash-exl3-k4-mc-k8-max.config) |
| 1 RTX PRO 6000 + 1 Spark | [One Spark](../../examples/configs/hy4-flash-exl3-k4-mc-1rtx-1spark.config) |
| 1 RTX PRO 6000 + 4 Sparks | [Four Sparks](../../examples/configs/hy4-flash-exl3-k4-mc-1rtx-4spark.config) |

The v7 [MC comparison](../../scripts/bench/release-smoke-v7-mc-compact.json)
ran `original`, `k6-compact` and `fp8-compact` on the same two-RTX layout as
the K8 base. That comparison is retired (TJ 2026-12-05); its last cards stay in
the [benchmarks index](../../benchmarks/README.md#hy4-flash). The
`1 RTX + 1 Spark` and `1 RTX + 4 Sparks` supplemental matrix cards are retired
from the active published matrix (#1008); Spark serving support, starting
configs, and archived reports stay in the
[benchmarks index](../../benchmarks/README.md#hy4-flash).

## FITQ 2.0 package

[`wrldsuksgo2mars/Hy4-flash-FITQ2-4bpw`](https://huggingface.co/wrldsuksgo2mars/Hy4-flash-FITQ2-4bpw) has
native FITQ 2.0 experts and core (#1155). It needs CuteAFD newer than v9.0.0. Its [speed](#speed) is measured on 1 RTX only.
Tested layouts: 1 RTX PRO 6000 alone, 2 RTX PRO 6000 without Sparks, and 1 RTX PRO 6000 with 2 Sparks. With 1 or
4 Sparks, or with 2 RTX and Sparks, it is not tested yet. Starting configs:

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000, no Sparks | [Min](../../examples/configs/hy4-flash-fitq2-4bpw-min.config) |
| 2 RTX PRO 6000, no Sparks | [Max](../../examples/configs/hy4-flash-fitq2-4bpw-max.config) |
| 1 RTX PRO 6000 + 1, 2 or 4 Sparks | [One Spark](../../examples/configs/hy4-flash-fitq2-4bpw-1rtx-1spark.config) (set `SPARK_COUNT` and the hosts) |

Three Sparks are refused. With two RTX every expert layer fits on the cards, so the planner uses no Sparks
unless `RTX_EXPERT_LAYERS` moves layers to them.

Two things have to be there before the first start:

1. For a package without FP8 Engram tables, the second checkpoint with them and the vision tower. The launcher
   names the exact revision and the download command if it is missing.
2. A build newer than v9.0.0. Regular builds of `dev` have the package's expert programs. Until the next
   release, build a slot; `wip.sh` reads the package's codes and chooses the programs itself. Leave out
   `--role coordinator` for a layout with Sparks:

```bash
./wip.sh --slot SLOT --role coordinator --config examples/configs/hy4-flash-fitq2-4bpw-min.config
./run.sh --config examples/configs/hy4-flash-fitq2-4bpw-min.config --wip SLOT --dry-run
./run.sh --config examples/configs/hy4-flash-fitq2-4bpw-min.config --wip SLOT
```

Prefill runs in INT8 on the RTX cards and on Sparks (`EXL3_PREFILL=auto`; falling back to 16 bits on Sparks only when an installed Spark layout lacks A8 programs), and `EXL3_PREFILL=exact` runs all of it in 16 bits. Where the experts prefill at 16 bits, a prompt's short last step does too, unless `PREFILL_ROWS` is 64: then the Sparks prefill in INT8, and so do the cards if `DECODE_ROWS` is at most 64. Decode runs in INT8 too (`EXL3_DECODE=auto`), the dense core and the experts, on the RTX cards and on Sparks. INT8 experts on Sparks need a build with #1246; an older one is refused if the launch puts expert layers there, and starts with all of them on the RTX cards. With `DECODE_ROWS` above 64 the experts run a wider step as two launches of at most 64 rows, as the dense core does. Measured on 1 RTX PRO 6000 and 2 Sparks with Hy4-flash-FITQ2-4bpw: see [INT8 experts on Sparks](#int8-experts-on-sparks). `EXL3_DECODE=exact` runs all of it in 16 bits. See [FITQ INT8 decode](../options.md#fitq-int8-decode).
Packages with one or two expert widths, such as `fq4` for all experts, run the same programs as packages with mixed widths.

Prompts that arrive together may be prefilled in one unit, which can change the wording of an answer.
`PREFILL_PACKING=exact` prefills each prompt alone; it needs a build with #1240, older builds refuse to start with it.

### Speed

`Hy4-flash-FITQ2-4bpw` on one RTX PRO 6000, next to the v9 card of `Hy4-flash-EXL3-K4-MC`:

| | [FITQ2-4bpw](../../benchmarks/hy4_flash/2026-12-25-smoke-hy4-flash-fitq2-4bpw-1rtx-hy4-flash-fitq2-4bpw-min/report.svg) | [EXL3-K4-MC](../../benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg) |
| --- | ---: | ---: |
| 1 request, code | 172.5 tok/s, 19.1 ms per step | 212.5 tok/s, 17.3 ms per step |
| 1 request, prose | 98.3 tok/s | 108.5 tok/s |
| 1 request, JSON | 190.0 tok/s | 203.6 tok/s |
| 4 requests together | 264.3 tok/s | 278.3 tok/s |
| 8 requests together | 404.8 tok/s | 434.0 tok/s |
| 16 requests together | 596.3 tok/s | 584.6 tok/s |
| Prefill, 8,192 tokens | 7,874 tok/s | 5,671 tok/s |

With one request the FITQ 2.0 package is slower, with 16 requests it is about as fast, and its prefill is clearly
faster. This is not a matched comparison:

- **Build:** `dev` at 77ebac0145 (24 December 2026) for FITQ2-4bpw, v9.0.0-rc2 (17 December 2026) for EXL3-K4-MC.
- **Power limit:** 425 W throughout for FITQ2-4bpw; 425 to 600 W, 482 W on average, for EXL3-K4-MC.
- **Drafts:** on code, 53% of the drafted tokens were accepted for FITQ2-4bpw and 63% for EXL3-K4-MC.

FITQ2-4bpw ran with the defaults: core and experts in INT8 in prefill and decode, and the DFly2 drafter.

### Quality

Distance from the BF16 original on text that Hy4-flash wrote itself, next to `Hy4-flash-EXL3-K4-MC` on the same
positions (lower KL is closer):

| | Positions | FITQ2-4bpw: mean KL | EXL3-K4-MC: mean KL | FITQ2-4bpw: same first choice | EXL3-K4-MC: same first choice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode | 12,645 | 0.0075 | 0.0090 | 96.5% | 95.8% |
| Prefill | 11,731 | 0.0070 | 0.0088 | 96.8% | 96.2% |

On text that was only given to the model, both packages are much further from the original, by about the same
amount: mean KL 0.31 in decode and 0.49 in prefill for FITQ2-4bpw, 0.31 and 0.48 for EXL3-K4-MC. This comes from
given text in agent sessions and around structured output; on source files both stay at about 0.01.

Conditions: Standard-v2 on one RTX PRO 6000, 35 windows for decode and 35 others for prefill, against the F32
reference `hy4-flash-v1_20261118_own-text-bf16-f32`.

- **FITQ2-4bpw:** encoded core matrices and experts in INT8 in prefill and decode; INT8 KV cache. INT8 decode needs a
  build with #1192 for the core and with #1193 for the experts; older builds decode them in 16 bits.
- **EXL3-K4-MC:** 8-bit core (`CORE_VIEW=k8-compact`) and FP8 KV cache, measured with v7.0.0-rc3.

INT8 decode of the experts costs a little accuracy. One run each on the same positions, decode only:

| Decode | Mean KL | Same first choice |
| --- | ---: | ---: |
| Core and experts in INT8 (`EXL3_DECODE=auto`) | 0.0075 | 96.5% |
| Core in INT8, experts in 16 bits (`EXL3_DECODE=core:int8,rtx:exact`) | 0.0070 | 96.3% |
| All in 16 bits, prefill included (`EXL3_DECODE=exact`, `EXL3_PREFILL=exact`) | 0.0069 | 96.6% |

With INT8 experts, mean KL is 0.0004 higher than with 16-bit experts (95% interval 0.0002 to 0.0009), and higher in 22
of the 30 windows. The share of equal first choices shows no measurable difference. Both runs used the same build.
`EXL3_DECODE=core:int8,rtx:exact` brings back the 16-bit experts.

### INT8 experts on Sparks

`Hy4-flash-FITQ2-4bpw` on 1 RTX PRO 6000 and 2 Sparks, measured on 25 December 2026 (#1246). The experts decoded in
INT8 on the card and on the Sparks, as `EXL3_DECODE=auto` does.

Quality on generated text against the BF16 reference, with layers 21 to 41 on the Sparks:

| | 16-bit experts in decode | INT8, today's default | Difference in mean KL (95% interval) |
| --- | ---: | ---: | ---: |
| Decode, 12,645 positions | 0.0073 | 0.0073 | -0.0001 (-0.0003 to +0.0002) |
| Prefill, 11,731 positions | 0.0070 | 0.0072 | +0.0003 (+0.0000 to +0.0005) |

The 16-bit run is from the day before. Since then the Sparks' prefill has moved to INT8 as well (#1194), so the table
compares the whole default of both days, not INT8 decode alone. With INT8, 16 requests together, each prefilled on
its own, gave the same texts as one at a time, with and without the drafter.

Speed, with all 41 expert layers on the Sparks so that only their decode programs differ:

| Rows per decode step | 16 bits | INT8 | Difference |
| --- | ---: | ---: | --- |
| 17 to 64 (16 requests with drafts) | 99.9 ms | 93.9 ms | 6% shorter |
| 2 to 16 (one request with drafts) | 25.3 ms | 24.7 ms | within the spread: 2% longer in one pass, 7% shorter in the other |

Both numbers come from one pair of starts. By default only 4 expert layers are on the Sparks, so there the difference
should hardly show. 1 and 4 Sparks, and 2 RTX with Sparks, have not been run with INT8 experts.

## Hy4.1-flash

Hy4.1-flash runs in the same family: the body has the same shapes as Hy4-flash. The engine tells the two apart by
their config, never by their name. What differs:

- **Drafter (DFly2.1):** seven draft tokens a step instead of five. Each token's logits are corrected with the token
  drafted before it. `DRAFT_LENGTH` can shorten the draft.
- **Engram tables:** other contents in the same shapes, and the model was trained without rounding them to FP8
  (`engram_fp8_embedding` is false). The engine reads the package's own BF16 tables unrounded, so it needs no second
  checkpoint. They are 118.0 GiB of mapped files that stay on the coordinator: only the rows a prompt needs are read, and
  the page cache keeps as many of them as host memory allows. Keep the package on a fast local disk.
- **Reasoning effort:** the chat template knows `no_think` and `high`, not `max`.

[`wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw`](https://huggingface.co/wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw) is the published FITQ 2.0 package,
209.88 GB in all. The example configs pin its `main` at `7d8bc1ba62b9ca38286f9c8467dc73ff64d5e779`. It needs CuteAFD newer
than v9.0.0 and is tested on 1 RTX PRO 6000 without Sparks, text only, with room for 1.21 million tokens of KV cache
beside the drafter. Two RTX, Sparks and image input are not tested yet. On text that the model wrote itself, its mean KL
from the BF16 original is 0.0058 in decode and in prefill; the [model card](https://huggingface.co/wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw)
has the conditions and the results on other text.

In `main`, the experts of layers 1 to 3 have 2 bits. The branch
[`fitq-allocation`](https://huggingface.co/wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw/tree/fitq-allocation) has the 0.5 to
1.75 bits that FITQ chose for them. It is 1.43 GB smaller, which leaves room for 1.38 million tokens instead of 1.21 on
one card. In return it is further from the original on plain text without the chat format, though `main` does not predict
the real text measurably better, and on answers the two are practically equal. To use it, set `MODEL_REVISION` to the
branch's commit. Speed is measured on `fitq-allocation` only; the model card has the first figures.

Build and start it as described [above](#fitq-20-package), without the second checkpoint, with one of these configs:

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000, no Sparks | [Min](../../examples/configs/hy4.1-flash-fitq2-4bpw-min.config) |
| 2 RTX PRO 6000, no Sparks | [Max](../../examples/configs/hy4.1-flash-fitq2-4bpw-max.config) |

## Vision

`VISION=auto` serves the checkpoint's bundled 27-layer ViT (`vit.*`, 441 BF16
tensors, 0.87 GiB). It is a SigLIP2-So400m body: patch-16 biased conv
embedding, a learned 128x128 position grid resized per image, 16 heads x 72,
exact GELU, then RMSNorm and a 2x2 conv merger to the 3072-wide LM. The
checkpoint's `image_newline` closes every merged row, so an `h x w` patch grid
fills `h/2 * (w/2 + 1)` image rows between `<|hy_image start|>` and
`<|hy_image end|>`. Those rows carry interleaved 3D M-RoPE positions. Numerics
follow Tencent's serving stack (SGLang `hunyuan_v4_vl.py`), cross-checked
against Transformers PR 50903. The tower lives in its own packed arena, charged
once by joint admission, and encodes up to eight images per batched pass. Image
spans hash into exact prefix-cache marks. `VISION=off` keeps text-only serving.

## Changelog

| Release | Date | Changes | Basic eval |
| --- | --- | --- | --- |
| v8 | 2026-12-04 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v9 | 2026-12-17 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
