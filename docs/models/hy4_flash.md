# Hy4-flash

> **Retired 2026-12-26 / 2026-12-29 (#1347, #1621):** Use [Hy4.1-flash](#hy41-flash)
> for new runs. The original Hy4-flash checkpoints (`tencent/Hy4-flash`,
> `wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC`, and `wrldsuksgo2mars/Hy4-flash-FITQ2-4bpw`)
> are retired from active configs, release matrices, and local storage while engine
> serving support remains intact. The Hy4-flash results below are historical.

The historical v7–v9 Release-smoke checkpoint was `wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC`
with EXL3 K4 MUL1 routed experts and host-resident FP8 Engram tables. Its v9
cards used automatic KV sizing and `CORE_VIEW=k6-compact`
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

The historical v7 [MC comparison](../../scripts/bench/release-smoke-v7-mc-compact.json)
ran `original`, `k6-compact` and `fp8-compact` on the same two-RTX layout as
the K8 base. That comparison is retired (TJ 2026-12-05); its last cards stay in
the [benchmarks index](../../benchmarks/README.md#hy4-flash). The
`1 RTX + 1 Spark` and `1 RTX + 4 Sparks` supplemental matrix cards are retired
from the active published matrix (#1008), and all seven Hy4-flash EXL3 starting
configs were removed (#1621); Spark serving support and archived reports stay in
the [benchmarks index](../../benchmarks/README.md#hy4-flash).

## FITQ 2.0 package

[`wrldsuksgo2mars/Hy4-flash-FITQ2-4bpw`](https://huggingface.co/wrldsuksgo2mars/Hy4-flash-FITQ2-4bpw) (retired from local storage, #1621; use [Hy4.1-flash](#hy41-flash) for new runs) has
native FITQ 2.0 experts and core (#1155). It needs CuteAFD newer than v9.0.0. Its historical [speed](#speed) was measured on 1 RTX only.
Tested layouts: 1 RTX PRO 6000 alone, 2 RTX PRO 6000 without Sparks, and 1 RTX PRO 6000 with 2 Sparks. With 1 or
4 Sparks, or with 2 RTX and Sparks, it was not tested.

For `Hy4-flash-FITQ2-4bpw` and `Hy4.1-flash-FITQ2-4bpw` in SparkNest, each RTX card receives its encoded core,
vocabulary and assigned experts by push, and each Spark receives its assigned experts. From other folders both
read from the mount. The plan counts the receiver or reader buffers during loading. We checked push against the mount for
`Hy4.1-flash-FITQ2-4bpw` on 1 RTX PRO 6000 with 2 Sparks and on 2 RTX PRO 6000 without Sparks.
Push remains untested for `Hy4-flash-FITQ2-4bpw`, for 1 or 4 Sparks, and for 2 RTX with Sparks.

Prefill runs in INT8 on the RTX cards and on Sparks (`EXL3_PREFILL=auto`; falling back to 16 bits on Sparks only when an installed Spark layout lacks A8 programs), and `EXL3_PREFILL=exact` runs all of it in 16 bits. Where the experts prefill at 16 bits, a prompt's short last step does too, unless `PREFILL_ROWS` is 64: then the Sparks prefill in INT8, and so do the cards if `DECODE_ROWS` is at most 64. Decode runs in INT8 too (`EXL3_DECODE=auto`), the dense core and the experts, on the RTX cards and on Sparks. INT8 experts on Sparks need a build with #1246; an older one is refused if the launch puts expert layers there, and starts with all of them on the RTX cards. With `DECODE_ROWS` above 64 the experts run a wider step as two launches of at most 64 rows, as the dense core does. Measured on 1 RTX PRO 6000 and 2 Sparks with Hy4-flash-FITQ2-4bpw: see [INT8 experts on Sparks](#int8-experts-on-sparks). `EXL3_DECODE=exact` runs all of it in 16 bits. See [FITQ INT8 decode](../options.md#fitq-int8-decode).
Packages with one or two expert widths, such as `fq4` for all experts, run the same programs as packages with mixed widths.

With `EXPERT_SWAP_BOUNDARY=static` or `on`, the card also runs a layer alone, in prefill and in decode, if the expert cache holds all its 512 experts (#1775). Prefill on the card needs a larger expert workspace there, and the plan reserves it only if it completes a layer that way. Otherwise every layer leaves at least one expert to the Sparks. `cuteafd plan --layout` and the log of the start say which of the two it is.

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

[`wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5`](https://huggingface.co/wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5) is the current published FITQ 2.0 `4.00 bpw` package (`207.91 GB` total including `118.02 GiB` of BF16 Engram tables and a native `fq6` vision tower, replacing the earlier `wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw` @ `7d8bc1ba62b9ca38286f9c8467dc73ff64d5e779` for v10 release cards and example configs, #1602, #1625). The example configs pin its `main` at `9fc4ad8bd871cad85a1e91be9756dcb5ef7ba9f8`. It needs CuteAFD newer than v9.0.0 and is tested on 1 RTX PRO 6000 without Sparks with text and native `fq6` vision, leaving room for 1.44 million tokens of KV cache beside the `DFly2.1` drafter and vision tower. Two RTX and Spark layouts are not tested yet. On text that the model wrote itself (`hy4.1-flash-v1_20261225_own-text-bf16-f32`), its mean KL from the BF16 original is `0.0062` in decode (`97.0%` top-1) and `0.0061` in prefill (`96.9%` top-1). In matched 10-domain QuantMark (`full_standard`, 210 rows), `cal-v5` lowers overall macro KL by `15.6%` (`0.1484` vs `0.1759`), with one trade-off: on chat-formatted text (`agentic` + `realmark_sessions`), the earlier `l3k2` package (`wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw`) is closer to the original in 39 of 42 rows (macro KL `0.0198` vs `0.0244`). The [model card](https://huggingface.co/wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5) has the full calibration provenance and quantization details.

Three dense attention projections (`layers.2.self_attn.q_b_proj`, `layers.3.self_attn.o_proj`, and `layers.3.self_attn.q_b_proj`) use `fq5p5`, and its bundled ViT uses native `fq6` linear GEMMs (`fitq2_hy4f`). Complete release builds include all `FITQ_DENSE_CODES` (`fq5p5` included) and native `fq6` vision AOT (`CUTEAFD_RELEASE_FITQ2_VISION_AOT=ON` on both coordinator and Spark); when building a targeted WIP slot from the example configs, set `CUTEAFD_WIP_FITQ_DENSE_CODES=fq5p5 CUTEAFD_WIP_VISION_ATTENTION_AOT=ON CUTEAFD_WIP_FITQ2_VISION_AOT=ON` (or pass `VISION=off` for text-only serving).

Build a slot with the selected config. For a Spark layout, replace the host and address placeholders and
use `--role both`. The package needs no second checkpoint.

```bash
config=examples/configs/hy4.1-flash-fitq2-4bpw-min.config
CUTEAFD_WIP_FITQ_DENSE_CODES=fq5p5 CUTEAFD_WIP_VISION_ATTENTION_AOT=ON CUTEAFD_WIP_FITQ2_VISION_AOT=ON ./wip.sh --slot SLOT --role coordinator --config "$config"
./run.sh --config "$config" --wip SLOT --dry-run
./run.sh --config "$config" --wip SLOT
```

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000, no Sparks (`4bpw-cal-v5`) | [Min](../../examples/configs/hy4.1-flash-fitq2-4bpw-min.config) |
| 2 RTX PRO 6000, no Sparks (`4bpw-cal-v5`) | [Max](../../examples/configs/hy4.1-flash-fitq2-4bpw-max.config) |
| 1 RTX PRO 6000 + 1 Spark (`4bpw-cal-v5`) | [One Spark](../../examples/configs/hy4.1-flash-fitq2-4bpw-1rtx-1spark.config) |
| 1 RTX PRO 6000, no Sparks (`FITQ2-K4`, rev `8ab5aa979c8e5c3a5dc2fa8e96fd5f84f189be0f`, v10 1× RTX comparison) | [K4 Min](../../examples/configs/hy4.1-flash-fitq2-k4-min.config) |

## Vision

`VISION=auto` serves the checkpoint's bundled 27-layer ViT (`vit.*`, 441 BF16
tensors, 0.87 GiB; FITQ 2.0 packages quantized with `--vision fq6`, such as
`Hy4.1-flash-FITQ2-4bpw-cal-v5`, store the 162 2D ViT linear weights in `fq6`
at 0.39 GiB and serve natively). It is a SigLIP2-So400m body: patch-16 biased conv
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
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-4bpw-cal-v5-1rtx-hy4-1-flash-fitq2-4bpw-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-4bpw-cal-v5-1rtx-hy4-1-flash-fitq2-4bpw-min/card.svg" width="360" alt="Hy4.1-flash-FITQ2-4bpw-cal-v5 (FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5+FITQ fq5+FITQ fq5p5) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-4bpw-cal-v5-2rtx-hy4-1-flash-fitq2-4bpw-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-31-smoke-hy4-1-flash-fitq2-4bpw-cal-v5-2rtx-hy4-1-flash-fitq2-4bpw-max/card.svg" width="360" alt="Hy4.1-flash-FITQ2-4bpw-cal-v5 (FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4+FITQ fq4p5+FITQ fq5+FITQ fq5p5) (2× RTX)"></a> |
| v9 | 2026-12-17 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
