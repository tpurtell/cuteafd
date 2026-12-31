# ERNIE 5.5 Flash

The v9 card checkpoint is `wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC`
(revision `09ff8d43b2f40f687082bb4b6e5eb316bc7ee423`) with EXL3 K4 MUL1 routed
experts (top-10 of 512) and four dense-core views. The v9 cards and starting
configs use `CORE_VIEW=k6-compact` (v8 cards used `k8-compact`), automatic KV
sizing, the default `MLA_KV_CACHE=i8` on the six MLA-DSA layers,
`DRAFT_KV_CACHE=fp8` for the bundled dSpark drafter and `HOST_CACHE_BYTES=auto`.
Serving is text only.

On two RTX GPUs, `ATTENTION_PLACEMENT=auto` (default) resolves to `layers`:
each GPU owns the records and indexer keys of three MLA-DSA layers, and HCA
splits heads. `GRAPH_PREWARM` defaults to `off` for ERNIE, so rank-local decode
and verify graph sites capture on first use. With dSpark and no Sparks, prefill
runs one 2,048-row unit (`PREFILL_ROWS` overrides it). Against the 1,024-row
unit of the v8 cards it measured about 11% faster 8K prefill with flat C1
decode, and an 8% smaller KV pool. Options and limits:
[ERNIE 5.5 Flash](../options.md#ernie-55-flash).

The prefix cache also takes a snapshot in front of the first user message (tools and system prompt of 1,024 tokens or
more), so that a new conversation with the same beginning goes on from there. Measured on 2026-12-27 with the K4 package
on 1 RTX + 2 Sparks, `k6-compact` and dSpark, prompts of about 11,500 tokens with 9,300 in front of the first user
message: a second conversation started in 22% of the cold time (0.59 instead of 2.70 s), with the same results as a cold
run. The first one with a new beginning took 3.1% (0.08 s) longer. These are medians of the 5 or 6 pairs during which the
power limit of the card held still; all 11 pairs give 23% and 3.1%. Two RTX and the other core views take the same path but
have not been measured. `PREFIX_POINT_BOUNDARIES=0` turns it off.

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000 + 2 Sparks | [Min](../../examples/configs/ernie55-flash-exl3-k4-mc-min.config) |
| 2 RTX PRO 6000, no Sparks | [Max](../../examples/configs/ernie55-flash-exl3-k4-mc-max.config) |

## Core-view comparison

The max card also ran with `CORE_VIEW=original`, `k6-compact` and
`fp8-compact` on the same two-RTX layout for v8, changing only the view. The
4-view study retires from the active v9 multi-core views table while the min and
max `k8-compact` cards remain current and all four v8 reports remain archived in
the [benchmarks index](../../benchmarks/README.md#ernie-55-flash). Each view is one launch, not
interleaved, so the table shows where each view lands, not an A/B verdict. Some C8 and C16 cells ran under the shared 850 W power budget (about
425 W per GPU). `original` and `fp8-compact` ran on dev `b22f45ad`, which lets
the bundled drafter's BF16 projection admit the full prefill unit; on
`0ca07cb2` both views stopped at startup.

Each cell is the card's value: C1 code decode / C16 aggregate decode / 8K
prefill (tok/s), generated-row KL and top-1, admitted KV pool and readiness.

| Core view | Build | C1 / C16 / 8K tok/s | KL, top-1 | KV pool tokens | Readiness |
| --- | --- | --- | --- | ---: | ---: |
| `k8-compact` (card) | `0ca07cb2` | 308.5 / 735.3 / 5,059 | 0.0147, 97.50% | 6,365,184 | 47.3 s |
| `original` | `b22f45ad` | 271.6 / 739.8 / 5,212 | 0.0162, 97.73% | 4,827,648 | 49.5 s |
| `k6-compact` | `0ca07cb2` | 298.4 / 634.7 / 4,970 | 0.0163, 97.68% | 6,777,088 | 44.8 s |
| `fp8-compact` | `b22f45ad` | 302.2 / 617.8 / 4,805 | 0.0234, 97.15% | 6,347,520 | 89.2 s |

All four views pass the quality gate, speculation lossless and the template
and tool-call checks. The `original` view admits a smaller pool because its
BF16 core is larger. The `fp8-compact` readiness is a single launch; its cause
is not known.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v8 | 2026-12-04 | Published benchmarks | <a href="../../benchmarks/ernie55_flash/2026-12-04-smoke-ernie-5-5-flash-preview-exl3-k4-mc-1rtx-2spark-ernie55f-mc-k8-compact-min/report.svg"><img src="../../benchmarks/ernie55_flash/2026-12-04-smoke-ernie-5-5-flash-preview-exl3-k4-mc-1rtx-2spark-ernie55f-mc-k8-compact-min/card.svg" width="360" alt="ERNIE-5.5-Flash-Preview-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/ernie55_flash/2026-12-04-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k8-compact-max/report.svg"><img src="../../benchmarks/ernie55_flash/2026-12-04-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k8-compact-max/card.svg" width="360" alt="ERNIE-5.5-Flash-Preview-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/ernie55_flash/2026-12-31-smoke-ernie-5-5-flash-preview-exl3-k4-mc-1rtx-2spark-ernie55f-mc-k6-compact-min/report.svg"><img src="../../benchmarks/ernie55_flash/2026-12-31-smoke-ernie-5-5-flash-preview-exl3-k4-mc-1rtx-2spark-ernie55f-mc-k6-compact-min/card.svg" width="360" alt="ERNIE-5.5-Flash-Preview-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/ernie55_flash/2026-12-31-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k6-compact-max/report.svg"><img src="../../benchmarks/ernie55_flash/2026-12-31-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k6-compact-max/card.svg" width="360" alt="ERNIE-5.5-Flash-Preview-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v9 | 2026-12-16 | Published benchmarks | <a href="../../benchmarks/ernie55_flash/2026-12-16-smoke-ernie-5-5-flash-preview-exl3-k4-mc-1rtx-2spark-ernie55f-mc-k6-compact-min/report.svg"><img src="../../benchmarks/ernie55_flash/2026-12-16-smoke-ernie-5-5-flash-preview-exl3-k4-mc-1rtx-2spark-ernie55f-mc-k6-compact-min/card.svg" width="360" alt="ERNIE-5.5-Flash-Preview-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/ernie55_flash/2026-12-16-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k6-compact-max/report.svg"><img src="../../benchmarks/ernie55_flash/2026-12-16-smoke-ernie-5-5-flash-preview-exl3-k4-mc-2rtx-ernie55f-mc-k6-compact-max/card.svg" width="360" alt="ERNIE-5.5-Flash-Preview-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
