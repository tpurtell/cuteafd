# LiquidAI LFM3

`lfm3` (`Lfm3ForCausalLM`) serves `LiquidAI/LFM3-1.7B-NVFP4` (revision
`cfe4b5eabe33e828256f760f72c0af600ceff0ad`) on RTX GPUs only: one RTX (TP1)
or two RTX with heads split (TP2), with no Spark role. The checkpoint is a
hybrid of short causal convolutions and gated GQA attention (full layers plus
a 256-token sliding window), with ModelOpt NVFP4 W4A4 dense FFNs. There is no
media tower. One RTX drafts with the official DFlash2 drafter by default; two RTX serve
without one ([Speculation](#speculation)).

Complete release builds carry the LFM3 coordinator programs
(`CUTEAFD_RELEASE_LFM3_AOT=ON`), and `serve-lfm3` serves from the release
image. The v9 release matrix schedules the 1× RTX TP1 card (`2× RTX` TP2 stays
`n/a` in the release matrix while the 2-RTX starting config remains supported).
Options and limits: [options](../options.md).

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000, no Sparks (TP1) | [Min](../../examples/configs/lfm3-1.7b-nvfp4-min.config) |
| 2 RTX PRO 6000, no Sparks (TP2 heads) | [Max](../../examples/configs/lfm3-1.7b-nvfp4-max.config) |

## KV formats

Full attention takes `GQA_KV_CACHE=fp8` (default), `bf16`, `i8`, `i8:i4`, `i4`,
or opt-in 64-token unrotated BMS pages `i8:i4m` (`53,312` B/page on TP1,
`27,200` B/page per GPU on TP2) and `i4m` (`38,016` B/page on TP1, `19,584`
B/page per GPU on TP2; `DECODE_ROWS <= 64`, `DECODE_GRAPH_BUCKETS != on`,
rotated `i4mr`/`i8:i4mr` remain refused). The sliding window takes
`SWA_KV_CACHE=fp8` (default), `bf16` or `i8` (`i4`/`i4m`/`i4mr` refused).
`ATTENTION_PRECISION` accepts only `bf16`: there is no FP8 attention tier.

## Quality semantics

Fidelity is scored against the BF16 teacher `LiquidAI/LFM3-1.7B`. The
checkpoint's FFNs run calibrated ModelOpt W4A4, so absolute BF16-teacher
fidelity is reported as Info (`calibrated W4A4`) on cards and is not a
pass/fail gate. This applies to every KV pair: even `bf16`/`bf16` KV misses
the default `confident_top1 >= 0.98` tripwire, so the raw fidelity verdict
fails every pair.

1× RTX PRO 6000, full tier, 64 windows, 23,303 generated rows (decode path):

| GQA / SWA KV | Top-1 | Top-3 | Confident top-1 | KL | Admitted 1× RTX pool |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp8` / `fp8` (default) | 93.26% | 99.44% | 97.47% | 0.04648 | 15,525,696 (1.000×) |
| `bf16` / `bf16` | 93.14% | 99.46% | 97.36% | 0.04418 | — |
| `i8` / `i8` | 93.24% | 99.49% | 97.60% | 0.04373 | — |
| `i8:i4` / `i8` | 93.16% | 99.39% | 97.37% | 0.04714 | — |
| `i8:i4m` / `fp8` (BMS) | 93.28% | 99.45% | 97.46% | 0.04569 | 19,682,496 (1.268×) |
| `i4m` / `fp8` (BMS) | 92.90% | 99.42% | 97.33% | 0.04824 | 27,603,072 (1.778×) |
| `i4` / `i8` | 92.78% | 99.39% | 97.15% | 0.04970 | — |
| `i4` / `fp8` (K1) | 92.93% | 99.39% | 97.24% | 0.05056 | — |

The NVFP4 precision tier sets top-1 at 0.93 or higher and KL at 0.05 or lower.
`fp8`, `i8`, `i8:i4` and BMS `i8:i4m` full-attention KV match or beat the
`bf16` control (`i8:i4m` beats `fp8` on decode KL `−0.00079`, u95 `+0.00074`,
and top-1 `+0.026 pp`, clearing 0.005 paired non-inferiority on both decode and
prefill while expanding the 1× RTX pool `1.268×`). BMS `i4m` expands the pool
`1.778×`, clears 0.005 paired KL non-inferiority vs `fp8` on both decode
(`+0.00176`, u95 `+0.00354`) and prefill (`+0.00175`, u95 `+0.00329`, top-1
`93.08%`), and strictly beats K1 `i4`/`fp8` on decode KL (`−0.00232`, u95
`−0.00074 < 0`, cutting KL loss vs `fp8` by 56.9%) and prefill top-1 (`+0.43
pp`) and KL (`−0.00165`, u95 `−0.00034 < 0`), while decode top-1 (`92.90%`)
sits 0.10 points under the 0.93 bar; cards keep the `fp8`/`fp8` default and
treat `i8:i4m`/`i4m`/`i4` as opt-in capacity options. The 2-RTX (TP2) layout
has no fidelity measurement yet.

## Speculation

LFM3 drafts by default on one RTX (#1581): `SPECULATOR` unset, `auto` or `dflash2` adds LiquidAI's
official drafter `LiquidAI/LFM3-1.7B-DFlash2` (revision `2e5428869729d8afd7824b06d88c531d06593a92`;
`SPECULATOR_MODEL_ID` / `SPECULATOR_MODEL_REVISION` override it). `SPECULATOR=off` serves without it.
A drafter that is not on the machine stops the launch with its download command.

| Layout | `SPECULATOR` unset or `auto` | `SPECULATOR=dflash2` |
| --- | --- | --- |
| 1 RTX | drafts | drafts |
| 1 RTX with BMS KV pages (`GQA_KV_CACHE=i4m`, `i8:i4m`) | no drafter, with a note | refused |
| 2 RTX | no drafter, with a note | refused |

The in-process sidecar has its own `SIDECAR_LFM3_SPECULATOR` setting. With
`SIDECAR_LFM3` enabled, `auto` (the default) and `dflash2` load the same pinned
drafter on the sidecar's single RTX rank, even when the primary spans two cards.
`off` disables sidecar drafting. With `ELASTIC_VMM=on`, the sidecar's mapped slot
has no drafter storage, so `auto` serves without it and `dflash2` is refused.

The static sidecar runs at full speed. The launcher's deployment plan includes
the sidecar's drafter weights, context rings, workspace and graph reserve before
choosing a GPU. The primary sizes its KV pool after the sidecar warms up.
At high concurrency, try `SIDECAR_LFM3_SPECULATOR=off` to recover that memory.

The default suits a few requests at a time. Two measured limits (#1531, 2026-12-28, 1× RTX PRO 6000 at
425 W, `LFM3-1.7B-NVFP4`, `DECODE_ROWS=64`):

- **Slower at 16 requests.** The default does not depend on the number of requests; a server that is
  mostly full is faster with `SPECULATOR=off`. 512 tokens a request, default draft policy:

  | Requests | Without a drafter | With DFlash2 | Ratio |
  | --- | --- | --- | --- |
  | 1 (decode) | 564 tok/s | 1,067 tok/s | 1.89 |
  | 16 (whole wave) | 8,031 tok/s | 6,505 tok/s | 0.81 |

  The two columns of the last row are from different runs of the same day (three waves without, four with the
  drafter). Each wave is 16 answers of 512 tokens. Without a drafter all 16 end together; with it they end between
  0.6 and 1.3 s, and the later half of the wave runs with fewer than 16. While all 16 are active the
  drafter's steps make about 8,240 tok/s against about 8,200 without it, so with a queue that refills the slots
  the two should be close; that was not measured.
  Such a step takes 5.3 ms: 2.3 ms drafter pass, 2.6 ms verify, 0.35 ms the rest. 64 decode rows leave
  each request room for about 3 drafts there; 2.6 are drafted and 1.7 accepted, so this is not the drafter's
  own limit. The pass runs the drafter's FP8 matrices 128 rows at a time. 64 at a time gave the same texts, a pass of
  2.7 ms and 6,243 tok/s; up to 4 requests both are the same.
- **Cold drafts after a prefix hit.** In a second turn that resumed at a prefix mark, 2.23 of 15 fixed
  drafts were accepted a round. The reference drafter accepts 6.72 on the same text with the engine's
  2,048 context rows, and 2.18 with only the rows since the hit. This is one dialogue whose answer copies
  numbers from the first turn, so an ordinary chat probably loses less.

With 15 fixed drafts and one request at a time, four prompts gave 3.08 accepted drafts a round in the
engine and 3.19 in the reference (380 rounds).

- **What runs.** Five drafter layers (hidden 2048, 16 query and 4 KV heads) read the target's
  residual stream after layers 2, 6, 10, 18 and 22 and propose 15 tokens after each anchor. The
  target verifies the block in one decode step and keeps the longest matching prefix, so the
  output is the target's own. The drafter takes its input rows from the target's embedding
  table and projects through the same table; neither is copied.
- **Memory.** About 394 MiB of drafter weights as FP8 at load (the default) or 646 MiB as stored
  BF16 (`SPECULATOR_FP8=off`), plus its context rings, and a replay record of 13 conv layers ×
  `DECODE_ROWS` × 4,096 B (3.4 MB at 64 rows). The plan counts all of it.
- **Convolution state.** With a drafter every decode step records its rows' gated convolution
  inputs and leaves the 13 conv histories alone; the kept rows are shifted in when the step is
  accepted. Attention needs nothing: rejected rows lie past the frontier.
- **One RTX only.** On two RTX the tied embedding and output head are split by vocabulary rows
  between the cards, and the drafter reads both whole on its own card. `SPECULATOR=dflash2` with
  two RTX is refused with that reason by the launcher, the planner and `serve-lfm3`, and so are
  BMS KV pages (`i4m`, `i8:i4m`) by the planner and `serve-lfm3`.
- **Past position 128,000.** The drafter was trained for 128,000 positions. Once a whole block
  no longer fits below that, the request goes on target-only to the end of the 262,144 context.
- **Prefix cache.** Marks hold no drafter state. After a prefix hit the drafter starts cold at
  the restored frontier and warms up over the following tokens (the loss is measured above).
- **Limits.** No token tree or longer blocks.
- **Drafter rings.** `DRAFT_KV_CACHE` stores them as `fp8` (the default), `bf16` or `i8`; the plan
  charges the format that is set. The in-process LFM3 sidecar always uses FP8 drafter
  projections and rings, independently of the primary model's `DRAFT_KV_CACHE` and `SPECULATOR_FP8`.

Target-only decode on RTX PRO 6000 measures 536.34 / 3,676.88 / 7,428.45 tok/s (1× RTX TP1) and
672.65 / 4,179.06 / 7,631.67 tok/s (2× RTX TP2 heads) at C1 / C8 / C16 (separate qualification
sweeps, clean thermals).

### Gate 4

The published cards predate the drafter: they are target-only and carry the shared **no-speculator Gate 4 exemption**
([shared-engine Gate 4](../architecture/shared-engine.md#6-gates-for-a-new-family)):
- `cuteafd bench` records baseline `spec_lossless` as `skipped` (`no speculator`)
  and the `spec_lossless_set` panel as `unsupported`
  (`no speculator: nothing to check`; reported as `skipped` by `wip-cards.py`).
- Published cards and reports display `speculator none` (`no speculation`).
- Decode invariance is verified instead through batch-width bitwise invariance
  (`--verify-rows 1,4,16,64`: zero argmax differences and `0.000e+00` KL/NLL
  delta across 4,465 generated rows) and eager-vs-graphed decode plus exact
  prefix-restore checks (`lfm3-golden --check-decode-graphs --prefix-check-at`).

A card of the one-RTX default has the drafter and needs the lossless check instead of the exemption.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v9 | 2026-12-16 | Published benchmarks | <a href="../../benchmarks/lfm3/2026-12-16-smoke-lfm3-1-7b-nvfp4-1rtx-lfm3-1-7b-nvfp4-min/report.svg"><img src="../../benchmarks/lfm3/2026-12-16-smoke-lfm3-1-7b-nvfp4-1rtx-lfm3-1-7b-nvfp4-min/card.svg" width="360" alt="LFM3-1.7B-NVFP4 (1× RTX)"></a> |
