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
choosing a GPU. The sidecar's device-only prefix marks hold target state only.
After a prefix hit the drafter starts cold at the restored row. The primary
sizes its KV pool after the sidecar warms up.
At high concurrency, try `SIDECAR_LFM3_SPECULATOR=off` to recover that memory.

The default suits low to moderate concurrency. Two measured limits (1× RTX PRO 6000 at 425 W,
`LFM3-1.7B-NVFP4`):

- **Concurrency & drafter pass cost.** The default does not depend on the number of requests; a server
  serving full waves at 16 requests or more is still faster end-to-end with `SPECULATOR=off`, though
  steady full-batch steps are close at 16 requests. Two metrics are quoted below: **whole-wave / wall
  tok/s** divides total wave output tokens by end-to-end wall time until the slowest request finishes
  (including tail drain as requests finish at different times), while **steady tok/s** (and 1-request
  **decode tok/s**) measures step throughput while all requests in the batch remain active.

  Pre-`#1547` baseline (#1531, `DECODE_ROWS=64`, 512 tokens/request, default draft policy):

  | Requests (metric) | Without a drafter | With DFlash2 (pre-`#1547`) | Ratio |
  | --- | ---: | ---: | ---: |
  | 1 (decode tok/s) | 564 tok/s | 1,067 tok/s | 1.89 |
  | 16 (whole-wave tok/s) | 8,031 tok/s | 6,505 tok/s | 0.81 |

  The two columns of the 16-request row are from different runs of the same day (three waves without, four
  with the drafter). Each wave is 16 answers of 512 tokens; without a drafter all 16 end together, whereas
  with it they finish between 0.6 and 1.3 s so the tail runs below full batch. While all 16 were active the
  pre-`#1547` drafter averaged ~8,240 steady tok/s vs ~8,200 without it. With `#1547`'s faster GQA DFlash2
  kernels (table below), same-session interleaved measurements at 16 requests narrow the whole-wave gap to
  `0.89×` at `DECODE_ROWS=64` and `0.95×` at `DECODE_ROWS=128`, while steady full-batch throughput is
  `0.99×` at 64 rows and `1.04×` at 128 rows. At 8 requests DFlash2 beats `SPECULATOR=off` on both
  whole-wave and steady throughput. At 64 requests `SPECULATOR=off` stays fastest.
- **Cold drafts after a prefix hit** with `PREFIX_DRAFT=off`, or `auto` with `HOST_CACHE_BYTES=0`. In a
  second turn that resumed at a prefix mark without the drafter's rings, 2.23 of 15 fixed drafts were
  accepted a round. The reference drafter accepts 6.72 on the same text with the engine's 2,048 context
  rows, and 2.18 with only the rows since the hit. This is one dialogue whose answer copies numbers from
  the first turn; ten other conversations lose less (table under **Prefix cache** below). By default
  marks hold the rings.

With 15 fixed drafts and one request at a time, four prompts gave 3.08 accepted drafts a round in the
engine and 3.19 in the reference (380 rounds).

- **What runs.** Five drafter layers (hidden 2048, 16 query and 4 KV heads) read the target's
  residual stream after layers 2, 6, 10, 18 and 22 and propose 15 tokens after each anchor. The
  target verifies the block in one decode step and keeps the longest matching prefix, so the
  output is the target's own. The drafter takes its input rows from the target's embedding
  table and projects through the same table; neither is copied.
- **Memory.** About 394 MiB of drafter weights as FP8 at load (the default) or 646 MiB as stored
  BF16 (`SPECULATOR_FP8=off`), plus its context rings, and a replay record of 13 conv layers ×
  `DECODE_ROWS` × 4,096 B (3.4 MB at 64 rows, 6.8 MB at 128 rows). The plan counts all of it.
- **Verify row budget (`DECODE_ROWS`).** `DECODE_ROWS` defaults to `auto` (`64`). On one RTX with
  DFlash2 and non-BMS KV, `DECODE_ROWS=128` is supported whenever boot verify demand
  (`CONCURRENCY × (max_draft + 1)`) reaches 128 (`CONCURRENCY >= 8` at the native 15-token block,
  or `CONCURRENCY >= 16` at `DRAFT_LENGTH=7`; `CONCURRENCY > 32` keeps all context slots and chunks
  drafter passes into batches of at most 32 sequences). Requests above 128, target-only launches
  (`SPECULATOR=off`), two RTX, and BMS KV pages (`i4m`, `i8:i4m`) remain refused above 64. At 128
  rows, startup prewarms 31 padded decode graphs (`+7` stride graphs at 128 rows) with zero late
  captures and `other_bytes = 0`. Official strict lossless checks (`spec_lossless_set`, identical
  token IDs and row hashes) pass `10/10` at `DECODE_ROWS=128` both concurrently (10 requests in
  flight, exercising verify steps above 64 rows, `PREFILL_PACKING=exact`) and serially (1 request),
  alongside exact greedy text parity against `SPECULATOR=off` at C1 (`4/4`), C8 (`8/8`) and C16
  (`16/16`) and against `DECODE_ROWS=64` at C64 (`64/64`).

  Measured 1× RTX PRO 6000 (425 W, `FP8` KV, `LFM3-1.7B-NVFP4` + `LFM3-1.7B-DFlash2`, `512`
  tokens/request, `DRAFT_POLICY=history`, paired with `#1547` fast GQA DFlash2 kernels):
  - **C=8 and C=16** (`CONCURRENCY=16` boot): one symmetric interleaved session
    (`off / 64 / 128 / 128 / 64 / off`, 6 waves/arm, no dropped waves, no GPU throttling).
  - **C=64** (`CONCURRENCY=64` boot): separate 6-wave/arm interleaved `64 / 128 / 128 / 64` session
    for DFlash2, with `SPECULATOR=off` from a paired 2-wave C=64 baseline.

  | Requests | Config | Wall tok/s | Steady tok/s | `draft_ms` | `verify_ms` | Acc. drafts / seq / round | KV pool tokens |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 8 | `SPECULATOR=off` (`64`) | 4,100 | 4,243 | 0.000 | 1.831 | 0.000 | 15,523,392 |
  | 8 | `DFlash2`, `DECODE_ROWS=64` | 4,241 (1.03×) | 4,757 (1.12×) | 1.247 | 2.556 | 1.436 | 15,372,160 |
  | 8 | `DFlash2`, `DECODE_ROWS=128` | 4,185 (med 4,364) | 4,681 (med 4,777) | 1.247 | 2.634 | 1.450 | 15,362,560 (−0.06%) |
  | 16 | `SPECULATOR=off` (`64`) | 7,419 | 7,954 | 0.000 | 1.888 | 0.000 | 15,523,392 |
  | 16 | `DFlash2`, `DECODE_ROWS=64` | 6,627 (0.89×) | 7,910 (0.99×) | 1.682 | 2.634 | 1.405 | 15,372,160 |
  | 16 | `DFlash2`, `DECODE_ROWS=128` | 7,076 (0.95×, +6.8% vs 64) | 8,289 (1.04×, +4.8% vs 64) | 1.680 | 2.684 | 1.482 | 15,362,560 (−0.06%) |
  | 64 | `SPECULATOR=off` (`64`, 2 waves) | 18,557 | 21,197 | 0.000 | 2.712 | 0.000 | 15,357,568 |
  | 64 | `DFlash2`, `DECODE_ROWS=64` | 16,897 (0.91× of off) | 19,684 (0.93× of off) | 0.001 | 2.773 | 0.000 | 15,075,904 |
  | 64 | `DFlash2`, `DECODE_ROWS=128` | 10,162 (0.60× of 64) | 11,490 (0.58× of 64) | 5.820 | 3.334 | 0.814 | 15,066,624 (−0.06%) |

  At 16 requests, `DECODE_ROWS=128` beats `DECODE_ROWS=64` (+6.8% wall / +4.8% steady, raising
  accepted drafts per round from 1.405 to 1.482 for 0.06% of the KV pool; an earlier 6-wave/arm
  `64/128/128/64` run similarly measured +4.3% wall / +4.0% steady on its 3 quiet waves/arm after
  dropping the second launch pair hit by host CPU contention), while still trailing `SPECULATOR=off`
  on whole-wave throughput (0.95×) because of tail drain. At 8 requests, 128 vs 64 rows is within
  noise (one C=8 `128` wave dipped to 3,321; medians are 4,364 vs 4,277). At 64 requests, 64 anchors
  fill a 64-row verify step so `DECODE_ROWS=64` skips drafting (`16,897` wall tok/s, `0.91×` of
  `SPECULATOR=off`, or `15,786` = `0.85×` in the same C=64 session), whereas `DECODE_ROWS=128` runs
  two 32-sequence draft passes (`5.82 ms`, power-capped at 425 W) for one draft slot per request
  (`0.814` accepted); `DECODE_ROWS=64` therefore remains the default.
- **Convolution state.** With a drafter every decode step records its rows' gated convolution
  inputs and leaves the 13 conv histories alone; the kept rows are shifted in when the step is
  accepted. Attention needs nothing: rejected rows lie past the frontier.
- **One RTX only.** On two RTX the tied embedding and output head are split by vocabulary rows
  between the cards, and the drafter reads both whole on its own card. `SPECULATOR=dflash2` with
  two RTX is refused with that reason by the launcher, the planner and `serve-lfm3`, and so are
  BMS KV pages (`i4m`, `i8:i4m`) by the planner and `serve-lfm3`.
- **Past position 128,000.** The drafter was trained for 128,000 positions. Once a whole block
  no longer fits below that, the request goes on target-only to the end of the 262,144 context.
- **Prefix cache.** A prefix mark also holds the drafter's context rings of its request
  (`PREFIX_DRAFT=auto`, on with the host tier), so a follow-up turn drafts with what the drafter had
  read. The rings are 10,813,440 B with `DRAFT_KV_CACHE=fp8`, 11,141,120 B with `i8` and 20,971,520 B
  with `bf16`, beside 1,724,416 B of target state (FP8 KV). With the host tier they cost main memory and
  only the staging marks on the card grow. A mark holds no rings if the drafter has not read up to it,
  as past position 128,000; its follow-ups, and all with `PREFIX_DRAFT=off`, start cold at the restored
  row.

  In one sequential pair of runs (#1583), we estimate that restoring the rings increased
  client-observed streaming throughput by **24 %** on follow-up turns with one request at a time.
  We divided the median on/off throughput ratio for turns 2 and 3 by the first-turn ratio
  (1.274 / 1.028 ≈ 1.24). Turn 1 had no prefix hit, so it provided a baseline for changes in
  machine load between runs.

  On 2026-12-29 we ran ten three-turn conversations (up to 700 tokens per answer) first with
  `PREFIX_DRAFT=off` and then with `on` on a machine handling other work. Both runs used
  1× RTX PRO 6000 (425 W, driver 595.112.13), `LFM3-1.7B-NVFP4`, `FP8` KV and rings,
  `DECODE_ROWS=64` and the default draft policy.

  | Turn | Accepted drafts a round, off → on | Client streaming tok/s, off → on | Median on/off ratio | Median first token, off → on |
  | --- | ---: | ---: | ---: | ---: |
  | 1 (no prefix hit) | 2.03 → 2.03 | 1,044 → 1,085 | 1.03 | 5.6 → 4.9 ms |
  | 2 | 1.62 → 2.67 | 924 → 1,243 | 1.23 | 5.8 → 6.1 ms |
  | 3 | 1.89 → 3.10 | 1,006 → 1,413 | 1.37 | 7.4 → 7.4 ms |
  | 2 and 3 | 1.75 → 2.87 | 963 → 1,322 | 1.27 | 6.4 → 7.3 ms |

  All 30 answers were identical with and without the rings. All 20 follow-ups restored their
  marks from main memory. Each mark takes 1,724,416 B without the rings and
  12,537,856 B with the rings. `lfm3-golden --prefix-check-at N --draft DIR` found the restored rings
  equal byte for byte in `fp8` (marks at rows 1,000, 2,048, 5,001 and 12,289), `bf16` and `i8` (5,001),
  and the drafter's next 15 tokens the same. Not measured: several requests at once, and speed with
  `bf16` or `i8` rings. These prompts are not those of the tables above, so compare only within a table.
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
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/lfm3/2026-12-31-smoke-lfm3-1-7b-nvfp4-1rtx-lfm3-1-7b-nvfp4-min/report.svg"><img src="../../benchmarks/lfm3/2026-12-31-smoke-lfm3-1-7b-nvfp4-1rtx-lfm3-1-7b-nvfp4-min/card.svg" width="360" alt="LFM3-1.7B-NVFP4 (1× RTX)"></a> |
