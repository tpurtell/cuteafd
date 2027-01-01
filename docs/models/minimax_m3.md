# MiniMax M3.1 Flash

> **Fidelity correction (#844).** Historical non-BMS Quick and Standard scores
> used prefill-shaped waves for the rows labeled decode with dSpark enabled.
> This includes both 2026-12-05 cards (min and max).
> The corrected scorer passed Standard-v2 on the minimum configuration.

On 2026-12-16, the minimum configuration (one RTX, three Sparks, dSpark)
passed both Standard-v2 generated-row checks at `dc88a458cf29` (#21834).
Native decode scored 12,679 rows (KL 0.0386840, top-1 94.2346%).
Prefill scored 12,080 rows (KL 0.0218027, top-1 94.3626%).

Automatic KV sizing uses the shared 2M-token target on every card, including
32 GB / RTX 5090. Placement and expert onboarding are fixed at that target;
the pool then grows into remaining admitted memory, within native encoding
limits. `KV_MAX_TOKENS` is unset by default and can explicitly cap growth.
See [memory policy](../options.md#memory-and-pools).

Native MiniMax M3.1 Flash serves through the shared scheduler, continuous
prefill executor, Spark exchange, exact prefix cache and device token selector.
Qualified layouts are one RTX PRO 6000 with three Sparks or two RTX PRO 6000
with six Sparks (the max card; four Sparks remains qualified), using the checkpoint's
MXFP8 dense core, NVFP4 W4A4 routed experts and FP8 MSA KV/index storage (default
`GQA_KV_CACHE=fp8`; opt-in `bf16`, `i8`, `i8:i4`, `i4`, BMS `i4m`/`i8:i4m`, and
RHT-128 rotated BMS `i4mr` with `DECODE_ROWS <= 64`, while `i8:i4mr` stays refused).

## Launch

Use `cuteafd serve --family minimax_m3` or `./run.sh`; the release images serve
it. The existing [minimum config](../../examples/configs/minimax-m31-flash-nvfp4-min.config)
has the qualified geometry. Set your own endpoints. Shared settings are in [MiniMax Serving](../options.md#minimax-serving).
Bundled native DSpark defaults on for one RTX, two-RTX Layers and two-RTX Heads:
unset/`SPECULATOR=auto` selects `dspark`; `SPECULATOR=off` disables it. Direct
`cuteafd serve --family minimax_m3` uses the same default, with `--dspark=false`
as its explicit disable. Drafts are verified on the shared `history` policy
(`DRAFT_POLICY`, the same for every family), with `DRAFT_LENGTH` as the
fixed-width measurement override.
The example's explicit `SPECULATOR=off` stays in force until its separate line
change joins the next placement-input publication batch; remove that line or set
`dspark` to use the family default now. `VISION=auto` starts bundled vision
when the KV pool still meets `KV_MIN_TOKENS`; `VISION=off` keeps the
text-only examples reproducible. Keep `AUDIO=off`; remaining gates are tracked in [#1856](https://github.com/tpurtell/cuteafd/issues/1856).

`ATTENTION_PLACEMENT=auto|heads` retains whole-layer ownership on one RTX
(the API calls its single-rank mode `heads`). On two RTX, `auto|heads` selects
native head splitting: 32 query heads, two KV heads and two index query heads
per rank, half KV and one independent full index copy per rank. Explicit
`layers` retains contiguous attention with qualified FP32 split FFNs.
Context placement is not implemented.

Heads decode Q/K/V/index projection, O projection, router and half-FFNs replay
through the shared graph cache; context-sensitive attention and peer
publish/wait/merge stay eager. Boot-C16 rows 1/4/16 measured graph arenas are
82 / 64 MiB with 711 / 540 sections, one 2 MiB tail per rank and shared extra:
168 / 132 MiB default reserves. Layers remains 128 / 88 MiB. Native Heads
512-row raw logits are byte-identical between graphs and eager, across two
repeats, with zero steady captures or evictions. All 60-layer prompt/turn
snapshot banks, replicated indexes, partial pages and siblings are byte-exact.

### Heads Default Decision (#2132)

TJ selected Heads as the two-RTX default on 2026-11-15 after reviewing the
same-build two-RTX + four-Spark A/B in both arm orders. One RTX is unchanged.

| Metric | Layers | Heads | Heads / Layers |
| --- | ---: | ---: | ---: |
| C1 code decode (tok/s) | 34.015 | 37.820 | 1.112 |
| 8K prefill (tok/s) | 2218.95 | 2336.01 | 1.053 |
| C16 confirm, Heads first (tok/s) | 235.400 | 284.182 | 1.207 |
| C16 earlier, reclaim-contaminated (tok/s) | 226.723 | 218.695 | 0.965 |

Start PSI was CPU/memory 0/0; confirm start page reclaim was zero. Timed Heads
C16 nevertheless recorded 13,693 pages/s reclaim in the confirm and 31,090 in
the earlier order. These caveats remain part of the evidence: the default is
user-approved, not represented as a reclaim-clean speed verdict. Both GPUs
recorded zero power-cap/thermal slowdown, busy clocks about 2.80 / 2.85 GHz,
maximum 63 C and minimum T.Limit headroom 32 C.

Quick generated fidelity passes on both layouts: Layers KL 0.023462 / top-1
95.2312%, Heads KL 0.024686 / top-1 94.9422%. Prompt 9745 / turn 9343 restore
and cold recomputation are byte-identical within each layout. FP32 reduction
order can cross MXFP8/NVFP4 quantization thresholds; exact teacher-forced FFN
inputs produce byte-identical Heads/Layers output at all tested row sizes.

Host ownership differs only by a 120 KiB expert-usage mirror. The 32 GiB host
prefix cache, 2.02 GiB RDMA rings, 97.44 MiB Spark intake and 4.42 MiB sync-H2D
staging are identical. Replicated KV/index buffers are on-device. Startup
non-file RSS is about 2.23 MiB higher for Heads; whole-host anonymous growth
in the timed windows is not process-attributable from the retained probes.

### Native DSpark Qualification (#2165)

The bundled drafter verifies causal query rows through native captured decode;
zero-proposal rounds retain target taps and publish only after the shared commit.
Strict sequential and true-concurrent boot-C4 checks pass 10/10 on one RTX and
Heads, including identical emitted IDs/raw-logit hashes. The native oracle compares
logits, taps, physical KV/index pages and full draft windows/frontiers byte-for-byte
against independent plain native decode, including a following proposal-bearing
verify/commit. No new compiled program or kernel export is needed.

Retained same-seal measurements (2026-11-15, `694026976`, RTX PRO 6000, three/four
Sparks, boot C16, one warmed launch per arm) give DSpark-on/off emitted tok/s ratios:

| Layout | C1 | C4 | C16 | Explicit 8K prefill |
| --- | ---: | ---: | ---: | ---: |
| 1 RTX + 3 Sparks | 1.755 | 1.295 | 1.122 | 0.996 |
| 2 RTX Layers + 4 Sparks | 1.869 | 1.182 | 1.031 reversed | 0.974 |
| 2 RTX Heads + 4 Sparks | 1.587 | 1.396 | 1.126 | 0.975 reversed |

The first Layers C16 pair was 0.936; the targeted reverse-order pair is
260.07 on / 252.31 off. Heads explicit 8K was initially 0.936; reversed it is
2291.15 on / 2349.07 off. The prefill cost is not hidden, and reversed values
are not presented as a repeated-session average. Shared policy's per-layer timing
is enabled in both arms; these are the measured policy's actual costs. Quality
passes on all three cards; one-RTX admitted KV pool is 1,138,688 off / 1,073,152 on,
while both two-RTX layouts keep 2,097,152 tokens.

Sweep windows show zero power-cap or thermal slowdown. Initial maximum temperature
is 58-61 C, minimum T.Limit headroom 33-38 C, available busy clocks 2767-2856 MHz
(one-RTX on lacks busy-clock samples). Reversed windows peak at 54 C with at least
40 C headroom; available busy clocks are 2782-2853 MHz. Retained receipts report
no host/fabric caveats. Receipts are `v51-minimax-native-default-ab`,
`v51-minimax-layers-c16-reversed` and `v51-minimax-heads-8192-reversed` under the
local build cache; no measurements were rerun for the default-only landing.

## Qualification

The [2026-11-14 trace-free basic card](../../benchmarks/minimax_m3/2026-11-14-custom-minimax-m3-1-flash-1rtx-3spark-minimax-flash-min-cand-r1/report.svg)
at `3a70a3768` used one RTX PRO 6000 + three Sparks, boot C16, automatic pool
and host prefix cache, and the default graph reserve. Generated aggregate
fidelity passes: KL 0.0265743, top-1 94.7977% (2076 generated rows). Context
and per-window scores are informational under the approved MiniMax scoring policy.
Prompt/turn restores (9743/9338 tokens) and cold recomputation are byte-identical.
Tool-call parsing/re-render and C1/C4 greedy identity also pass.

Basic C1/C8 are 18.42/70.37 tok/s; warmed C1/C16 sweep is 18.42/138.12 tok/s;
8K prefill is 2313 tok/s (2166 with tail). Ready time is 82.55 s; admitted
pool is 1,146,880 tokens. RTX ready and first-request reconciliation both differ
by +925,409 bytes, inside half of the 100 MiB release padding. The measured CUDA
baseline is one named resident owner; the 40 MiB graph arena has 44 MiB reserve
slack. No request errors or steady-state decode captures/evictions were observed.

Thermal conditions: basic card has 1.013 s power-cap slowdown and zero thermal
slowdown, busy SM mean 2828.6 MHz, max 62 C, minimum T.Limit headroom 32 C,
and reported cap 425-450 W. C1/C16 sweeps have zero power-cap/thermal slowdown,
busy SM means 2827/2815.4 MHz, max 62/60 C and headroom 31/35 C. Trace and
speculation instrumentation are disabled; these are not comparisons to another engine.

The canonical [Release smoke](../../benchmarks/minimax_m3/2026-11-14-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-flash-min-cand-r1/report.svg)
on the same immutable seal supplies the matrix row: C1/C8/C16
18.23/70.25/101.08 tok/s and 8K prefill 2314 tok/s. It repeats the fidelity,
exact restore and tool checks successfully. Its basic thermal window records
2.003 s power-cap slowdown, zero thermal slowdown, busy SM mean 2829.6 MHz,
max 62 C and minimum T.Limit headroom 32 C (425-450 W reported cap).
The custom qualification sweep and canonical basic concurrency are different
workloads, not a speed comparison.

## Two-RTX Qualification

The [mixed-traffic card](../../benchmarks/minimax_m3/2026-11-14-custom-minimax-m3-1-flash-2rtx-4spark-minimax-flash-min-cand-r1/report.svg)
at `60831478b` passes generated fidelity (KL 0.0245256, top-1 95.2312%), exact
prompt/turn restores (9741/9340 tokens), cold recomputation, tool re-render,
greedy C1/C4 identity and 8K context-load C1/C16 traffic. Native decode-shaped
FP32 golden separately passes KL 0.0245271/top-1 94.9422%, zero missing/nonfinite.

Mixed-card C1/C8 are 18.58/83.31 tok/s, C1/C16 sweep 18.53/171.76 tok/s,
8K prefill 2210 tok/s, pool 2,097,152 tokens and ready time 69.21 s. RTX0/1
ready and first-request memory deltas are +8,260,411/+5,237,371 bytes, within
half of release padding, with graph slack zero. Both GPUs record zero
power-cap/thermal slowdown at 425 W each; basic busy SM means 2805.5/2851.2 MHz,
max temperatures 56/62 C and minimum T.Limit headroom 37/34 C.

The canonical [two-RTX Release smoke](../../benchmarks/minimax_m3/2026-11-14-smoke-minimax-m3-1-flash-2rtx-4spark-minimax-flash-min-cand-r1/report.svg)
on the same seal supplies the matrix row: C1/C8/C16 18.54/83.43/125.91 tok/s,
8K prefill 2227 tok/s (tail 2060), pool 2,097,152 and readiness 69.61 s.
Fidelity, exact restore, tool and greedy checks pass. Both GPUs record zero
power-cap/thermal slowdown, busy SM means 2804.1/2850.7 MHz, max56/61 C and
minimum T.Limit headroom37/33 C at reported420-425/425 W caps.

## Split Graph Qualification

The same-build `5b7dd075a` graph-off versus measured-base-only TP2 diagnostic
uses 2 RTX + 4 Sparks, unchanged 2,097,152-token pool and six local TP2 expert
layers. Prefix snapshots are disabled for the cold 8K measurement, so these are
not shipping-cache readiness measurements. C1 is 18.527 -> 18.410 tok/s, C16
148.719 -> 150.353 tok/s, post-load C1 18.417 -> 18.488 tok/s and 8K prefill
2217 -> 2220 tok/s: no clear throughput change. Both Ready and first-request
memory deltas are +6,163,259 / +5,237,371 bytes, within half of release padding.
No power-cap or thermal slowdown occurs; busy SM clocks are about 2797-2805 /
2849-2855 MHz, maximum temperature 63 C and minimum T.Limit headroom 31 C.

A generated `a00` decode golden has 512 full-vocabulary rows byte-identical
between eager and graph replay; its 68 generated-role rows pass KL 0.00125054
and top-1 98.5294%. Shared counters prove 177 / 120 C1 startup captures and
90,624 / 61,440 decode hits, with zero steady captures, misses or evictions.
The C16 trace covers 531 / 360 sections across rows 1/4/16, with the same zero
steady-capture result. Real-weight dense/shared FFN padding is byte-exact at
live/bucket boundaries for both BF16 and FP32 partial wires. TP1 is unchanged.

The [canonical TP2 smoke](../../benchmarks/minimax_m3/2026-11-14-smoke-minimax-m3-1-flash-2rtx-4spark-minimax-flash-tp2-graphs/report.svg)
uses shipping prefix and shared graph-reserve defaults at `a5f41e113`. Generated
aggregate fidelity passes on 2076 rows (KL 0.0234624, top-1 95.2312%); prompt
9740 / turn 9340 restores and cold recomputation are byte-identical, tool
re-render passes, and greedy C1/C4 is 4/4. Readiness is 74.001 s, including
0.159 s of explicitly measured graph prewarm. The earlier 13.5 s A/B launch-time
difference is not attributable to graph prewarm. C1/C8/C16 are
18.661 / 83.352 / 127.724 tok/s and 8K prefill is 2221 tok/s. Ready and
first-request memory deltas are +8,260,411 / +7,334,523 bytes. Default reserves
are 128 / 88 MiB, measured arenas remain 62 / 42 MiB, and steady decode has
zero captures, eager runs or evictions. Basic power-cap/thermal slowdown is
zero on both GPUs, busy clocks 2796.7 / 2850.1 MHz, maximum temperature 63 C
and minimum T.Limit headroom 33 C. One distinct-C4 timing point reports host
page reclaim, so this smoke is correctness/default coverage, not paired speed
evidence.

## Native MXFP8 Decode

The canonical selector smokes at `4269c4b1f` cover
[1 RTX + 3 Sparks](../../benchmarks/minimax_m3/2026-11-14-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-selector-1rtx/report.svg)
and [2 RTX + 4 Sparks](../../benchmarks/minimax_m3/2026-11-14-smoke-minimax-m3-1-flash-2rtx-4spark-minimax-selector-2rtx/report.svg).
Native group-32 MXFP8 activation records and weights retain their numerics;
measured shape-specific decode tiles avoid the prefill tile's small-row waste.
C1/C8/C16 are 32.724 / 87.550 / 118.531 tok/s on one RTX and
34.457 / 111.243 / 155.004 tok/s on two RTX. Prefill 8K is 2302 / 2134 tok/s,
readiness 82.574 / 69.176 s, and pools remain 1,146,880 / 2,097,152 tokens
with zero / six local expert layers. These are canonical observations, not
an interleaved speed comparison to earlier reports.

Both cells pass generated aggregate fidelity, exact prompt/turn restores and
cold recomputation, tool re-render and C1/C4 greedy identity (4/4). One-RTX
ready/first memory delta is +925,409 bytes; two-RTX deltas are
+8,260,411 / +7,334,523 bytes, within the bar. The one-RTX basic window has
2.0 s power-cap slowdown, zero thermal slowdown, busy clock 2836.3 MHz,
maximum 62 C and minimum T.Limit headroom 36 C. Two RTX have no power-cap or
thermal slowdown, busy clocks 2790.2 / 2850.1 MHz, maximum 61 C and minimum
headroom 34 C. The two-cell build scope includes both Spark TP3 and TP4;
shared `wip-cards` derives this union automatically.

## Six-Spark Max Card

The [2026-11-16 Release smoke](../../benchmarks/minimax_m3/2026-11-16-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-6spark-smoke-cand-r1/report.svg)
at `234a3be51` selects six Sparks for the max card. The
[max config](../../examples/configs/minimax-m31-flash-nvfp4-max.config) retains
Heads, native dSpark, the automatic 2,089,408-token FP8 pool and zero onboarded
layers. The intermediate dimension divides into 512 columns per Spark.

| Metric (tok/s) | Published four Sparks | Six Sparks | Ratio |
| --- | ---: | ---: | ---: |
| C1 code | 59.66 | 70.57 | 1.183 |
| C4 | 86.93 | 123.19 | 1.417 |
| C8 | 123.90 | 156.80 | 1.266 |
| C16 | 161.85 | 213.99 | 1.322 |
| 8K prefill | 2562 | 2579 | 1.007 |

These are same-day published observations, not interleaved identical-build A/B.
One warmed launch per layout supplies the card. The six-Spark basic window
records zero power-cap and thermal slowdown, busy clocks 2791 / 2844 MHz,
maximum temperatures 55 / 60 C and minimum T.Limit headroom 39 / 33 C at
425 / 425 W. The four-Spark basic window also records zero slowdown. Advisory
host page reclaim at C8/C16/8K remains in the report; it does not trigger a
repeat session. Readiness is 26.55 s.

The Standard run scored 12,679 generated rows labeled decode in prefill-shaped
waves (KL 0.0370610, top-1 94.3844%). Its prefill section passed on 12,080
generated rows (KL 0.0212633, top-1 94.5281%). Both sections had zero missing
or non-finite rows. The thresholds are KL <= 0.05 and top-1 >= 93%. Context
and per-window scores are informational. The basic card recorded Quick
generated fidelity (KL 0.0229594, top-1 95.9056%) with the same scoring
limitation and passed lossless speculation. No launch defaults change.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v6 | 2026-11-19 | v6 reference cards for native MXFP8/NVFP4 serving with DSpark. | [1 RTX + 3 Sparks](../../benchmarks/minimax_m3/2026-11-19-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/report.svg), [2 RTX + 6 Sparks](../../benchmarks/minimax_m3/2026-11-19-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/report.svg) |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/minimax_m3/2027-01-01-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/report.svg"><img src="../../benchmarks/minimax_m3/2027-01-01-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/card.svg" width="360" alt="MiniMax-M3.1-Flash (nvfp4-g16-divisor) (1× RTX)"></a> <a href="../../benchmarks/minimax_m3/2027-01-01-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/report.svg"><img src="../../benchmarks/minimax_m3/2027-01-01-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/card.svg" width="360" alt="MiniMax-M3.1-Flash (nvfp4-g16-divisor) (2× RTX)"></a> |
| v9 | 2026-12-16 | Published benchmarks | <a href="../../benchmarks/minimax_m3/2026-12-16-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/report.svg"><img src="../../benchmarks/minimax_m3/2026-12-16-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/card.svg" width="360" alt="MiniMax-M3.1-Flash (nvfp4-g16-divisor) (1× RTX)"></a> <a href="../../benchmarks/minimax_m3/2026-12-16-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/report.svg"><img src="../../benchmarks/minimax_m3/2026-12-16-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/card.svg" width="360" alt="MiniMax-M3.1-Flash (nvfp4-g16-divisor) (2× RTX)"></a> |
| v8 | 2026-12-05 | Published benchmarks | <a href="../../benchmarks/minimax_m3/2026-12-05-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/report.svg"><img src="../../benchmarks/minimax_m3/2026-12-05-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/card.svg" width="360" alt="MiniMax-M3.1-Flash (nvfp4-g16-divisor) (1× RTX)"></a> <a href="../../benchmarks/minimax_m3/2026-12-05-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/report.svg"><img src="../../benchmarks/minimax_m3/2026-12-05-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/card.svg" width="360" alt="MiniMax-M3.1-Flash (nvfp4-g16-divisor) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/minimax_m3/2026-11-28-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/report.svg"><img src="../../benchmarks/minimax_m3/2026-11-28-smoke-minimax-m3-1-flash-1rtx-3spark-minimax-m31-flash-min/card.svg" width="360" alt="MiniMax-M3.1-Flash (nvfp4-g16-divisor) (1× RTX)"></a> <a href="../../benchmarks/minimax_m3/2026-11-28-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/report.svg"><img src="../../benchmarks/minimax_m3/2026-11-28-smoke-minimax-m3-1-flash-2rtx-6spark-minimax-m31-flash-max/card.svg" width="360" alt="MiniMax-M3.1-Flash (nvfp4-g16-divisor) (2× RTX)"></a> |
| v5.1 WIP | 2026-11-16 | Select six Sparks for the two-RTX Heads max card; retain dSpark, auto pool and zero onboarded layers. | One warmed Release smoke at `234a3be51`: C1/C16 70.57/213.99 tok/s, 1.183x/1.322x the same-day published four-Spark card; zero power-cap/thermal slowdown. Standard prefill passed. Decode scores were prefill-shaped (#844, #1856). |
| v5.1 WIP | 2026-11-14 | Qualify public one-RTX native serving, exact prefix restores, tool grammar and named baseline/graph memory owners. | Basic card at `3a70a3768`, generated aggregate fidelity pass; two-RTX and narrow heads remain gated by #1856. |
| v5.1 WIP | 2026-11-14 | Qualify public two-RTX contiguous attention and FP32 split FFNs; eager split sections, native TP2 experts and exact shared prefix state. | Golden and mixed card at `60831478b`; narrow heads/media/drafts remain pending #1856. |
| v5.1 WIP | 2026-11-15 | Replay bounded TP2 router, split FFN and fold/publication sections with per-rank measured graph owners. | Same-build C1/C16/8K A/B is throughput-neutral; generated graph/eager and real-row padding oracles are byte-exact; #2112. |
| v5.1 WIP | 2026-11-15 | Select native group-32 MXFP8 small-row projection kernels with measured row cutovers. | Canonical one/two-RTX smokes at `4269c4b1f`: C1 32.724 / 34.457 tok/s; fidelity, cache, tools and memory pass; #2111. |
| v5.1 WIP | 2026-11-16 | Refresh both reference cards with native DSpark enabled, calibrated FP8 KV scales and fixed Heads wire staging. | Release smoke at `ab605b69a`: 1 RTX + 3 Sparks C1/C4/C8/C16 49.95/68.97/96.44/125.98 tok/s; 2 RTX Heads + 4 Sparks 59.66/86.93/123.90/161.85. Generated fidelity, 128-token lossless speculation and C1/C4 identity pass; C1 proposal acceptance 47.67%/53.86% from the exact code request trace. Thermal slowdown zero; one-RTX power-cap slowdown 3.00 s, two-RTX zero. Canonical observations, not same-day A/B; #1856. |
