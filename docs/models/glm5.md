# GLM 5.3

The v7/v8 release cards use K8 compact on 1 RTX + 4 Sparks and 2 RTX + 6
Sparks (v9+ MC main cards switch to K6 compact). V7 drops the original, K6 compact and FP8 compact comparison (TJ 2026-11-28); its last cards stay pinned in the [comparison matrix](../../scripts/bench/release-smoke-v7-mc-compact.json)'s retired list. EXLR8 support is retired (#1478); historical cards remain archived below.

Automatic KV sizing uses the shared 2M-token target on every card, including
32 GB / RTX 5090. Placement and expert onboarding are fixed at that target;
the pool then grows into remaining admitted memory, within native encoding
limits. `KV_MAX_TOKENS` is unset by default and can explicitly cap growth.
See [memory policy](../options.md#memory-and-pools).

Ported from `../glmrt`: MLA with a DeepSeek Sparse Attention (DSA) indexer,
a top-8 sigmoid router, and a DFlash2 draft speculator.

## Supported checkpoints / quants

- `zai-org/GLM-5.3` official FP8 — supported, but only fits a small KV pool
  at full size; EXL3 and NVFP4 quants are the recommended way to run the
  full model (see `PLAN.md` quant scope).
- `wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC` at
  `2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e` - EXL3 K4 routed experts
  with original BF16, K8 and K6 core views. This replaces the standalone
  `GLM-5.3-EXL3-K4-v1` and `GLM-5.3-EXL3-K4-Core-K6` release rows;
  their historical reports remain archived. MC original min/max, all three
  max core views and all three min Standard fidelity views are measured
  ([#1906](https://github.com/tpurtell/cuteafd/issues/1906)).
- NVIDIA ModelOpt NVFP4 (`nvidia/GLM-5.3-NVFP4`) — routed experts in NVFP4
  group-16; dense parts run through the FP8-block/W8A8 paths described
  below.

**Starting configs** (the release images serve them; replace the
placeholder Spark hosts and addresses): MC original
[min](../../examples/configs/glm53-exl3-k4-mc-min.config) ·
[max](../../examples/configs/glm53-exl3-k4-mc-max.config).
NVFP4 still loads, but its retired-card recipes were deleted with the
standalone EXL3 K4-v1 and K4-Core-K6 ones once their checkpoints left our store
(#637); `CORE_VIEW=k6-compact` on the MC configs gives the K6 core.

For checkpoints with a supported bundled vision tower, `VISION=auto` admits it
when the KV pool still meets `KV_MIN_TOKENS`.

## Core views

The old `-HQA` checkpoint was withdrawn from Hugging Face. Use the published MC checkpoint for selectable core views.

The published MC follows the [MC contract](../mc-checkpoints.md).
`CORE_VIEW=original` (default) restores the source-native BF16 core;
`k8-compact` and `k6-compact` select complete native trellis cores, including
attention, dense/shared FFNs and the vocabulary head. Experts and non-core
tensors are shared unchanged. Repaired revisions also restore native BF16
MTP core matrices in `original`; stored compact views keep their K4 MTP core.
MTP routed experts remain quantized and unchanged. Native MTP is unused with
the shipped external drafters: both MTP core and MTP experts retain speculator
ownership, are not loaded or charged, and are not converted by `fp8-compact`. Plain checkpoints refuse compact selectors.
Selected metadata and fingerprints are immutable across planning and serving.

The MC min/max configs above pin `MODEL_ID`, `MODEL_REVISION` and
`CORE_VIEW=original`. The [v7 release smoke matrix](../../scripts/bench/release-smoke-v7.json)
overrides the core view and keeps DFlash2 on both layouts.

`fp8-compact` is an explicit, quality-affecting opt-in. Metadata-selected
attention, dense/shared FFN and vocabulary-head matrices use native block FP8
(E4M3 values plus F32 block-128 scales) in the final target arena. Selection is
per projection: unselected group members, KvB and indexer tensors stay BF16.
The native MTP layer remains unused. The head uses the shared Muse/GLM/Step
executor with independent target/drafter scratch, not a BF16 shadow.
Requires the v52e coordinator projection exports. Max-card qualification on
2026-11-16 passes Standard generated-row quality and strict DFlash2 losslessness
(10/10 cases, token IDs and row hashes exact). `original` remains the default.

One warmed launch per view on 2 RTX PRO 6000 + 6 Sparks, 425 W/card,
checkpoint `2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e`, engine `a0751bf38`:

| Metric | Original | FP8 compact |
| --- | ---: | ---: |
| C1 emitted tok/s | 49.04 | 53.52 |
| C16 emitted tok/s | 180.68 | 191.81 |
| 8K prefill tok/s | 3392 | 3122 |
| KV pool tokens | 2097152 | 2097152 |
| Onboarded RTX expert layers | 5 | 8 |
| Generated decode KL / top-1 | 0.03686 / 94.544% | 0.04530 / 94.091% |
| Generated prefill KL / top-1 | 0.03100 / 95.177% | 0.03880 / 94.775% |

All 106 input-determined prompt hashes match. Decode windows have zero power-cap
or thermal slowdown; busy GPU1 C16 clocks are 2851/2833 MHz. Prefill incurs
about 1 power-cap GPU-second on original versus 2-3 on FP8, no thermal
slowdown, maximum 75 C and minimum T.Limit headroom 23 C across points.
Corrected CUDA peaks (observer context removed) are GPU0 99.60 to 99.38 GB,
GPU1 98.10 to 98.96 GB: extra onboarding consumes weight savings. Absolute
family quality bars pass, but the added KL is not a paired non-inferiority
claim. Evidence is retained in PR #2214 and task `v5x-mc-fp8-glm-scratch-fixed`.

Standard fidelity (2026-11-13) uses the published 32 decode + 32 prefill
windows rooted at `zai-org/GLM-5.3-BF16`, on the min card. Both paths use
bounded streamed prefill scoring (`full-prefill-logits=false`); every completed
path scored 16,384 positions with zero missing or non-finite rows. The
routed-expert 4 to <6 bpw bar is generated-row KL <= 0.05 and top-1 >= 0.93;
context-inclusive scores are informational, not the qualification policy.

| View / report | Path | All KL / top-1 | Generated KL / top-1 | All / generated NLL | Tier verdict |
| --- | --- | --- | --- | --- | --- |
| [original](../../benchmarks/glm5/2026-11-13-custom-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-original-fidelity-min-cand-r1/report.json) | decode | 0.37971 / 89.40% | 0.03769 / 94.64% | 1.08586 / 0.21380 | pass |
| [original](../../benchmarks/glm5/2026-11-13-custom-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-original-fidelity-min-cand-r1/report.json) | prefill | 0.24984 / 91.52% | 0.03105 / 94.93% | 0.84777 / 0.19732 | pass |
| [k8-compact](../../benchmarks/glm5/2026-11-13-custom-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k8-compact-fidelity-min-cand-r1/report.json) | decode | 0.38169 / 89.31% | 0.03690 / 94.82% | 1.12098 / 0.21919 | pass |
| [k8-compact](../../benchmarks/glm5/2026-11-13-custom-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k8-compact-fidelity-min-cand-r1/report.json) | prefill | 0.25403 / 91.53% | 0.03181 / 95.09% | 0.87328 / 0.19533 | pass |
| [k6-compact](../../benchmarks/glm5/2026-11-13-custom-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k6-compact-fidelity-min-cand-r1/report.json) | decode | 0.37460 / 89.56% | 0.03797 / 94.49% | 1.05540 / 0.21935 | pass |
| [k6-compact](../../benchmarks/glm5/2026-11-13-custom-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k6-compact-fidelity-min-cand-r1/report.json) | prefill | 0.24913 / 91.67% | 0.03410 / 95.09% | 0.83868 / 0.20053 | pass |

One launch per view, default speculation, floating 850 W shared budget.
No software/hardware thermal slowdown occurred. GPU0 panel windows:

| View | Power-cap seconds | Busy SM clock | Max temperature | Min T.Limit headroom |
| --- | ---: | ---: | ---: | ---: |
| original | 51.9 s | 2478 MHz | 66 C | 30 C |
| k8-compact | 54.9 s | 2150 MHz | 69 C | 25 C |
| k6-compact | 52.9 s | 2186 MHz | 69 C | 25 C |

K8 completed after the family-owned DFlash target-head admission fix
([#1965](https://github.com/tpurtell/cuteafd/pull/1965)); its launch, scoring and
teardown all exited successfully.

Original fidelity completed before a bounded teardown timeout; subsequent
inspection confirmed the serving container absent. The report counts; the
cleanup issue is tracked in [#1948](https://github.com/tpurtell/cuteafd/issues/1948).

## MC original min card

The 2026-11-13 [Release smoke report](../../benchmarks/glm5/2026-11-13-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-original-min-cand-r1/report.svg),
including quick fidelity and exact prefix-cache checks, passes quality.
C1 / C8 / 8K / 8K-with-tail: 44.73 / 79.24 /
2775 / 2586 tok/s. This is a single warmed
candidate run, not an A/B speed claim. Host page-reclaim caveats are retained
in the run evidence; they do not trigger a repeat campaign.

Baseline GPU0: 38.0 s power-cap, zero thermal slowdown,
2640 MHz busy SM clock, 71 C maximum temperature,
27 C minimum T.Limit headroom, floating 850 W shared budget.

## MC max core-view cards

Measured 2026-11-13 on two RTX PRO 6000 GPUs plus six Sparks, with a
2,097,152-token pool, default speculation and one warmed launch per view.
All six campaign jobs completed with exit 0 and passed quick fidelity and
speculation losslessness. These smoke checks complement, not replace, the
published Standard fidelity panels above.

| View / report | C1 | C8 | 8K | 8K with tail |
| --- | ---: | ---: | ---: | ---: |
| [original](../../benchmarks/glm5/2026-11-13-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-original-max-cand-r1/report.svg) | 51.24 | 100.20 | 3356 | 3126 |
| [k8-compact](../../benchmarks/glm5/2026-11-13-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k8-compact-max-cand-r1/report.svg) | 50.17 | 105.86 | 3373 | 3057 |
| [k6-compact](../../benchmarks/glm5/2026-11-13-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k6-compact-max-cand-r1/report.svg) | 56.82 | 105.27 | 3285 | 3102 |

Rates are tok/s. Host page-reclaim and CPU/memory-pressure caveats remain
in the raw campaign evidence (`ab_verdict=rerun`); there is **no causal
core-view speed claim** and no extra comparison run. Original selects the
release-table cell; compact views remain supplementary reports.

No software/hardware thermal slowdown occurred in any recorded window.
Baseline windows below use GPU0 / GPU1 order; floating daemon budget 850 W.
Power-cap throttling reflects that budget, not thermal slowdown.

| View | Power-cap seconds | Busy SM clock (MHz) | Max temperature (C) | Min T.Limit headroom (C) |
| --- | ---: | ---: | ---: | ---: |
| original | 4.0 / 6.0 | 2682 / 2823 | 63 / 68 | 30 / 28 |
| k8-compact | 9.0 / 6.0 | 2564 / 2784 | 66 / 73 | 27 / 22 |
| k6-compact | 8.0 / 5.0 | 2532 / 2774 | 66 / 74 | 30 / 24 |

Prompt-end, turn-end and short fresh-continuation cache checks passed,
including byte-identical cold recomputes, for every view.

## Engineering summary

- Attention: MLA with a DSA indexer selecting top-k tokens; pool-gated
  indexer variant shares a previous full layer's selection on shared-indexer
  layers. Dense first layers, then MoE from `first_moe_layer` on.
- Router: sigmoid noaux_tc with `e_score_correction_bias`, routed scale 2.5,
  top-8 of the checkpoint's expert count.
- Routed experts run on Spark TP via `expertd-native`: FP8 128x128
  blocks, EXL3 K4/K5, or ModelOpt NVFP4 (group 16). The solver can also place
  a local RTX TP2 routed prefix through the shared expert backends
  ([P9 qualification](https://github.com/tpurtell/cuteafd/pull/148)); its measured
  qualification is EXL3 K4, not a blanket native NVFP4 hardware claim.
- Speculator: the native MTP layer is not run — DFlash2 external drafters
  are the measured-best speculator for this family, with an adaptive policy
  priced by distinct Spark expert reads.
- Native K6 uses the shared trellis projection contracts, without a BF16
  dense/head shadow. The stored 640-channel `kv_a` output completes its
  native transform before cropping to 576 logical channels. DFlash2 borrows
  the resident K6 target head on its admitted stream; unused K4 MTP weights
  are validated but are not loaded into the routed workers.
- KV format: FP8 MLA latent record (E4M3 + per-128 FP32 group scales, plus
  BF16 RoPE where the layer carries rotary dims); mHC hyper-connections with
  Sinkhorn iterations and an `hc_head` final collapse.
- RTX/Spark layouts: natural minimum is 1 RTX + 4 Sparks with a DFlash2
  drafter; maximum is 2 RTX + 6 Sparks. On two GPUs the projections are
  head-split (`q_b`/`kv_b`/`o_proj`/shared expert, one hidden all-reduce per
  layer) and the attention placement defaults to `context`: each 64-row KV
  page lives once, on GPU `j mod 2`, and decode exchanges the query halves,
  the indexer candidates and the head partials (`ATTENTION_PLACEMENT=heads`
  keeps the replicated latent). Prefill gathers the history into a staging
  view and runs the head-split programs on it, byte-identical to `heads`.
- Prefix cache: page-only state; under `context` each page is stored once
  from its owner, and the pinned host tier is on. Snapshots are taken in front
  of the first user message (tools and system prompt of 1,024 tokens or more),
  at prompt end and at turn end. The first prompt with a new such part took about
  0.36 s longer in the test (#1304), each later one started about 3.6 s sooner.
- Sparse-MLA prefill uses native BF16 QK and PV with FP32 accumulation under
  both `ATTENTION_PRECISION` settings. It widens the stored E4M3 codes exactly,
  applies the record scales in FP32 after QK, and rounds scale-weighted P to
  BF16 for PV. There is no separate lower tier for native prefill.

## Default precision (single residency)

Every weight has one resident format. Precision is chosen by measurement:
FP8 converts at load into the only copy where it is faster and the golden
stays within ~0.005 nat KL/NLL; drafters run FP8 whenever emitted tok/s is
higher (they cannot change the output). Measured 2026-10-03, natural minimum,
one warm launch per arm, `CONCURRENCY=4`, code tok/s (C4 aggregate), golden
512 tokens.

| Arm | C1 | C4 | 8K prefill | KL · top-1 · NLL |
| --- | ---: | ---: | ---: | --- |
| checkpoint (BF16 DFlash2) | 41.5 | 63.9 | 2,609 | 0.022 · 90.2% · 3.548 |
| **FP8 DFlash2 (default)** | 43.9 | 71.1 | 2,627 | 0.022 · 90.2% · 3.548 |

GLM 5.3 EXL3 K4, 1 RTX + 4 Sparks. `SPECULATOR_FP8=off` keeps the BF16 drafter.

| Attention configuration | Default | Contract |
| --- | --- | --- |
| `ATTENTION_PLAN_ROWS` / `--attention-plan-rows` | `auto` | Numerical recipe chosen once before admission: loaded drafter width + 1, clamped to 64; without a drafter, 1. Explicit 1..64 overrides it. Serial decode and verification share the recipe; selected scratch covers all 64 execution rows. |

## D-GLM attention qualification

`context` remains the default. Explicit `layers` uses the shared owner-aware
pipeline, whole attention/cache/indexer groups on one GPU, split FFNs and
AfterAttention residual broadcasts. Decode and verify keep one packed step;
ordered prefill currently supports at most two lanes, versus three by default
for `context`. Matched comparisons pin two lanes in both modes; default
three-lane Context 8K prefill is a separate measurement.

The initial 2026-10-15 campaign is **not qualified**: both Layers launches
failed the prefill device-logits return contract after graph warmup, and a
Context launch failed the shared expert-worker CUDA memory query. All three
matched pairs must restart on one fixed sealed candidate, at exactly
2,097,152 pool tokens, two RTX PRO 6000 GPUs and six expert ranks. No placement
speedup or default decision follows from the incomplete arms.

Owned-phase graph calibration from those two launches (78 layers, two TP2
expert layers, 1M context, 213 shapes, 49,416 executables per rank):

| Ready graph bytes | Rank 0 | Rank 1 |
| --- | ---: | ---: |
| Provisional estimate | 8,400,720,000 | 8,400,720,000 |
| Measured capture delta | 5,790,236,672 | 5,762,973,696 |
| Calibrated estimate (117,000 bytes/executable) | 5,781,672,000 | 5,781,672,000 |

The calibrated errors are 8.2 / 17.8 MiB; a separate 10% growth reserve is not
counted at ready. This is an SM120 RTX PRO 6000 measurement, not a 5090 or
arbitrary-shape qualification; new hardware/census and full ready-ledger
agreement require rechecking.

The final Context carry-over check, `ae1c2627` versus sealed K4
`3be01a02`, produced byte-identical saved F32 logits (6,000 x 154,880;
SHA256 `d31225130e056c1237628424d4d2a3cb2f2c1bdaec2bdd106b5d7dbc73dc184b`).
Both used a 2M pool, three prefill lanes and all 78 layers, with routed experts
intentionally skipped to isolate the unchanged coordinator path. NLL was
9.045842721924554 on both; maximum absolute difference and KL were zero.
This is not a routed-expert quality result.

The fresh 2026-10-16 three-session campaign on that same seal is **not
qualified**. All six launches served the exact 2,097,152-token pool; quick
fidelity and `cache_exact` passed in every arm. Layers passed strict lossless
10/10 in all three sessions. Context passed 10/10, then 9/10 (token 109,
0.0054-nat margin), then 5/10. The third Context session also failed baseline
speculation losslessness at token 85/128 with a 0.351-nat margin, while its
repeated drafts-off output and all 128 recorded rows were byte-identical.
Its strict code-5 case diverged at token 89 with a 0.8107-nat margin. These
are correctness failures under investigation, not accepted rounding or
fabric-related speed caveats. Exact retained-prompt replay, fixed verify
widths and a current-base check are required before attribution.

The final Layers census changed to three TP2 expert layers: 49,203
executables per rank over 213 shapes. Predicted ready graph bytes were
5,756,751,000 per rank; measured capture deltas were 5,767,168,000 and
5,739,905,024 bytes, within 10 / 17 MiB. This clears the graph-component
64-MiB bar, not the still-pending full tagged ready-ledger comparison.
Every arm retained an A/B rerun verdict from fabric/residual-traffic caveats;
the third Layers arm additionally failed matched prompt hashes. No speed
or placement-default decision follows. The separate default-three-lane
8K run is held until the correctness investigation is resolved.

The 2026-10-17 attribution follow-up did **not reproduce** the Context
failure. In one queue turn, immutable original seal `3be01a02` ran first,
then rebased K4 head `1bdda27c`; each used its own matching launcher and the
same benchmark client. Both used the original nonce `301102bc7c4af2fa`,
baseline then strict-set then client-sweep order, two prefill lanes, plan
rows 8, exactly 2,097,152 pool tokens, two RTX PRO 6000 GPUs and six expert
ranks. Both passed strict 10/10 with identical generated IDs and raw-logit
row hashes, quick fidelity and `cache_exact` (prompt and turn restores plus
cold recompute). Neither encountered the known Spark admission query OOM.

The current head additionally saved 456 paired full-vocabulary F32
log-probability rows: code-1/2/3/5/6/7, generated offsets 25 through 100,
154,880 entries per row. All pairs were byte-identical; both KL directions,
L2 and maximum absolute difference were zero. Original-seal diagnostics
were trace-only because its immutable server predates row-dump support.
Two independent plain-base full-order checks also passed strict 10/10,
quick fidelity and exact cache restore. These are scoped non-reproductions,
not a proven root cause, evidence that later fixes cured the earlier
failure, or general row/batch invariance. The earlier failures remain part
of the record. Full tagged ready-ledger agreement and a new matched
placement decision remain pending; Context stays the default.

D-GLM is **decided: Context default, Layers explicit** after the 2026-10-17
single matched decision pair on sealed `1bdda27c`. Layers ran first, then
Context, with two lanes, plan rows 8, exactly 2,097,152 pool tokens, two
RTX PRO 6000 GPUs and six expert ranks. Prompt hashes matched. Both passed
quick fidelity, `cache_exact` and strict 10/10 IDs/raw-logit hashes.

`ATTENTION_PLACEMENT=layers` is an explicit opt-in in release and WIP
launches; `auto` still resolves to `context` on a supported two-GPU layout.
The launcher logs the explicit choice, and image/program and memory admission
remain mandatory. Older images without the executor/programs are not enabled
by this launcher change.

| Client measurement | Layers | Context | Layers / Context |
| --- | ---: | ---: | ---: |
| C1 code decode, tok/s | 45.77 | 47.70 | 0.96 |
| C16 code decode, tok/s | 123.46 | 136.00 | 0.91 |
| Cold 8K prefill, tok/s | 1,198.25 | 2,323.74 | 0.52 |
| Cold 8K TTFT, s | 6.713 | 3.462 | 1.94 |

These measurements are **provisional**: both arms retained fabric/foreign
traffic A/B rerun flags, and Layers also reported sequence/retransmit
warnings. They do not establish an accepted speedup or precise regression
magnitude. The default-change bar (C1 at least 1.03, C16 at least 0.98) was
not met; there is no reason to change Context or repeat this campaign.
Default-three-lane Context performance and full ready-memory agreement
are not qualified by this two-lane decision pair.

## Known limits

<!-- release-v2-limits -->
- **Memory vs. kernel support:** checkpoint context and compiled index extent are 1,048,576 tokens. Default effective context is separately bounded by the admitted pool and reported on each card; below 262,144 is a per-cell agentic-floor finding. A memory-fitting layout alone does not qualify a full-length prompt. The 31.8 GiB no-fit cells are separate memory rejections with six Sparks; increasing compiled extent does not remove their byte shortfalls.
- `wrldsuksgo2mars/GLM-5.3-EXL3-K4-v1` does not fit a single 32 GB coordinator even with all six Sparks (planner memory rejection, not a missing kernel); it needs a larger coordinator card or a different checkpoint/placement. Historical v2 planner at the 31.8 GiB cap with automatic pool: rtx0 full memory layout needs 38219720132 bytes, budget 31997506355 bytes, shortfall 6222213777 bytes. See the linked planner-only 5090 cell; no performance was measured.
- `nvidia/GLM-5.3-NVFP4` does not fit a single 32 GB coordinator even with all six Sparks (planner memory rejection, not a missing kernel); it needs a larger coordinator card or a different checkpoint/placement. Historical v2 planner at the 31.8 GiB cap with automatic pool: coordinator weights need 52.6 GiB, over the 32 GiB coordinator budget; rtx0 full memory layout needs 54111029708 bytes, budget 31997506355 bytes, shortfall 22113523353 bytes. See the linked planner-only 5090 cell; no performance was measured.

- Official FP8 is outside the v1 release scope: its routed expert weights
  exceed the six-Spark serving budget. EXL3 and NVFP4 cover this family in
  the release matrix.

- A local RTX TP2 expert prefix is supported (P9), but that is not a claim
  that the entire model fits RTX-only; the reference layouts still use Sparks.
- Speculative verify and plain decode, and C1/C4 greedy outputs, can differ.
  The current smoke gate permits verified numerical rounding; it does not
  establish byte-identical speculative output or batch invariance.
  The Core-K6 qualification additionally passed the ten-case strict lossless
  set on the minimum layout: all 128 token IDs and raw-logit row hashes per
  case matched drafts on/off, with real verified/accepted drafts recorded.
  Both layouts passed exact prompt/turn cache restores and quick fidelity
  against the official BF16 root. These scoped checks are not a general
  row/batch-invariance or full-context qualification.
- Prefill remains Spark-bound at both reference layouts; additional RTX
  head-split capacity does not remove the expert-wave bottleneck.
- Declared NVFP4 routed experts use native W4A4 at every row count, including
  decode and verify, with per-expert checkpoint calibration and BF16 Spark
  ingress. The W4A16 serving fallback and intermediate FP8 wire quantization
  were removed ([checkpoint-numerics change](https://github.com/tpurtell/cuteafd/commit/a69d81625c86119a2c239ac0c888d33e5c3010a1)).
  Gate/up input scales must agree for the fused activation quantization;
  small-row throughput tuning remains separate from arithmetic support.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v5.1 WIP | 2026-11-13 | MC original min/max Release smoke, max K8/K6 cards and published Standard fidelity (#1906). | [Original min](../../benchmarks/glm5/2026-11-13-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-original-min-cand-r1/report.svg) |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/glm5/2026-12-31-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k6-compact-min/report.svg"><img src="../../benchmarks/glm5/2026-12-31-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k6-compact-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-12-31-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k6-compact-max/report.svg"><img src="../../benchmarks/glm5/2026-12-31-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k6-compact-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v9 | 2026-12-16 | Published benchmarks | <a href="../../benchmarks/glm5/2026-12-16-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k6-compact-min/report.svg"><img src="../../benchmarks/glm5/2026-12-16-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k6-compact-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-12-16-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k6-compact-max/report.svg"><img src="../../benchmarks/glm5/2026-12-16-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k6-compact-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v8 | 2026-12-05 | Published benchmarks | <a href="../../benchmarks/glm5/2026-12-05-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k8-compact-min/report.svg"><img src="../../benchmarks/glm5/2026-12-05-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k8-compact-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-12-05-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5/2026-12-05-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/glm5/2026-11-28-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k8-compact-min/report.svg"><img src="../../benchmarks/glm5/2026-11-28-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-k8-compact-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-11-28-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5/2026-11-28-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v6 | 2026-11-19 | Published benchmarks | <a href="../../benchmarks/glm5/2026-11-19-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-original-min/report.svg"><img src="../../benchmarks/glm5/2026-11-19-smoke-glm-5-3-exl3-k4-mc-1rtx-4spark-glm53-mc-original-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-11-19-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-original-max/report.svg"><img src="../../benchmarks/glm5/2026-11-19-smoke-glm-5-3-exl3-k4-mc-2rtx-6spark-glm53-mc-original-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5/2026-11-19-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/report.svg"><img src="../../benchmarks/glm5/2026-11-19-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/card.svg" width="360" alt="glm-5.3-exlr8-k2-k3-k4 (1× RTX)"></a> |
| v2 | 2026-10-09 | Thinking-off template correction; exact full-logits fidelity workspace admission; runtime-sized SM120 launches and robust GPU/RDMA selection; shared C8 and fidelity tiers. | <a href="../../benchmarks/glm5/2026-10-09-smoke-glm53-exl3-no-fit-rc3-sim5090/report.svg"><img src="../../benchmarks/glm5/2026-10-09-smoke-glm53-exl3-no-fit-rc3-sim5090/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (5090)"></a> <a href="../../benchmarks/glm5/2026-10-09-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min-rc3/report.svg"><img src="../../benchmarks/glm5/2026-10-09-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min-rc3/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-09-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max-rc3/report.svg"><img src="../../benchmarks/glm5/2026-10-09-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max-rc3/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-09-smoke-glm53-nvfp4-no-fit-rc3-sim5090/report.svg"><img src="../../benchmarks/glm5/2026-10-09-smoke-glm53-nvfp4-no-fit-rc3-sim5090/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (5090)"></a> <a href="../../benchmarks/glm5/2026-10-09-smoke-glm-5-3-nvfp4-1rtx-4spark-glm53-nvfp4-min-rc3/report.svg"><img src="../../benchmarks/glm5/2026-10-09-smoke-glm-5-3-nvfp4-1rtx-4spark-glm53-nvfp4-min-rc3/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-09-smoke-glm-5-3-nvfp4-2rtx-6spark-glm53-nvfp4-max-rc3/report.svg"><img src="../../benchmarks/glm5/2026-10-09-smoke-glm-5-3-nvfp4-2rtx-6spark-glm53-nvfp4-max-rc3/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (2× RTX)"></a> |
| v5 | 2026-11-10 | Published benchmarks | <a href="../../benchmarks/glm5/2026-11-10-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/report.svg"><img src="../../benchmarks/glm5/2026-11-10-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/card.svg" width="360" alt="glm-5.3-exlr8-k2-k3-k4 (1× RTX)"></a> |
| v4.1 | 2026-10-31 | Spark EXL3 FC1 rotation in-tile on DGX Spark (#913, fixes #912): max 8K prefill 2.6k → 3.5k. | <a href="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/report.svg"><img src="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max/report.svg"><img src="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exl3-k4-core-k6-1rtx-4spark-glm53-exl3-k6core-min/report.svg"><img src="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exl3-k4-core-k6-1rtx-4spark-glm53-exl3-k6core-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-Core-K6 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-core-k6-2rtx-6spark-glm53-exl3-k6core-max/report.svg"><img src="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-core-k6-2rtx-6spark-glm53-exl3-k6core-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-Core-K6 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-nvfp4-1rtx-4spark-glm53-nvfp4-min/report.svg"><img src="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-nvfp4-1rtx-4spark-glm53-nvfp4-min/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/report.svg"><img src="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/card.svg" width="360" alt="glm-5.3-exlr8-k2-k3-k4 (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-max/report.svg"><img src="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-max/card.svg" width="360" alt="glm-5.3-exlr8-k2-k3-k4 (2× RTX)"></a> |
| v4 | 2026-10-30 | Published benchmarks | <a href="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/report.svg"><img src="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max/report.svg"><img src="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exl3-k4-core-k6-1rtx-4spark-glm53-exl3-k6core-min/report.svg"><img src="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exl3-k4-core-k6-1rtx-4spark-glm53-exl3-k6core-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-Core-K6 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-core-k6-2rtx-6spark-glm53-exl3-k6core-max/report.svg"><img src="../../benchmarks/glm5/2026-10-31-smoke-glm-5-3-exl3-k4-core-k6-2rtx-6spark-glm53-exl3-k6core-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-Core-K6 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/report.svg"><img src="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-1rtx-4spark-glm53-exlr8-min/card.svg" width="360" alt="glm-5.3-exlr8-k2-k3-k4 (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-max/report.svg"><img src="../../benchmarks/glm5/2026-10-30-smoke-glm-5-3-exlr8-k2-k3-k4-2rtx-6spark-glm53-exlr8-max/card.svg" width="360" alt="glm-5.3-exlr8-k2-k3-k4 (2× RTX)"></a> |
| v3 | 2026-10-18 | Published benchmarks | <a href="../../benchmarks/glm5/2026-10-18-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/report.svg"><img src="../../benchmarks/glm5/2026-10-18-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5/2026-10-18-smoke-glm-5-3-nvfp4-1rtx-4spark-glm53-nvfp4-min/report.svg"><img src="../../benchmarks/glm5/2026-10-18-smoke-glm-5-3-nvfp4-1rtx-4spark-glm53-nvfp4-min/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (1× RTX)"></a> |
| v1 | 2026-10-04 | E4M3 MLA prefill, Spark EXL3 wave scheduling and TP6 tiles; bounded decode graphs and automatic KV pool; FP8 DFlash2; stop-token grammar completion. | <a href="../../benchmarks/glm5/2026-10-04-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/report.svg"><img src="../../benchmarks/glm5/2026-10-04-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark-glm53-exl3-min/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (min)"></a> <a href="../../benchmarks/glm5/2026-10-04-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max/report.svg"><img src="../../benchmarks/glm5/2026-10-04-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark-glm53-exl3-max/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (max)"></a> <a href="../../benchmarks/glm5/2026-10-04-smoke-glm-5-3-nvfp4-1rtx-6spark-glm53-nvfp4-min/report.svg"><img src="../../benchmarks/glm5/2026-10-04-smoke-glm-5-3-nvfp4-1rtx-6spark-glm53-nvfp4-min/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (min)"></a> <a href="../../benchmarks/glm5/2026-10-04-smoke-glm-5-3-nvfp4-2rtx-6spark-glm53-nvfp4-max/report.svg"><img src="../../benchmarks/glm5/2026-10-04-smoke-glm-5-3-nvfp4-2rtx-6spark-glm53-nvfp4-max/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (max)"></a> |
| v0 | 2026-10-02 | First release | <a href="../../benchmarks/glm5/2026-10-02-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark/report.svg"><img src="../../benchmarks/glm5/2026-10-02-smoke-glm-5-3-exl3-k4-v1-1rtx-4spark/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (min)"></a> <a href="../../benchmarks/glm5/2026-10-02-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark/report.svg"><img src="../../benchmarks/glm5/2026-10-02-smoke-glm-5-3-exl3-k4-v1-2rtx-6spark/card.svg" width="360" alt="GLM-5.3-EXL3-K4-v1 (exl3-k4) (max)"></a> <a href="../../benchmarks/glm5/2026-10-02-smoke-glm-5-3-nvfp4-1rtx-6spark/report.svg"><img src="../../benchmarks/glm5/2026-10-02-smoke-glm-5-3-nvfp4-1rtx-6spark/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (min)"></a> <a href="../../benchmarks/glm5/2026-10-02-smoke-glm-5-3-nvfp4-2rtx-6spark/report.svg"><img src="../../benchmarks/glm5/2026-10-02-smoke-glm-5-3-nvfp4-2rtx-6spark/card.svg" width="360" alt="GLM-5.3-NVFP4 (nvfp4-g16) (max)"></a> |

## Additional benchmarks

| Engine version | Date | Profile | Hardware | Report |
| --- | --- | --- | --- | --- |

_No additional benchmark reports yet._
