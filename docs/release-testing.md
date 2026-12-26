# How releases are measured

## Cards

Each model and quant gets a basic profile on two reference layouts: the
natural minimum (1× RTX + the fewest Sparks it fits) and the maximum
(2× RTX + 4 or 6 Sparks).

Release smoke measures text C1 decode, warmed C8 aggregate code throughput,
cold exactly-8,192-token prefill (served tokenizer and chat template), quick fidelity against the family golden reference, exact
prefix-cache restore and lossless speculation. It is not a full multimodal,
full-context or C16 qualification. Cards are single launches, not A/B
measurements: compare cells across releases only with matched-prompt runs
(`scripts/bench/wip-cards.py --interleave --matched-prompts`, see
[WIP hardware cards](wip-cards.md)), because speculative decode speed depends
on the prompt. A release regression is C1 more than 3% slower in every
matched pair, or a median more than 5% slower.

### INT8 decode and build scope

Record the build and exported model set on speed cards and in kernel duels.
Run published release cards on the release image. For dense FITQ INT8 decode,
[the exporter](../python/tools/aot/export_b12x_dense_trellis_k6_aot.py)
(`add_fitq_a8_decode`) shares an input step by input width and codebook.
For each input step, the exporter takes the first group in
`A8_DECODE_COUNTER_ORDER` with a matching matrix. The widest output in
that group sets the counter width. Only matrices of that width can use
SparkInfer’s cross-CTA shared-memory route. Adding a later group leaves
earlier groups’ routes unchanged.

On GLM-5.3 Flash TP2, the 8192 → 4096 sparse attention output projection
gets counters in a Flash-only build. In the release set, NemoChonk Flash’s
8192 → 5632 projection gets them and GLM Flash uses N16 at 1 and 16 rows.
With no drafts, those rows correspond to C1 and C16.

| Estimated time saved per step by the Flash-only route | C1 | C16 |
|---|---:|---:|
| K6 | +3.40 µs | +36.55 µs |
| K8 | −8.65 µs | −24.13 µs |

An RTX PRO 6000 microbenchmark (SparkInfer `11a3378358`, `_fitq_a8_decode.py`)
gave bit-identical F32 outputs in all four cases. Estimates multiply the
median paired input + GEMM time difference on one rank (20 pairs) by 11
sparse layers. The ranks run concurrently. Even if the full K6 savings
carry through, a 3% reduction requires a release step of at most 0.113 ms
at C1 or 1.218 ms at C16. End-to-end step times were not measured here.

GLM-5.4 belongs to a later group. Its TP2 attention output projection
(8192 → 6144) gets counters in a GLM-5.4-only build. In the release set,
the earlier group retains the 5632-wide counters. The same RTX test
gave bit-identical F32 outputs for both routes at each width and row count.

| Estimated time saved per step by the GLM-5.4-only route | C1 | C16 |
|---|---:|---:|
| K6 | +726.09 µs | +873.49 µs |
| K8 | −435.78 µs | −412.15 µs |

With speculation off, each rank runs this projection 106 times per step
(78 layers plus 28 repeated passes). Multiplying the median paired savings
by 106 gives the estimates above. Even with full overlap between ranks
and all savings exposed, a 3% K6 reduction requires a release step of at
most 24.20 ms at C1 or 29.12 ms at C16. K8 was slower on the model-only
route. Check the release build at the same concurrency before drawing
conclusions about end-to-end speed.

## Retired 5090 cards

Current cards have no 5090 column. Older memory-capped PRO 6000 simulations
remain in benchmark history and README's retired cards. Planner-only no-fit
reports contain no performance.

## Context

Memory fit, compiled extent and the admitted pool are distinct. GLM, GLM Flash,
V4 and V4.1 compile a 1,048,576-token index extent; Qwen's is clamped to its
checkpoint's 262,144. The admitted pool can reduce effective context: cards
report it, and values below the 262,144-token agentic floor are listed as
findings, never hidden by enlarging pools.

## v2.0.0 matrix

26 natural-minimum/maximum cells: 23 pass every check, the two V4.1 NVFP4 cells
fail fidelity (not recommended) and the V4 Pro EXL3 minimum fails fidelity at
KL 0.0605. All three required spot checks pass, as do the GLM draft-kernel
selftests on SM120 and SM121. The simulated-5090 column has nine passing cells,
one V4.1 NVFP4 fidelity FAIL and four planner-only no-fit cells. The Qwen EXL3
1× RTX row also lists a separate no-Spark card with vision on RTX0 at a fixed
262,144-token pool. Vision state per cell is in the family pages.

rc3 (promoted unchanged to v2.0.0) changed the Spark transport every Spark
family shares, so rc2 and rc3 were compared on matched prompts, three
interleaved pairs per card: MiMo V2.6 Flash minimum, GLM 5.3 EXL3 maximum,
V4 Flash maximum and GLM Flash tr3 maximum. No card regressed: paired-median C1
changed +0.2%, +2.9%, +0.1% and −1.6%; decode with speculation off +0.2%,
+0.5%, 0.0% and −1.5%. Below the regression threshold, and not established
changes: C8 −3.9% on GLM 5.3 and −3.8% on GLM Flash tr3 (MiMo and V4 flat), and
V4 Flash 8K prefill −2.6%.

MiMo V2.6 Flash MOPD replaced the legacy Flash rows; its
[text-only bring-up qualification](models/mimo_v2.md#flash-mopd-qualification-2026-10-05)
keeps its original conditions.

Prefill warm-ups use the same exact token length as their timed request.
Earlier approximate-8K results are not directly comparable. Reports include
a development-only **8K w/tail** point: `3 * served unit rows + 40` tokens
(8,296 for 2,752-row units), with requested/actual counts and unit/tail shape.
It is not drawn on card images or published in README tables.
