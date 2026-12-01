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
