# Qwen 3.8 Flash Next

Automatic KV sizing uses the shared 2M-token target on every card, including
32 GB / RTX 5090. Placement and expert onboarding are fixed at that target;
the pool then grows into remaining admitted memory, within native encoding
limits. `KV_MAX_TOKENS` is unset by default and can explicitly cap growth.
See [memory policy](../options.md#memory-and-pools).

`qwen4_exp`: Gated DeltaNet (GDN) linear attention with a full-attention
layer every fourth, a PLE n-gram memory table, and fused expert tensors.

## Supported checkpoints / quants

- `Qwen/Qwen3.8-Flash-Next` official release — FP8 128x128-block routed
  experts (`qwen4:fp8`).
- EXL3 K4.25 publications of the same checkpoint (`qwen4:exl3-k45`): active
  `wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1` (BF16 host-mapped PLE
  tables; replaces the deleted `PLE-FP8-v1` hybrid checkpoint, `#1484`).
- NVIDIA ModelOpt NVFP4 — routed experts run native W4A4 (`qwen4:nvfp4`).

**Starting configs** (replace the placeholder Spark hosts and addresses):
EXL3 K4.25 [min](../../examples/configs/qwen38-exl3-min.config)
(`wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1`); NVFP4
[min](../../examples/configs/qwen38-nvfp4-min.config).

## Engineering summary

- Attention: Gated DeltaNet linear recurrence on most layers, full GQA with
  an indexer every fourth layer.
- Shared expert with a sigmoid gate; hyper-connections (low-rank) mix the
  residual stream alongside the router.
- PLE n-gram memory table: a mapped table gathering 16 rows of 160 per token
  from pinned host RAM (or GPU), with bounded prefetch.
- Routed experts: 512 experts, top-10, hidden 2560 / intermediate 640, SiLU
  unclamped, stored as one fused `[experts, ...]` tensor per projection per
  layer; EXL3 K4/K5, FP8 128x128 blocks, or ModelOpt NVFP4 group-16; a local
  (RTX-resident, TP1) expert path is supported.
- Speculator: native MTP (full attention, 512 experts, and a hyper-connection
  feedback path). The launcher defaults to MTP3 when the checkpoint declares
  its one native MTP layer, across supported expert formats and local/Spark layouts; `SPECULATOR=off` disables it and `SPECULATOR_DEPTH` overrides the
  depth. The policy adapts the number of drafts to concurrency and acceptance.
- KV precision: `GQA_KV_CACHE=fp8|bf16|i8|i8:i4|i4` (default `fp8`), forwarded as `--gqa-kv-cache`
  on plan and serve.
- RTX/Spark layouts: qualified EXL3 fits on one RTX with resident local
  experts; the official FP8 expert package (~173 GB) does not fit one RTX.
  Spark EXL3 supports whole-expert TP1 and TP4 using uneven intermediate
  slices for the 640-wide experts. The qualified small-RTX layout keeps
  backbone experts on one Spark and the MTP layer's experts on the RTX.
- Prefix cache: merged — 256-row units over the full-attention layers, a
  combined GDN-state + PLE mark, with n-gram history recomputed from token
  ids rather than cached.

## Default precision (single residency)

Every weight has one resident format. Precision is chosen by measurement:
FP8 converts at load into the only copy where it is faster and the golden
stays within ~0.005 nat KL/NLL; drafters run FP8 when delivered tok/s is
higher and the speculation-lossless gate passes. Measured 2026-10-03,
then-current one-RTX reference, one warm launch per arm, `CONCURRENCY=4`, code tok/s
(C4 aggregate), golden 512 tokens.

| Arm | C1 | C4 | 8K prefill | KL · top-1 · NLL |
| --- | ---: | ---: | ---: | --- |
| checkpoint (BF16 projections, head) | 196 | 439 | 6,146 | 0.034 · 88.5% · 3.297 |
| **FP8 head (default)** | 222 | 441 | 6,100 | 0.036 · 88.5% · 3.300 |
| FP8 head + FP8 GDN/attention projections | 247 | 489 | 6,177 | 0.046 · 86.7% · 3.360 |

Qwen 3.8 Flash Next EXL3 K4.25, 1 RTX, MTP 3. FP8 projections fail the KL gate (+0.012) and stay opt-in (`QWEN_FP8_DECODE=on`); `QWEN_FP8_HEAD=off` keeps BF16. The target and MTP share the same head; enabling MTP adds no second vocabulary-head copy.

## Default speculation and placement

`EXPERT_BACKEND=auto` prefers resident local EXL3 experts when the planner
admits the weights, MTP, serving reservations and requested KV pool. An unset
or `auto` `SPECULATOR` selects native MTP whenever the checkpoint declares its
one physical MTP layer, regardless of expert quantization or admitted Spark
world. Rust resolves three recursive drafts by default; explicit
`SPECULATOR_DEPTH` overrides that depth and `SPECULATOR=off` disables drafting.
Missing kernel/tensor routes and multiple physical MTP layers refuse precisely.

| Attention configuration | Default | Contract |
| --- | --- | --- |
| `ATTENTION_PLAN_ROWS` / `--attention-plan-rows` | `auto` | Numerical recipe from actually loaded MTP depth + 1, clamped to 64; without MTP, 1. Explicit 1..64 overrides it. Split count and merge backend stay fixed for decode/verify; explicit prefill remains direct, including short prefills. |

The default is selected by delivered C1/C4 code and reasoning-on agentic
tok/s, with C16 and 8K prefill measured alongside. Native MTP also prefills
its own attention state. Release smoke uses
the current speculation-lossless rule: a greedy flip is informational when
plain decode repeats every token and row exactly and verify rows already
differed before the flip. A sudden state change still fails. Golden NLL and
prefix-cache restore checks must pass.

## EXL3 reference configurations (v1, historical)

This section records the v1 reference recipe; the v2 release cards use the 1× RTX local-expert minimum with automatic pool, the simulated-5090 cell with one Spark, and the separate no-Spark vision card.

The natural minimum is a 32 GB RTX + one Spark; the maximum is one RTX
PRO 6000 with resident local experts. The minimum card uses an RTX PRO
6000 at 325 W with a **32 GiB logical device ceiling**, not a physical 5090.
It validates capacity, not 5090 throughput. Both cards load
`wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1`, revision
`888306bd3996d6317758c07df50622829259ad17`.

Common launcher settings: `CONCURRENCY=4`, `MAX_CONTEXT_TOKENS=16384`,
`MAX_OUTPUT_TOKENS=4096`, `POOL_TOKENS=32768`, `PREFIX_CACHE_ENTRIES=20`,
`SPECULATOR=mtp`, `SPECULATOR_DEPTH=3`, `COPY_DRAFTS=off`. Keep the default
BF16 projections, shared single-copy FP8 head, and mapped host PLE table.

- Minimum: `RTX_GPUS=1`, `GPU_MEMORY_CAP=32GiB`,
  `EXPERT_BACKEND=spark`, `SPARK_COUNT=1`, `SPARK_HOSTS=moa`,
  `SPARK_MEMORY_CAP=110000000000`. All backbone experts are on moa;
  only the one MTP expert layer stays on the coordinator.
- Maximum: `RTX_GPUS=1`, `EXPERT_BACKEND=local`, `SPARK_COUNT=0`; omit the
  GPU memory cap. Backbone and MTP experts stay resident on the RTX.

`cuteafd plan MODEL --layout --rtx 1 --gpu-memory-cap 32GiB --spark-ranks 1`
models the ceiling. The same launcher budget is enforced before weight,
KV, workspace and graph allocations and includes physical/untracked device
usage; it does not reserve a dummy allocation or alter SM/L2 geometry.
Mapped host PLE backing is not charged as device memory. Explicit KV pools
are refused on shortfall, not silently reduced.

The new minimum, speculation-off control and local maximum pass Release
smoke. Their teacher-forced rows are byte-identical at all 512 golden
positions; this smoke set is not a new precision qualification. Prompt-end
and turn-end prefix restores pass. MTP3 wins the matched minimum C1/C4 code
and reasoning-on code-agent measurements, so the reference retains MTP3.
Readiness includes Spark loading in the launcher, whereas the card's
readiness field measures only the coordinator process.

## Known limits

<!-- release-v2-limits -->
- **Historical v2 agentic-floor findings:** `qwen38-nvfp4-min` admits effective context 217,856 tokens and `qwen38-nvfp4-sim5090` 243,456, both with automatic pools, below the 262,144-token floor. C1/C8/~8K and quick fidelity/cache pass; these are capacity findings, not compiled-extent or quality failures.
- **Vision on one RTX:** `VISION=auto` admits the bundled tower whenever the KV pool still meets `KV_MIN_TOKENS`. The earlier pool-target-first policy made the 1× RTX `qwen38-exl3-min` and `qwen38-nvfp4-min` cards text-only. The simulated-5090 cells place vision on a Spark. A fixed `POOL_TOKENS=262144` with `VISION=rtx:0` admits vision for EXL3: the separate "1× RTX, no Sparks (local experts)" card serves at C1 229 / C8 718 / 8K 6,393 with KL 0.015 and exact cache. NVFP4 at the same settings is refused at startup: "fixed Qwen KV pool of 262144 tokens does not fit with 30380 startup graphs (5003075616 graph reserve bytes)".
- **Planner vs runtime pool:** the planner under-charges startup graphs (536,870,912 B planned vs 5,003,075,616 B reserved at runtime) and, for NVFP4, expert scratch (+1,063,126,016 B), so local planner pools (EXL3 541,696, NVFP4 436,480) exceed runtime pools (367,872, 218,112). Cards report the runtime value; closing the gap is v3 admission work.
- **Memory vs. kernel support:** checkpoint and exported index extent are 262,144 tokens (clamped to Qwen geometry). The default effective context is also bounded by the admitted pool and reported on each card; below 262,144 is a per-cell agentic-floor finding. The historical v2 cards use one coordinator; current Spark-free two-RTX layouts support whole-layer attention ownership and native TP2 local experts.
- **Two-RTX qualification:** [P10](https://github.com/tpurtell/cuteafd/pull/147) qualified the Spark-free EXL3/MTP3 layout (strict 10/10 and exact prefix restore), now the default when two RTX are requested without Sparks. One-RTX, split-off and Spark layouts retain single-GPU attention. This does not add a head-split executor or qualify every quant.

- FP8 experts have no Spark TP layout yet: 640 is not evenly divisible the
  way the FP8 MoE kernel currently tiles larger TP degrees. Spark supports
  EXL3 and NVFP4; the official FP8 checkpoint is outside the v1 smoke matrix.
- Spark workers serve backbone expert layers only. Native MTP
  keeps `mtp.layers.0.mlp.experts` resident on the coordinator; it does not
  copy backbone experts there. Spark MTP3 is qualified for EXL3 TP1. An unset
  Spark speculator follows checkpoint-native presence, just like local placement.
- The historical local EXL3 C1 difference includes the change from v0
  decode-only FP8 projections with dual residency to BF16 projections.
  Matched BF16 ABAB passes parity. Single-copy FP8 projections remain
  opt-in because their golden NLL/KL misses the precision gate.
- The automatic MTP default is independent of expert format; unsupported native
  tensor/kernel routes still refuse through the runtime contract.
- Local NVFP4 supports explicit `SPECULATOR=mtp`, `SPECULATOR_DEPTH=3`.
  Routed layers use the NVFP4 TP1 package; the MTP layer uses the FP8 TP1
  package. Both stay resident, with one copy per layer and separately
  admitted prefill scratch. This fixes the earlier minimum-card launch failure.
  The automatic MTP default covers local EXL3 and NVFP4, as the release cards ran.
- MTP verify and plain decode can differ at low-margin greedy positions,
  and C1/C4 outputs can differ. The current gate accepts proven verify
  rounding; byte-identical speculation and batch invariance are open. The
  new minimum passes its speculation probe byte-exactly; the local maximum
  passes via the existing near-tie rule. This is not a universal lossless proof.
- Tool calls parse, reasoning is retained, and short reasoning-on code-agent
  sessions succeed. Chat-template tool-result re-render still differs from
  the original token prefix and is informational, not byte-exact.
- The supported Spark-free pair owns whole layers. `ATTENTION_PLACEMENT=heads`
  opts into a head split of attention and the shared expert over two RTX, with
  EXL3 experts, the BF16 core and FP8 or BF16 KV; the MTP layer stays whole on
  the first one, and the second one holds the wider half of the routed experts
  (384 of 640 units). Against whole layers on the same pair (#863, EXL3-K4.25,
  FP8 KV, MTP3, 2× RTX PRO 6000) decode was 22.5%, 17.8%, 8.1% and 23.7% faster
  at 1, 8, 16 and 64 requests and 8K / 12K prefill 13.7% / 11.1% faster;
  speculative decode matched plain decode bit for bit over 79 steps, and the
  KL increase against one RTX had upper 95% bounds of 0.00120 (decode) and
  0.00101 (prefill). It stays opt-in.
  Spark expert placement is slower than qualified local EXL3 at the reference
  configurations.
- One-RTX NVFP4 local experts must fit resident weight and serving
  reservations. Implicit paging was removed; `--expert-window` explicitly
  enables the slower paging fallback. The local automatic MTP default covers
  EXL3 and NVFP4.
- Declared NVFP4 routed experts use native W4A4 at every row count,
  including decode and verify; the W4A16 serving fallback was removed
  ([checkpoint-numerics change](https://github.com/tpurtell/cuteafd/commit/a69d81625c86119a2c239ac0c888d33e5c3010a1)).
  Small-row throughput tuning remains separate from arithmetic support.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v2 | 2026-10-09 | Bundled vision auto admission with calibrated image token cap; precreated serving graphs and bounded verify rows; unified SM120/small-card admission; resident local one-RTX reference and explicit no-two-GPU-split column; separate 1× RTX no-Spark card with vision on RTX0 at a fixed 262,144 pool (default 1× RTX cells are text-only). | <a href="../../benchmarks/qwen4/2026-10-09-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-1spark-qwen38-exl3-rc3-sim5090/report.svg"><img src="../../benchmarks/qwen4/2026-10-09-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-1spark-qwen38-exl3-rc3-sim5090/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (5090)"></a> <a href="../../benchmarks/qwen4/2026-10-09-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-nospark-vision-rc3/report.svg"><img src="../../benchmarks/qwen4/2026-10-09-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-nospark-vision-rc3/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> <a href="../../benchmarks/qwen4/2026-10-09-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-rc3-sim5090/report.svg"><img src="../../benchmarks/qwen4/2026-10-09-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-rc3-sim5090/card.svg" width="360" alt="Qwen3.8-Flash-Next-NVFP4 (nvfp4-g16) (5090)"></a> <a href="../../benchmarks/qwen4/2026-10-09-smoke-qwen3-8-flash-next-nvfp4-1rtx-qwen38-nvfp4-min-rc3/report.svg"><img src="../../benchmarks/qwen4/2026-10-09-smoke-qwen3-8-flash-next-nvfp4-1rtx-qwen38-nvfp4-min-rc3/card.svg" width="360" alt="Qwen3.8-Flash-Next-NVFP4 (nvfp4-g16) (1× RTX)"></a> |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/qwen4/2026-12-31-smoke-qwen3-8-flash-next-exl3-k4-25-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-12-31-smoke-qwen3-8-flash-next-exl3-k4-25-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> |
| v9 | 2026-12-16 | Published benchmarks | <a href="../../benchmarks/qwen4/2026-12-16-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-12-16-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> |
| v8 | 2026-12-05 | Published benchmarks | <a href="../../benchmarks/qwen4/2026-12-05-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-12-05-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/qwen4/2026-11-28-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-11-28-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> |
| v6 | 2026-11-19 | Published benchmarks | <a href="../../benchmarks/qwen4/2026-11-19-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-11-19-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> |
| v5 | 2026-11-10 | Published benchmarks | <a href="../../benchmarks/qwen4/2026-11-10-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-11-10-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> |
| v4.1 | 2026-10-31 | PLE table look-ahead, placement-driven read profile and FUSE read cap (#917); Spark FC1 rotation in-tile (#913): min 8K prefill +6.5%, 5090 +12%. | <a href="../../benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-1spark-qwen38-exl3-5090/report.svg"><img src="../../benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-1spark-qwen38-exl3-5090/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (5090)"></a> <a href="../../benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> |
| v4 | 2026-10-30 | Published benchmarks | <a href="../../benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-1spark-qwen38-exl3-5090/report.svg"><img src="../../benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-1spark-qwen38-exl3-5090/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (5090)"></a> <a href="../../benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> |
| v3 | 2026-10-18 | Published benchmarks | <a href="../../benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-1spark-qwen38-exl3-5090/report.svg"><img src="../../benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-1spark-qwen38-exl3-5090/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (5090)"></a> <a href="../../benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/report.svg"><img src="../../benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (1× RTX)"></a> <a href="../../benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-5090/report.svg"><img src="../../benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-5090/card.svg" width="360" alt="Qwen3.8-Flash-Next-NVFP4 (nvfp4-g16) (5090)"></a> <a href="../../benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-min/report.svg"><img src="../../benchmarks/qwen4/2026-10-18-smoke-qwen3-8-flash-next-nvfp4-1rtx-2spark-qwen38-nvfp4-min/card.svg" width="360" alt="Qwen3.8-Flash-Next-NVFP4 (nvfp4-g16) (1× RTX)"></a> |
| v1 | 2026-10-05 | Automatic resident local EXL3 placement and native MTP3 with a shared FP8 head; generic coordinator device-budget admission; qualified 32 GiB RTX + one Spark EXL3 minimum with coordinator-local MTP experts and resident one-RTX maximum; resident mixed NVFP4/FP8 local experts for NVFP4 MTP3, with explicit paging fallback. | <a href="../../benchmarks/qwen4/2026-10-05-smoke-qwen38-exl3-32gib-1rtx-1spark-mtp3/report.svg"><img src="../../benchmarks/qwen4/2026-10-05-smoke-qwen38-exl3-32gib-1rtx-1spark-mtp3/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (min)"></a> <a href="../../benchmarks/qwen4/2026-10-05-smoke-qwen38-exl3-1rtx-local-mtp3/report.svg"><img src="../../benchmarks/qwen4/2026-10-05-smoke-qwen38-exl3-1rtx-local-mtp3/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (max)"></a> <a href="../../benchmarks/qwen4/2026-10-05-smoke-qwen3-8-flash-next-nvfp4-1rtx-rc2/report.svg"><img src="../../benchmarks/qwen4/2026-10-05-smoke-qwen3-8-flash-next-nvfp4-1rtx-rc2/card.svg" width="360" alt="Qwen3.8-Flash-Next-NVFP4 (nvfp4-g16) (min)"></a> <a href="../../benchmarks/qwen4/2026-10-04-smoke-qwen3-8-flash-next-nvfp4-1rtx-4spark-qwen38-nvfp4-max/report.svg"><img src="../../benchmarks/qwen4/2026-10-04-smoke-qwen3-8-flash-next-nvfp4-1rtx-4spark-qwen38-nvfp4-max/card.svg" width="360" alt="Qwen3.8-Flash-Next-NVFP4 (nvfp4-g16) (max)"></a> |
| v0 | 2026-10-02 | First release | <a href="../../benchmarks/qwen4/2026-10-02-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx/report.svg"><img src="../../benchmarks/qwen4/2026-10-02-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (min)"></a> <a href="../../benchmarks/qwen4/2026-10-02-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-4spark/report.svg"><img src="../../benchmarks/qwen4/2026-10-02-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-4spark/card.svg" width="360" alt="Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1 (exl3-k4+exl3-k5) (max)"></a> <a href="../../benchmarks/qwen4/2026-10-02-smoke-qwen3-8-flash-next-nvfp4-1rtx-4spark/report.svg"><img src="../../benchmarks/qwen4/2026-10-02-smoke-qwen3-8-flash-next-nvfp4-1rtx-4spark/card.svg" width="360" alt="Qwen3.8-Flash-Next-NVFP4 (nvfp4-g16) (min)"></a> |

## Additional benchmarks

| Engine version | Date | Profile | Hardware | Report |
| --- | --- | --- | --- | --- |

_No additional benchmark reports yet._
