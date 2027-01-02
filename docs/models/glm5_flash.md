# GLM 5.3 Flash

The v9 card set carries `GLM-5.3-Flash-EXL3-K4-MC-MUL1` (`k6-compact` for v9,
1 RTX + 2 Sparks min and 2 RTX max; pre-v9 dev cards used `k8-compact`). The MCG K4 (`GLM-5.3-Flash-EXL3-K4-MC`; checkpoint and configs retired 2026-12-29, `#1618`) and K3.25 MC
(`GLM-5.3-Flash-EXL3-K3.25-MC`) cards retire for v9 (TJ 2026-12-13; moved to
Retired, serving support unchanged), and so does FITQ format 1.0
(`GLM-5.3-Flash-EXL3-K4-MC-FITQ`, #875). Its checkpoint and configs are
retired too (TJ 2026-12-19, #1007: no FITQ codes other than 2.0), and
`GLM-5.3-Flash-FITQp-K4-MC` retired on 2026-12-20 (#1033, #1030, Ask #327:
4096-wide input rotation; CuteAFD runs 128-wide FITQ input rotations only);
their last cards stay in Retired. The v7 two-RTX core-view
[comparisons](../../scripts/bench/release-smoke-v7-mc-compact.json) were retired
earlier (TJ 2026-12-05) and their last cards stay in the
[benchmarks index](../../benchmarks/README.md#glm-53-flash). The K3.25 MC comparison was retired earlier (TJ 2026-11-28). EXLR8 support is retired (#1478); historical cards remain archived below.

Automatic KV sizing uses the shared 2M-token target on every card, including
32 GB / RTX 5090. Placement and expert onboarding are fixed at that target;
the pool then grows into remaining admitted memory, within native encoding
limits. `KV_MAX_TOKENS` is unset by default and can explicitly cap growth.
See [memory policy](../options.md#memory-and-pools).

A hybrid-attention sibling of GLM 5.3: most layers run linear Kimi Delta
Attention (KDA), a minority run MLA + DSA. Alongside the official FP8 and
K3.25 checkpoints,
[`wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1`](https://huggingface.co/wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1)
is published at revision `1bca67feffab2747e0e489e571185bc06336ee26`, with
a BF16 original core (default), `k8-compact` and `k6-compact` views:
[min, 1 RTX + 2 Sparks](../../examples/configs/glm53-flash-exl3-k4-mc-mul1-min.config)
and [max, 2 RTX, no Sparks](../../examples/configs/glm53-flash-exl3-k4-mc-mul1-max.config).
They explicitly select `CORE_VIEW=original`; the historical
[Release smoke cards and supplementary modes comparison](../../benchmarks/README.md#v51-mc-modes-comparison)
cover prior MCG K4 and K4-Core-K6 layouts and max K8/K6/FP8 modes. Both the
standalone K4-Core-K6 and MCG K4 (`GLM-5.3-Flash-EXL3-K4-MC`, `#1618`)
checkpoints and configs are retired; their historical reports remain.
They require an engine with MC `CORE_VIEW` support (dev after #1778; first
release after v5.0.0); v5.0.0 and the retained image tags cannot run these recipes.

## Supported checkpoints / quants

- `zai-org/GLM-5.3-Flash` official FP8.
- `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8`: unchanged EXL3
  routed experts with official native FP8 MLA/dense/shared projections bundled
  in the same checkpoint. No second weight checkpoint is read at runtime.
- `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1` (rev `1bca67feffab2747e0e489e571185bc06336ee26`):
  EXL3 K4 MUL1 routed experts with the original BF16 core and optional MUL1 `k8-compact` / `k6-compact`
  core views, read directly from `config.json` + tensor headers.
- `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC` (**retired 2026-12-29**, `#1618`;
  checkpoint deleted from HF and configs removed; last cards kept in Retired):
  MCG EXL3 K4 experts with the original BF16 core and optional compact core views.
- `wrldsuksgo2mars/GLM-5.3-Flash-FITQp-K4-MC` (rev `a89b9716f433f7df715f2a107cea2e9901468307`, #875;
  **retired 2026-12-20**, #1033, #1030, Ask #327: 4096-wide input rotation; CuteAFD runs 128-wide
  FITQ input rotations only; configs deleted, last cards kept in Retired):
  FITQ K4 routed experts packed in the same MC layout, with the original BF16 core and FITQ
  `k8-compact` (plain 8-bit) / `k6-compact` (`fitq_q4k6`) core views, in FITQ format 2. Historical
  quality measurements stay below ([fidelity](#fitqp-k4-fidelity)).
- `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC`: the same publication contract with
  EXL3 K3.25 experts; its original-core card replaces the plain K3.25-Core-FP8
  card in the v6 set (#2473).
- NVIDIA ModelOpt NVFP4 (`nvidia/GLM-5.3-Flash-NVFP4`) — routed experts and
  dense MLPs both run natively in NVFP4.

**Starting configs** (natural minimum and maximum; replace the
placeholder Spark hosts and addresses): v10 FITQ 2.0 4bpw-auto (`wrldsuksgo2mars/GLM-5.3-Flash-FITQ2-4bpw-auto`, rev `85c792a3c4798ea453ea621cba9c46cfd12b8af5`, replacing EXL3-K4-MC-MUL1 in v10 release cards, `#1625`) [min, 1 RTX + 1 Spark](../../examples/configs/glm53-flash-fitq2-4bpw-auto-min.config) · [max, 2 RTX](../../examples/configs/glm53-flash-fitq2-4bpw-auto-max.config); Official FP8 [min](../../examples/configs/glm53-flash-fp8-min.config) · [max](../../examples/configs/glm53-flash-fp8-max.config); EXL3 K4 MC MUL1 (v9 cards retired for v10; serving support remains) [min](../../examples/configs/glm53-flash-exl3-k4-mc-mul1-min.config) · [max](../../examples/configs/glm53-flash-exl3-k4-mc-mul1-max.config); EXL3 K3.25 MC [min](../../examples/configs/glm53-flash-exl3-k325-mc-min.config) · [max](../../examples/configs/glm53-flash-exl3-k325-mc-max.config).

## Core views

`wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1` and `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC` follow the
[MC contract](../mc-checkpoints.md): `CORE_VIEW=original` retains every
source-native BF16 core projection; `k8-compact` and `k6-compact` select
complete trellis cores. Repaired revisions include BF16 MTP core in `original`,
while stored compact views retain their existing K4 MTP core. MTP routed
experts remain quantized and unchanged. Native MTP is unused with the shipped
external drafters: MTP core and experts retain speculator ownership, are not
loaded or charged, and are not converted by `fp8-compact`.
Plain checkpoints have no implicit compact views.
FP8 conversion retains the family's existing runtime scope; no tower,
router, embedding or routed expert is converted by core selection.
The view also decides the decode graphs: `k8-compact` and `fp8-compact` use
live-row buckets under `DECODE_GRAPH_BUCKETS=auto`, while `k6-compact` and the
BF16 `original` core keep exact-row graphs until buckets are measured there
(`on` runs them, #882).

`fp8-compact` converts the selected target-owned original attention, dense/shared FFN
and vocabulary-head matrices to block FP8. It leaves native keep tensors,
routers, embeddings, the vision tower and routed experts unchanged.
The v6 original max comparison used FP8-QK MLA attention. The v7 study
compares every view with the same attention settings as the K8 base.

With `EXPERT_SWAP_BOUNDARY=static` or `on`, the card also runs a layer alone, in prefill and in decode, if the expert cache holds all its
experts (#1775). Prefill on the card needs a larger expert workspace there, and the plan reserves it only if it completes a layer that way.
Otherwise every layer leaves at least one expert to the Sparks. `cuteafd plan --layout` and the log of the start say which of the two it is.

FITQ 2.0 uses FP32 row scales. Every matrix rotates inputs and outputs in blocks of 128,
except a head that may have no output rotation.
The loader rejects other FITQ input rotation sizes.
The token embedding has no rotation: a package holds it as BF16 or as `int8row`, 8 bits per value and one F16 scale
per row. `int8row` and a head without output rotation are decoded to BF16 while loading, so they take the memory of
a BF16 matrix on the card.
Matrices that read the same rows with equal stored signs (KDA `q`, `k` and `v`; MLA `q_a` and `kv_a`; the
dense or shared gate and up) rotate them once in the K6 chain. The fused K8 programs rotate inside the launch
and do not share.
For FITQ 2.0, set `RTX_GPUS=2` and `SPARK_COUNT=0`, `1`, `2`, `4` or `8`, or `RTX_GPUS=1` with at least one Spark. A package in SparkNest is
pushed to the cards and Sparks, any other is mounted.
The target requires GPU embeddings and decode graphs, and its vision tower runs on a card.
The plan charges the tower there. A package with an incomplete tower is refused by name; `VISION=off` starts it text-only.
The Sparks take routed expert layers (`RTX_EXPERT_LAYERS`). Beside two cards, `auto` keeps all 42 layers of the 4 bpw package on the
cards and leaves the Sparks idle, because the KV pool there is already above 2,097,152 tokens; one prefill wave runs then.
Sparks help when that pool is too small, for many long contexts: set `RTX_EXPERT_LAYERS` to fewer layers.
With `RTX_EXPERT_LAYERS=0` the cards run no expert, so a named `EXL3_DECODE=int8` needs only the Sparks' expert programs beside the core's.
One RTX needs Sparks, because the experts alone take 150 GB; `auto` then puts as many layers on the card as fit.
Historical plans for `GLM-5.3-Flash-FITQ2-4bpw-cal-v5` (retired from local storage, #1621; engine FITQ 2.0 support remains) with 16 requests, the DFlash2 drafter and the vision tower:

| Layout | Expert layers on the cards | Memory per Spark | KV pool, tokens | Prefill waves | Started on hardware |
| --- | --- | --- | --- | --- | --- |
| 2 RTX | 42 | none | 3,606,016 | 1 | yes |
| 2 RTX + 4 Sparks, `RTX_EXPERT_LAYERS=10` | 10 | 30.8 GB | 21,693,952 | 3 | yes |
| 2 RTX + 2 Sparks, `RTX_EXPERT_LAYERS=0` | 0 | 78.5 GB | 28,057,088 | 3 | no |
| 2 RTX + 4 Sparks, `RTX_EXPERT_LAYERS=0` | 0 | 40.5 GB | 28,009,472 | 3 | no |
| 1 RTX + 1 Spark | 17 | 88.0 GB | 2,327,296 | 3 | no |
| 1 RTX + 2 Sparks | 17 | 45.2 GB | 2,315,520 | 3 | yes |
| 1 RTX + 4 Sparks | 17 | 23.7 GB | 2,291,712 | 3 | no |

A server measures the free memory of its cards, so its pool may be up to 16,000 tokens larger than the plan's: 3,621,888 with 2 RTX and
21,709,824 with 2 RTX + 4 Sparks. Both ran by push with the tower and the prompt cache in host memory at their defaults; the answers were
those of starts without them, in 16 of 16 texts.

Measured on RTX PRO 6000 cards on 2026-12-27, INT8 decode with the DFlash2 drafter:

| | 2 RTX + 4 Sparks, 10 layers on the cards, `VISION=off` | 1 RTX + 2 Sparks, 16 layers on the card |
| --- | --- | --- |
| One request at a time | 135 tokens per second | 93 tokens per second |
| Loading, per Spark, by push | 1.19 to 1.23 GB/s | 1.56 to 1.59 GB/s |
| Loading, per Spark, from the mount | 1.02 to 1.08 GB/s | 2.42 to 2.49 GB/s |
| Push and mount give the same answers | 16 of 16 texts | 16 of 16 texts and 2 of 2 pictures |
| Same text with and without drafts | 10 of 10 | 10 of 10 |

The goal is 2 GB/s per Spark; so far only the mount with 2 Sparks meets it. With `DECODE_GRAPH_BUCKETS=on` the expert layers on the
cards also ran from recorded graphs in both layouts, at 130 tokens per second with two cards. That run had `GPU_MEMORY_CAP=94GiB`: without it
the first card had too little free memory for graphs. Since `#1474` the plan charges that memory, and with the default settings both cards
record and replay their graphs without a cap.
The DFlash2 drafter runs by default, split over two cards or whole on one, as with the other GLM Flash checkpoints;
`TP2_DFLASH=off` keeps it whole on the first card and `SPECULATOR=off` starts without one. It does not change which
parts decode in INT8. In the plan for two cards it lowers the KV pool from 4,106,752 to 3,606,016 tokens
(with `VISION=off` from 4,344,832 to 4,019,200). Package and drafter each load by push or from a mount, whichever their own folder needs.
`SPECULATOR=dspark` is accepted for FITQ 2.0 packages too, but has not been tested with them.
With the drafter and exact-row graphs the server records about 5 decode graphs per round, mostly by rewriting graphs it
already holds. On two cards with FITQ2-4bpw (card job 39036, `#1472`) an unexplained time difference with one request comes to
about 2% of a round if all of it is put down to recording. With 16 requests, step times at equal row counts differed by at
most 0.3% between 10 and 15 to 17 recordings per round. No run had recording switched off. That does not justify an
estimated 350 MiB per card for a larger graph reserve (`GPU_GRAPH_RESERVE`) in this setup.
Regular SM120 coordinator builds export its
stacked dense INT8 decode (`EXL3_DECODE=core:int8`) and routed INT8 (`rtx:int8`; or both together
with `int8`) programs by default (`glmf` in `CUTEAFD_FITQ_A8_DECODE`, `#1221`). At
runtime, `EXL3_DECODE=auto` decodes the dense core and the experts in INT8. If the build has none of a part's INT8
programs, or they lack one of the experts' codes, that part runs at 16 bits and the log says why. A build with only
some of a part's programs is refused. `exact` keeps 16-bit decode, and `core:exact,rtx:int8` keeps it for the core.
Measured on two RTX PRO 6000 (`GLM-5.3-Flash-FITQ2-4bpw-cal-v5`, retired from local storage #1621, no drafter):

| INT8 against 16 bits | Generated positions | KL | First choice | Decode step |
| --- | --- | --- | --- | --- |
| Core and experts, 2026-12-27, build `82520dbdb3` | 7,500 (Standard-v2) | 0.0244 / 0.0245 | 95.47% / 95.51%, -0.04 points | 9.46 / 10.60 ms at 1 row, 23.58 / 27.27 ms at 9 to 16 |
| Experts only, 2026-12-25, earlier build | 7,500 (Standard-v2) | 0.0253 / 0.0246 | 95.15% / 95.61%, -0.47 points | 9.44 / 10.67 ms at 1 row, 22.46 / 24.94 ms at 16 (synchronized steps) |

The 95% interval of the first row's -0.04 points is -0.41 to +0.36. One request ran at 102 instead of 91 tokens per
second, 16 requests at 581 instead of 510. See [FITQ INT8 decode](../options.md#fitq-int8-decode) for row and topology limits.
Core, head and drafter matrices may also be `fq0p5` through `fq5p5`, each in its own code, on a build with
[`CUTEAFD_FITQ_DENSE_CODES`](../options.md#fitq-dense-core-codes) (`fq0p5` through `fq1p75` are CPU-tested so far;
`fq0p5` through `fq3p5` are not decoded by the host BF16 head path).

## FITQp K4 fidelity

`GLM-5.3-Flash-FITQp-K4-MC` against the BF16 source, Standard-v2 generated rows (7,500 for decode, 7,604 for prefill),
no drafter, 2026-12-16. FITQ 1.0 ran on the same build. The last row is from a later build (see below):

| Layout | Core | `EXL3_PREFILL` | KL, decode / prefill | Top-1, decode / prefill | FITQ 1.0 KL, decode / prefill |
| --- | --- | --- | --- | --- | --- |
| 2 RTX | `k6-compact` | `exact` | 0.0271 / 0.0305 | 95.3% / 94.6% | 0.0277 / 0.0312 |
| 2 RTX | `k6-compact` | `int8` | 0.0279 / 0.0296 | 95.4% / 94.8% | 0.0284 / 0.0316 |
| 2 RTX | `k8-compact` | `exact` | 0.0265 / 0.0297 | 95.1% / 94.9% | 0.0281 / 0.0294 |
| 2 RTX | `k8-compact` | `int8` | 0.0286 / 0.0310 | 95.3% / 94.6% | 0.0289 / 0.0296 |
| 1 RTX + 4 Sparks | `k6-compact` | `exact` | 0.0282 / 0.0297 | 94.9% / 94.9% | not measured |
| 1 RTX + 2 Sparks | `k6-compact` | `int8` | 0.0280 / 0.0311 | 95.3% / 94.7% | not measured |

- The 1 RTX + 2 Sparks row ran on 2026-12-17 on commit `1dc2bbae75` (SparkInfer `38b3fae6`), which shares the input
  rotations (#872). The other rows are from before #872. Exact prefill was not measured in this layout.
- All six are within the limits for the size (KL 0.05, top-1 93%).
- The quality is the same as FITQ 1.0's. With exact prefill the average KL is 2.3% lower on both cores, but the 97.5%
  intervals include zero (K6 −7.3% to +3.6%, K8 −6.5% to +2.5%), so no difference is shown.
- On 2 RTX, INT8 prefill passes its limit of 0.005 against exact prefill on both cores. The largest KL increase is 0.0022 (upper
  95% 0.0033), for decode with `k8-compact`.
- Not measured: the `original` core, which the minimum config runs on 1 RTX + 2 Sparks, and `k8-compact` with Sparks.

## Engineering summary

- Attention: hybrid — Kimi Delta Attention (token-sequential linear
  recurrence) on most layers, MLA + DSA (no RoPE, pooled indexer with
  gated-softmax pool keys) on the rest.
- mHC hyper-connections, collapsing with an unweighted mean (GLM 5.3 uses a
  learned `hc_head` instead).
- Routed experts: top-8 of 288 sigmoid experts with a SwiGLU clamp of 10;
  FP8 128x128 blocks, EXL3 K3/K4, or ModelOpt NVFP4 group-16. GLM 5.3 Flash
  is the only GLM family with a local (RTX-resident, TP1) expert path.
- Speculator: the native MTP layer is not run. External drafters: DFlash2
  (incoai/GLM-5.3-Flash-DFlash2, the default for every checkpoint) or the
  RedHat dSpark (`SPECULATOR=dspark`, RedHatAI/GLM-5.3-Flash-speculator.dspark-preview:
  eight drafts per block, Markov and confidence heads); KDA state is backed
  up and replayed per verify step (there is no free rollback for recurrent
  state). DFlash2 vs dSpark, emitted tok/s, C1 / C4 code / agentic C1:

  | checkpoint | layout | DFlash2 | dSpark | no drafter |
  | --- | --- | --- | --- | --- |
  | EXL3 K3.25 | 1 RTX + 2 Sparks | 110.8 / 292 / 100.1 | 101.8 / 275 / 76.6 | 60.7 / 192 / 63.4 |
  | EXL3 K3.25 | 2 RTX + 4 Sparks | 167.4 / 322 / 153.7 | 146.8 / 346 / 100.3 | 82.0 / 287 / 85.9 |
  | NVIDIA NVFP4 | 1 RTX + 2 Sparks | 87.3 / 231 / 77.7 | 69.1 / 190 / 57.4 | 52.8 / 200 / 54.4 |
  | NVIDIA NVFP4 | 2 RTX + 4 Sparks | 117.3 / 415 / 131.1 | 118.2 / 347 / 91.3 | 74.8 / 232 / 79.1 |
  | tr3 4bpw | 1 RTX + 2 Sparks | 99.0 / 212 / 86.8 | 71.4 / 269 / 65.2 | 56.1 / 173 / 58.1 |
  | tr3 4bpw | 2 RTX + 4 Sparks | 149.6 / 435 / 131.0 | 132.0 / 407 / 87.2 | 78.3 / 280 / 81.5 |
- Drafter context rings: one per sequence (`--max-sequences`), the draft
  batch at most that many; `DRAFT_CONTEXT_SLOTS` overrides.
  `draft_ring_misses` (`/v1/stats`, every request-complete line) counts
  drafting admissions that found no ring, and must read 0.
- Dense NVFP4 MLPs run natively on a ModelOpt release; its per-tensor FP8
  dense MLPs prefill as static W8A8 on their own scales; BF16 attention,
  indexer and shared experts quantize to FP8 blocks at load (GLM Flash has
  no BF16 path for them; `CUTEAFD_GLM_BF16=native` is the GLM 5.3 family's).
- KV format: `MLA_KV_CACHE=fp8|bf16|i8|i4` (default `fp8`) selects the MLA+DSA
  layers' latent record, with no RoPE part
  (see [KV cache keys](../options.md#family-support-option-values)). Also, a recurrent FP32
  state per KDA layer plus short-convolution state. `GLM5_FLASH_KDA_STATE=bf16`
  (`--kda-state bf16`, opt-in; BF16 KDA projections on one GPU) stores the
  recurrent state in BF16, rounded after every decode, verify and commit row
  and at each chunked-prefill window end: half the state and prefix-mark bytes.
- KDA replay records: `GLM5_FLASH_REPLAY_RECORDS=auto` selects `shared`
  (`--replay-records shared`) on one GPU with Spark experts and a pool sized
  from measured memory; other layouts keep `own`. Shared keeps the speculative
  replay records (321,421,312 B at 64 rows) in the prefill lanes' scratch,
  which no decode step reads, instead of an allocation of their own. A record
  lives from a speculative verify to its commit, and a commit after a prefill
  fails instead of reading records the prefill overwrote.
- RTX/Spark layouts: scales from 1 RTX with local experts up through
  multi-Spark TP for the full checkpoint. `RTX_GPUS=auto/2` selects the
  two-GPU head split when both coordinator GPUs are available;
  `RTX_GPUS=1` or `COORDINATOR_SPLIT=off` serves from one GPU.
- Spark EXL3 worker host path: a call's routes are written straight into
  pinned staging and uploaded with one batched asynchronous copy, the wire
  decode reads the hidden rows in the mapped request frame (no device copy),
  and the worker polls its stream instead of a blocking synchronize (which woke
  about 8 us after the GPU finished). `GLM5_FLASH_EXL3_WORKER_PATH=blocking`
  (`CUTEAFD_EXL3_WORKER_PATH=blocking`) restores the copies and the blocking
  synchronize, for A/B; the kernels, their inputs and their bits are the same.
- Route capture for kernel benchmarks: `GLM5_FLASH_EXL3_ROUTE_DUMP=DIR` (an
  absolute directory on every Spark; `CUTEAFD_EXL3_ROUTE_DUMP=DIR/routes`)
  appends each call's layer, rows, expert ids and gate weights to
  `DIR/routes.<executor>.bin`, at most `GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS` calls
  (default 200,000). SparkInfer's `benchmarks/benchmark_glmf_decode_schedule.py
  --routes file:PATH` replays them.
- Spark EXL3 decode schedule: `GLM5_FLASH_EXL3_SCHEDULE=gb10`
  (`expertd-native --exl3-schedule gb10`, opt-in) runs the TP4 decode exports
  `m1-gb10` and `m80-gb10`: the default exports' products and sums, so the
  same bits, with the weight words staged L2 evict-first (the b12x `gb10`
  decode schedule) and, at m80, 64x128 tiles at two CTAs per SM. On a GB10,
  an expert call at 1-80 rows took 1.4-11.2% less time than the default's.
- Target head on tensor cores (Hugh Madden, #102; every family since #119's
  follow-on): with the BF16 head (`GLM5_FLASH_FP8_HEAD=off`; `auto` selects
  packed on TP1 and FP8 on TP2 for BF16 checkpoint heads), the target's logits
  run as a BF16 tensor-core GEMM with
  FP32 accumulation at every row count, one read of the head (the shared route
  for every family, launcher key `TARGET_HEAD`). `GLM5_FLASH_TARGET_HEAD=exact`
  or `TARGET_HEAD=exact` keeps the pedantic FP32 GEMM as a diagnostic. With the
  FP8 or packed head the setting does not apply, and an explicit `tensor` there
  is refused.
- 128-row decode and verify steps: `DECODE_ROWS=auto` keeps `64`;
  explicit `128` (`--decode-rows 128`) remains opt-in on one GPU. Builds with
  `CUTEAFD_GLMF_WIDE_DECODE_ROWS=128` run steps of 65-128 rows on the
  `*_m128` programs and records 128-row replay records for their commits;
  steps of up to 64 rows keep the `_m64` programs, their bits and speed. A
  verify step schedules up to the GPU's whole sparse MLA waves (127 rows on an
  RTX 5090, 128 on 188 SMs), so 16 sequences verify 6-7 drafts each instead of
  3; the speculative startup graph set ends at that budget. The decode
  workspace, token selector and replay records hold 128 rows (321 MB more
  records on one GPU, charged by every KV admission and `cuteafd plan
  --layout --decode-rows 128`). With `GLM5_FLASH_REPLAY_RECORDS=shared` the
  KDA records of 128 rows (642,842,624 B) still fit the 782,236,672-byte
  prefill scratch, so they take no memory of their own. Start-up loads the
  `*_m128` programs only with 128 rows. Every routed-expert resource (the
  dense NVFP4 package, local FP8 or EXL3 experts, the Spark transports and
  their intake planes) holds the widest step, `max(--prefill-rows,
  --decode-rows)`, so prefill lanes narrower than 128 rows still take a
  127-row verify step through the experts. The launcher passes the decode
  rows to the encoder placement plan as well as to serving.
- Prefix cache: merged — 256-row units (4 MLA pages plus the pool page) and
  a KDA recurrent-state mark at the commit point (`kda_len`). Snapshots are taken
  in front of the first user message (tools and system prompt of 1,024 tokens or
  more), at prompt end and at turn end. Marks live in a
  device arena of 2C + 2 marks (147.6 MB each with an FP32 state), which both
  KV admissions reserve, or with `GLM5_FLASH_PREFIX_MARKS=pool`
  (`--prefix-marks pool`, opt-in) in units of the KV pool itself (49 per FP32
  mark), taken at capture and evicted with the snapshot's rows. Unit 0 is then
  never handed out: the decode sparse MLA reads its first record for masked
  candidates, and a mark's bytes there would turn decode rows into NaN. Pool
  marks turn the pinned host tier on (`HOST_CACHE_BYTES=auto` unless set; 0
  keeps it off), so the snapshots the pool evicts move to RAM.
- Drafter after a prefix hit: a mark also holds the DFlash2 drafter's
  context rings of its sequence (`PREFIX_DRAFT=auto`, on with the host
  tier; 21.6 MB with FP8 rings, 41.9 MB with BF16; half of it on each GPU
  for `TP2_DFLASH=on`), so a further turn drafts with what the drafter had
  seen. A snapshot of a request that did not draft has none, and the drafter
  then starts empty at the restored row, as it does with `PREFIX_DRAFT=off`
  or the dSpark drafter. The text is the same either way.
- Packed admission prefill on one RTX uses the shared `PREFILL_PACKING` option
  (`--prefill-packing exact|unrestricted`, default `unrestricted`); TP2 remains
  disabled pending sequence-aware peer hooks (#1865). Prompts that wait together
  prefill in one pass, up to the first prefill lane's rows: each prompt's mHC sites,
  router scores, KDA layers, DSA indexer and LM head
  run over its own rows as its own pass would, the rest over all rows, with one Spark wave per
  MoE layer for the burst (`glmf-golden --packed-check N` compares each sequence with its own
  pass). A packed prompt whose own grammar or sampling fails fails alone; the others keep
  their first tokens. Adaptive verification uses only the shared draft policy.
- Sparse-MLA prefill uses native two-term E4M3 QK and PV (`e4m3-q2p2`) under
  both `ATTENTION_PRECISION` settings. It meets the BF16-tier accuracy target;
  there is no separate lower tier for native prefill.

## Launcher defaults

The launcher resolves these after selecting the coordinator split. Explicit
values always win; selecting the old values restores the old command stream.
The `serve-glmf` CLI defaults remain unchanged. Rows 128 stay opt-in because
wider verification cost C16 and post-C16 C1 in the qualification measurement;
rows 64 recovered the matched gate while retaining the four other defaults.
That measurement used the retired cost-model policy. Current serving uses the
shared per-position `history` policy; it does not fit draft or verify costs.

| Launcher key | Default | Resolution / old value |
| --- | --- | --- |
| `DECODE_ROWS` | `auto` | Resolves to `64`. Explicit `128` remains opt-in on one GPU with the required m128 programs. |
| `ATTENTION_PLAN_ROWS` | `auto` | The target uses the same 8-row reduction plan with any drafter or none. Explicit 1..64 overrides it. Both m64 and m128 reserve scratch for the full execution capacity. |
| `GLM5_FLASH_INDEX_CACHE` | `auto` | `compact` on one GPU, `keys` with a head split. |
| `GLM5_FLASH_REPLAY_RECORDS` | `auto` | `shared` on one GPU with Spark experts and an automatic pool; otherwise `own`. |
| `GLM5_FLASH_DRAFT_HEAD` | `tensor` | With an external drafter; `exact` restores the old path. Target verification is unchanged. |
| `GLM5_FLASH_DRAFT_LINEAR` | `w8a8` | With an FP8 external drafter; BF16 or no drafter keeps `w8a16`. |
| `GLM5_FLASH_PREFIX_MARKS` | engine arena | Pool marks remain opt-in pending a matched neutral-or-better hardware gate, including their automatic host tier. |

Each automatic decision logs its resolved value and reason. Encoder placement
uses the same index storage, replay storage, decode rows and mark store as
serving. `cuteafd plan --layout --index-cache compact` uses the engine's exact
compact geometry: 6,172 bytes per token (including the pool-page entry) plus
per-sequence open-pool state; keys use 11,804 bytes per token. Under a two-GPU
head split (`ATTENTION_PLACEMENT=heads`), `auto` keeps `keys` and explicit
`compact` uses the replicated compact index cache in both planning and serving.
128-row own replay records double the 64-row allocation (321,421,312 to
642,842,624 bytes); shared records occupy prefill scratch instead. Pool marks
reserve unit 0 outside the admitted token count and enable
`HOST_CACHE_BYTES=auto` unless explicitly set (including `0`).

## Default precision (single residency)

Every weight has one resident format. The launcher passes the head setting to
one shared checkpoint/topology resolver used by plan and serve:
`GLM5_FLASH_FP8_HEAD=auto` (including unset) selects `packed` for BF16-head
checkpoints on one coordinator GPU and `on` (FP8) on a two-GPU head split.
Native K6 heads retain their checkpoint representation first and
ignore conversion settings. KDA auto remains `row128` on both layouts.
Explicit `on` (FP8), `off` (BF16), and `packed` head choices remain available.
Existing `GLMF_*` aliases retain their precedence rules.

The packed BF12 head uses the shared `V41_FP8_HEAD=packed` mechanism on
BF16-head checkpoints, including official FP8 and EXL3 K3.25-Core-FP8 releases.
Normal coordinator dense push delivers one BF16 source directly into transient
`staging/glmf.load.head.bf16`, not a second checkpoint read. After the group
commits, it packs into the target weight arena, verifies every operand bit for
bit and releases the source before drafter load. Admission charges source
staging only during Load, and the retained packed arena exactly once.
For [154880, 4096], payload is 911.784 MiB: 298.216 MiB less than BF16 but
287.878 MiB more than FP8 (arena tails and scratch excluded). Target projection
reconstructs original BF16 operands; reduction order need not produce
cuBLAS-identical logits. The drafter reads the coarse plane. Explicit packed
on a two-GPU split is refused; auto falls back to FP8 so existing split layouts
keep working. DFlash2 defaults to FP8 on both layouts;
`SPECULATOR_FP8=off` keeps it BF16.

Matched recheck, 2026-10-04: GLM 5.3 Flash EXL3 K3.25, RTX PRO 6000 at
325 W, fixed code prompts/nonces, one warm batch per concurrency, 512
identical teacher-forced golden positions (reference NLL 3.45433). D uses
BF16 KDA/head + FP8 drafter; F uses FP8 row128 KDA/head/drafter. Rates are
emitted tok/s; C4 is aggregate. Agentic timing replays one common four-turn
reasoning-enabled history and reports median per-turn decode rate.

1 RTX + 2 Sparks, medians of three interleaved launches per arm:

| Arm | C1 | C4 | 8K prefill | Agentic | Top-1 | KL | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 101.9 | 159.4 | 5,141 | 127.6 | 87.11% | 0.04288 | 3.47328 |
| **F (default)** | **111.1** | **172.4** | **5,137** | **132.6** | 86.52% | 0.04231 | 3.46966 |

F gains 9.0% C1, 8.2% C4 and 3.9% agentic decode, with 0.59 points less
top-1 and better KL/NLL. The three-position top-1 loss is borderline against
the later paired ~0.5-point bar and is noisy on 512 positions; it does not
establish a precise quality ranking. Readiness medians were 41 → 43 s
(worker and container startup included).

2 RTX + 4 Sparks, head split, one warm launch per arm:

| Arm | C1 | C4 | 8K prefill | Agentic | Top-1 | KL | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **D (default)** | **157.6** | **283.2** | **6,767** | **202.0** | 88.48% | 0.04508 | 3.47410 |
| F (opt-in) | 172.1 | 255.7 | 5,113 | 209.4 | 86.91% | 0.04780 | 3.47082 |

Original column-split F gains 9.2% C1 but loses 9.7% C4 and 24.4% prefill
in this single pair, loses 1.56 top-1 points and worsens KL. It fails the
nominal paired top-1 bar under the head split; its KL delta of 0.00273 nat
is within the later 0.005-nat bar. The large performance loss was not stable
across subsequent warmed launches. Readiness was 53 → 50 s. Both
arms/layouts pass fidelity and exact prefix-cache restores; the speculation
check permits verify rounding and does not establish byte-identical
speculative output. See the
[full comparison and conditions](../../benchmarks/glm5_flash/2026-10-04-fp8-recheck/comparison.json).

The original timed 8K regression is principally expert-receive waiting:
BF16 expert waits were 387/382 ms, versus 575/979 ms for FP8, while FP8 GPU
wait stayed 487/487 ms (BF16 454/453 ms). The FP8 warm request was faster
than BF16. Profiling separately found a real local wide-row W8A16 expansion
cost, but unchanged synchronization/peer counts and no observed prefill
allocation or graph instantiation. Original route/clock evidence was absent,
so attributing the growing expert wait to thermal throttling is unsupported.
Missing GPU1 exports, BF16 reconversion, duplicated full-head KDA and
row128 slice recalibration were ruled out; all 238 companion KDA tensor
payloads matched.

The matched continuation confirms that the original FP8 arm can prefill at
about 6,816 tok/s and emit C4 at 290.55 tok/s; the historical large loss
does not reproduce. A BF16 launch instead shows the long waits: identical
BF16 routes across launches, ~455 ms coordinator GPU wait, near-stable
expert execution, but synchronized 436-442 ms gaps between worker responses
on all four ranks. Sampled Spark clocks remain ~2.34-2.42 GHz with event
reason masks zero. This points to intermittent coordinator/transport
waiting, not slow FP8 expert compute or established thermal throttling.

Shared-agent contention was considered. In the slow 2026-10-05
01:26:35-01:26:45 UTC window, retained Docker events show W4A4 workers
already stopped by 01:24:36 and Hugh's next workers starting at 01:28:46;
only this task's workers appear active in the intervening lifecycle record.
No overlapping serving/build container was found. These logs do not exclude
all host/fabric traffic or older long-lived processes. Coordinator scheduling
or transport timeout/retry remains an open issue requiring correlated
dispatch, completion, retry and traffic evidence, not a precision verdict.

The numerical contribution is different: the original KDA output computes
half-K partials, rounds each to BF16, then adds them. KDA-only and head-only
ablations put most of the added KL in KDA; retaining FP32 output partials
improves the paired golden result. Full-K token-row ownership removes that
partial-rounding/reduction change at the KDA output. It does not prove
end-to-end batch or speculative numerical invariance.

## Split KDA token-row opt-in

The qualified component path keeps KDA heads, recurrence and state split, but
shares normalized heads for each GPU's owned token rows. Each GPU projects
its rows with the full output-weight K dimension; completed rows concatenate
without a partial sum. This avoids rounding two KDA output partials before
the peer addition. It does not replace MLA, dense/shared FFN, or Spark
expert reduction.

With two distinct coordinator GPUs, select the following on `cuteafd serve-glmf`,
retaining the existing FP8 DFlash2 drafter:

```text
--kda-fp8 row128 --fp8-head --kda-output-shard --kda-prefill-expanded
```

The last two switches also accept `CUTEAFD_GLMF_KDA_OUTPUT_SHARD=1` and
`CUTEAFD_GLMF_KDA_PREFILL_EXPANDED=1` inside the coordinator container.
`run-family.sh` does not forward these environment variables from the host;
the task kit's KDA-only image entrypoint selects them explicitly. Do not add
them as unknown launcher configuration keys. Expansion is transient in
existing scratch; there is still one resident FP8 format per tensor.

The full KDA output FP8 payload/scales are replicated once on each GPU,
adding 561 MiB per GPU over column slicing. Extra peer slots add 128 MiB per
GPU at 4096 prefill rows. Global row count chooses GEMV/TMA arithmetic even
when each GPU owns fewer rows; odd and zero-owned suffixes retain matching
peer flag sequences. Component gates cover full-head byte equality, guards,
changed-input graph replay and the 1/22/63/64/512/513/4096-row cases.

At 4096 rows, the qualified whole-output-path component measured column
shard to token rows at 1579.8 to 1212.3 us idle (-23.3%) and 2443.9 to
1791.8 us under 31.7 GB/s GPU0 ingress (-26.7%). Expansion is included;
one warm graph per condition and 16 timed replays were used. Per-GPU peer
payload falls from 48 to 32 MiB. These component timings are not an
end-to-end throughput claim.

Earlier prototype9, EXL3 K3.25 with FP8 DFlash2, two RTX PRO 6000 at
325 W plus TP4, one warmed launch per arm:

| Arm | C1 | C4 | Warm 8K prefill | Top-1 /512 | KL | NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 KDA/head | 156.88 | 253.48 | 6,704 | 453 | 0.045076 | 3.474099 |
| Full-K token-row FP8 KDA/head | 167.65 | 255.18 | 6,796 | 460 | 0.045916 | 3.460224 |

The candidate passes the revised paired quality bar (KL +0.000840 nat,
no top-1 loss). C1 improves 6.9%; C4 and prefill are effectively flat in
this single pair. The seven-position top-1 gain is noisy, not evidence of
better precision. Readiness was 56 to 49 s; exact prefix restores pass.
The warm prefill rate is not the median of all timed requests.

### Final interleaved qualification

2026-10-05, same EXL3 K3.25 / FP8 DFlash2 / two RTX PRO 6000 at 325 W
plus ostrich/dodo/emu/kiwi TP4. Launch order D/O/T/D/T/D/T; the inherited
outer timeout ended after D-b, then the missing T-b/D-c/T-c completed under
separate locks. D and T each have three launches, O one. Fixed code
prompts/nonces, thinking disabled, 320-token cap, one warm batch at C1/C4;
prefill calibration plus one exact-8192 warm request and two timed requests
per launch, zero prefix hits. Source/request SHA256 and actual token hashes
match. Audit and worker timing enabled, no profiler: these are matched
diagnostic numbers, not release-card or reasoning-agent measurements.

Medians across launches, with observed min-max in parentheses. Prefill uses
the median of each launch's two timed rates, then the three-launch median.
No samples, including the slow D-a, are excluded.

| Metric | D: BF16 KDA/head | T: full-K token-row FP8 KDA/head | Median change |
| --- | ---: | ---: | ---: |
| C1 emitted tok/s | 154.16 (144.01-154.64) | 165.83 (162.79-166.17) | +7.6% |
| C4 aggregate emitted tok/s | 248.67 (210.94-276.65) | 259.78 (251.95-279.09) | +4.5% |
| 8K prefill tok/s | 6,713 (3,946-6,783) | 6,823 (6,767-6,865) | +1.6% |
| Reasoning-on agentic | Not measured | Not measured | No claim |
| Readiness s | 61 (53-66) | 61 (52-64) | Flat |
| Golden top-1 /512 | 453 | 460 | +1.37 points; noisy |
| Compact KL nat | 0.0450756 | 0.0459160 | +0.0008404 |
| NLL | 3.474099 | 3.460224 | -0.013875 |

Each paired quality gate passes with zero missing positions. Scores repeat
exactly on the same 512 positions; this is not a larger independent sample.
C1 improves in every pair (+13.0%, +7.2%, +7.8%). C4 varies widely: the
last two paired changes are only +1.3%/+0.9%; call it parity to modest gain,
not a firm 4.5% general speedup. The last two 8K pairs are -0.24%/+1.63%,
also effectively parity. D-a timed rates were 2682/5210 tok/s and exhibit
the synchronized wait issue described above. All six timed T rates lie
6731-6870 tok/s. Original O's one-launch 8K/C1/C4 rates are
6816/169.29/290.55; it still misses the nominal top-1 bar (445/512).

Recommendation to Hugh and TJ: **promote token-row FP8 KDA/head for the
measured two-RTX EXL3 K3.25 split layout** under the stated paired quality
and C1 bar. It passes quality and consistently gains C1 without a meaningful
C4/prefill regression. This branch deliberately leaves BF16 split defaults
unchanged; promotion is their decision. Do not extend this recommendation
without gates to NVFP4, tr3, different hardware or exact speculative/batch
invariance. One-RTX natural-minimum row128 KDA/FP8 head remains recommended
on the existing performance evidence; its historical three-position top-1
loss is borderline/noisy under the revised bar, not a fresh qualification.

Provenance: frozen engine `eb8bf7c`, published fork `6205cb3`, identical
D/O/T binary/native image layers with arm-only environment differences.
The frozen image includes inactive retired prototypes; the clean serving
branch cannot select them. Final evidence and overlap audit are indexed by
the local STATUS; no new V4.1 serving parity launch was performed here.

`--kda-fp32-partials` is a mutually exclusive diagnostic, not the recommended
serving path. The unfinished `--split-mla-rows` and `--split-ffn-rows`
prototypes are retired; their historical commits do not qualify them for
serving. No launcher or precision default changes in this branch.

Hugh Madden owns the follow-up ([issue #1](https://github.com/tpurtell/cuteafd/issues/1)).
The reproducible local kit, provenance, final measurements and gate logs are
indexed by `peerswarm.state/caches/builds/glmf-split-fp8/STATUS.md`.
The existing 512-position top-k-plus-tail golden is a smoke check, not a
full-vocabulary teacher KL comparison or a statistically precise top-1
ranking (about 1.4 percentage-point standard error). The paired precision
bar is FP8 minus same-layout BF16 KL at most 0.005 nat and top-1 loss at most
about 0.5 percentage point; small top-1 deltas need a larger fidelity set.

## Known limits

`ATTENTION_PLACEMENT=layers` is available explicitly in release and WIP
launches after [P7 qualification](https://github.com/tpurtell/cuteafd/pull/287)
(EXL3 K3.25, two RTX, no Sparks: strict 10/10 and exact cache). `auto` stays
`context` on a supported two-GPU layout. The launcher logs the opt-in and
still enforces image/program and memory admission; this is not qualification
of every quant, mixed placement or hardware combination.

<!-- release-v2-limits -->
- **Memory vs. kernel support:** checkpoint context and compiled index extent are 1,048,576 tokens. Default effective context is separately bounded by the admitted pool and reported on each card; below 262,144 is a per-cell agentic-floor finding. A memory-fitting layout alone does not qualify a full-length prompt.
- Automatic bundled vision can reduce the KV pool below the target, but not below `KV_MIN_TOKENS`.
- The tr3 quant's bundled chat template has no image markers or base-model hint. `VISION=auto` (the default) serves it text only: the encoder plan turns vision off with one note naming the reason and the override, and no tower is placed or loaded. Corrected cards use `CHAT_TEMPLATE_FROM=zai-org/GLM-5.3-Flash` explicitly, which serves images with the official template. An explicit `VISION=spark[:rank]` or `rtx[:gpu]` without it still fails at start-up, naming the same gap and override. This is a configuration finding, not proof of a text-quality defect.
- Greedy speculative output is not launch-deterministic (historical unchanged lazy/lazy runs diverged at token 6); live draft-cost timing is a candidate, not a proven cause.
- Synchronized ~440 ms Spark response gaps (normally 15-18 ms) were observed once; coordinator/transport cause is unproven.
- Historical v2 defaults (where they apply): compact DSA index cache, shared replay records, tensor-core draft head and W8A8 draft GEMMs on one GPU with Spark experts and an automatic pool; a head split keeps token keys, 64 rows and its own replay records. 128-row decode/verify (Hugh's #25 m128 programs) stays opt-in after the matched C16 gate. Simulated-5090 planner pools roughly double from the earlier build (EXL3/tr3 319,488 → 710,912; NVFP4 331,776 → 734,208; FP8 297,472 → 668,672 tokens); all four simulated cards reach the full 1,048,576 effective context. Hugh's #26–#29 ship in v2; #31 (packed admission prefill and chain verify) is not in that release. Opt-in combinations are not all qualified end to end.

- All weight projections load from the primary checkpoint. NVFP4 and tr3
  BF16 block projections quantize to FP8 at load, including the two-GPU
  split; native NVFP4 dense and routed experts retain their own format.
  Dated cards below describe their original checkpoint/precision recipes.
- Original column-split FP8 KDA/head misses the nominal paired top-1 bar
  on the two-GPU layout. Its large single-pair C4/prefill losses were not
  stable across warmed launches. Full-K KDA token rows pass component
  correctness and all three final paired quality gates, but do not establish
  full batch/speculative invariance. BF16 KDA/head stays the split default;
  token rows remain an explicit opt-in, scoped to the measured EXL3 K3.25
  layout rather than qualified across all quants or on RTX 5090.
- Prefill timing is sensitive to the exact smoke prompt, including its
  random nonce. Release comparisons use a separate fixed-prompt probe;
  historical single-card throughput alone does not establish a regression.
- Speculative verify is not byte-identical to plain decode, and C1/C4
  greedy outputs can differ. Prefix-cache restores and rejected-suffix
  causality pass; batch-invariant prefill and verify are deferred.
- One-RTX NVFP4 local experts must fit resident weight and serving
  reservations. Implicit expert paging was removed; `--expert-window` is
  an explicit fallback with a substantial latency cost.
- Declared NVFP4 routed experts use native W4A4 at every row count,
  including decode and verify; the W4A16 serving fallback was removed
  ([checkpoint-numerics change](https://github.com/tpurtell/cuteafd/commit/a69d81625c86119a2c239ac0c888d33e5c3010a1)).
  Small-row throughput tuning remains separate from arithmetic support.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| dev | 2026-12-13 | K8 codebook cards for MCG, MUL1 and FITQ (`k8-compact`; min 1 RTX + 2 Spark, max 2 RTX). FITQ is `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-FITQ` (rev `5b6ffe7e5b847ef64915e95f48fefdecd6d46a6b`): plain 8-bit core plus FITQ t4 experts, with INT8 prefill (`EXL3_PREFILL=int8`) and merged Spark prefill waves. 8K prefill vs MUL1: min 6,475 vs 4,507 tok/s, max 8,921 vs 7,021; Quick KL 0.0152 (min) and 0.0163 (max) vs MUL1 0.0214 and 0.0185. | <a href="../../benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-1rtx-2spark-glmf-mc-k8-compact-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-1rtx-2spark-glmf-mc-k8-compact-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-k8-compact-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-12-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-k8-compact-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-fitq-1rtx-2spark-glmf-mc-fitq-k8-compact-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-fitq-1rtx-2spark-glmf-mc-fitq-k8-compact-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-FITQ (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-fitq-2rtx-glmf-mc-fitq-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-13-smoke-glm-5-3-flash-exl3-k4-mc-fitq-2rtx-glmf-mc-fitq-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-FITQ (exl3-k4) (2× RTX)"></a> |
| dev | 2026-11-25 | Engine support for `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1` (rev `1bca67feffab2747e0e489e571185bc06336ee26`): MUL1 dense-core views (`k8-compact` / `k6-compact`), `exl3/exl3-glmf-k34-mul1` placement inputs, min/max starting configs and matrix entries. Standard-v2 fidelity A/B vs MCG (`k8-compact`, 2× RTX, 0 Sparks, BF16 root): decode generated KL 0.0278 vs 0.0286 (Δ −0.0008), top-1 94.95% vs 95.33%, top-3 99.81% vs 99.75%; prefill generated KL 0.0292 vs 0.0326 (Δ −0.0035), top-1 95.16% vs 94.60%, top-3 99.76% vs 99.64% (both pass). | <a href="../../benchmarks/glm5_flash/2026-11-25-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-original-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-25-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-original-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-11-25-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-original-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-25-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-original-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (2× RTX)"></a> |
| dev | 2026-11-08 | Hugh Madden's exact packed/BF12 head is the TP1 default for BF16 checkpoint heads; TP2 auto stays FP8 and native K6/EXLR8 stays native. Packing preserves the original BF16 operands, not cross-kernel logit byte identity; one normal push source is verified, drained and retired before the retained arena census. | Same-session EXL3 K3.25 min (1 RTX PRO 6000 + 2 Sparks, DFlash2, warmed C1/C16): FP8 to packed NLL 0.148232 to 0.147859, official BF16-root KL 0.036194 to 0.036123; both quick fidelity gates pass. Ready 31.86 to 26.64 s, unchanged 2,097,152-token pool. Speed roughly neutral: C1 108.01 to 104.17 tok/s (0.964x), C16 aggregate 282.26 to 286.97 tok/s (1.017x). Baseline host reclaim makes the runner's aggregate verdict `rerun`, not a clean speed win; adaptive draft policy host-timing variance (#1555) is the likely source of the C1 spread, with the earlier separate-session +4% directional only. Timed C1/C16: no power-cap or thermal slowdown, 450 W; max 67 C, minimum T.Limit headroom 27 C. TP2 auto-to-FP8 short C1 decode passes. [Qualification receipts](https://github.com/tpurtell/cuteafd/pull/1562#issuecomment-6722181272). |
| v2 | 2026-10-09 | Bundled vision auto admission; Hugh Madden ports #14-#29 (pooled prefix marks/pinned host tier, graph accounting, shared lane workspaces, compact-index/BF16-state/GB10-schedule opt-ins); unified SM120 and small-card planning. #25-#29 included; opt-in modes retain separate gates; compact index cache, shared replay records, tensor draft head and W8A8 drafter on by default where they apply (128 rows opt-in). | <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-1rtx-4spark-glm53f-fp8-rc3-sim5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-1rtx-4spark-glm53f-fp8-rc3-sim5090/card.svg" width="360" alt="GLM-5.3-Flash (fp8-block128x128/f32) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-1rtx-4spark-glm53f-fp8-min-rc3/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-1rtx-4spark-glm53f-fp8-min-rc3/card.svg" width="360" alt="GLM-5.3-Flash (fp8-block128x128/f32) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-2rtx-4spark-glm53f-fp8-max-rc3/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-2rtx-4spark-glm53f-fp8-max-rc3/card.svg" width="360" alt="GLM-5.3-Flash (fp8-block128x128/f32) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-rc3-sim5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-rc3-sim5090/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-min-rc3/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-min-rc3/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-exl3-k3-25-v1-2rtx-4spark-glm53f-exl3-max-rc3/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-exl3-k3-25-v1-2rtx-4spark-glm53f-exl3-max-rc3/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-rc3-sim5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-rc3-sim5090/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min-rc3/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min-rc3/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-nvfp4-2rtx-4spark-glm53f-nvfp4-max-rc3/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-nvfp4-2rtx-4spark-glm53f-nvfp4-max-rc3/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-rc3-sim5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-rc3-sim5090/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min-rc3/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min-rc3/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-tr3-4bpw-2rtx-4spark-glm53f-tr3-max-rc3/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-09-smoke-glm-5-3-flash-tr3-4bpw-2rtx-4spark-glm53f-tr3-max-rc3/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (2× RTX)"></a> |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/glm5_flash/2026-12-31-smoke-glm-5-3-flash-fitq2-4bpw-auto-1rtx-1spark-glm53-flash-fitq2-4bpw-auto-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-31-smoke-glm-5-3-flash-fitq2-4bpw-auto-1rtx-1spark-glm53-flash-fitq2-4bpw-auto-min/card.svg" width="360" alt="GLM-5.3-Flash-FITQ2-4bpw-auto (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-31-smoke-glm-5-3-flash-fitq2-4bpw-auto-2rtx-glm53-flash-fitq2-4bpw-auto-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-31-smoke-glm-5-3-flash-fitq2-4bpw-auto-2rtx-glm53-flash-fitq2-4bpw-auto-max/card.svg" width="360" alt="GLM-5.3-Flash-FITQ2-4bpw-auto (2× RTX)"></a> |
| v9 | 2026-12-17 | Published benchmarks | <a href="../../benchmarks/glm5_flash/2026-12-16-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-k6-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-16-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-k6-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-16-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-k6-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-16-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-k6-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-17-smoke-glm-5-3-flash-fitqp-k4-mc-1rtx-2spark-glm53-flash-fitqp-k4-mc-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-17-smoke-glm-5-3-flash-fitqp-k4-mc-1rtx-2spark-glm53-flash-fitqp-k4-mc-min/card.svg" width="360" alt="GLM-5.3-Flash-FITQp-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-17-smoke-glm-5-3-flash-fitqp-k4-mc-2rtx-glm53-flash-fitqp-k4-mc-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-17-smoke-glm-5-3-flash-fitqp-k4-mc-2rtx-glm53-flash-fitqp-k4-mc-max/card.svg" width="360" alt="GLM-5.3-Flash-FITQp-K4-MC (exl3-k4) (2× RTX)"></a> |
| v8 | 2026-12-05 | Published benchmarks | <a href="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k4-mc-1rtx-2spark-glmf-mc-k8-compact-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k4-mc-1rtx-2spark-glmf-mc-k8-compact-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-original-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-original-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-original-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-original-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k3-25-mc-1rtx-2spark-glm53f-k325-mc-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k3-25-mc-1rtx-2spark-glm53f-k325-mc-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-MC (exl3-k3+exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k3-25-mc-2rtx-glmf-k325-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-12-05-smoke-glm-5-3-flash-exl3-k3-25-mc-2rtx-glmf-k325-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-MC (exl3-k3+exl3-k4) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k4-mc-1rtx-2spark-glmf-mc-k8-compact-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k4-mc-1rtx-2spark-glmf-mc-k8-compact-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-original-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k4-mc-mul1-1rtx-2spark-glmf-mc-mul1-original-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-original-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k4-mc-mul1-2rtx-glmf-mc-mul1-original-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC-MUL1 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k3-25-mc-1rtx-2spark-glm53f-k325-mc-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k3-25-mc-1rtx-2spark-glm53f-k325-mc-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-MC (exl3-k3+exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k3-25-mc-2rtx-glmf-k325-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-28-smoke-glm-5-3-flash-exl3-k3-25-mc-2rtx-glmf-k325-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-MC (exl3-k3+exl3-k4) (2× RTX)"></a> |
| v6 | 2026-11-19 | Published benchmarks | <a href="../../benchmarks/glm5_flash/2026-11-19-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-19-smoke-glm-5-3-flash-exl3-k4-mc-2rtx-glmf-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-11-19-smoke-glm-5-3-flash-exl3-k3-25-mc-2rtx-glmf-k325-mc-k8-compact-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-19-smoke-glm-5-3-flash-exl3-k3-25-mc-2rtx-glmf-k325-mc-k8-compact-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-MC (exl3-k3+exl3-k4) (2× RTX)"></a> |
| v5 | 2026-11-10 | Published benchmarks | <a href="../../benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exlr8-k2-k3-k4-2rtx-glmf-exlr8-k4-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-11-10-smoke-glm-5-3-flash-exlr8-k2-k3-k4-2rtx-glmf-exlr8-k4-max/card.svg" width="360" alt="glm-5.3-flash-exlr8-k2-k3-k4 (2× RTX)"></a> |
| v4.1 | 2026-10-31 | Spark EXL3 FC1 rotation in-tile on DGX Spark (#913): min and 5090 8K prefill +7-15%. | <a href="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-5090/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-Core-FP8 (exl3-k3+exl3-k4) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-Core-FP8 (exl3-k3+exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-2rtx-glm53f-exl3-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-2rtx-glm53f-exl3-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-Core-FP8 (exl3-k3+exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k4-core-k6-1rtx-2spark-glm53f-exl3-k6-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k4-core-k6-1rtx-2spark-glm53f-exl3-k6-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-Core-K6 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-exl3-k4-core-k6-2rtx-glm53f-exl3-k6-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-exl3-k4-core-k6-2rtx-glm53f-exl3-k6-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-Core-K6 (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-5090/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-5090/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (1× RTX)"></a> |
| v4 | 2026-10-30 | Published benchmarks | <a href="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-5090/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-Core-FP8 (exl3-k3+exl3-k4) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-1rtx-2spark-glm53f-exl3-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-Core-FP8 (exl3-k3+exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-2rtx-glm53f-exl3-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-exl3-k3-25-core-fp8-2rtx-glm53f-exl3-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-Core-FP8 (exl3-k3+exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k4-core-k6-1rtx-2spark-glm53f-exl3-k6-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-31-smoke-glm-5-3-flash-exl3-k4-core-k6-1rtx-2spark-glm53f-exl3-k6-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-Core-K6 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-exl3-k4-core-k6-2rtx-glm53f-exl3-k6-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-30-smoke-glm-5-3-flash-exl3-k4-core-k6-2rtx-glm53f-exl3-k6-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K4-Core-K6 (exl3-k4) (2× RTX)"></a> |
| v3 | 2026-10-18 | Published benchmarks | <a href="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-5090/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-exl3-k3-25-v1-2rtx-glm53f-exl3-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-exl3-k3-25-v1-2rtx-glm53f-exl3-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-5090/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (1× RTX)"></a> <a href="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-5090/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-5090/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (5090)"></a> <a href="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-18-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (1× RTX)"></a> |
| v1 | 2026-10-04 | Two-RTX head split and DFlash2 for all quants; single-copy FP8 drafter; FP8 KDA/head on one GPU and BF16 under the split; stop-token grammar completion; resident local NVFP4 experts; corrected NVFP4 split loading without a companion and complete-chunk prefill warm-up. | <a href="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-1rtx-4spark-glm53f-fp8-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-1rtx-4spark-glm53f-fp8-min/card.svg" width="360" alt="GLM-5.3-Flash (fp8-block128x128/f32) (min)"></a> <a href="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-2rtx-4spark-glm53f-fp8-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-2rtx-4spark-glm53f-fp8-max/card.svg" width="360" alt="GLM-5.3-Flash (fp8-block128x128/f32) (max)"></a> <a href="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark-glm53f-exl3-min/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (min)"></a> <a href="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-exl3-k3-25-v1-2rtx-4spark-glm53f-exl3-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-exl3-k3-25-v1-2rtx-4spark-glm53f-exl3-max/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (max)"></a> <a href="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-nvfp4-1rtx-2spark-glm53f-nvfp4-min/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (min)"></a> <a href="../../benchmarks/glm5_flash/2026-10-05-smoke-glm-5-3-flash-nvfp4-2rtx-4spark-rc2/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-05-smoke-glm-5-3-flash-nvfp4-2rtx-4spark-rc2/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (max)"></a> <a href="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark-glm53f-tr3-min/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (min)"></a> <a href="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-tr3-4bpw-2rtx-4spark-glm53f-tr3-max/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-04-smoke-glm-5-3-flash-tr3-4bpw-2rtx-4spark-glm53f-tr3-max/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (max)"></a> |
| v0 | 2026-10-02 | First release | <a href="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-2spark/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (min)"></a> <a href="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-4spark/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-exl3-k3-25-v1-1rtx-4spark/card.svg" width="360" alt="GLM-5.3-Flash-EXL3-K3.25-v1 (exl3-k3+exl3-k4) (max)"></a> <a href="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-nvfp4-1rtx-4spark/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-nvfp4-1rtx-4spark/card.svg" width="360" alt="GLM-5.3-Flash-NVFP4 (nvfp4-g16) (min)"></a> <a href="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-tr3-4bpw-1rtx-2spark/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (min)"></a> <a href="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-tr3-4bpw-1rtx-4spark/report.svg"><img src="../../benchmarks/glm5_flash/2026-10-02-smoke-glm-5-3-flash-tr3-4bpw-1rtx-4spark/card.svg" width="360" alt="GLM-5.3-Flash-tr3-4bpw (exl3-k4) (max)"></a> |

## Additional benchmarks

| Engine version | Date | Profile | Hardware | Report |
| --- | --- | --- | --- | --- |

_No additional benchmark reports yet._
