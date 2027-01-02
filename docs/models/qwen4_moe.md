# Qwen4-35B-A3B MoE

`qwen4_moe` (`Qwen4MoeForConditionalGeneration`) is a distinct family
from [Qwen 3.8 Flash Next](qwen4.md), although both use the shared Qwen
engine and scheduler.

The official `Qwen/Qwen4-35B-A3B-FP8` release uses a BF16 core and native FP8
experts (W8A8). It runs on one or two RTX GPUs, alone or with Sparks that hold
the routed experts. Without Sparks, DFlash2 drafts by default.

The examples for [one RTX](../../examples/configs/qwen4-35b-a3b-fitq2-k3-cal-v5-min.config)
and [two RTX GPUs](../../examples/configs/qwen4-35b-a3b-fitq2-k3-cal-v5-max.config)
pin `wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5` for qualification with
local experts. Use a build with the FITQ 2.0 programs.

MCG K4 and MCG or MUL1 K2/K3 checkpoints need a `./wip.sh` build with the corresponding expert package.

Every layout that fits in memory and has its programs in the image runs. Where a result is missing, the launch
prints an `[UNQUALIFIED_WORK]` line that names it; [What has been measured](#what-has-been-measured) has the list.

The FP8 checkpoint is pinned at revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`. It has BF16 core weights
and individual E4M3 FP8 routed expert projections with FP32 128×128 block scales.

## Engineering summary

- 40 layers, Gated DeltaNet recurrence and indexed GQA full attention
  every fourth layer; hyper-connections and a PLE n-gram embedding table.
- Hidden width 2048, 256 routed experts, top-8, intermediate width 512
  and SiLU activation, plus a shared expert. Checkpoint geometry and
  quantization are derived from the config and tensor headers, not
  Flash Next's fused expert layout.
- Shared projection, prefill, scheduler, prefix-cache and API infrastructure;
  one retained decode slot (64 rows), one prefill wave, distinct retained
  decode and prefill workspaces. Compiled capacities are 64, 128 and 4096
  rows; available capacity is not a qualified configuration. Prefill on
  `m4096` runs the GDN recurrence in 16-token tiles for units of more than 64
  rows (`chunked_min_rows = 64`) and token by token for units of 64 rows or
  fewer, and the two round differently. A prefix-cache restore is byte-identical
  to the saved state, but the logits after it can differ from those of an
  uncached prefill, which splits the prompt elsewhere. GDN output and state
  are bit-identical to an unsplit prefill only when every split is on a
  multiple of 16 tokens and has more than 64 rows on both sides; a tail of 64
  rows or fewer differs even after an aligned split (#849). FITQ's INT8 prefill also
  depends on the row count ([FITQ INT8 prefill](../options.md#fitq-int8-prefill)). `PREFILL_ROWS`
  moves the splits, so fidelity and A/B cards that are compared must use the
  same value.
- The prefix cache also takes a snapshot in front of the first user message (tools and system prompt of 1,024 tokens or
  more), so that a new conversation with the same beginning goes on from there. Measured on 2026-12-27 with
  FITQ2-K3 on 1 RTX, DFlash2 and FP8 KV, prompts of about 11,500 tokens with 9,300 in front of the first user message:
  a second conversation started in 21% of the cold time (0.11 instead of 0.53 s), with the same results as a cold run.
  The first one with a new beginning took 1.6% (8 ms) longer; both are medians of 5 pairs. The other checkpoints,
  native MTP, two RTX, Sparks and prompts with images take the same path but have not been measured.
  `PREFIX_POINT_BOUNDARIES=0` turns it off.
- KV precision: `GQA_KV_CACHE=fp8|bf16|i8|i8:i4|i4|i4m|i8:i4m|i4mr` (default
  `fp8`), forwarded as `--gqa-kv-cache`. Every layout admits with its own native
  record programs and record bytes. Opt-in BMS (`i4m`, `i8:i4m`, and rotated
  `i4mr`) runs across `1..=2` RTX (`ATTENTION_PLACEMENT=layers`, using global HF
  `layer_idx` RHT-128 sign tables totaling 5,120 B across 10 full-attention
  layers) and `0..=8` Sparks with `DECODE_ROWS <= 64` and
  `DECODE_GRAPH_BUCKETS != on`: `SPECULATOR=auto` resolves to `dflash2` on the
  qualified 0-Spark layouts (`1..=2` RTX, `0` Sparks; a missing drafter
  checkpoint refuses launch with its download command rather than silently
  serving `off`) and resolves to `off` on Spark-expert layouts (`1..=8` Sparks)
  until qualified on hardware, while explicit `SPECULATOR=dflash2` or `off` is
  accepted across `1..=2` RTX and `0..=8` Sparks (native MTP stays refused on
  BMS per RFC #402 C2; MC quants and
  compact views are accepted, unmeasured). On
  `Qwen/Qwen4-35B-A3B-FP8` (`1× RTX`, `0 Sparks`, `SPECULATOR=off`,
  qualification commit `f5af44a49d` / SparkInfer `eb9e8c7d`), Standard-v2
  generated-row fidelity passes strict tier for `fp8` (decode top-1 `0.9611` /
  KL `0.0141`, prefill `0.9613` / `0.0137`), `i4m` (decode `0.9553` / `0.0171`,
  prefill `0.9581` / `0.0159`), and `i4mr` (decode `0.9559` / `0.0168`, prefill
  `0.9603` / `0.0155`, passing paired non-inferiority vs `i4m`), with `1.4852×`
  admitted KV pool headroom (`4.21M -> 6.25M` tokens); `1× RTX` and `2× RTX`
  (`0` Sparks) `i4mr` + DFlash2 (`auto` and explicit) pass `10/10` bitwise
  `spec == decode` lossless qualification with `other_bytes == 0` and `0`
  steady-state graph captures (`#788`), while quiet-host `i4mr`-vs-`fp8`,
  2× RTX throughput, and Spark `i4mr` lossless/speed remain unmeasured (`#493`,
  `#788`).
- Native Qwen4 MoE chat/tokenizer protocol accepts thinking off, low, high
  and xhigh, with the matching output parser. Bench/probe family metadata
  is distinct from Flash Next.

## What has been measured

Three results count for a layout: output fidelity against the BF16 reference, speculative output that equals plain
decoding token for token (a set of ten prompts), and prefix-cache restores that are byte-identical to the saved state.
All of it is with FP8 KV unless the table says otherwise. "Sparks" means every routed layer is on the Sparks
(`RTX_EXPERT_LAYERS=0`).

| Checkpoint | Core view | Fidelity | Drafts equal plain decoding | Prefix cache |
|---|---|---|---|---|
| FP8 | original | 1 and 2 RTX; `i4m` and `i4mr` KV on 1 RTX | DFlash2 on 1 and 2 RTX (also `i4mr`), and 1 RTX with 1 or 6 Sparks; native MTP on 1 and 2 RTX, and 1 RTX with 1 to 6 Sparks | 1 and 2 RTX |
| MUL1-K4 | all four | 1 RTX; `original` and `k6-compact` on 2 RTX | 1 RTX; `original` on 2 RTX | 1 RTX; `original` and `k6-compact` on 2 RTX |
| FITQp K4 | `k6-compact` | 1 RTX (also `k8-compact`) and 2 RTX; 1 RTX with 4 Sparks; with exact prefill also 1 RTX with 1 or 2 Sparks | 1 and 2 RTX | 1 and 2 RTX |

Everything else lacks at least one of the three and runs with a warning. That includes image input, the other KV
formats and every Spark layout not named here.

How a prompt is cut into prefill steps is a separate question, checked on 1 RTX on 2026-12-16. FP8, and FITQp K4 at
`k6-compact` with `EXL3_PREFILL=exact`, give the same bytes in one step and in several. With INT8 prefill, the
default, FITQp K4 does not always: a small step rounds differently in the K6 core
([FITQ INT8 prefill](../options.md#fitq-int8-prefill)), and from there on the rows can differ. On one fidelity text
(512 scored rows), going from 4096 to 2752 `PREFILL_ROWS` moved the output by a mean KL of 0.0054; INT8 against
exact prefill is 0.0088 there. Other checkpoints, 2 RTX and Sparks have not been checked.

The cache column compares the restored state, not the reply after it. With FITQp K4 on 1 RTX, the second turn
of all four test conversations got a different reply than without a cache, also under `EXL3_PREFILL=exact`.
Only 27 to 29 tokens of it were not cached, so they prefilled in a short step. The recurrent layers round
differently in steps that short ([why](#engineering-summary)), which is the likely reason; how much INT8 prefill
adds is not known.

The README shows quality and speed of the release cards.

The current cards cover official FP8 on one and two RTX GPUs with zero Sparks.
The v9 MUL1 and FITQp cards are historical. MUL1 still supports all four core
views and Spark experts. The retired FITQp checkpoint used 2048-wide input
rotations, while the engine supports 128-wide FITQ input rotations.
The [min](../../examples/configs/qwen4-35b-a3b-fp8-min.config) and
[max](../../examples/configs/qwen4-35b-a3b-fp8-max.config) configurations
are the release configurations for FP8. Their first release-smoke cards (dev
`eea95274`, 2026-12-12, #658) are in the README results table: min
(DFlash2) 462.2 tok/s at C1, 845.7 at C8 and 6947 tok/s 8K prefill
(KL 0.0196, top-1 95.96%); max (DFlash2) 551.9, 1047 and 7363
(KL 0.01781, top-1 96.22%). Both cards originally printed `Drafter: none`
(`#774`); because the original launch logs are gone, their `Drafter`
layout (`GPU 0`, `1,171,105,984` bytes / `1.17 GB`) was computed after
the run by running `cuteafd plan --layout --json` on the sealed
`eea95274` binary with the recorded settings. Both ran with `DECODE_GRAPHS=off`;
admission and package checks remain fail-closed. The
[1 RTX + 1 Spark](../../examples/configs/qwen4-35b-a3b-fp8-1rtx-1spark.config)
recipe was added for the retired one-time v9 RTX-vs-Spark expert comparison
(serving support remains), while
[1 RTX + 6 Sparks](../../examples/configs/qwen4-35b-a3b-fp8-1rtx-6spark.config)
is a separate wide-TP experiment, not a release card target.

**External DFlash2 drafter (#551, #788, the default on 1× and 2× RTX with no
Spark experts for both non-BMS and BMS `i4m`/`i8:i4m`/`i4mr` KV caches):**
unset or `SPECULATOR=auto` on those 0-Spark layouts, or an explicit
`SPECULATOR=dflash2` (also accepted with `1..=8` Sparks across non-BMS and BMS
KV caches), serves
`RadixArk/Qwen4-35B-A3B-Dflash2` (pinned revision
`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`) beside the target instead of native
MTP. Its body runs in the checkpoint's BF16 through seven
`draft_bf16` projection programs in the Qwen4 MoE coordinator program kit; a
kit built before them refuses the launch by program name. The drafter reads
the hidden state the next layer reads (its attention site's mix of the four
hyper-connection streams) after target layers 19, 23, 27, 31 and 35: in a
256-token replay that source accepted 4.74 of 7 drafts per block against
3.35 for the mean of the four streams and under 1.8 for any single stream.
It keeps its own independent 2048-token
`DRAFT_KV_CACHE=fp8|bf16|i8` (default `fp8`) context ring per sequence, and
proposes seven tokens a block (clamped to `63 - p mod 64` per verify round on
BMS pages, with post-accept seal and rejected-draft rollback) through
the target's embedding and BF16 head; the target verifies every token. On 2×
RTX the drafter lives beside the head on rank 0, and rank 1 layers write their
taps over peer access ordered by the exit hop. A
restored prefix goes on with the drafter's context that its snapshot was taken
with (`PREFIX_DRAFT=auto`, on with the host tier; a mark grows by 5,570,560 B
with `fp8` or `i8`, 10,485,760 B with `bf16`). Without it the drafter starts
empty at the restored frontier. Native MTP stays refused alongside
DFlash2 and on BMS KV (RFC #402 C2); on BMS (`i4m`, `i8:i4m`, `i4mr`),
`SPECULATOR=auto` resolves to `dflash2` on `1..=2` RTX with `0` Sparks (a
missing drafter checkpoint fails launch with its download command rather than
silently serving `off`) and resolves to `off` on Spark-expert launches
(`1..=8` Sparks, never selecting native MTP); `SPECULATOR=mtp` (non-BMS) or
`off` overrides the default, and non-BMS Spark-expert launches keep the
planner's automatic choice. For `Qwen/Qwen4-35B-A3B-FP8` with one MTP layer,
FP8 GQA KV and graphs, vision and audio off, this selects native MTP on one
RTX with 1–6 explicit Spark ranks and `RTX_EXPERT_LAYERS=0` (#557). Other
Spark layouts default to `off`.
Measured on 1× RTX PRO 6000 (three interleaved rounds, 2026-12-10, not a
quiet-window qualification): a median 390.8 tok/s at C1 and 1392 at C8,
against 241.4 and 1054 for native MTP and 149.4 and 758.9 with speculation
off, ahead of MTP in every round.
With exact-row decode
graphs, a speculative step keeps every row count up to eight and only
multiples of four above, dropping the deepest draft rows, so concurrent
blocks reuse a bounded set of captured graphs.

## MC quants (#610)

Multi-core quant of the BF16 original:
`wrldsuksgo2mars/Qwen4-35B-A3B-MUL1-K4-MC` (`-FITQp-K4-MC` retired 2026-12-20,
#1033, #1030, Ask #327: 2048-wide input rotation; configs deleted, historical
cards and measurements retained).
Routed experts are uniform K4 EXL3 (MUL1 or FITQ codebook); the BF16
core serves at `CORE_VIEW=original`. The routed packages are
`exl3-qwen4moe-k45-mul1`, the FITQ 2.0 slot package of the checkpoint's codes
(`exl3-qwen4moe-kfq0p5...-fitq`), and `exl3-qwen4moe-k45` for MCG
(BF16-input RTX exports; FITQ adds the `m<capacity>-a8` prefill siblings that
`EXL3_PREFILL=auto`, the default, selects).
The `original` view keeps the MTP module in source BF16, its routed experts as two
fused stacks (`mtp.layers.0.mlp.experts.gate_up_proj` and `down_proj`), which have
no engine path: native MTP is refused by name, so use the default external
DFlash2 drafter or `SPECULATOR=off` (#615). `k8-compact` and `k6-compact` store the
whole core keep-list (`lm_head`; GDN `in_proj_qkv`/`in_proj_z`/`out_proj`;
attention `q`/`k`/`v`/`index_qk`/`o_proj`; shared-expert `gate`/`up`/`down_proj`)
as K8 or K6 trellis in the experts' codebook. Both views serve on 1 and 2 RTX
with whole-layer attention: the shared dense trellis
programs run the keep-list between the program kit's compact-core stage programs
(`qwen4moe_gdn_projected_m{64,128,4096}`, `qwen4moe_attn_pack`,
`qwen4moe_attn_gate`, `qwen4moe_shared_act`, `qwen4moe_shared_gate`), and a kit
without them refuses the view by name. `EXL3_PREFILL=auto` also runs FITQ core
projections through their A8 prefill programs. The b|a projection and the
shared-expert gate stay BF16. Compact views run exact-row decode graphs only and
no native MTP. `fp8-compact` (#613) reads the original
view and converts exactly that keep-list at load to row-major E4M3 with FP32
128x128 block scales (no BF16 copy stays resident); the shared native FP8
projections (`native_attention_n{N}_k{K}_m{64,4096}`, the F32 head at `m64`,
`m128` above 64 decode rows) run it between the same stage programs. Decode and
verify bind the GEMV stage and prefill its own stage, chosen by phase. A build
without those exports refuses the view by name. fp8-compact runs on the RTX only (no
Spark layout).

**Spark experts (#614, priced in #691).** GB10 Sparks can run the K4 routed experts.
The RTX coordinator keeps the core, attention and any onboarded prefix. The Spark
workers read the same catalog and run the `exl3-qwen4moe` Spark package
(BF16 rows in, BF16 replies; FITQ adds the `m<capacity>-a8` prefill siblings,
with the #622 shared FC1 rotation and dynamic tile claims). For MCG and MUL1
codebooks only worlds that split the four H128 blocks evenly serve (1, 2 or 4
Sparks), and 3 Sparks is refused by name; FITQ 2.0 packages serve 1 to 8 Sparks
via `tp = gcd(N, 4), ep = N / tp` (automatic selection keeps the default
even-split counts 1, 2, 4 and 8, with 8 Sparks remaining contiguous EP2xTP4 —
note that 8 Sparks has not run on hardware yet; explicit
`SPARK_COUNT=3|5|6|7` runs interleaved EPxTP with an `[UNQUALIFIED_WORK]`
warning). The `QwenMoe` contract prices every Spark
rank's packed EXL3 weight arena over the routed suffix, arena driver overhead,
load-phase mount/push staging, SM121 decode/prefill execution owners (including
A8 siblings under `EXL3_PREFILL=auto`), and RDMA/exchange transport, reconciling
1-to-1 against runtime `SparkAdmission`. The retired Spark comparisons set
`RTX_EXPERT_LAYERS=0` to force all experts onto Sparks and disabled speculation.
Native MTP has no EXL3 experts yet and the external
DFlash2 drafter has not been measured with EXL3 experts on Sparks. 1 RTX + 1 Spark (TP1, width
512) matches 1 RTX local 10/10 byte-exact on greedy C1 prompts and identically on
standard-v2 generated-row fidelity (#691, measured on an MCG K4 quant). Multi-rank
TP2/TP4 Spark layouts round each rank's partial reply to BF16 before coordinator
reduction, so greedy outputs are not byte-exact with TP1 RTX-only, while
generated-row fidelity passes within noise (#691).

With `EXPERT_SWAP_BOUNDARY=static` or `on`, the card also runs a layer alone, in prefill and in
decode, if the expert cache holds all its experts (#1775). Prefill on the card needs a larger expert
workspace there, and the plan reserves it only if it completes a layer that way. Otherwise every layer
leaves at least one expert to the Sparks. Such a layer prefills in INT8 where the package has the
programs, like one of `RTX_EXPERT_LAYERS`. `cuteafd plan --layout` and the log of the start say which
of the two it is.

The following measurements compare INT8 and exact prefill on
FITQp K4 (`k6-compact`, FP8 KV, no drafter, Standard-v2, 16,384 rows each for decode and prefill,
2026-12-16).

| Layout | KL, decode / prefill | Top-1, decode / prefill | KL change against exact (upper 95%), decode / prefill |
|---|---|---|---|
| 2 RTX | 0.0176 / 0.0171 | 95.5% / 95.6% | +0.0002 (0.0009) / −0.0002 (0.0004) |
| 1 RTX + 4 Sparks | 0.0173 / 0.0176 | 95.7% / 95.8% | −0.0001 (0.0004) / +0.0003 (0.0008) |

The 2 RTX row compares with exact prefill on 1 RTX, the Spark row with exact prefill on 1 RTX + 1 Spark in the same
step size. Both are within the 0.0025 limit for the change.

Uniform MCG or MUL1 K3 checkpoints run on the K2/K3 package's K3 tier
(`exl3-qwen4moe-k23`, `exl3-qwen4moe-k23-mul1`): the expert catalog prefers the [2, 3]
tier pair, so K2 is unchanged and K4 still resolves [4, 5]. RTX-only, like MCG/MUL1 K2.

The `k6-compact` core uses `fitq_q4k6`, and `k8-compact` uses `fitq_plain8`.
FITQ 2.0 uses FP32 row scales. Dense and routed programs declare `fitq_abi = 1`.
Full release builds include all Qwen4 MoE FITQ 2.0 expert packages in the build registry.
A WIP build selects the package from the checkpoint named in its config.
A FITQ 2.0 package with its complete BF16 vision tower serves images from an RTX. `VISION=auto` takes the card that leaves
the larger KV pool. It serves text only when the package has no complete tower or no valid
`preprocessor_config.json`, or the pool floor leaves no room; the launcher then prints `vision auto disabled:` with the
reason. `VISION=rtx` or `rtx:N` is refused in those cases.
`VISION=spark` is not supported with FITQ 2.0.
Decode defaults to INT8 when the package includes INT8 decode programs, for the dense core and for the
experts in every code, on RTX and on Sparks. With 2 Sparks, INT8 decode measured the same quality as 16 bits
and shorter decode steps ([numbers](../options.md#fitq-int8-decode)); other Spark counts are unmeasured. Set `EXL3_DECODE=exact` to
keep 16-bit decode.

Every FITQ code's `suh` holds the input signs alone (+-1): FITQ stores no input-channel scales,
and the FITQ loaders refuse any other value. INT8 prefill shares the FC1 rotation across the
experts in a layer. Use `EXL3_PREFILL=exact` when gate and up projections require different
rotations across experts.

The checkpoint stores `suh` as `[K / 128, 128]` and `svh` as `[N / 128, 128]`, and the storage map repeats both as
`rotation`: every input and output rotates in blocks of 128. A FITQ input rotation other than 128 is refused as a
technical limit. Matrices that read the same rows with equal stored signs (`qkv` and `z`; `q`, `k`, `v` and
`index_qk`; the shared gate and up) rotate them once in the split decode chain. The fused K8 programs rotate
inside the launch and do not share.

## Changelog

| Engine version | Date | Change | Published benchmarks |
| --- | --- | --- | --- |
| v9 | 2026-12-17 | Published benchmarks | <a href="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-fp8-1rtx-qwen4-35b-a3b-fp8-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-fp8-1rtx-qwen4-35b-a3b-fp8-min/card.svg" width="360" alt="Qwen4-35B-A3B-FP8 (fp8-block128x128/f32) (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-fp8-2rtx-qwen4-35b-a3b-fp8-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-fp8-2rtx-qwen4-35b-a3b-fp8-max/card.svg" width="360" alt="Qwen4-35B-A3B-FP8 (fp8-block128x128/f32) (2× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-mul1-k4-mc-1rtx-qwen4-35b-a3b-mul1-k4-mc-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-mul1-k4-mc-1rtx-qwen4-35b-a3b-mul1-k4-mc-min/card.svg" width="360" alt="Qwen4-35B-A3B-MUL1-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-mul1-k4-mc-2rtx-qwen4-35b-a3b-mul1-k4-mc-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-mul1-k4-mc-2rtx-qwen4-35b-a3b-mul1-k4-mc-max/card.svg" width="360" alt="Qwen4-35B-A3B-MUL1-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-1rtx-qwen4-35b-a3b-fitqp-k4-mc-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-1rtx-qwen4-35b-a3b-fitqp-k4-mc-min/card.svg" width="360" alt="Qwen4-35B-A3B-FITQp-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-2rtx-qwen4-35b-a3b-fitqp-k4-mc-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-2rtx-qwen4-35b-a3b-fitqp-k4-mc-max/card.svg" width="360" alt="Qwen4-35B-A3B-FITQp-K4-MC (exl3-k4) (2× RTX)"></a> |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fp8-1rtx-qwen4-35b-a3b-fp8-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fp8-1rtx-qwen4-35b-a3b-fp8-min/card.svg" width="360" alt="Qwen4-35B-A3B-FP8 (fp8-block128x128/f32) (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fp8-2rtx-qwen4-35b-a3b-fp8-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fp8-2rtx-qwen4-35b-a3b-fp8-max/card.svg" width="360" alt="Qwen4-35B-A3B-FP8 (fp8-block128x128/f32) (2× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fitq2-k3-cal-v5-1rtx-qwen4-35b-a3b-fitq2-k3-cal-v5-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fitq2-k3-cal-v5-1rtx-qwen4-35b-a3b-fitq2-k3-cal-v5-min/card.svg" width="360" alt="Qwen4-35B-A3B-FITQ2-K3-cal-v5 (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fitq2-k3-cal-v5-2rtx-qwen4-35b-a3b-fitq2-k3-cal-v5-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-31-smoke-qwen4-35b-a3b-fitq2-k3-cal-v5-2rtx-qwen4-35b-a3b-fitq2-k3-cal-v5-max/card.svg" width="360" alt="Qwen4-35B-A3B-FITQ2-K3-cal-v5 (2× RTX)"></a> |
