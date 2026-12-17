# Qwen4-35B-A3B MoE

`qwen4_moe` (`Qwen4MoeForConditionalGeneration`) is a distinct family
from [Qwen 3.8 Flash Next](qwen4.md), although both use the shared Qwen
engine and scheduler.

Release images serve it through `./run.sh` on one or two RTX, alone or with Sparks that hold the routed
experts:

- `Qwen/Qwen4-35B-A3B-FP8`, the official release: BF16 core, native FP8 experts (W8A8), DFlash2 drafts by
  default without Sparks;
- MUL1-K4, FITQ-K4 and FITQp K2 to K4 multi-core quants with four core views (`original`, `k8-compact`,
  `k6-compact`, `fp8-compact`). The experts of FITQ and FITQp prefill in INT8 by default.

The other quants below (MCG, MUL1 K2/K3, FITQ K2, K2.5 and K3) need a `./wip.sh` build with their expert
package; a release image refuses them and names the package.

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
  BMS per RFC #402 C2; `QWEN4_MOE_PREFIX_DRAFT=on` stays non-BMS; MC quants and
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
| MUL1-K4, FITQ-K4 | all four | 1 RTX; `original` and `k6-compact` on 2 RTX | 1 RTX; `original` on 2 RTX | 1 RTX; `original` and `k6-compact` on 2 RTX |
| FITQ-K4 with Sparks | `k6-compact`, `original` | `k6-compact` with exact prefill on 1 RTX with 1, 2 or 4 Sparks; `original` with INT8 prefill on 1 RTX with 2 Sparks | not measured | not measured |
| FITQp K4 | `k6-compact` | 1 RTX (also `k8-compact`) and 2 RTX; 1 RTX with 4 Sparks; with exact prefill also 1 RTX with 1 or 2 Sparks | 1 and 2 RTX | 1 and 2 RTX |
| FITQp K3 | `k6-compact` | 1 RTX (also `k8-compact`) and 2 RTX | 1 and 2 RTX | 1 and 2 RTX |
| FITQp K2 | `k6-compact` | 1 RTX (also `k8-compact`) and 2 RTX; 1 RTX with 2 or 4 Sparks; with exact prefill also 1 RTX with 1 Spark | not measured | not measured |
| MCG-K4 | all four | 1 RTX; `original` and `k6-compact` on 2 RTX; `original` on 1 RTX with 1, 2 or 4 Sparks | 1 RTX; `original` on 2 RTX | 1 RTX; `original` on 2 RTX |
| FITQ K2, K3, MUL1 K2 | `k6-compact` | 1 and 2 RTX | not measured | 1 and 2 RTX |

Everything else lacks at least one of the three and runs with a warning. That includes image input, the other KV
formats and every Spark layout not named here.

How a prompt is cut into prefill steps is a separate question, checked on 1 RTX on 2026-12-16. FP8, and FITQp K4 at
`k6-compact` with `EXL3_PREFILL=exact`, give the same bytes in one step and in several. With INT8 prefill, the
default, FITQp K4 does not always: a small step rounds differently in the K6 core
([FITQ INT8 prefill](../options.md#fitq-int8-prefill)), and from there on the rows can differ. On one fidelity text
(512 scored rows), going from 4096 to 2752 `PREFILL_ROWS` moved the output by a mean KL of 0.0054; INT8 against
exact prefill is 0.0088 there. Other checkpoints, 2 RTX and Sparks have not been checked.

The cache column compares the restored state, not the reply after it. With FITQp K3 and K4 on 1 RTX, the second turn
of all four test conversations got a different reply than without a cache, with K4 also under `EXL3_PREFILL=exact`.
Only 27 to 29 tokens of it were not cached, so they prefilled in a short step. The recurrent layers round
differently in steps that short ([why](#engineering-summary)), which is the likely reason; how much INT8 prefill
adds is not known.

Measured is not the same as within the limit: all three K2 quants are over the KL limit for their size. MUL1 K2 and
FITQ K2 reach 0.135 to 0.146 in the quick check, FITQp K2 0.092 to 0.094 on the larger Standard set, against 0.08. The
README shows quality and speed of the release cards.

**Release card matrix (#327, #719, #735, #875):** 1× RTX and 2× RTX, both with zero Sparks,
across official FP8 (`Qwen/Qwen4-35B-A3B-FP8`) and three `CORE_VIEW=k6-compact`
multi-core EXL3 checkpoints (`MUL1-K4-MC`, `FITQp-K4-MC` and `FITQp-K3-MC`), plus
a 4-view `1× RTX` multi-core comparison on `MUL1-K4-MC`. The one-time v9
RTX-vs-Spark expert quality comparison (`1× RTX` local vs `1× RTX + 1 Spark`,
`RTX_EXPERT_LAYERS=0`) across all four checkpoints was published in v9.0.0 and
retired from the current matrix (#735); `1× RTX + 1 Spark` serving support,
starting configs, and archived v9.0.0 reports remain.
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
`eea95274` binary with the recorded settings. Both explicitly set `DECODE_GRAPHS=off` pending
#324; admission and package checks remain fail-closed. The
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
restored prefix starts the drafter's context empty at the restored
frontier unless the experimental `QWEN4_MOE_PREFIX_DRAFT=on` keeps its
ring marks; that opt-in follows the resolved speculator and stays restricted to
1× RTX non-BMS exact-prefix launches. Native MTP stays refused alongside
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

Three multi-core quants of the BF16 original:
`wrldsuksgo2mars/Qwen4-35B-A3B-MCG-K4-MC`, `-MUL1-K4-MC` and `-FITQp-K4-MC`.
The FITQ cards and starting configs use the FITQp checkpoints (#875); the earlier
`-FITQ-K4-MC`, `-FITQ-K3-MC` and `-FITQ-K2-MC` (FITQ format 1.0) still load.
Routed experts are uniform K4 EXL3 (MCG, MUL1 or FITQ codebook); the BF16
core serves at `CORE_VIEW=original`. The routed packages are
`exl3-qwen4moe-k45`, `exl3-qwen4moe-k45-mul1` and `exl3-qwen4moe-k46-fitq`
(BF16-input RTX exports; FITQ adds the `m<capacity>-a8` prefill siblings that
`EXL3_PREFILL=auto`, the default, selects). Layouts: min = 1 RTX, max = 2 RTX
with `ATTENTION_PLACEMENT=layers`, all experts local, no Sparks
([MCG](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-max.config),
[MUL1](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-max.config),
[FITQp](../../examples/configs/qwen4-35b-a3b-fitqp-k4-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-fitqp-k4-mc-max.config)).
The `original` view keeps the MTP module in source BF16, its routed experts as two
fused stacks (`mtp.layers.0.mlp.experts.gate_up_proj` and `down_proj`), which have
no engine path: native MTP is refused by name, so use the default external
DFlash2 drafter or `SPECULATOR=off` (#615). `QWEN4_MOE_PREFIX_DRAFT=on` keeps the
drafter's ring marks on MC quants too, at every served view (#616). `k8-compact` and `k6-compact` store the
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

**Spark experts (#614, priced in #691; FITQ SyAv K2/K3 in #726, the FITQ Q pairs in #830).** The MC quants also run their
K4 and FITQ K2/K3 routed experts on GB10 Sparks beside the RTX coordinator, as GLM Flash MC
does: the RTX keeps the core and attention (and any onboarded prefix), and the Spark
workers read the same catalog and run the `exl3-qwen4moe` Spark package
(BF16 rows in, BF16 replies; FITQ adds the `m<capacity>-a8` prefill siblings,
with the #622 shared FC1 rotation and dynamic tile claims). Only the worlds that split the four H128
blocks evenly serve (1, 2 or 4 Sparks): no codebook has compact Spark storage,
and 3 Sparks is refused by name. The `QwenMoe` contract prices every Spark
rank's packed EXL3 weight arena over the routed suffix, arena driver overhead,
load-phase mount/push staging, SM121 decode/prefill execution owners (including
A8 siblings under `EXL3_PREFILL=auto`), and RDMA/exchange transport, reconciling
1-to-1 against runtime `SparkAdmission`. The configs put every routed layer on the
Sparks (`RTX_EXPERT_LAYERS=0`), since the experts fit one RTX and automatic
onboarding would leave the Sparks idle: 1 RTX + 1 Spark (`k6-compact`, from the
retired one-time v9 RTX-vs-Spark comparison; serving support remains:
[MUL1-K4](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-1spark.config),
[FITQp-K4](../../examples/configs/qwen4-35b-a3b-fitqp-k4-mc-1rtx-1spark.config),
[FITQp-K3](../../examples/configs/qwen4-35b-a3b-fitqp-k3-mc-1rtx-1spark.config)),
1 RTX + 2 Sparks (`original`:
[MCG](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-1rtx-2spark.config),
[MUL1](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-2spark.config),
[FITQp](../../examples/configs/qwen4-35b-a3b-fitqp-k4-mc-1rtx-2spark.config))
and 2 RTX + 4 Sparks (`original`:
[MCG](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-2rtx-4spark.config),
[MUL1](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-2rtx-4spark.config),
[FITQp](../../examples/configs/qwen4-35b-a3b-fitqp-k4-mc-2rtx-4spark.config)).
Speculation is off there: native MTP has no EXL3 experts yet and the external
DFlash2 drafter has not been measured with EXL3 experts on Sparks. 1 RTX + 1 Spark (TP1, width
512) matches 1 RTX local 10/10 byte-exact on greedy C1 prompts and identically on
standard-v2 generated-row fidelity (MCG decode KL 0.017124 / top-1 95.54%,
prefill KL 0.016732 / top-1 95.95%). Multi-rank TP2/TP4 Spark layouts round each
rank's partial reply to BF16 before coordinator reduction, so greedy outputs are
not byte-exact with TP1 RTX-only, while generated-row fidelity passes within
noise (MCG TP2 decode KL 0.016743 / top-1 95.40%, prefill KL 0.017118 / top-1
95.76%; MCG TP4 decode KL 0.017383 / top-1 95.45%, prefill KL 0.017182 / top-1
95.84%; `FITQ-K4-MC` `EXL3_PREFILL=int8` TP2 decode KL 0.017060 / top-1 95.37%, prefill
KL 0.016961 / top-1 95.88%; #691). MCG/MUL1 K2 and FITQ t2p5 stay RTX-only:
their packages have no Spark layouts yet (#630, #631), and the planner and WIP
build scope refuse Spark ranks for them by name.

The second MCQ pass (#619) adds 2-bit quants of every codebook and one 3-bit
FITQ point: `wrldsuksgo2mars/Qwen4-35B-A3B-MCG-K2-MC`, `-MUL1-K2-MC`,
`-FITQ-K2-MC` and `-FITQ-K3-MC`. Their target layers' routed experts are K2
(MCG, MUL1) or FITQ SyAv t2/t3; the MTP layer's experts stay BF16 as above. The
routed packages are `exl3-qwen4moe-k23`, `exl3-qwen4moe-k23-mul1` and
`exl3-qwen4moe-k23-fitq` (one package for FITQ K2 and K3). FITQ SyAv decodes in
the cooperative kernel and prefills on the warp-specialized kernel, with the
same `m<capacity>-a8` siblings as FITQ K4, so `EXL3_PREFILL=auto` (default) runs
routed prefill units above 128 rows on the FITQ WS A8 exports (#629). Core views
(original, k8-compact, k6-compact) and RTX layouts as above
([MCG-K2](../../examples/configs/qwen4-35b-a3b-mcg-k2-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-mcg-k2-mc-max.config),
[MUL1-K2](../../examples/configs/qwen4-35b-a3b-mul1-k2-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-mul1-k2-mc-max.config),
[FITQp-K2](../../examples/configs/qwen4-35b-a3b-fitqp-k2-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-fitqp-k2-mc-max.config),
[FITQp-K3](../../examples/configs/qwen4-35b-a3b-fitqp-k3-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-fitqp-k3-mc-max.config) /
[1 RTX + 1 Spark](../../examples/configs/qwen4-35b-a3b-fitqp-k3-mc-1rtx-1spark.config)). The FITQp configs run
the `exl3-qwen4moe-k23q3-fitq` package described below.

FITQ t2p5 (2.5 bits per weight, #631) is the third SyAv code:
`wrldsuksgo2mars/Qwen4-35B-A3B-FITQ-K2P5-MC`. Its `.fitq` marker holds the code
id 25 (10 x the rate; integer codes keep K) and its trellis tiles are 40 int16
(80 bytes); the storage map names `fitq_t2p5` with `bits_per_weight` 2.5. Routed
widths that include t2p5 resolve the decoder tiers [25, 3] (t2p5, then an
empty or used t3 tier) and the package `exl3-qwen4moe-k2p53-fitq`; t2 beside
t2p5, or SyAv beside t4/t6, is refused. The package runs the cooperative kernel
only (no warp-specialized prefill and no A8 siblings), so routed prefill is A16
and `EXL3_PREFILL=int8` is refused. Building it needs a SparkInfer pin that
registers the t2p5 code; the packager refuses older pins. Layouts as above
([FITQ-K2P5](../../examples/configs/qwen4-35b-a3b-fitq-k2p5-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-fitq-k2p5-mc-max.config)).

FITQp (#796, #797) is the FITQ quantizer default at 2 and 3 bits: its routed experts store
the Q3 codes `fitq_q3k2` / `fitq_q3k3` (repositories named `Qwen4-35B-A3B-FITQp-K<bits>-MC`),
and the Q2 codes `fitq_q2k2` / `fitq_q2k3` are written only for experiments (the GPTQModel quantizer's
`codes` argument); the one `fitq` codebook reads every code by its marker. A Q tile is
16 x K int16, the t2 / t3 width, so the headers cannot tell a Q module from a SyAv one: the
storage map names the code, the loader takes the module's width key from it (its `.fitq`
marker value, 1000 + 10v + K: 1032 / 1033, 1022 / 1023), and a Q name on another width,
codebook or outside the routed experts is refused. A Q code's step (`unit`) is data of the
package, in `codes.json` at its root: `{"codes": [{"name", "code_id", "value", "K", "delta",
"centre", "unit"}, ...]}`, one entry for each code of the K2/K3 pair, written by MCQ from the
codebook that encoded the weights. The loader writes `fp32(unit) / 2` into the 16-byte header in
front of each Q tier's row scales, where the kernels read it, and refuses a Q package whose file,
entry or unit is missing or invalid (#802). K2 and K3 Q experts resolve the decoder
tiers [1032, 1033] (package `exl3-qwen4moe-k23q3-fitq`) or [1022, 1023]
(`exl3-qwen4moe-k23q2-fitq`); Q beside any other code, or Q2 beside Q3, is refused. Both
packages run on the RTX coordinators (cooperative A16 for decode and prefill) and on 1, 2 or 4
Sparks (#830), where they take the FITQ SyAv K2/K3 recipe: cooperative decode and
warp-specialized prefill above 128 rows. They have no row-addressed segments. The k23q3 package
ships the INT8 prefill siblings for every RTX and Spark layout, so `EXL3_PREFILL=auto` (default)
runs FITQp K2/K3 routed prefill above 128 rows on them, and `EXL3_PREFILL=exact` keeps A16
([what INT8 prefill changes between runs](../options.md#fitq-int8-prefill)). Int8
against exact on FITQp K2 and K3 (`k6-compact`, Standard-v2 generated rows, 2,752-row units): KL
increase at most 0.0010 (upper 95% 0.0022) and top-1 loss at most 0.0020 on 1 RTX and on 1 RTX +
1 Spark (#830). On 2 RTX, K3 with int8 has a KL of 0.047 in the quick check; on 2 or 4 Sparks it is not
measured with int8. Int8 on the other layouts, for K2 and K4 (`k6-compact`, FP8 KV, no drafter, Standard-v2, 16,384
rows each for decode and prefill, 2026-12-16):

| Quant and layout | KL, decode / prefill | Top-1, decode / prefill | KL change against exact (upper 95%), decode / prefill |
|---|---|---|---|
| K2, 2 RTX | 0.0937 / 0.0892 | 89.6% / 90.4% | +0.0007 (0.0016) / +0.0003 (0.0020) |
| K2, 1 RTX + 2 Sparks | 0.0938 / 0.0885 | 89.5% / 90.2% | +0.0008 (0.0026) / −0.0004 (0.0009) |
| K2, 1 RTX + 4 Sparks | 0.0927 / 0.0874 | 89.5% / 90.4% | −0.0003 (0.0008) / −0.0015 (0.0003) |
| K4, 2 RTX | 0.0176 / 0.0171 | 95.5% / 95.6% | +0.0002 (0.0009) / −0.0002 (0.0004) |
| K4, 1 RTX + 4 Sparks | 0.0173 / 0.0176 | 95.7% / 95.8% | −0.0001 (0.0004) / +0.0003 (0.0008) |

The 2 RTX rows compare with exact prefill on 1 RTX, the Spark rows with exact prefill on 1 RTX + 1 Spark in the same
step size. All five are within the limit for the change, 0.005 at K2 and 0.0025 at K4. K2 itself misses its own limits
(KL 0.08, top-1 90%) on every layout, as it does with exact prefill.

The k23q2 package has no
INT8 siblings and always prefills A16 (`package_exl3_aot.py build --fitq-q-a8` adds them for private
qualification). Both need a
SparkInfer pin that registers `FITQ_Q_WIDTHS`; the packager refuses older pins. Every FITQ code's `suh` may carry real input-channel scales
(signs times per-channel magnitudes), which the kernels read as stored. FITQp gives each core
matrix its own scales; a layer's routed experts share one gate / up vector (the RMS over every
expert's gate and up weights, which A8 prefill's shared FC1 rotation requires and checks at
bind), and each routed down projection takes its own scales from its own weights (Ask #264).
The loader places each expert's down `suh` in its own row of the `intermediate_rotations`
table, and the routed kernels apply it per expert. A research MCQ option
(`expert_fc1_scales = "per-expert"`, packages named `-PerExpertGU`) gives each expert's gate and
up their own scales too; the loader keeps each expert's gate / up `suh` row and the A16 kernels
apply it, while shared-rotation A8 prefill refuses such a checkpoint at bind and names
`EXL3_PREFILL=exact`.

Uniform MCG or MUL1 K3 checkpoints run on the K2/K3 package's K3 tier
(`exl3-qwen4moe-k23`, `exl3-qwen4moe-k23-mul1`): the expert catalog prefers the [2, 3]
tier pair, so K2 is unchanged and K4 still resolves [4, 5]. RTX-only, like MCG/MUL1 K2.

The K6 core of a FITQ package holds one of two 6-bit codes: `fitq_t6`, or `fitq_q4k6`, which the
quantizer writes for new packages. Both have the same 96 x int16 tile, so the storage map names the
code and the loader checks it against the `.fitq` marker (6 or 1046). Each code has its own dense
programs (decode, A16 and INT8 prefill); `fitq_q4k6` needs a SparkInfer pin that registers
`FITQ_Q4K6`. Its step is a kernel constant, not an entry of `codes.json`. A core that mixes the two
codes, or an installed build without the programs of the stored one, is refused by name. Routed
experts in `fitq_q4k6` are refused: no routed package decodes it yet.

FITQ packages may rotate a matrix's input in blocks wider than 128 (#843). Such a package states
`"fitq_format": 2`; a package without the key is format 1.0, rotates in 128 everywhere and loads as
before. Any other value is refused. In format 2 every matrix states its own widths: `suh` is stored as
`[K / R, R]`, `svh` as `[N / 128, 128]`, and the storage map repeats both as `rotation`. Qwen4 MoE runs
2048-wide inputs, the whole hidden state in one block, for `qkv`, `z`, `q`, `k`, `v`, `index_qk`, the
shared and routed gate / up and the LM head. Their other inputs (`o_proj`, `out_proj`, `down_proj`) and
all outputs rotate in 128. A width without an installed program is refused by name.

- Core: only the input step differs. The wide programs (`trellis_input_k2048_r2048_bf16` and its INT8 prefill
  form `trellis_input_k2048_r2048_<code>_a8`) stand beside the 128-wide ones and share their core and output
  programs. The fused K8 programs named `..._k8_fused_prerotated` read the rows they leave; the head's
  `..._r2048_..._k8_fused` rotates its own.
- Routed experts: the owner of a layer, an RTX or a Spark, mixes the layer's rows once with
  `expert_reply_exl3_input_mix_h2048_r2048`, then runs the unchanged expert kernels. The expert packages
  are the same for both formats.
- Matrices that read the same rows with equal stored signs (`qkv` and `z`; `q`, `k`, `v` and `index_qk`;
  the shared gate and up) rotate them once in the split decode chain, in either format, and in format 2 also
  in INT8 prefill and in fused K8 decode. The 128-wide fused K8 programs rotate inside the launch and do not
  share.
- Where a layer's routed experts run on an RTX and use the signs of its shared expert, the shared gate's
  launch also writes their mix (`trellis_input_k2048_r2048_mix_bf16`), so the owner launches none of its own.
  Layers on Sparks and INT8 prefill keep the separate mix.

Nothing here has an option. Each launch logs one line, `Qwen4 trellis input rotations`, with the widths in
use, the number of wide core matrices, the routed layers with a mix, whether the rotation is shared, and how
many layers take their mix from the shared expert.

`#630` verified SM121 bitwise kernels and packager exports for the K2/K3 packages,
and `#726` wired `qwen4moe:exl3-k23-fitq` into the planner (`plan/experts.rs`),
SM121 Spark slot census (`spark_slot_census.json`), and WIP build scope
(`wip_aot_scopes.py`) on the same even worlds as FITQ t4/t6 (TP1, TP2, TP4; no
compact storage).
MCG/MUL1 K2 (`qwen4moe:exl3-k23`, `qwen4moe:exl3-k23-mul1`) and FITQ t2p5
(`qwen4moe:exl3-k2p53-fitq`, #631) remain RTX-only and are refused on Spark ranks
by name.

## Changelog

| Engine version | Date | Change | Published benchmarks |
| --- | --- | --- | --- |
| v9 | 2026-12-17 | Published benchmarks | <a href="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-fp8-1rtx-qwen4-35b-a3b-fp8-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-fp8-1rtx-qwen4-35b-a3b-fp8-min/card.svg" width="360" alt="Qwen4-35B-A3B-FP8 (fp8-block128x128/f32) (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-fp8-2rtx-qwen4-35b-a3b-fp8-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-fp8-2rtx-qwen4-35b-a3b-fp8-max/card.svg" width="360" alt="Qwen4-35B-A3B-FP8 (fp8-block128x128/f32) (2× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-mul1-k4-mc-1rtx-qwen4-35b-a3b-mul1-k4-mc-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-mul1-k4-mc-1rtx-qwen4-35b-a3b-mul1-k4-mc-min/card.svg" width="360" alt="Qwen4-35B-A3B-MUL1-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-mul1-k4-mc-2rtx-qwen4-35b-a3b-mul1-k4-mc-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-16-smoke-qwen4-35b-a3b-mul1-k4-mc-2rtx-qwen4-35b-a3b-mul1-k4-mc-max/card.svg" width="360" alt="Qwen4-35B-A3B-MUL1-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-1rtx-qwen4-35b-a3b-fitqp-k4-mc-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-1rtx-qwen4-35b-a3b-fitqp-k4-mc-min/card.svg" width="360" alt="Qwen4-35B-A3B-FITQp-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-2rtx-qwen4-35b-a3b-fitqp-k4-mc-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k4-mc-2rtx-qwen4-35b-a3b-fitqp-k4-mc-max/card.svg" width="360" alt="Qwen4-35B-A3B-FITQp-K4-MC (exl3-k4) (2× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k3-mc-1rtx-qwen4-35b-a3b-fitqp-k3-mc-min/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k3-mc-1rtx-qwen4-35b-a3b-fitqp-k3-mc-min/card.svg" width="360" alt="Qwen4-35B-A3B-FITQp-K3-MC (exl3-k3) (1× RTX)"></a> <a href="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k3-mc-2rtx-qwen4-35b-a3b-fitqp-k3-mc-max/report.svg"><img src="../../benchmarks/qwen4_moe/2026-12-17-smoke-qwen4-35b-a3b-fitqp-k3-mc-2rtx-qwen4-35b-a3b-fitqp-k3-mc-max/card.svg" width="360" alt="Qwen4-35B-A3B-FITQp-K3-MC (exl3-k3) (2× RTX)"></a> |
