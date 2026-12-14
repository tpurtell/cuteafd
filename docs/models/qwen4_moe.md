# Qwen4-35B-A3B MoE

`qwen4_moe` (`Qwen4MoeForConditionalGeneration`) is a distinct family
from [Qwen 3.8 Flash Next](qwen4.md), although both use the shared Qwen
engine and scheduler.

**Status: Planned; private v9 qualification only.** The checkpoint under
qualification is `Qwen/Qwen4-35B-A3B-FP8`, revision
`96ea0a8503cae69ab63ba4710bce595e50d2998e`. It has BF16 core weights
and individual E4M3 FP8 routed expert projections with FP32 128×128 block
scales; experts execute native W8A8. Only the original core view has
qualification evidence; compact core views are not a serving commitment.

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
  `m4096` uses chunked tensor-core GDN (`chunked_min_rows = 64`), so exact
  prefix-cache restores remain byte-identical at a fixed split point while
  logits can differ across unaligned prompt split points versus straight
  prefill.
- KV precision: `GQA_KV_CACHE=fp8|bf16|i8|i8:i4|i4|i4m|i8:i4m|i4mr` (default
  `fp8`), forwarded as `--gqa-kv-cache`. Every layout admits with its own native
  record programs and record bytes. Opt-in BMS (`i4m`, `i8:i4m`, and rotated
  `i4mr`) runs across `1..=2` RTX (`ATTENTION_PLACEMENT=layers`, using global HF
  `layer_idx` RHT-128 sign tables totaling 5,120 B across 10 full-attention
  layers) and `0..=8` Sparks with `DECODE_ROWS <= 64` and
  `DECODE_GRAPH_BUCKETS != on`: `SPECULATOR=auto` resolves to `off` on BMS
  pending hardware `spec == decode` lossless qualification, while explicit
  `SPECULATOR=dflash2` or `off` is accepted across `1..=2` RTX and `0..=8`
  Sparks (native MTP stays refused on BMS per RFC #402 C2;
  `QWEN4_MOE_PREFIX_DRAFT=on` stays non-BMS; MC quants and compact views are
  accepted, unmeasured). On
  `Qwen/Qwen4-35B-A3B-FP8` (`1× RTX`, `0 Sparks`, `SPECULATOR=off`,
  qualification commit `f5af44a49d` / SparkInfer `eb9e8c7d`), Standard-v2
  generated-row fidelity passes strict tier for `fp8` (decode top-1 `0.9611` /
  KL `0.0141`, prefill `0.9613` / `0.0137`), `i4m` (decode `0.9553` / `0.0171`,
  prefill `0.9581` / `0.0159`), and `i4mr` (decode `0.9559` / `0.0168`, prefill
  `0.9603` / `0.0155`, passing paired non-inferiority vs `i4m`), with `1.4852×`
  admitted KV pool headroom (`4.21M -> 6.25M` tokens); quiet-host `i4mr`-vs-`fp8`,
  DFlash2 + BMS lossless qualification/speed, 2× RTX, and Spark `i4mr` speed are
  unmeasured (`#493`, `#788`).
- Native Qwen4 MoE chat/tokenizer protocol accepts thinking off, low, high
  and xhigh, with the matching output parser. Bench/probe family metadata
  is distinct from Flash Next.

## Qualification and limits

Private bring-up (#267, job #6139) reached Ready, generated output, and
passed one generated-row fidelity window against the official reference:
1× RTX PRO 6000, 0 Sparks, all-local FP8 experts, FP8 GQA KV, C1,
8192-token context, 32768-token pool, 128 prefill rows, one wave,
MTP/vision/decode graphs off. This is one measured shape, not a release
card or a general quality or performance claim.

Phase 2A (#269) is landed: shared prefill-unit execution at one wave,
coordinator expert-slot accounting, Spark pre-weight rendezvous,
wave-merge and guarded MTP/media plumbing. Implementation is not
qualification. In particular, the graph census, additional KV
formats, multi-wave prefill, MTP, bundled vision, exact prefix restores
and broader fidelity/benchmark gates remain required before release.

**v9 release intent (#327, #719):** 1× RTX and 2× RTX, both with zero Sparks,
across official FP8 (`Qwen/Qwen4-35B-A3B-FP8`) and three `CORE_VIEW=k8-compact`
multi-core EXL3 checkpoints (`MUL1-K4-MC`, `FITQ-K4-MC` and `FITQ-K3-MC`), plus
a 4-view `1× RTX` multi-core comparison on `MUL1-K4-MC` and a one-time v9
RTX-vs-Spark expert quality comparison (`1× RTX` local vs `1× RTX + 1 Spark`,
`RTX_EXPERT_LAYERS=0`) across all four checkpoints.
The [min](../../examples/configs/qwen4-35b-a3b-fp8-min.config) and
[max](../../examples/configs/qwen4-35b-a3b-fp8-max.config) configurations
are WIP qualification recipes. Their first release-smoke cards (dev
`eea95274`, 2026-12-12, #658) are in the README results table: min
(DFlash2) 462.2 tok/s at C1, 845.7 at C8 and 6947 tok/s 8K prefill
(KL 0.0196, top-1 95.96%); max 551.9, 1047 and 7363
(KL 0.01781, top-1 96.22%). Their `Drafter` line was corrected after the runs:
it first printed `none`, because this server does not yet report DFlash2 to the
benchmark, although both reports record the loaded drafter and its drafts. The
launch logs are gone, so the line names only DFlash2, not its GPU or size. Both
cards explicitly set `DECODE_GRAPHS=off` pending
#324; admission and package checks remain fail-closed. The
[1 RTX + 1 Spark](../../examples/configs/qwen4-35b-a3b-fp8-1rtx-1spark.config)
recipe covers the one-time v9 RTX-vs-Spark expert comparison, while
[1 RTX + 6 Sparks](../../examples/configs/qwen4-35b-a3b-fp8-1rtx-6spark.config)
is a separate wide-TP experiment, not a v9 card target. No
configuration here bypasses the Planned runtime status or the normal
readiness/placement checks.

**External DFlash2 drafter (#551, #788, the default on 1× and 2× RTX with no
Spark experts and non-BMS KV cache):** unset or `SPECULATOR=auto` on those
non-BMS layouts, or an explicit `SPECULATOR=dflash2` (also accepted on BMS
`i4m`/`i8:i4m`/`i4mr` and with `1..=8` Sparks), serves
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
DFlash2 and on BMS KV (RFC #402 C2); `SPECULATOR=mtp` (non-BMS) or `off`
overrides the default, and BMS (`i4m`, `i8:i4m`, `i4mr`) plus Spark-expert
launches keep the planner's automatic choice (`off`) until hardware
`spec == decode` lossless qualification passes.
Measured on 1× RTX PRO 6000 (three interleaved rounds, 2026-12-10, not a
quiet-window qualification): a median 390.8 tok/s at C1 and 1392 at C8,
against 241.4 and 1054 for native MTP and 149.4 and 758.9 with speculation
off, ahead of MTP in every round.
With exact-row decode
graphs, a speculative step keeps every row count up to eight and only
multiples of four above, dropping the deepest draft rows, so concurrent
blocks reuse a bounded set of captured graphs.

## MC quants (#610, in progress)

Three multi-core quants of the BF16 original, not yet published:
`wrldsuksgo2mars/Qwen4-35B-A3B-MCG-K4-MC`, `-MUL1-K4-MC` and `-FITQ-K4-MC`.
Routed experts are uniform K4 EXL3 (MCG, MUL1 or FITQ codebook); the BF16
core serves at `CORE_VIEW=original`. The routed packages are
`exl3-qwen4moe-k45`, `exl3-qwen4moe-k45-mul1` and `exl3-qwen4moe-k46-fitq`
(BF16-input RTX exports; FITQ adds the `m<capacity>-a8` prefill siblings that
`FITQ_PREFILL=int8`, the default, selects). Layouts: min = 1 RTX, max = 2 RTX
with `ATTENTION_PLACEMENT=layers`, all experts local, no Sparks
([MCG](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-max.config),
[MUL1](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-max.config),
[FITQ](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-fitq-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-fitq-max.config)).
Every MC quant keeps the MTP module in source BF16, its routed experts as two
fused stacks (`mtp.layers.0.mlp.experts.gate_up_proj` and `down_proj`), which have
no engine path: native MTP is refused by name, so use the default external
DFlash2 drafter or `SPECULATOR=off` (#615). `QWEN4_MOE_PREFIX_DRAFT=on` keeps the
drafter's ring marks on MC quants too, at every served view (#616). `k8-compact` and `k6-compact` store the
whole core keep-list (`lm_head`; GDN `in_proj_qkv`/`in_proj_z`/`out_proj`;
attention `q`/`k`/`v`/`index_qk`/`o_proj`; shared-expert `gate`/`up`/`down_proj`)
as K8 or K6 trellis in the experts' codebook. Both views serve on 1 and 2 RTX
with whole-layer attention (milestone 2, unmeasured): the shared dense trellis
programs run the keep-list between the program kit's compact-core stage programs
(`qwen4moe_gdn_projected_m{64,128,4096}`, `qwen4moe_attn_pack`,
`qwen4moe_attn_gate`, `qwen4moe_shared_act`, `qwen4moe_shared_gate`), and a kit
without them refuses the view by name. `FITQ_PREFILL=int8` also runs FITQ core
projections through their A8 prefill programs. The b|a projection and the
shared-expert gate stay BF16. Compact views run exact-row decode graphs only and
no native MTP. `fp8-compact` (#613, unmeasured) reads the original
view and converts exactly that keep-list at load to row-major E4M3 with FP32
128x128 block scales (no BF16 copy stays resident); the shared native FP8
projections (`native_attention_n{N}_k{K}_m{64,4096}`, the F32 head at `m64`,
`m128` above 64 decode rows) run it between the same stage programs. Decode and
verify bind the GEMV stage and prefill its own stage, chosen by phase. A build
without those exports refuses the view by name. fp8-compact runs on the RTX only (no
Spark layout).

**Spark experts (#614, priced in #691; FITQ SyAv K2/K3 in #726).** The MC quants also run their
K4 and FITQ SyAv K2/K3 routed experts on GB10 Sparks beside the RTX coordinator, as GLM Flash MC
does: the RTX keeps the core and attention (and any onboarded prefix), and the Spark
workers read the same catalog and run the `exl3-qwen4moe` Spark package
(BF16 rows in, BF16 replies; FITQ adds the `m<capacity>-a8` prefill siblings,
with the #622 shared FC1 rotation and dynamic tile claims). Only the worlds that split the four H128
blocks evenly serve (1, 2 or 4 Sparks): no codebook has compact Spark storage,
and 3 Sparks is refused by name. The `QwenMoe` contract prices every Spark
rank's packed EXL3 weight arena over the routed suffix, arena driver overhead,
load-phase mount/push staging, SM121 decode/prefill execution owners (including
A8 siblings under `FITQ_PREFILL=int8`), and RDMA/exchange transport, reconciling
1-to-1 against runtime `SparkAdmission`. The configs put every routed layer on the
Sparks (`RTX_EXPERT_LAYERS=0`), since the experts fit one RTX and automatic
onboarding would leave the Sparks idle: 1 RTX + 1 Spark (`k8-compact`, for the
one-time v9 RTX-vs-Spark comparison:
[MUL1-K4](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-1spark.config),
[FITQ-K4](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-fitq-1rtx-1spark.config),
[FITQ-K3](../../examples/configs/qwen4-35b-a3b-fitq-k3-mc-1rtx-1spark.config)),
1 RTX + 2 Sparks (`original`:
[MCG](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-1rtx-2spark.config),
[MUL1](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-2spark.config),
[FITQ](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-fitq-1rtx-2spark.config))
and 2 RTX + 4 Sparks (`original`:
[MCG](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-2rtx-4spark.config),
[MUL1](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-mul1-2rtx-4spark.config),
[FITQ](../../examples/configs/qwen4-35b-a3b-exl3-k4-mc-fitq-2rtx-4spark.config)).
Speculation is off there: native MTP has no EXL3 experts yet and the external
DFlash2 drafter is not qualified with Spark experts. 1 RTX + 1 Spark (TP1, width
512) matches 1 RTX local 10/10 byte-exact on greedy C1 prompts and identically on
standard-v2 generated-row fidelity (MCG decode KL 0.017124 / top-1 95.54%,
prefill KL 0.016732 / top-1 95.95%). Multi-rank TP2/TP4 Spark layouts round each
rank's partial reply to BF16 before coordinator reduction, so greedy outputs are
not byte-exact with TP1 RTX-only, while generated-row fidelity passes within
noise (MCG TP2 decode KL 0.016743 / top-1 95.40%, prefill KL 0.017118 / top-1
95.76%; MCG TP4 decode KL 0.017383 / top-1 95.45%, prefill KL 0.017182 / top-1
95.84%; FITQ `FITQ_PREFILL=int8` TP2 decode KL 0.017060 / top-1 95.37%, prefill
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
same `m<capacity>-a8` siblings as FITQ K4, so `FITQ_PREFILL=int8` (default) runs
routed prefill units above 128 rows on the FITQ WS A8 exports (#629). Core views
(original, k8-compact, k6-compact) and RTX layouts as above
([MCG-K2](../../examples/configs/qwen4-35b-a3b-mcg-k2-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-mcg-k2-mc-max.config),
[MUL1-K2](../../examples/configs/qwen4-35b-a3b-mul1-k2-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-mul1-k2-mc-max.config),
[FITQ-K2](../../examples/configs/qwen4-35b-a3b-fitq-k2-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-fitq-k2-mc-max.config),
[FITQ-K3](../../examples/configs/qwen4-35b-a3b-fitq-k3-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-fitq-k3-mc-max.config) /
[1 RTX + 1 Spark](../../examples/configs/qwen4-35b-a3b-fitq-k3-mc-1rtx-1spark.config)).

FITQ t2p5 (2.5 bits per weight, #631) is the third SyAv code:
`wrldsuksgo2mars/Qwen4-35B-A3B-FITQ-K2P5-MC`. Its `.fitq` marker holds the code
id 25 (10 x the rate; integer codes keep K) and its trellis tiles are 40 int16
(80 bytes); the storage map names `fitq_t2p5` with `bits_per_weight` 2.5. Routed
widths that include t2p5 resolve the decoder tiers [25, 3] (t2p5, then an
empty or used t3 tier) and the package `exl3-qwen4moe-k2p53-fitq`; t2 beside
t2p5, or SyAv beside t4/t6, is refused. The package runs the cooperative kernel
only (no warp-specialized prefill and no A8 siblings), so routed prefill is A16
and `FITQ_PREFILL` does not apply. Building it needs a SparkInfer pin that
registers the t2p5 code; the packager refuses older pins. Layouts as above
([FITQ-K2P5](../../examples/configs/qwen4-35b-a3b-fitq-k2p5-mc-min.config) /
[max](../../examples/configs/qwen4-35b-a3b-fitq-k2p5-mc-max.config)).

`#630` verified SM121 bitwise kernels and packager exports for the K2/K3 packages,
and `#726` wired `qwen4moe:exl3-k23-fitq` into the planner (`plan/experts.rs`),
SM121 Spark slot census (`spark_slot_census.json`), and WIP build scope
(`wip_aot_scopes.py`) on the same even worlds as FITQ t4/t6 (TP1, TP2, TP4; no
compact storage), unlocking the `FITQ-K3-MC` 1× RTX + 1 Spark comparison config.
MCG/MUL1 K2 (`qwen4moe:exl3-k23`, `qwen4moe:exl3-k23-mul1`) and FITQ t2p5
(`qwen4moe:exl3-k2p53-fitq`, #631) remain RTX-only and are refused on Spark ranks
by name.

## Changelog

| Engine version | Date | Change | Published benchmarks |
| --- | --- | --- | --- |

_No released benchmark cards yet._
