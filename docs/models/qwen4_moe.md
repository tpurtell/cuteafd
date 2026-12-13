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
  rows; available capacity is not a qualified configuration.
- KV precision: `GQA_KV_CACHE=fp8|bf16|i8|i8:i4|i4` (default `fp8`), forwarded
  as `--gqa-kv-cache`. Every layout admits with its own native record programs
  and record bytes; only FP8 has fidelity evidence.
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

**v9 release intent (#327):** 1× RTX and 2× RTX, both with zero Sparks.
The [min](../../examples/configs/qwen4-35b-a3b-fp8-min.config) and
[max](../../examples/configs/qwen4-35b-a3b-fp8-max.config) configurations
are WIP qualification recipes. Their first release-smoke cards (dev
`eea95274`, 2026-12-12, #658) are in the README results table: min
(DFlash2) 462.2 tok/s at C1, 845.7 at C8 and 6947 tok/s 8K prefill
(KL 0.0196, top-1 95.96%); max 551.9, 1047 and 7363
(KL 0.01781, top-1 96.22%). Both explicitly set `DECODE_GRAPHS=off` pending
#324; admission and package checks remain fail-closed. The
[1 RTX + 6 Sparks](../../examples/configs/qwen4-35b-a3b-fp8-1rtx-6spark.config)
recipe is a separate wide-TP experiment, not a v9 card target. No
configuration here bypasses the Planned runtime status or the normal
readiness/placement checks.

**External DFlash2 drafter (#551, the default on 1× RTX with no Spark
experts):** unset or `SPECULATOR=auto` on that layout, or an explicit
`SPECULATOR=dflash2`, serves `RadixArk/Qwen4-35B-A3B-Dflash2` (pinned revision
`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`) beside the target instead of
native MTP. Its body runs in the checkpoint's BF16 through seven
`draft_bf16` projection programs in the Qwen4 MoE coordinator program kit; a
kit built before them refuses the launch by program name. The drafter reads
the hidden state the next layer reads (its attention site's mix of the four
hyper-connection streams) after target layers 19, 23, 27, 31 and 35: in a
256-token replay that source accepted 4.74 of 7 drafts per block against
3.35 for the mean of the four streams and under 1.8 for any single stream.
It keeps a 2048-token
FP8 context ring per sequence, and proposes seven tokens a block through
the target's embedding and BF16 head; the target verifies every token. A
restored prefix starts the drafter's context empty at the restored
frontier unless the experimental `QWEN4_MOE_PREFIX_DRAFT=on` keeps its
ring marks; that opt-in follows the resolved speculator, so it works with
the default here and is refused wherever the launch does not resolve to
DFlash2. The drafter is refused with 2× RTX, BMS KV, or native MTP in the same
launch; `SPECULATOR=mtp` or `off` overrides the default, and 2× RTX,
Spark-expert and BMS KV launches keep the planner's automatic choice.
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
DFlash2 drafter or `SPECULATOR=off` (#615). `k8-compact` and `k6-compact` store the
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

**Spark experts (#614, refused until priced, #691).** The K4 MC packages have a
Spark recipe: the RTX would keep the core and attention (and any onboarded
prefix), and the Spark workers would read the same catalog and run the
`exl3-qwen4moe` Spark package (BF16 rows in, BF16 replies; FITQ adds the
`m<capacity>-a8` prefill siblings, with the #622 shared FC1 rotation and dynamic
tile claims), at the worlds that split the four H128 blocks evenly (1, 2 or 4
Sparks: no codebook has compact Spark storage, and 3 Sparks is refused by name).
The packager and the WIP build scope produce those Spark exports. The planner
still refuses every MC layout with Spark ranks by name, because the `QwenMoe`
contract charges only the RTX coordinators' EXL3 owners and would report a fit
without the Spark ranks' routed arenas and package workspace; the Spark example
configs return with that pricing (#691). The K2/K3 quants below have no Spark
recipe at all yet (#630).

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
[max](../../examples/configs/qwen4-35b-a3b-fitq-k3-mc-max.config)).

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

The K2/K3 and t2p5 experts run on the RTX cards only. The packager builds Spark (SM121)
exports of the K2/K3 packages when asked for explicit profiles; FITQ SyAv t2/t3
(and t2p5/t3) takes the same even worlds as FITQ t4/t6 (TP1, TP2, TP4), since FITQ has no
compact storage. The planner and the WIP build scope refuse Spark ranks for the
K2/K3 and t2p5 packages by name until their Spark layouts exist (#630); the K4 packages
resolve theirs (#614) and stop at the unpriced Spark owners (#691).

## Changelog

| Engine version | Date | Change | Published benchmarks |
| --- | --- | --- | --- |

_No released benchmark cards yet._
