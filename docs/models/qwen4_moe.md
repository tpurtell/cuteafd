# Qwen4-35B-A3B MoE

`qwen4_moe` (`Qwen4MoeForConditionalGeneration`) is a distinct family
from [Qwen 3.8 Flash Next](qwen4.md), although both use the shared Qwen
engine and scheduler.

**Status: Planned; private v9 qualification only.** The checkpoint under
qualification is `Qwen/Qwen4-35B-A3B-FP8`, revision
`7e689cc8aa1658cac9c3186dacd502852f312385`. It has BF16 core weights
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
are WIP qualification recipes; the two-RTX executor and measurements
are not yet qualified. Both explicitly set `DECODE_GRAPHS=off` pending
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
Native MTP does not run with EXL3 experts yet: use the default external
DFlash2 drafter or `SPECULATOR=off`. `k8-compact` and `k6-compact` core views
are milestone 2 and are refused at startup until then.

The second MCQ pass (#619) adds 2-bit quants of every codebook and one 3-bit
FITQ point: `wrldsuksgo2mars/Qwen4-35B-A3B-MCG-K2-MC`, `-MUL1-K2-MC`,
`-FITQ-K2-MC` and `-FITQ-K3-MC`. Their target layers' routed experts are K2
(MCG, MUL1) or FITQ SyAv t2/t3; the MTP layer's experts stay K4 and do not
select the package. The routed packages are `exl3-qwen4moe-k23`,
`exl3-qwen4moe-k23-mul1` and `exl3-qwen4moe-k23-fitq` (one package for FITQ
K2 and K3). FITQ SyAv decodes in the cooperative kernel and prefills on the
warp-specialized kernel, with the same `m<capacity>-a8` siblings as FITQ K4, so
`FITQ_PREFILL=int8` (default) runs routed prefill units above 128 rows on the
FITQ WS A8 exports (#629). Layouts as above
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

MC experts run on the RTX cards only. The packager builds Spark (SM121)
exports of every MC package when asked for explicit profiles; FITQ t4/t6,
SyAv t2/t3 and t2p5/t3 take only the worlds that split the four H128 blocks
evenly (TP1, TP2, TP4), since FITQ has no compact storage. The planner refuses
`--spark-ranks` for MC experts until the Qwen4 MoE Spark layouts exist (#610).

## Changelog

| Engine version | Date | Change | Published benchmarks |
| --- | --- | --- | --- |

_No released benchmark cards yet._
