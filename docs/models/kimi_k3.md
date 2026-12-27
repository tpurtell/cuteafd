# Kimi K3

Use [Kimi K3.1 Pro](#kimi-k31-pro) for new runs. The original Kimi K3 package
`Kimi-K3-EXL3-K2-Core-K6` is retired from qualification and remains available on
Hugging Face; its cards below are historical. Serving support remains.

The v9 card set retires K3 Core-K6 (its v8.0.0 2 RTX + 6 Sparks card moves to
Retired) and carries Kimi K3.1: `Kimi-K3.1-Pro-EXL3-K2-MC`
(K6 compact for v9 on 1 and 2 RTX + 6 Sparks; v7/v8 cards used K8 compact) plus the 1.5 bpw `pmul1x-f16` checkpoints
below (retired since). The v7 release dropped the original, K6 compact and FP8 compact comparison
(TJ 2026-11-28); its last cards stay pinned in the
[comparison matrix](../../scripts/bench/release-smoke-v7-mc-compact.json)'s retired list.

Automatic KV sizing uses the shared 2M-token target on every card, including
32 GB / RTX 5090. Placement and expert onboarding are fixed at that target;
the pool then grows into remaining admitted memory, within native encoding
limits. `KV_MAX_TOKENS` is unset by default and can explicitly cap growth.
See [memory policy](../options.md#memory-and-pools).

`wrldsuksgo2mars/Kimi-K3-EXL3-K2-Core-K6` serves on two RTX PRO 6000 GPUs plus
six Sparks: EXL3 K2 routed experts on the Sparks (with RTX onboarding), and a
native K6 dense core (attention, dense and shared FFN, vocabulary head) on the
RTX cards. Drafts come from DFlash2. Kimi K3 has no MTP.

On an active two-RTX split with DFlash2, `TP2_DFLASH=on` is the default:
the draft cache and attention are split by Context across both GPUs, while
producer weights and FFN stay on GPU1. This balances memory and compute;
the [qualification card](https://github.com/tpurtell/cuteafd/pull/1371)
reduced the per-GPU memory gap from 3.83 to 2.38 GiB with effectively tied
decode throughput. Larger KV pools can use the freed GPU1 headroom.
Set `TP2_DFLASH=off` to keep the draft on GPU1; direct CLI users can pass
`--tp2-dflash false`. Single-GPU or non-DFlash2 configurations default off.

Retired starting config, kept for the historical cards:
[max](../../examples/configs/kimi-k3-exl3-k6-max.config).

## Kimi K3.1 Pro

[Min starting config](../../examples/configs/kimi-k31-exl3-k2-mc-min.config): K6 compact core,
1 RTX + 6 Sparks. [Max starting config](../../examples/configs/kimi-k31-exl3-k2-mc-max.config):
MC original BF16 core, 2 RTX + 6 Sparks, automatic pool/context/onboarding,
automatic native DSpark. `CORE_VIEW=k6-compact` and the standalone native Core-K6
checkpoint are also supported. MC revision `1455b31b` corrects compact-view
metadata (unchanged weight shards); older `d6c4b6ce` compact views refuse (#2118).
K8 compact uses the same runtime admission; fidelity does not gate serving.
Whole-core FP8 refuses only unsupported tensor roles with the missing route.
K3 DFlash2 hidden-state compatibility remains independently unqualified.
Inferact block dSpark integration is tracked in #2261: native BF16 weights,
checkpoint-derived 2,048-token GQA window, rank-512 Markov confidence, shared
policy/executor and target embedding/head. Unset/`auto` `SPECULATOR` selects DSpark
for K3.1 targets, whatever the core view, GPU count or KV format. K3 targets
default to the `lightseekorg/kimi-k3-dflash2` DFlash2 drafter and refuse `dspark`. This default doesn't mean every setup works: view,
KV, placement and memory checks still apply. `SPECULATOR_FP8=auto` selects FP8 projection weights and
`DRAFT_KV_CACHE=fp8` stores the independent drafter rings. Explicit
`SPECULATOR=off` wins; weight and ring precision overrides remain independent.
Planning checks the drafter's architecture, hidden and vocabulary sizes, the target
layers it reads, and mask token against the target's metadata. Speculators-format drafters must also
name the same model (ignoring organization). Native-format drafters must match its
layer count and BOS, EOS and PAD IDs. A missing drafter or mismatch refuses the
launch; it never falls back to `off`. Revisions, digests, core views and Spark
counts aren't compared. Unsupported whole-core FP8 target roles
still refuse before loading with the missing kernel/tensor contract. Cold and
full-prompt warm strict sets passed 10/10 on both TP2 core views; TP1 K6 has its
own gate. FP8 weights save 1.227 GB net per GPU after scratch. Sustained C8/C16
results, not closed-batch drain tails, select the default arm (#2261).
The sampled Inferact 4.16 reference uses a different draft-sampling/rejection
method and is not directly comparable (#2312). TP1 runs on one RTX; TP2 splits 96 query/16 KV heads to
48/8 per rank and splits FFN neurons, with private exchange flags and local
per-rank prefix marks. FC/norms are replicated, Markov/confidence on the head.
`DRAFT_KV_CACHE` selects FP8 (default) or BF16 independently of target KV and drafter weights;
MLA DFlash2 drafters also accept `i8`. `MLA_KV_CACHE` (default `fp8`) also accepts `bf16`, `i8`,
`i8:i8`, `i4` and `i4:i8`. Integer target or draft KV refuses some setups: see
[KV cache keys](../options.md#family-support-option-values).
One-RTX K6 fit depends on pool/context and Spark capacity: the matched
766,784-token pool at the measured post-reboot Spark capacity fits the
Inferact drafter with two onboarded layers. The default 108 GiB Spark budget
can refuse this configuration; #2082 tracks measured-cap admission.

Full-model BF16/K6 fidelity is accepted. TJ accepted partial paired scoring
coverage explicitly: Layers 26 decode windows and Context 51 windows
(36 decode, 15 prefill), all full-vocabulary F32 rows and committed KDA/MLA/index
states exact, zero mismatches, with matching Serve/Golden admission. This is
77 exact windows, not a completed 72+72-window proof (#1777/#2128).

`VISION=auto` keeps the bundled still tower when the KV pool can still meet
`KV_MIN_TOKENS`; use `VISION=off` for text-only serving.

### Shared start of new conversations

The prefix cache also takes a snapshot in front of the first user message (tools and system prompt of 1,024 tokens or
more), so that a new conversation with the same beginning goes on from there. Measured on 2026-12-27 with
`Kimi-K3.1-Pro-EXL3-K2-MC` on 1 RTX + 6 Sparks, `CORE_VIEW=k6-compact`, DSpark, text only, prompts of about 11,500
tokens with 9,300 in front of the first user message:

- A second conversation started in 25.4% of the cold time (2.84 instead of 11.19 s).
- The first one with a new beginning took 7.4% (0.76 s) longer. The limit for turning the snapshot on by default was 5%;
  it is on by decision (Ask #437), because every later conversation saves about 8 s.
- After a restore, 64 rows of logits equalled those of a cold run, also when the beginning came back from main memory.

The times are medians of all 10 pairs: the power limit of the card moved during nearly every prompt. A snapshot with
its KV pages takes about 0.6 GB of the host prefix cache. 56 of them filled the 34 GB of that run; with an automatic
size of 15.1 GB (a pinned context of 49,152 tokens and `CONCURRENCY=4`, #1493) about 25 would, so a beginning that
nobody uses for a while is dropped sooner. Kimi K3, two RTX, the other core views and prompts with images take the
same path but have not been measured. `PREFIX_POINT_BOUNDARIES=0` turns the snapshot off.

### Kimi K3.1 Pro 1.5 bpw (`pmul1x-f16`, EXLR8 v4)

Both 1.5 bpw checkpoints were retired on 2026-12-26 (#1351): their starting configs are
gone and nothing tests them on hardware any more. Engine support remains, and the v9 cards
below are historical. For new runs use `Kimi-K3.1-Pro-EXL3-K2-MC` above.

They run native `pmul1x-f16` routed experts on the
Sparks (~478 GiB across 92 layers) with zero repacking:

- Official [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5)
  (revision `84b2e312cd722750104c1730ec89d468ef56760b`, `EXLR8_MANIFEST=k1p5`,
  `CORE_VIEW=original`): recovered BF16 dense trunk (83.6 GiB) + native K2
  `pmul1x-f16` shared experts (2.8 GiB) + K1.5 routed experts, no vision tower.
  Its 86.4 GiB BF16+K2 coordinator weights exceed one RTX PRO 6000, so it runs
  on 2 RTX + 6 Sparks only.
- Multi-core [`wrldsuksgo2mars/Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16`](https://huggingface.co/wrldsuksgo2mars/Kimi-K3.1-Pro-MC-EXLR8-K1P5-PMUL1X-F16)
  (revision `958dfca181066f3e63873bba2b96c2e8b70cb2c2`): pairs the K3.1 MC dense
  core views (`CORE_VIEW=k6-compact` on the v9 cards) and bundled vision tower
  with the 1.5 bpw `pmul1x-f16` routed experts. Natural minimum is 1 RTX + 5 Sparks
  (4 Sparks exceeds the default 108 GiB Spark cap), and max is 2 RTX + 6 Sparks.

## Core views

The old Kimi K3 `-HQA` checkpoint was withdrawn from Hugging Face.

`wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC` uses the [MC contract](../mc-checkpoints.md).
`CORE_VIEW=original` retains the complete source-native BF16 core, not a mixture
of native attention outputs and trellis inputs. `k8-compact` and `k6-compact`
select complete trellis cores. Direct CLI uses `--core-view VALUE`.
The selected metadata, memory ownership, worker identity and graph prewarm key
remain fixed for the model lifetime. Untraced views use unpinned bootstrap
shapes, never another view's measured graph inventory.

`fp8-compact` is an opt-in load-time conversion of the original view's declared
`core_tensors` to block FP8. The two-GPU serving path awaits qualification.

## Release card

[<img src="../../benchmarks/kimi_k3/2026-10-31-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/card.svg" width="360" alt="Kimi K3 (2× RTX)">](../../benchmarks/kimi_k3/2026-10-31-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/report.svg)

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v5 | 2026-11-10 | Published benchmarks | <a href="../../benchmarks/kimi_k3/2026-11-10-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/report.svg"><img src="../../benchmarks/kimi_k3/2026-11-10-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/card.svg" width="360" alt="Kimi-K3-EXL3-K2-Core-K6 (exl3-k2) (2× RTX)"></a> |
| v9 | 2026-12-17 | Published benchmarks | <a href="../../benchmarks/kimi_k3/2026-12-17-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k6-compact-min/report.svg"><img src="../../benchmarks/kimi_k3/2026-12-17-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k6-compact-min/card.svg" width="360" alt="Kimi-K3.1-Pro-EXL3-K2-MC (exl3-k2) (1× RTX)"></a> <a href="../../benchmarks/kimi_k3/2026-12-17-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-k6-compact-max/report.svg"><img src="../../benchmarks/kimi_k3/2026-12-17-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-k6-compact-max/card.svg" width="360" alt="Kimi-K3.1-Pro-EXL3-K2-MC (exl3-k2) (2× RTX)"></a> |
| v8 | 2026-12-05 | Published benchmarks | <a href="../../benchmarks/kimi_k3/2026-12-05-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k8-compact-min/report.svg"><img src="../../benchmarks/kimi_k3/2026-12-05-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k8-compact-min/card.svg" width="360" alt="Kimi-K3.1-Pro-EXL3-K2-MC (exl3-k2) (1× RTX)"></a> <a href="../../benchmarks/kimi_k3/2026-12-05-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-k8-compact-max/report.svg"><img src="../../benchmarks/kimi_k3/2026-12-05-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-k8-compact-max/card.svg" width="360" alt="Kimi-K3.1-Pro-EXL3-K2-MC (exl3-k2) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/kimi_k3/2026-11-28-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/report.svg"><img src="../../benchmarks/kimi_k3/2026-11-28-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/card.svg" width="360" alt="Kimi-K3-EXL3-K2-Core-K6 (exl3-k2) (2× RTX)"></a> <a href="../../benchmarks/kimi_k3/2026-11-28-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k8-compact-min/report.svg"><img src="../../benchmarks/kimi_k3/2026-11-28-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k8-compact-min/card.svg" width="360" alt="Kimi-K3.1-Pro-EXL3-K2-MC (exl3-k2) (1× RTX)"></a> <a href="../../benchmarks/kimi_k3/2026-11-28-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-k8-compact-max/report.svg"><img src="../../benchmarks/kimi_k3/2026-11-28-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-k8-compact-max/card.svg" width="360" alt="Kimi-K3.1-Pro-EXL3-K2-MC (exl3-k2) (2× RTX)"></a> |
| v6 | 2026-11-19 | Published benchmarks | <a href="../../benchmarks/kimi_k3/2026-11-19-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/report.svg"><img src="../../benchmarks/kimi_k3/2026-11-19-smoke-kimi-k3-exl3-k2-core-k6-2rtx-6spark-kimi-k3-max/card.svg" width="360" alt="Kimi-K3-EXL3-K2-Core-K6 (exl3-k2) (2× RTX)"></a> <a href="../../benchmarks/kimi_k3/2026-11-19-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k6-compact-min/report.svg"><img src="../../benchmarks/kimi_k3/2026-11-19-smoke-kimi-k3-1-pro-exl3-k2-mc-1rtx-6spark-kimi-k31-mc-k6-compact-min/card.svg" width="360" alt="Kimi-K3.1-Pro-EXL3-K2-MC (exl3-k2) (1× RTX)"></a> <a href="../../benchmarks/kimi_k3/2026-11-19-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-original-max/report.svg"><img src="../../benchmarks/kimi_k3/2026-11-19-smoke-kimi-k3-1-pro-exl3-k2-mc-2rtx-6spark-kimi-k31-mc-original-max/card.svg" width="360" alt="Kimi-K3.1-Pro-EXL3-K2-MC (exl3-k2) (2× RTX)"></a> |
