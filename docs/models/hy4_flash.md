# Hy4-flash

The v7/v8 Release-smoke checkpoint is `wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC`
with EXL3 K4 MUL1 routed experts and host-resident FP8 Engram tables. The v9
cards and starting configs use automatic KV sizing and `CORE_VIEW=k6-compact`
(v7/v8 cards used `k8-compact`). With bundled vision
support, `VISION=auto` admits the tower whenever the KV pool still meets
`KV_MIN_TOKENS`.

A FITQ 2.0 package stores its Engram tables in BF16 and may store its vision tower encoded; the
engine runs neither. Both come from a second checkpoint, by default the one above
(`ENGRAM_MODEL_ID`, `ENGRAM_MODEL_REVISION`), which must be downloaded too. Its FP8 tables are
61.5 GiB of page cache, as when that checkpoint is served itself. `ENGRAM_PLACEMENT=spark` is
refused. How to start such a package: [FITQ 2.0 package](#fitq-20-package).

On two RTX GPUs, `ATTENTION_PLACEMENT=auto` (default) resolves to mixed
placement through the family resolver: ContextSplit (`context`) on the 12
MLA/DSA layers (parity-owned KV/index pages with no DSA KV replication, ~2.0×
KV pool capacity) and head-split on the 30 SWA-512 layers. Explicit
`ATTENTION_PLACEMENT=heads` opts into replicated-KV head-split across all
layers for BF16/FP8 KV; single-GPU layouts keep whole layers.

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000, no Sparks | [Min](../../examples/configs/hy4-flash-exl3-k4-mc-min.config) |
| 2 RTX PRO 6000, no Sparks | [Max (K6)](../../examples/configs/hy4-flash-exl3-k4-mc-k6-max.config) · [Max (K8)](../../examples/configs/hy4-flash-exl3-k4-mc-k8-max.config) |
| 1 RTX PRO 6000 + 1 Spark | [One Spark](../../examples/configs/hy4-flash-exl3-k4-mc-1rtx-1spark.config) |
| 1 RTX PRO 6000 + 4 Sparks | [Four Sparks](../../examples/configs/hy4-flash-exl3-k4-mc-1rtx-4spark.config) |

The v7 [MC comparison](../../scripts/bench/release-smoke-v7-mc-compact.json)
ran `original`, `k6-compact` and `fp8-compact` on the same two-RTX layout as
the K8 base. That comparison is retired (TJ 2026-12-05); its last cards stay in
the [benchmarks index](../../benchmarks/README.md#hy4-flash). The
`1 RTX + 1 Spark` and `1 RTX + 4 Sparks` supplemental matrix cards are retired
from the active published matrix (#1008); Spark serving support, starting
configs, and archived reports stay in the
[benchmarks index](../../benchmarks/README.md#hy4-flash).

## FITQ 2.0 package

`wrldsuksgo2mars/Hy4-flash-FITQ2-4bpw` (native FITQ 2.0 experts and core, #1155) is not published yet, and
its speed and quality are not measured yet. Its starting configs are for qualification:

| Layout | Starting config |
|---|---|
| 1 RTX PRO 6000, no Sparks | [Min](../../examples/configs/hy4-flash-fitq2-4bpw-min.config) |
| 2 RTX PRO 6000, no Sparks | [Max](../../examples/configs/hy4-flash-fitq2-4bpw-max.config) |
| 1 RTX PRO 6000 + 1, 2 or 4 Sparks | [One Spark](../../examples/configs/hy4-flash-fitq2-4bpw-1rtx-1spark.config) (set `SPARK_COUNT` and the hosts) |

Three Sparks are refused. With two RTX every expert layer fits on the cards, so the planner uses no Sparks
unless `RTX_EXPERT_LAYERS` moves layers to them.

Two things have to be there before the first start:

1. The second checkpoint with the FP8 Engram tables and the vision tower. The launcher names the exact
   revision and the download command if it is missing.
2. A build with the package's expert programs. Release images have none for this package: the programs with
   a 5.5-bit expert code (`q3k5p5`) are only built on request. `wip.sh` reads the package's codes and
   chooses the programs itself; leave out `--role coordinator` for a layout with Sparks:

```bash
./wip.sh --slot SLOT --role coordinator --config examples/configs/hy4-flash-fitq2-4bpw-min.config
./run.sh --config examples/configs/hy4-flash-fitq2-4bpw-min.config --wip SLOT --dry-run
./run.sh --config examples/configs/hy4-flash-fitq2-4bpw-min.config --wip SLOT
```

Prefill runs in INT8 on the RTX cards and on Sparks for both FITQ 2.0 slot packages and native two-code Q-pair packages (`EXL3_PREFILL=auto`; falling back to 16 bits on Sparks only when an installed Spark layout lacks A8 programs), and `EXL3_PREFILL=exact` runs all of it in 16 bits. Decode always runs in 16 bits: `EXL3_DECODE` is not a key of this family.

## Vision

`VISION=auto` serves the checkpoint's bundled 27-layer ViT (`vit.*`, 441 BF16
tensors, 0.87 GiB). It is a SigLIP2-So400m body: patch-16 biased conv
embedding, a learned 128x128 position grid resized per image, 16 heads x 72,
exact GELU, then RMSNorm and a 2x2 conv merger to the 3072-wide LM. The
checkpoint's `image_newline` closes every merged row, so an `h x w` patch grid
fills `h/2 * (w/2 + 1)` image rows between `<|hy_image start|>` and
`<|hy_image end|>`. Those rows carry interleaved 3D M-RoPE positions. Numerics
follow Tencent's serving stack (SGLang `hunyuan_v4_vl.py`), cross-checked
against Transformers PR 50903. The tower lives in its own packed arena, charged
once by joint admission, and encodes up to eight images per batched pass. Image
spans hash into exact prefix-cache marks. `VISION=off` keeps text-only serving.

## Changelog

| Release | Date | Changes | Basic eval |
| --- | --- | --- | --- |
| v8 | 2026-12-04 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-04-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v9 | 2026-12-17 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-17-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-12-16-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/report.svg"><img src="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-1rtx-hy4-flash-exl3-min/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/report.svg"><img src="../../benchmarks/hy4_flash/2026-11-28-smoke-hy4-flash-exl3-k4-mc-2rtx-hy4-flash-exl3-max/card.svg" width="360" alt="Hy4-flash-EXL3-K4-MC (exl3-k4) (2× RTX)"></a> |
