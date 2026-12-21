# Meta Muse-Glimmer 1.5 30B

`muse_glimmer` (`MuseGlimmerForConditionalGeneration`) serves
`meta-models/Muse-Glimmer-1.5-30B` (BF16, revision
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) and its standalone dense FITQ 2.0
package `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6` on RTX GPUs only: one
RTX (TP1) or two RTX with attention heads and MLP width split (TP2), with no
Spark expert role (`SPARK_COUNT=0`, `EXPERT_BACKEND=local`).

Hardware qualification and release cards are pending. Only CPU
`--check-headers`/layout checks and Stage 1 BF16 1× RTX (TP1) tests have run so
far; **2× RTX TP2**, all **9 full-attention + 3 sliding-window KV format
combinations**, **FITQ2-K6 dense**, decode-graph qualification, and 4,096-row /
packed prefill remain **pending live hardware qualification**. Serving
currently requires a matching `./wip.sh` coordinator slot (`--wip SLOT`); BF16
builds need the ordered-K16 text projections and Muse-Glimmer vision projection
exports, and FITQ2-K6 builds also need `CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON`
(derived automatically by `scripts/lib/wip_aot_scopes.py`). Options and limits:
[options](../options.md).

## Starting configs

| Checkpoint | 1× RTX (TP1) | 2× RTX (TP2 heads) |
|---|---|---|
| `meta-models/Muse-Glimmer-1.5-30B` (BF16) | [Min](../../examples/configs/muse-glimmer-1.5-30b-bf16-min.config) | [Max](../../examples/configs/muse-glimmer-1.5-30b-bf16-max.config) |
| `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6` (dense `fq6`, unpinned until published) | [Min](../../examples/configs/muse-glimmer-1.5-30b-fitq2-k6-min.config) | [Max](../../examples/configs/muse-glimmer-1.5-30b-fitq2-k6-max.config) |

## Architecture and checkpoint formats

- **Text backbone (`muse_glimmer_text`)**: 52 dense transformer layers in a
  3:1 hybrid schedule — **39** `sliding_attention` layers (`sliding_window = 2048`,
  split-half RoPE with `rope_theta = 500000.0`) and **13** `full_attention`
  layers at indices `3, 7, 11, ..., 51` (`i % 4 == 3`, **NoPE**,
  `layer_rope_theta = 0`), supporting up to `1,048,576` tokens (`max_position_embeddings = 1M`).
- **Dimensions & numerics**: `hidden_size = 6656`, dense SwiGLU MLP
  (`intermediate_size = 19968`, `silu`), untied BF16 `embed_tokens` and
  `lm_head` (`vocab_size = 202048`), 16:1 GQA (`32` Q / `2` KV heads,
  `head_dim = 128`, no attention bias), weightless per-head QK-norm
  (`eps = 1e-5`) scaled by `qk_scale_factor = 3.87`, sigmoid attention output
  gate (`gate_proj`, no `o_norm`), FP32 centered RMSNorms (`rms_norm_eps = 1e-5`,
  `post_norm_eps = 1e-8`) with plain residual adds, `output_multiplier = 0.19611613513818404`,
  and `final_logit_softcapping = 20.0`.
- **Bundled vision & video tower (`muse_glimmer_vision`)**: 50 layers
  (37 `window_attention` + 13 `full_attention` at `i % 4 == 3` and layer 49),
  `hidden_size = 1536`, `intermediate_size = 8960`, 16 heads (`head_dim = 96`),
  `patch_size = 14`, `patch_temporal = 2`, `merge_size = 2`, `32×32` learned
  positional table with raster (non-swapped) bilinear interpolation, and a
  3-layer `gelu` adapter (`6144 -> 4096 -> 4096 -> 6656`). Serves still images
  (`image_url`) and local RTX video clips (`video_url`, MP4/WebM, up to 600
  frames sampled at 2 fps, up to 256 tokens per temporal pair, sharing the
  64 MiB decoded request limit). `VISION=auto` and `VISION=rtx` place the
  single bundled tower on the first selected RTX (`rtx:0`); pin explicitly to
  `VISION=rtx:0` or, on 2× RTX TP2, `VISION=rtx:1` (both accept images and
  video; `VISION=off` serves text only). There is no bundled audio tower
  (`AUDIO=off`).
- **BF16 vs FITQ2-K6 dense**:
  - Official BF16 (`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, 12 shards,
    1,436 tensors, `59.553 GB` on disk): text weight arena is `51.884 GiB` on
    1× RTX TP1 and `27.196 GiB/GPU` on 2× RTX TP2 (replicated `embed_tokens`
    and norms, row-sharded `lm_head`, head/MLP-split layers; TP2 live hardware
    qualification pending).
  - FITQ2-K6 dense (`wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6`, standalone
    FITQ 2.0 package, no MC views): quantizes all `416` decoder linear
    projections (`52 × 8`) to `fq6` (`srow_bytes = 4`, `rot = 128`) while
    keeping all `1,020` remaining tensors (`embed_tokens`, `lm_head`, norms,
    and vision tower) in exact BF16. Planner-estimated text weight arena is
    `22.613 GiB` on 1× RTX TP1 and `12.564 GiB/GPU` on 2× RTX TP2 (**pending
    live hardware verification**; FITQ2-K6 configs remain unpinned until
    published).
  - Optional vision arena (on the selected RTX — `rtx:0` by default, or `rtx:1`
    on TP2): `3.580 GiB` weights + `0.923 GiB` planner-estimated scratch
    (`4.503 GiB` total; **scratch estimate pending live hardware verification**).
- **Serving geometry**: one decode lane (`DECODE_LANES=1`), `CONCURRENCY`
  defaults to `16` (up to `64`), `DECODE_ROWS` defaults to `64` and is capped at
  `64` in serving (`resolve_decode_rows`; `muse-glimmer-golden --decode-rows`
  accepts `1..=128`), one prefill wave of up to `4,096` rows (`PREFILL_ROWS`,
  sliding attention appends at most `DECODE_ROWS` rows per strip),
  `PREFILL_PACKING=unrestricted` (default) or `exact`, `EXL3_PREFILL=auto`
  (resolves to `int8` fused H128+INT8 prefill on FITQ2-K6 while decode and
  verify stay exact A16; pass `EXL3_PREFILL=exact` or `core:exact` to opt back
  into exact A16 prefill; BF16 checkpoints stay exact and refuse `int8`),
  `GPU_GRAPH_RESERVE` (4 MiB default on 1× RTX, provisional per-rank estimate
  on TP2), `CONSOLE_TEXT=on|off`, exact prefix caching (`PREFIX_PARTIAL=off`,
  `PREFIX_CACHE_ENTRIES=auto`, `HOST_CACHE_BYTES=auto`),
  `ATTENTION_PLACEMENT=auto|heads`.

## KV formats

The 9 full-attention modes and 3 sliding-window modes below are accepted as
flags and verified in CPU layout/`--check-headers` checks; **live GPU
qualification across these modes (and TP2) is pending** (only Stage 1 BF16 TP1
tests have run so far).

Full attention (`GQA_KV_CACHE`, 13 NoPE layers) accepts:

- `bf16` (staging default), `fp8` (16B-padded `272 B`/record on TP2), `i8`
- Opt-in 4-bit modes: plain `i8:i4` and `i4`, unrotated 64-token BMS pages
  `i8:i4m` and `i4m`, and RHT-128 rotated BMS pages `i8:i4mr` and `i4mr`

Sliding-window attention (`SWA_KV_CACHE`, 39 layers, 2048-token window,
physical append ring `2112` rows at `DECODE_ROWS=64` or `2176` rows at
`DECODE_ROWS=128`) accepts `bf16` (staging default), `fp8`, or `i8` (4-bit and
BMS formats are refused on SWA layers). `ATTENTION_PRECISION` accepts `bf16`
only.

Staging defaults stay `bf16`/`bf16` pending paired `i8` vs `fp8` vs `bf16`
generated-row fidelity qualification against the strict-F32 reference.

## Speculation and Gate 4 exemption

`meta-models/Muse-Glimmer-1.5-30B` ships no bundled MTP or draft head. Stage A
runs target-only (`SPECULATOR=off`, `Drafts::None`) and refuses non-`off`
speculator selections.

Accordingly, Muse-Glimmer carries the temporary shared
**no-speculator Gate 4 exemption** for Stage A per RFC §8.4 ([shared-engine Gate 4](../architecture/shared-engine.md#6-gates-for-a-new-family)):

- `cuteafd bench` records baseline `spec_lossless` as `skipped`
  (`no speculator`) and the `spec_lossless_set` panel as `unsupported`
  (`no speculator: nothing to check`).
- Reports and cards display `speculator none` (`no speculation`).
- Decode invariance is verified instead via `muse-glimmer-golden` (`N=1` vs `N`
  bitwise logits and committed KV state across full NoPE pages and wrapped SWA
  rings, wide/packed prefill units up to 4,096 rows, non-vacuous graph-vs-eager
  decode with residency + launch telemetry checks, and exact prefix-restore
  checks compared directly against cold `N=1`).

Official companion DFlash-2 drafters exist (`meta-models/Muse-Glimmer-1.5-30B-assistant`
BF16 and `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`); wiring DFlash-2
speculation onto `serve-muse-glimmer` is tracked as a follow-up (Stage B+).

## Qualification (`muse-glimmer-golden`)

`muse-glimmer-golden` (also reachable via `cuteafd golden --family muse_glimmer`
and `scripts/bench/golden-run.py --family muse_glimmer`) verifies checkpoint
headers on CPU and runs bitwise `N=1` vs `N` logits + committed KV comparisons
(all 13 full layers, all 39 sliding layers' visible chronological windows
including wrap-around past 2048 and `ring_rows`, and BMS open-page staging on
every rank):

```bash
# CPU-only header, arena, and KV-record check (BF16 or FITQ2-K6, TP1 or TP2)
cuteafd muse-glimmer-golden --snapshot /path/to/snapshot --check-headers

# GPU N=1 vs N logits + KV byte check through golden-run.py
python3 scripts/bench/golden-run.py --task glimmer-n1 --family muse_glimmer \
  --model meta-models/Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
  --gpus 0 --arm "a=$SLOT" -- \
  --snapshot '{snapshot}' --tokens /path/to/tokens.json \
  --batch-widths 17,64 --route all --prefill-rows 4096 --check-kv true --dump-dir '{out}/dump'
```

- `--route both` (default) compares chunked `prefill`, eager `decode`, and an
  automatic wide `prefill_unit` (`> decode_rows`, up to `--prefill-rows 4096`,
  covering full-unit projections and `sliding_strips`). `--route all` (or
  `--route packed` / `--check-packed-prefill true`) also checks a 2-sequence
  `prefill_packed` unit.
- Add `--prefix-len 2040` (or a full sequence `>= 2176` tokens) to exercise SWA
  ring wrap points, `--check-decode-graphs true` to compare captured/replayed
  decode graphs bitwise against eager `N=1` (refuses `CUTEAFD_GPU_GRAPH_RESERVE=0`
  and asserts graph residency and non-zero launch/hit telemetry on every rank),
  and `--prefix-check-at P` (e.g. `2112`) to verify exact prefix capture/restore
  and continuation logits + final KV directly against cold `N=1`.

## Status and pending items

No release cards or production throughput measurements have been published yet;
only CPU `--check-headers`/layout checks and Stage 1 BF16 1× RTX (TP1) tests
have run so far. Tracked pre-cut and post-cut follow-up items:

- **Live qualification (pre-cut)**: generated-row fidelity (`verdict()`) for
  BF16 and FITQ2-K6 (text and still/non-square images + moving video), paired
  `i8`/`fp8`/`bf16` KV default selection, live GPU verification of all 9 full +
  3 sliding KV formats and FITQ2-K6 / vision scratch memory footprints,
  `cache_exact` and `qualify-prefix-cache.py` host-offload torture, and
  `muse-glimmer-golden` `N=1` vs `N` bitwise logits + KV + graph + wide/packed
  prefill + prefix-restore checks on 1× RTX and 2× RTX.
- **2× RTX TP2 qualification & optimization**: live TP2 hardware qualification
  (including live-row TP2 head gather) and TP2 section-join measurement.
- **Stage B performance optimizations**: bucketed `live_rows` decode/verify
  graphs (`DECODE_GRAPH_BUCKETS` currently stays `auto`/`off` with fixed
  masked width) and SparkInfer CuTe DSL AOT attention (`MimoGqaAttention` D128)
  plus fused norms, SwiGLU, and softcap kernels.
- **FITQ2-K6 prefill & program scoping (landed in Stage A)**: `EXL3_PREFILL=auto`
  defaults to fused H128+INT8 prefill (`trellis_glimmer_*_fitq_q4k6_a8`, keeping
  decode and verify exact A16; opt out with `EXL3_PREFILL=exact`), and `fitq_q4k6`
  program loading filters to `glimmer_*` shapes and their H128 transform
  dependencies.
- **Vision placement**: single local RTX replica (`VISION=auto|rtx|rtx:0|off`,
  plus `VISION=rtx:1` on 2× RTX TP2); Spark vision placement remains deferred
  (`#1088`).
