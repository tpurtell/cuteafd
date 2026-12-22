# Meta Muse-Glimmer 1.5 30B

`muse_glimmer` (`MuseGlimmerForConditionalGeneration`) serves
`meta-models/Muse-Glimmer-1.5-30B` (BF16, revision
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) and its standalone dense FITQ 2.0
package `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6` (pinned revision
`dddc184f6f81df09d9f4a95923267e6333ba10c9`) on RTX GPUs only: one RTX (TP1) or
two RTX with attention heads and MLP width split (TP2), with no Spark expert
role (`SPARK_COUNT=0`, `EXPERT_BACKEND=local`).

Stage A live **1× RTX PRO 6000 (TP1)** qualification passed Gates A, B, D, and
E plus M5 strict IEEE F32 golden fidelity for BF16 and FITQ2-K6 (`bf16/bf16` KV
default; FITQ2-K6 `exact` and `int8` prefill; memory reconciliation
`other_bytes=0`, `Δ=±2 MiB`; `muse-glimmer-golden` exact `N=1` vs `N` logits,
committed KV, decode-graph parity, wide/packed prefill across the second SWA
wrap, and prefix-restore). **Gate C end-to-end 50-layer vision-tower FP32
yardstick parity did not pass** and remains open under `#1078` (moving-video
group 1 `1.2032` and landscape still `1.4357` vs the `1.10` limit; see
[Gate C vision parity](#gate-c-vision-tower-parity-1078--open)). **2× RTX
TP2**, untested 4-bit KV combinations, **FITQ2-K6 dense INT8 decode (`#1085`)**,
Stage B attention/graph optimizations, and promoted release cards remain
pending. Serving currently requires a matching `./wip.sh` coordinator slot
(`--wip SLOT`); BF16 builds need the ordered-K16 text projections and
Muse-Glimmer vision projection exports, and FITQ2-K6 builds also need
`CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON` (derived automatically by
`scripts/lib/wip_aot_scopes.py`). Options and limits: [options](../options.md).

## Starting configs

| Checkpoint | 1× RTX (TP1) | 2× RTX (TP2 heads) |
|---|---|---|
| `meta-models/Muse-Glimmer-1.5-30B` (BF16, `4bc2b405`) | [Min](../../examples/configs/muse-glimmer-1.5-30b-bf16-min.config) | [Max](../../examples/configs/muse-glimmer-1.5-30b-bf16-max.config) |
| `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6` (dense `fq6`, `dddc184f`) | [Min](../../examples/configs/muse-glimmer-1.5-30b-fitq2-k6-min.config) | [Max](../../examples/configs/muse-glimmer-1.5-30b-fitq2-k6-max.config) |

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
  - FITQ2-K6 dense (`wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6`, revision
    `dddc184f6f81df09d9f4a95923267e6333ba10c9`, standalone FITQ 2.0 package, no
    MC views): quantizes all `416` decoder linear projections (`52 × 8`) to
    `fq6` (`srow_bytes = 4`, `rot = 128`) while keeping all `1,020` remaining
    tensors (`embed_tokens`, `lm_head`, norms, and vision tower) in exact BF16.
    Text weight arena is `22.613 GiB` on 1× RTX TP1 (verified live on RTX PRO
    6000) and `12.564 GiB/GPU` planner-estimated on 2× RTX TP2 (TP2 live
    hardware verification pending).
  - Optional vision arena (on the selected RTX — `rtx:0` by default, or `rtx:1`
    on TP2): `3.580 GiB` weights + `0.923 GiB` scratch (`4.503 GiB` total,
    verified live on 1× RTX PRO 6000).
  - **DFlash-2 drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`)**:
    5-layer DFlash-2 drafter (`hidden_size = 6656`, `intermediate_size = 19968`,
    `32` Q / `8` KV heads of `128`, `sliding_window = 2048`, `block_size = 16`
    for up to `15` draft tokens, `target_layer_ids = [1, 13, 25, 37, 49]`,
    ModelOpt `W4A16_NVFP4` body linears + BF16 conv/selector/norms/codebooks,
    zero persistent dequantized caches). Separate drafter weight arena is
    `1,870,212,864 B` (`1.742 GiB`) on 1× RTX TP1 and `1,213,665,024 B`
    (`1.130 GiB`) on GPU 0 / `1,003,360,000 B` (`0.934 GiB`) on GPU 1 with
    `TP2_DFLASH=on`. Plain BF16 assistant checkpoints are also supported when
    selected via `SPECULATOR_MODEL_ID` / `--draft`.
- **Serving geometry**: one decode lane (`DECODE_LANES=1`), `CONCURRENCY`
  defaults to `16` (up to `64`), `DECODE_ROWS` defaults to `64` and supports up
  to `128` in serving (`native_draft_block = 15`, `muse-glimmer-golden
  --decode-rows` also accepts `1..=128`), one prefill wave of up to `4,096`
  rows (`PREFILL_ROWS`, sliding attention appends at most `DECODE_ROWS` rows
  per strip), `PREFILL_PACKING=unrestricted` (default) or `exact`,
  `EXL3_PREFILL=auto` (resolves to `int8` fused H128+INT8 prefill on FITQ2-K6
  and refuses to start when required Glimmer A8 programs are missing — no
  16-bit fallback; decode and verify remain exact A16 in Stage A while dense
  INT8 decode follows in Stage B `#1085`; pass `EXL3_PREFILL=exact` or
  `core:exact` to opt back into exact A16 prefill; BF16 checkpoints stay exact
  and refuse `int8`), `GPU_GRAPH_RESERVE` (4 MiB default on 1× RTX, provisional
  per-rank estimate on TP2), `CONSOLE_TEXT=on|off`, exact prefix caching
  (`PREFIX_PARTIAL=off`, `PREFIX_CACHE_ENTRIES=auto`, `HOST_CACHE_BYTES=auto`),
  `ATTENTION_PLACEMENT=auto|heads`.

## KV formats

On 1× RTX TP1 (Gate E against the M5 strict F32 golden), `bf16`/`bf16` stays
the Stage A default: `fp8`/`fp8` failed strict paired non-inferiority against
`bf16` (`97.238%` top-1 / `0.008334` KL vs `98.786%` / `0.001452` KL on the
10-window quick suite), while `i8`/`i8` passed quality (`98.500%` /
`0.002107` KL) and `i8:i4m`/`i8:i4mr` passed quick checks (`97.833%` /
`0.005159` KL and `97.762%` / `0.004633` KL) but await Stage B attention
kernels (`#1085`) to make `i8` competitive in throughput. **2× RTX TP2** and
the remaining 4-bit full-attention combinations (`i8:i4`, `i4`, `i4m`, `i4mr`)
are verified in CPU layout/`--check-headers` checks and remain pending live GPU
qualification.

Full attention (`GQA_KV_CACHE`, 13 NoPE layers) accepts:

- `bf16` (Stage A default), `fp8` (16B-padded `272 B`/record on TP2), `i8`
- Opt-in 4-bit modes: plain `i8:i4` and `i4`, unrotated 64-token BMS pages
  `i8:i4m` and `i4m`, and RHT-128 rotated BMS pages `i8:i4mr` and `i4mr`

Sliding-window attention (`SWA_KV_CACHE`, 39 layers, 2048-token window,
physical append ring `2112` rows at `DECODE_ROWS=64` or `2176` rows at
`DECODE_ROWS=128` in `muse-glimmer-golden`) accepts `bf16` (Stage A default),
`fp8`, or `i8` (4-bit and BMS formats are refused on SWA layers).
`ATTENTION_PRECISION` accepts `bf16` only.

## Speculation (`DFlash-2`)

`serve-muse-glimmer` defaults to native `W4A16_NVFP4` DFlash-2 speculation
(`SPECULATOR=dflash2`, default `SPECULATOR_MODEL_ID=meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`
pinned to `29586efd3008f8df8f0c6fd573ec283e3cd85e43`, block size `16` / up to
`15` draft tokens) on both BF16 and FITQ2-K6 targets and both TP1 and TP2.
Plain BF16 assistant checkpoints (for example
`meta-models/Muse-Glimmer-1.5-30B-assistant`) are also supported via
`SPECULATOR_MODEL_ID` / `--draft`. Set `SPECULATOR=off` to serve target-only.

- **Native `W4A16_NVFP4` storage & execution (`#1098`)**: the 36 ModelOpt
  `W4A16_NVFP4` body projections stay packed in their separate drafter weight
  arena (`U8` packed weights + `F8_E4M3` block-16 scales + `F32` global scale
  `weight_scale_2`; zero persistent BF16/FP8/INT8 dequantized caches) and run
  through SparkInfer's `nvfp4_w4a16_linear_bf16` AOT kernel (exported in both
  `CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON` builds and the union `nvfp4_w4a16`
  placement job). The 11 conv/selector BF16 projections (and BF16 assistant
  projections) run through `draft_bf16_k{k}_n{n}` programs, which—like
  Muse-Glimmer's target static projections—require `glimmer` in
  `--dense-trellis-families` (`CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON` /
  `--wip SLOT`; the union `PROGRAMS.json` job does not list `glimmer` yet).
  The drafter borrows rank 0's raw un-normalized BF16 `embed_tokens` and
  chunked TP1/TP2 `lm_head` + `Op::Logits` (softcap `20.0`,
  `output_multiplier = 0.19611613513818404`).
- **Options**: `DRAFT_KV_CACHE` selects the drafter's 2048-token windowed GQA
  ring format (`fp8` default, `bf16`, or `i8`; `i4` is refused). `TP2_DFLASH`
  defaults to `off` on 2× RTX (keeping the whole drafter on GPU 0 until live
  2× RTX qualification in `#1086`; set `TP2_DFLASH=on` to split drafter
  attention/MLP across both GPUs over a dedicated `PeerExchange` while keeping
  selector and head on GPU 0). `DRAFT_LENGTH`, `DRAFT_POLICY`, and
  `SPECULATION_TRACE` follow the shared scheduler contract. After an exact
  prefix-cache hit, the drafter's KV ring starts cold at the restored frontier,
  so the first post-hit turn drafts conservatively until its context warms up.
- **Bitwise lossless Gate 4 contract & live-tested scope**: target taps
  capture fixed `DECODE_ROWS` rows inside decode/verify CUDA graphs on rank 0
  with zero live-row dependence (`784 + 5 = 789` nodes on BF16,
  `2032 + 5 = 2037` nodes on FITQ2-K6; 1 prewarmed capture, 0 steady-state
  captures). Live lossless verification has been run on **1× RTX PRO 6000
  (TP1), `DECODE_ROWS=64`, C1**: 10/10 `spec_lossless_set` cold cases (prompts
  of 200–227 tokens + 128 generated tokens) plus 2/2 raw matched greedy prompts
  (183–192 prompt tokens + 128 generated tokens) on both BF16 and FITQ2-K6 with
  the NVFP4 assistant.
- **Concurrent lossless checks** — Use `PREFILL_PACKING=exact` when comparing
  drafts on and off across concurrent requests. It prefills each prompt
  separately. The default `unrestricted` can group prompts differently
  between runs, which can change logits and emitted tokens.
  On FITQ2-K6 with the NVFP4 assistant, `spec_lossless_set` at
  `--lossless-concurrency 4` matched token IDs and logit row hashes in 10/10
  cases with exact packing and 8/10 with unrestricted packing. In the latter
  run, row hashes differed from row 0 for both `code-6` and `code-7`. Only
  `code-7` emitted different tokens, starting at index 64. The runs used the
  same inputs but different builds and profiling settings, so they do not
  isolate the effect of packing.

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

- `--exl3-prefill` defaults to **`exact`** in `muse-glimmer-golden` so a
  default `--route both` (or `--route all` / `--prefix-check-at`) run compares
  exact-vs-exact bytewise cleanly against the exact A16 `N=1` decode reference
  arm on FITQ2-K6. Pass `--exl3-prefill int8` (or `auto` / `core:int8`) with
  `--route decode` (without `--check-packed-prefill` or `--prefix-check-at`) to
  exercise INT8 prefill explicitly alongside bytewise decode invariance;
  combining INT8 prefill with bytewise `prefill`/`packed`/`both`/`all` or
  `--prefix-check-at` fails closed (qualify INT8 prefill quality via
  `cuteafd bench` fidelity scoring).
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

## Stage A qualification status and open items

No promoted release cards have been published yet. Stage A **1× RTX PRO 6000
(TP1)** live checks completed on `bf16/bf16` KV (`other_bytes = 0`, `Δ = ±2 MiB`
reconciliation, zero overrides; exact `N=1` vs `N` logits + KV + decode-graph +
wide/packed prefill across the second SWA wrap + prefix/host-cache exact
restore).

### M5 strict IEEE F32 golden fidelity (22,882 generated rows, full-vocab KL)

| Arm (1× RTX PRO 6000, `bf16/bf16` KV) | Gen Top-1 | Gen KL | Conf Top-1 | Strict `verdict()` | Notes |
|---|---:|---:|---:|---|---|
| BF16 (`4bc2b405`) | 98.820% | 0.001521 | 99.774% | PASS | Baseline |
| FITQ2-K6 (`dddc184f`), `EXL3_PREFILL=exact` (decode path) | 98.575% | 0.002503 | 99.702% | PASS | Passes paired NI vs BF16 |
| FITQ2-K6 (`dddc184f`), `EXL3_PREFILL=int8` (INT8 prefill scored via exact A16 decode path) | 98.457% | 0.002789 | 99.586% | PASS | Decode weights remain exact A16 in Stage A; passes paired NI vs exact & BF16 |
| FITQ2-K6 (`dddc184f`), `EXL3_PREFILL=int8` (prefill path) | 98.348% | 0.002888 | 99.567% | PASS | Passes paired NI vs exact |

> **Stage A vs Stage B INT8 decode (`#1085`)**: Stage A runs fused H128+INT8
> activation quantization for **prefill only** on FITQ2-K6 (`EXL3_PREFILL=auto`
> resolves to `int8`, saving `2.21 GiB` of prefill workspace and accelerating
> 8K prefill `+13–15%` vs `exact`), while **decode and verify weights remain
> exact A16**. The `98.457%` / `0.002789` KL row above is INT8 prefill scored
> through the exact A16 decode path — **FITQ2-K6 dense INT8 decode follows in
> Stage B (`#1085`)**.

### Gate 4 live 1× RTX PRO 6000 native `W4A16_NVFP4` DFlash-2 qualification (`#1098` — PASS on 1× RTX C1)

Measured on 1× RTX PRO 6000 (`DECODE_ROWS=64`, `CONCURRENCY=16`, `bf16/bf16`
target KV, `fp8` draft KV, `DRAFT_POLICY=history`, `PROFILE=census`,
`GRAPH_PREWARM=on`, `Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd`). The table
below reports the like-for-like **fixed-prompt baseline card**
(`decode-fixed-v1`, identical `prompt_sha256` across `SPECULATOR=off` and
`SPECULATOR=dflash2`):

| Target (`1× RTX PRO 6000`) | `other_bytes` (`ready` / `first_req`) | Drafter Arena | Steady-State Captures | `spec_lossless_set` (`spec-lossless-set-v1`) | Fixed-Prompt C1 Decode (`code` / `prose` / `json`, `off` -> `dflash2`) | Fixed-Prompt C1 / C4 / C8 / C16 Aggregate tok/s (`off` -> `dflash2`) |
|---|---:|---:|---:|---|---|---|
| **BF16** (`4bc2b405`) | `0` / `0` (`Δ=-2 MiB`) | `1,870,212,864 B` | `0` (`789` prewarmed nodes) | **10/10 PASS** (IDs & row hashes identical) | `18.4->55.6` (**3.02×**) / `18.4->25.0` (**1.36×**) / `18.1->81.1` (**4.47×**) | C1 `18.4->55.6` (**3.02×**), C4 `77.5->92.3` (**1.19×**), C8 `153.9->164.1` (**1.07×**), C16 `300.9->254.7` (**0.85×**) |
| **FITQ2-K6** (`dddc184f`, `EXL3_PREFILL=auto`) | `0` / `0` (`Δ=+2 MiB`) | `1,870,212,864 B` | `0` (`2037` prewarmed nodes) | **10/10 PASS** (IDs & row hashes identical) | `25.5->78.6` (**3.08×**) / `25.6->33.5` (**1.31×**) / `25.1->104.4` (**4.15×**) | C1 `25.5->78.6` (**3.08×**), C4 `110.0->120.8` (**1.10×**), C8 `218.1->197.2` (**0.90×**), C16 `433.3->298.5` (**0.69×**) |

- **High-concurrency regression (`#1113`)**: under the launcher default
  `CONCURRENCY=16`, `DECODE_ROWS=64`, and `DRAFT_POLICY=history`, drafting
  improves C1–C4 strongly (and BF16 C8 slightly) but **regresses aggregate
  throughput at C16 on BF16 (`0.85×`) and at C8/C16 on FITQ2-K6 (`0.90×` /
  `0.69×`)**. Lower power-capped SM clocks under heavier draft/verify power
  draw (`2784 -> 2612 MHz` at BF16 C16; `2612 -> 2159 MHz` at FITQ2-K6 C16)
  account for only part of the gap; shared `DRAFT_POLICY=history` continuing to
  draft at high concurrency is tracked in **`#1113`**. Set `SPECULATOR=off`
  for throughput-bound C8/C16 workloads until `#1113` lands.
- **Exact prompt/output identity scope & bench nonce-shift caveat (`#1112`)**:
  exact prompt and output SHA-256 identity across `SPECULATOR=off` vs
  `SPECULATOR=dflash2` was verified on **2/2 raw matched greedy prompts**
  (`matched_text.json`, 183–192 prompt tokens + 128 generated tokens) on both
  targets, alongside **10/10 `spec_lossless_set`** cases (`spec-lossless-set-v1`,
  200–227 prompt tokens + 128 generated tokens, identical token IDs and per-row
  logit hashes against internal drafts-off). `SPECULATOR=off` also verified
  clean on both targets (`other_bytes = 0`, 0 steady-state captures). Note that
  the separate `decode_content` and `concurrency` sweep panels in the `#32081`
  run had a 1-step prompt nonce shift between `off` and `dflash2` caused by
  `cuteafd-bench`'s extra `nonce()` call in `spec_lossless` when a speculator
  is active (`#1112`), so those panels are directional only and are excluded
  from the like-for-like table above.
- **Untested live DFlash-2 scope**: drafting past `2,048` / `2,112` tokens
  (drafter and target SWA ring wrap), `DECODE_ROWS=128` with drafts, media
  or prefix-hit turns with drafts, plain BF16 assistant live serving, and
  2× RTX (`TP2_DFLASH=off|on`, currently defaulting `TP2_DFLASH=off`) remain
  pending live qualification (`#1085` / `#1086`).

### Gate C vision-tower parity (`#1078` — OPEN)

Gate C end-to-end 50-layer vision-tower FP32 yardstick parity (threshold
`error_ratio <= 1.10`) **did not pass** and remains open under `#1078`:

- **Moving video (`gate_c_1078_video.json`, `gate_pass = false`)**: group 0
  passed (`error_ratio = 1.0579`, mean cosine `0.99853`), while **group 1
  missed** (`error_ratio = 1.2032 > 1.10`, mean cosine `0.99913`, native RMS
  `0.09234` vs official BF16 RMS `0.07675`).
- **Direct non-square still-image parity (`gate_c2_vision_tower_parity.json`,
  `pass = false`)**: portrait `336×560` passed (`error_ratio = 0.8369`), while
  **landscape `560×336` missed** (`error_ratio = 1.4357 > 1.10`).
- **Stage isolation**: structural checks (`patches_exact`,
  `unresized_patches_exact`, `byte_repeatable`, `device_allocations = 2`) and
  all **61 isolated stages per group (`<= 1.0285`)** passed, and live
  `/v1/chat/completions` multi-frame MP4 moving-video (2/2 clips) and
  still-image requests answered correctly. Cumulative drift first exceeds
  `1.10` and amplifies at **block 34** (peaking at `1.9801` at stage 50/52 on
  group 1); `#1078` remains open investigating BF16 sensitivity vs cumulative
  drift.

### Open follow-up items

- **Gate C vision parity (`#1078`)**: root-cause block-34 cumulative drift vs
  BF16 sensitivity on the 50-layer vision tower before closing Gate C.
- **High-concurrency speculation regression (`#1113`)**: shared
  `DRAFT_POLICY=history` continues drafting at C8/C16 under `DECODE_ROWS=64`
  where aggregate throughput currently regresses vs `SPECULATOR=off` (BF16 C16
  `0.85×`, FITQ2-K6 C8 `0.90×` / C16 `0.69×`).
- **2× RTX TP2 & extended DFlash-2 live qualification (`#1086`)**: live TP2
  hardware qualification (including live-row TP2 head gather, TP2 memory
  reconciliation, TP2 `muse-glimmer-golden`, TP2 `TP2_DFLASH=off|on`, and TP2
  section-join measurement), remaining untested 4-bit KV modes, and untested
  DFlash-2 regimes (`>2,048`-token ring wrap, `DECODE_ROWS=128`,
  media/prefix-hit turns, plain BF16 assistant).
- **Stage B performance optimizations (`#1085`)**: FITQ2-K6 dense INT8 decode,
  bucketed `live_rows` decode/verify graphs (`DECODE_GRAPH_BUCKETS` stays
  `auto`/`off` with fixed masked width in Stage A), SparkInfer CuTe DSL AOT
  attention (`MimoGqaAttention` D128) + `i8` KV default re-qualification, and
  fused norms, SwiGLU, and softcap kernels.
- **FITQ2-K6 prefill & program scoping (landed in Stage A)**: `EXL3_PREFILL=auto`
  defaults to fused H128+INT8 prefill (`trellis_glimmer_*_fitq_q4k6_a8`,
  refusing packages lacking Glimmer A8 programs with no 16-bit fallback; decode
  and verify remain exact A16; opt out with `EXL3_PREFILL=exact`), and
  `fitq_q4k6` program loading filters to `glimmer_*` shapes and their H128
  transform dependencies.
- **Vision placement**: single local RTX replica (`VISION=auto|rtx|rtx:0|off`,
  plus `VISION=rtx:1` on 2× RTX TP2); Spark vision placement remains deferred
  (`#1088`).
