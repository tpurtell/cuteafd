# Meta Muse-Glimmer 1.5 30B

`muse_glimmer` (`MuseGlimmerForConditionalGeneration`) serves
`meta-models/Muse-Glimmer-1.5-30B` (BF16, revision
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`) and its standalone dense FITQ 2.0
package `wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6` (pinned revision
`dddc184f6f81df09d9f4a95923267e6333ba10c9`) on one RTX (TP1) or two RTX
with attention heads and MLP width split (TP2). The dense model has no
Spark experts. The bundled vision tower can run on RTX or on one
[encoder-only Spark](../options.md).

Stage B live **1× RTX PRO 6000 (TP1)** target + native `W4A16_NVFP4` DFlash-2
qualification (`#1085` + `#1098`, including post-Wave-117 1× RTX GPU
requalification) passed `muse-glimmer-golden` checks (BF16 and FITQ2-K6;
`bf16`, `i8`, and BMS 64-token `i4mr`/`i8:i4m` KV; `EXL3_DECODE=exact` and
opt-in `#1111` `int8`; `D64` and 2-stripe `D128`; bucketed rungs `1/4/16/48/64` +
concurrent multi-sequence eager/graphed verify past the 2,048-token SWA wrap;
exact `SWA 2048` window-edge kernel check `6/6`; all `N <= 64` prefill/decode
byte-exact with `EXL3_PREFILL=exact`, not with shipping
`EXL3_PREFILL=auto -> int8`; and `--prefix-check-at 2144` exact restore on both
BF16 and FITQ2-K6), 4/4 full 53-window (22,882 generated rows) M5 strict IEEE
F32 golden fidelity checks (with `EXL3_PREFILL=exact`), default-reserve
`PROFILE=census` memory reconciliation (`other_bytes = 0`, 7/7 prewarmed bucket
rungs, single-copy drafter arena) on both BF16 and FITQ2-K6, `spec_lossless_set`
C1 and concurrent C4 (**10/10** on both BF16 and FITQ2-K6 under
`PREFILL_PACKING=exact`; under default `PREFILL_PACKING=unrestricted`, BF16
passed C4 **10/10** while FITQ2-K6 + `EXL3_PREFILL=int8` passed **6/10** with 2
cases emitting different tokens because packed prefill is not
batch-width-invariant), live drafts past the 2,048/2,112-token SWA ring wrap on
both BF16 (`4,861` prompt tokens) and FITQ2-K6 (`4,147` prompt tokens + `128`
exact output tokens with `82` neural and `11` copy drafts accepted), and
matched-power C1–C16 cards (BF16 C1 `2.95×` / C16 **`0.86×`**; matched locked
`425 W` FITQ2-K6 C1 **`1.64×`** / C4 `1.08×` / C8 **`0.87×`** / C16 **`0.68×`**,
tracked in `#1113`). Defaults on Muse-Glimmer are
**`GQA_KV_CACHE=i8` / `SWA_KV_CACHE=i8`**, **`DECODE_GRAPH_BUCKETS=auto`
(resolving `on` on 1× RTX TP1 and `off` on 2× RTX TP2 until `#1086` passes, or
`off` when `EXL3_DECODE=auto`/`int8` runs against a package carrying exact INT8
decode without `#1147` `*_a8_decode_live` twins)**, **`SPECULATOR=dflash2`**
(native `W4A16_NVFP4` assistant), **`EXL3_PREFILL=auto` (`int8` on FITQ2-K6)**,
and **`EXL3_DECODE=auto` (`int8` default on FITQ2-K6 when INT8 decode programs
are installed via `#1111`/`#1147`/`#1148`/`#1221` prequant input-step + core
with `*_live` bucketed graphs; cleanly falls back to 16-bit with a log line
when none are installed; refuses partial builds naming the missing program(s);
`EXL3_DECODE=exact` forces 16-bit)**. [Gate C vision parity](#gate-c-vision-tower-parity)
passed for stills and moving video on the 50-layer tower. **2× RTX
TP2** (`#1086`), remaining untested 4-bit KV combinations (`i4`, `i8:i4`,
`i4m`, `i8:i4mr`, `fp8`), `#1113` high-concurrency drafting policy, and
promoted release cards remain pending. For development, build a matching
`./wip.sh` slot (`--wip SLOT`) with
`CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON` (derived automatically by
`scripts/lib/wip_aot_scopes.py`, with `glimmer` in default
`CUTEAFD_LIVE_ROW_FAMILIES`). Options and limits: [options](../options.md).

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
  (`image_url`) and video clips (`video_url`, MP4/WebM, up to 600
  frames sampled at 2 fps, up to 256 tokens per temporal pair, sharing the
  64 MiB decoded request limit). With `SPARK_COUNT=1` and `EXPERT_BACKEND=auto`,
  `VISION=auto` uses the Spark for both media types. Without a selected Spark,
  the planner chooses the local RTX. Pin it to `VISION=rtx:0` or, on TP2,
  `VISION=rtx:1`. Use `VISION=off` for text only. There is no bundled audio tower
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
    hardware verification pending). `EXL3_PREFILL` defaults to `auto` (fused
    H128+INT8 `trellis_glimmer_*_fitq_q4k6_a8`), and `EXL3_DECODE` defaults to
    `auto` -> `int8` (`#1111`/`#1147`/`#1148` prequant input step
    `trellis_input_k*_fitq_q4k6_a8_decode[_live]` + core
    `trellis_glimmer_*_fitq_q4k6_a8_decode[_live]`, exported by default on SM120
    coordinator builds with `glimmer` in `CUTEAFD_FITQ_A8_DECODE` /
    `CUTEAFD_WIP_FITQ_A8_DECODE` and `CUTEAFD_LIVE_ROW_FAMILIES`, `#1221`,
    `A8D_MAX_ROWS=64` per launch tiled in exact 64-row stripes up to
    `DECODE_ROWS=512` (8 stripes via 48-byte `DecodeStepStripeHeader` above 128 rows)
    on bucketed `DECODE_GRAPH_BUCKETS=auto|on` decode graphs
    when `*_live` twins are exported; cleanly falls back to 16-bit with a log
    line when no INT8 decode programs are installed, refuses partial builds
    naming the missing program(s), fails closed on `DECODE_GRAPH_BUCKETS=on`
    or drops `auto` to single-graph mode on older packages carrying exact INT8
    decode without `*_live` twins; pass `EXL3_DECODE=exact` to force 16-bit
    decode). Wave 124 live 1× RTX PRO 6000 qualification (`#1148`) passed both
    strict 22,882-row M5 F32 `verdict()` (`98.31%` Top-1, `0.003371` KL,
    `spec_lossless_set` PASS, `other_bytes=0`) and locked 425 W matched A/B
    (`+9.21%` C1 code, `+6.94%` prose, `+10.80%` json, `+8.50%` C8, `+4.75%`
    pure decode, `-6..-10 MiB` graph VRAM).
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
  defaults to `16` (up to `64`), `DECODE_ROWS=auto` resolves to
  `max(64, CONCURRENCY × DRAFT_BLOCK)` up to `512` when speculating (`128` at
  C16, `256` at C32, `512` at C64 under default `DRAFT_BLOCK=8`; `64` when
  `SPECULATOR=off`, with explicit `DECODE_ROWS` overrides still respected;
  `muse-glimmer-golden --decode-rows` also accepts `1..=512`),
  `DECODE_GRAPH_BUCKETS=auto|on|off`
  (qualified `#1085` on 1× RTX: `auto` resolves to `on` on 1× RTX and to `off`
  on 2× RTX TP2 until `#1086` passes, while explicit `on` is accepted on both;
  bucketed mode keys body graphs on the shared bucket ladder
  `[1, 4, 8, 16, 32, 48, 64]` — plus `[96, 128]` for `DECODE_ROWS <= 128` and
  `[192, 256, 384, 512]` for `129..=512` — with
  measured SM120 working-set reserves **114 MiB** on 1× RTX BF16 [`W1=14 MiB`,
  soft 110 MiB] and **158 MiB** on 1× RTX FITQ2-K6 [`W1=46 MiB`, soft 142 MiB],
  scaling to 128 / 204 MiB at D128, and **214 MiB** on 1× RTX FITQ2-K6 at D512
  [`W1=86 MiB`, soft 182 MiB]. At D64 with explicit bucketing, TP2 reserves
  192 MiB per rank for BF16 (184 MiB soft cap plus 8 MiB headroom), with a
  104 MiB minimum for explicit overrides. Wider TP2 BF16 buckets use the scaled
  D64 working set as a floor for the provisional default (280 MiB per rank at
  D128, with a 134 MiB override minimum). The TP2 FITQ2 floor at D64 remains
  provisional at 158 MiB. `off` keeps the single fixed-width body graph with 4 MiB
  BF16 / 16 MiB FITQ2 on 1× RTX and 16 MiB/rank on TP2; the vocabulary head
  `lm_head` + softcap always runs outside capture at exact `live_rows`), one
  prefill wave of up to `4,096` rows (`PREFILL_ROWS`, sliding attention appends
  at most `DECODE_ROWS` rows per strip), `PREFILL_PACKING=unrestricted`
  (default) or `exact`, `EXL3_PREFILL=auto` (resolves to `int8` fused H128+INT8
  prefill on FITQ2-K6 and refuses packages lacking Glimmer A8 prefill programs;
  pass `EXL3_PREFILL=exact` or `core:exact` for exact A16 prefill),
  `EXL3_DECODE=auto` (`int8` default on Muse-Glimmer FITQ2-K6 when INT8 decode
  programs are installed, for dense `#1111`/`#1147` prequant input+core INT8
  decode up to 128 rows on bucketed `DECODE_GRAPH_BUCKETS=auto|on` or exact-row
  decode graphs; cleanly falls back to 16-bit with a log line when no INT8
  decode programs are installed, refuses partial/broken builds naming the
  missing program(s), and `EXL3_DECODE=exact` forces 16-bit decode; BF16
  checkpoints, explicit `int8`/`core:int8` on missing packages, and
  `DECODE_GRAPH_BUCKETS=on` without `*_a8_decode_live` twins fail closed), `GPU_GRAPH_RESERVE` (overrides per-rank
  graph reserve with plan-time validation against the measured `14 MiB` BF16 /
  `46 MiB` FITQ2 multi-rung and `2 MiB` / `8 MiB` single-graph minimums at D64:
  `auto` drops cleanly to single-graph mode with a plan note when the explicit
  reserve covers single-graph but not multi-rung, and both `auto` and `on` fail
  closed naming the required MiB when the explicit reserve is too small),
  `CONSOLE_TEXT=on|off`, exact prefix caching (`PREFIX_PARTIAL=off`,
  `PREFIX_CACHE_ENTRIES=auto`, `HOST_CACHE_BYTES=auto`),
  `ATTENTION_PLACEMENT=auto|heads`.

The prefix cache also takes a snapshot in front of the first user message (tools and system prompt of 1,024 tokens or
more), so that a new conversation with the same beginning goes on from there. Measured on 2026-12-27 with FITQ2-K6 on
1 RTX, DFlash2 and INT8 KV, prompts of about 11,700 tokens with 9,400 in front of the first user message: a second
conversation started in 21% of the cold time (0.5 instead of 2.4 s), with the same results as a cold run. The first one
with a new beginning took 0.7% (16 ms) longer; both are medians of 5 pairs. BF16, two RTX and prompts with images take
the same path but have not been measured. `PREFIX_POINT_BOUNDARIES=0` turns it off.

## KV formats

On 1× RTX TP1 (Stage B `#1085` with SparkInfer `MimoGqaAttention` D128, full
53-window / 22,882-generated-row M5 strict IEEE F32 golden), **`i8`/`i8`** is
the default for both BF16 and FITQ2-K6:
- **BF16 (`4bc2b405`)**: shipping `i8`/`i8` (`98.689%` Top-1, `0.002289` KL)
  passes strict paired non-inferiority vs BF16 `bf16`/`bf16` (`98.820%` Top-1,
  `0.001521` KL; `ΔTop-1 = -0.131 pp`, `ΔKL = +0.000768`).
- **FITQ2-K6 (`dddc184f`)**: default `EXL3_DECODE=auto -> int8` + `i8`/`i8`
  (`98.309%` Top-1, `0.003371` KL) passes strict M5 fidelity and paired
  non-inferiority vs `int8` + `bf16`/`bf16` (`98.357%` / `0.002850`,
  `ΔTop-1 = -0.048 pp`, `ΔKL = +0.000521`); `EXL3_DECODE=exact` + `i8`/`i8`
  (`98.265%` Top-1, `0.003223` KL) remains the 16-bit fallback.
- Across both checkpoints, `i8`/`i8` expands the admitted KV pool **`1.90×`**
  vs `bf16`/`bf16` (`9.89M` tokens @ C16 on FITQ2-K6, `5.54M` @ C16 on BF16).

**Stage B live coverage by KV format**:
- **Tested on Stage B 1× RTX (golden + 53-window M5 fidelity + DFlash-2 serving)**:
  `i8`/`i8` (default) and `bf16`/`bf16` (golden + 53-window M5 fidelity).
- **Tested on Stage B 1× RTX (`muse-glimmer-golden` BMS page-64 + multi-seq)**:
  `i4mr` and `i8:i4m` (on `FITQ2-K6` with `swa=i8`: all single-page
  `N=1,4,16,48,64` prefill/decode/graphed arms and concurrent multi-sequence
  eager/graphed verify 0-bit byte-identical to `N=1` across 3 pages / 192
  tokens; multi-page `prefill_unit(N=192)` verified 0-bit exact
  `bms_seal_from` vs `bms_seal` parity on first full-attention layer 3 and
  `mean_cos = 0.99985` / `0.99966`, `top1 = 95.31%` per RFC #402 C4
  before-attention sealing).
- **Untested on Stage B** (wired, not yet qualified on Stage B attention/sealer
  or 2× RTX TP2): `fp8` (failed Stage A 10-window paired NI at `97.238%` Top-1
  / `0.008334` KL; remains opt-in), `i8:i4`, `i4`, `i4m`, `i8:i4mr` (`i8:i4m`
  and `i8:i4mr` passed Stage A 10-window quick checks at `97.833%` / `0.005159`
  KL and `97.762%` / `0.004633` KL), and all **2× RTX TP2** KV modes (`#1086`).

Full attention (`GQA_KV_CACHE`, 13 NoPE layers) accepts:

- `i8` (default), `bf16`, `fp8` (16B-padded `272 B`/record on TP2)
- Opt-in 4-bit modes: plain `i8:i4` and `i4`, unrotated 64-token BMS pages
  `i8:i4m` and `i4m`, and RHT-128 rotated BMS pages `i8:i4mr` and `i4mr`

Sliding-window attention (`SWA_KV_CACHE`, 39 layers, 2048-token window,
physical append ring `2112` rows at `DECODE_ROWS <= 64`, `2176` rows at
`65..=128`, or `2560` rows at `129..=512`) accepts `i8` (default), `bf16`,
or `fp8` (4-bit and BMS formats are refused on SWA layers).
`ATTENTION_PRECISION` accepts `bf16` only.

## Speculation (`DFlash-2`)

`serve-muse-glimmer` defaults to native `W4A16_NVFP4` DFlash-2 speculation
(`SPECULATOR=dflash2`, default `SPECULATOR_MODEL_ID=meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`
pinned to `29586efd3008f8df8f0c6fd573ec283e3cd85e43`, default `DRAFT_BLOCK=8`
running 1 anchor + 7 draft masks through all 5 drafter layers, with explicit
`DRAFT_BLOCK=2..=16` override up to the checkpoint's trained block size `16`) on
both BF16 and FITQ2-K6 targets and both TP1 and TP2.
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
- **Bitwise lossless contract & Stage B + `#1098` integration**: in Stage B,
  target hidden-state taps (`target_layer_ids = [1, 13, 25, 37, 49]`) capture
  layer `layer - 1`'s post-add residual `hidden` immediately after fused
  `Op::PostAddPre` at `Stage::Attention(layer)` (and the final layer after
  `Op::PostAddFinal` / `Op::PostAdd`), bucketed decode/verify CUDA graphs tap
  `bucket_rows` rows on rank 0 (eager decode taps `live_rows`), and multi-unit
  BMS prefill projects each unit's rows onto call-relative tap offsets so later
  units never overwrite offset 0. Live **combined Stage B + DFlash-2**
  verification ran on **1× RTX PRO 6000 (TP1)** with shipping defaults
  (`i8/i8` KV, `DECODE_GRAPH_BUCKETS=auto -> on`, `SPECULATOR=dflash2`, zero
  `GPU_GRAPH_RESERVE` override) on both BF16 and FITQ2-K6 (pre-Wave-117):
  - **C1 `spec_lossless_set`**: **10/10** on both BF16 (`#32640`) and FITQ2-K6 (`#32639`).
  - **Concurrent C4 `spec_lossless_set`**: **10/10** on BF16 under default
    `PREFILL_PACKING=unrestricted` (`#32640`); on FITQ2-K6 with shipping
    defaults (`PREFILL_PACKING=unrestricted` + `EXL3_PREFILL=auto -> int8`),
    **6/10** (`#32639`, exit 1, with 4/10 cases diverging from row 0 and 2
    cases emitting different tokens because packed prefill across concurrent
    requests varies batch width and is not batch-width-invariant), and **10/10**
    with `PREFILL_PACKING=exact` (`#32669`, 0 verify graph captures). Use
    `PREFILL_PACKING=exact` whenever comparing drafts on and off across
    concurrent requests.
  - **`>2,112`-token SWA ring wrap with drafts**: **BF16** (`#32640`) passed at
    `4,861` prompt tokens with non-empty byte-identical output
    (`sha=b327aaddee610a30`) and `+11` accepted neural / `+65` copy drafts.
    **FITQ2-K6** passed in the post-Wave-117 single-run check (`#33050`,
    `PREFILL_PACKING=exact`, `4,147` prompt tokens -> `128` coherent output
    tokens, `output_sha256=6fe40958c7e0bc85...`, exact match vs
    `SPECULATOR=off`, `82/117` neural = `70.1%` + `11/11` copy = `93/128`
    accepted drafts across `34` rounds).
  - `other_bytes = 0` census with 7/7 prewarmed bucket rungs and single-copy
    drafter arena passed on both targets.
  - `DECODE_ROWS=128` with drafts, media or prefix-hit turns with drafts, plain
    BF16 assistant live serving, and 2× RTX (`TP2_DFLASH=off|on`) remain tracked
    in `#1086`.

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
  `prefill_packed` unit. Over BMS 64-token KV formats (`i4mr`, `i8:i4m`,
  `i4m`, `i8:i4mr`), single-page prefill/decode/graph arms (`<= 64` rows, with
  mid-page prefill chunks clamped to the page end) match `N=1` 0-bit exact on
  logits and all 52 layers of KV; multi-page `prefill_unit` (`> 64` rows) seals
  earlier pages before attention per RFC #402 C4 and verifies 0-bit exact
  `bms_seal_from` vs `bms_seal` parity on the first full-attention layer (layer
  3) plus logit cosine/NLL/KL integrity. **Split-KV reduction boundary (`1,024`
  keys)**: wide and packed `Cycle::Prefill` runs SWA and full attention with
  `max_splits = 1` (single-split reduction), whereas `Cycle::Decode` / `Verify`
  splits both SWA (`max_splits = 2`) and full (`max_splits = 32`) attention
  into `1,024`-key chunks past 1,024 keys. Consequently, prefill vs
  token-by-token decode is **0-bit byte-exact up to 1,024 keys** and differs by
  normal 1-ULP BF16 reduction-order rounding past 1,024 keys (do not run
  `--route all --prefix-len 2040` expecting byte-exact prefill vs decode).
  Decode/verify invariance (`--route decode`, `--check-decode-graphs true`,
  `--check-multi-seq true`) remains **0-bit byte-exact at every context
  length**, including across the 2,048/2,112-token SWA ring wrap.
- Use `--route decode --batch-widths 1,4,16,48,64 --check-decode-graphs true
  --check-multi-seq true` to verify decode-graph rungs `1, 4, 16, 48, 64`
  (width `1` exercises rung 1 directly under `--check-decode-graphs true`) plus
  concurrent multi-sequence eager and graphed verify steps against isolated
  `N=1` (0-bit identical logits and KV, asserting graph residency and non-zero
  launch/hit telemetry on every rank while refusing `CUTEAFD_GPU_GRAPH_RESERVE=0`).
- Use `--check-prefill-rounding true` on a `> 1,024`-token sequence to observe
  non-vacuous 0-bit exact prefill-vs-decode agreement on every row below 1,024
  keys (`rows<1024`, chunked by `decode_rows`, with `EXL3_PREFILL=exact`) and
  gradual BF16 split-KV reduction-order rounding growth up to `1,200` tokens.
  **Limitation**: `--check-prefill-rounding` measures end-to-end model logit
  rounding only and CANNOT catch SWA window off-by-one (`2047`/`2049`/`2112`),
  RoPE off-by-one, or dropped keys/64-key pages inside `1738..1930`; use the
  exact synthetic **SWA `2048` window-edge kernel test**
  (`muse-glimmer-golden --check-swa-window-edge true` / Rust CPU boundary
  tests, proven by mutation to fail decisively at `2047`, `2049`, RoPE
  off-by-one, a dropped key, and a dropped 64-key page) to verify the exact
  `2,048`-key window and ring arithmetic.
- Use `--prefix-check-at P` (e.g. `2144`, past the 2,112-row SWA ring wrap) to
  assert **0-bit exact** prefix capture/restore and continuation logits + final
  KV against a warm prefilled source at any position (and also 0-bit exact vs
  cold `N=1` when `P <= 1,024` or `--prefix-len >= P`, reporting split-KV
  reduction rounding vs cold `N=1` when the prefix exceeds 1,024 keys).

## Stage B qualification status and open items

No promoted release cards have been published yet. Stage B **1× RTX PRO 6000
(TP1)** live qualification (`#1085`) completed across BF16 and FITQ2-K6 with
11/11 0-bit byte-exact `muse-glimmer-golden` checks (BF16/FITQ2, `bf16`/`i8`
KV, `EXL3_DECODE=exact`/`int8`, `D64` and 2-stripe `D128`, SWA wraps, bucketed
`DECODE_GRAPH_BUCKETS=on`, and wide/packed prefill) and `PROFILE=census`
reconciliation (`other_bytes = 0`; 7-rung D64 charged `40.0 MiB` [`14,320`
nodes, `7` execs] on FITQ2-K6 under default `EXL3_DECODE=exact`, `46.0 MiB`
[`14,476` nodes, `7` execs] on FITQ2-K6 under opt-in `EXL3_DECODE=int8`, and
`14.0 MiB` [`5,740` nodes, `7` execs] on BF16).

Default-reserve live proof (100% shipping defaults, zero `GPU_GRAPH_RESERVE`
override, `reserve_overridden = false`):
- **`PROFILE=census` on FITQ2-K6 (`dddc184f`)**: `GQA_KV_CACHE=i8` /
  `SWA_KV_CACHE=i8`, `DECODE_GRAPH_BUCKETS=auto -> on`, `EXL3_PREFILL=auto ->
  int8`, `EXL3_DECODE=exact`, **`other_bytes = 0`** (`delta_vs_measured =
  +2.0 MiB`, `beyond_half_padding = false`), **7/7 bucket rungs prewarmed**
  inside the calibrated **`158 MiB`** default working-set reserve (`soft =
  142 MiB`, `headroom = 16 MiB`, `graph_cache.charged = 40.0 MiB` /
  `41,943,040 B`, `live_nodes = 14,320`, `live_execs = 7`, `15/15` live smoke
  decode graph hits, `0` captures / eager runs / evictions), and
  **`9,892,352`** KV pool tokens (`154,568` pages × `64`, `67,485 MiB`).
- **`muse-glimmer-golden` FITQ2-K6 `D128`**: zero `CUTEAFD_GPU_GRAPH_RESERVE`
  override, default `i8/i8` KV and `DECODE_GRAPH_BUCKETS=auto -> on`,
  **9/9 rungs prewarmed & resident** inside `golden.rs`'s calibrated **`204 MiB`**
  D128 default reserve, **0-bit byte-identical** (`210/210` rows, `diff_rows=0`,
  `argmax_diffs=0`, full + SWA KV byte-identical) across eager and graph replay
  at `N=17`, `N=64`, and 2-stripe `N=128`.

### M5 strict IEEE F32 golden fidelity (53 windows, 22,882 generated rows, full-vocab KL)

| Arm (1× RTX PRO 6000) | Gen Top-1 | Gen KL | Conf Top-1 | Strict `verdict()` | Named baseline / delta |
|---|---:|---:|---:|---|---|
| BF16 (`4bc2b405`), `bf16/bf16` KV (Stage A baseline) | 98.820% | 0.001521 | 99.774% | PASS | BF16 `bf16/bf16` baseline |
| BF16 (`4bc2b405`), **`i8/i8` KV** (Stage B shipping default) | 98.689% | 0.002289 | 99.707% | PASS | vs BF16 `bf16/bf16`: `ΔTop-1 = -0.131 pp`, `ΔKL = +0.000768` (paired NI PASS) |
| FITQ2-K6 (`dddc184f`), `EXL3_PREFILL=int8`, `EXL3_DECODE=exact`, `i8/i8` KV (16-bit control/fallback) | 98.265% | 0.003223 | 99.586% | PASS | 16-bit control (`ΔKL = -0.000148` vs `int8` dec + `i8/i8`; vs `int8` dec + `bf16/bf16`: `ΔTop-1 = -0.092 pp`, `ΔKL = +0.000373`) |
| FITQ2-K6 (`dddc184f`), `EXL3_PREFILL=int8`, `EXL3_DECODE=int8`, **`i8/i8` KV** (default under `auto`, `#1148`) | 98.309% | 0.003371 | 99.605% | PASS | Shipping default (`#1148` Wave 124 `#1221` build + `spec_lossless_set` PASS + `other_bytes=0`; vs FITQ2 `int8` dec + `bf16/bf16`: `ΔTop-1 = -0.048 pp`, `ΔKL = +0.000521`, paired NI PASS) |
| FITQ2-K6 (`dddc184f`), `EXL3_PREFILL=int8`, `EXL3_DECODE=int8`, `bf16/bf16` KV | 98.357% | 0.002850 | 99.596% | PASS | FITQ2 `int8` dec `bf16/bf16` control |

### Stage B 1× RTX PRO 6000 target throughput (`SPECULATOR=off`, bucketed graphs, `i8/i8` KV, floating 600 W default)

| Arm (1× RTX PRO 6000, `SPECULATOR=off`, `i8/i8` KV) | C1 | C4 | C8 | C16 | C32 | C64 | 8K Prefill | 64K Prefill | Pool (C16) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FITQ2-K6 `exact` dec / `int8` pre (16-bit control, clean 600 W) | 55.09 | 220.88 | 436.78 | 865.86 | — | — | 5,929.3 (bench 8K) | — | 9.89M |
| FITQ2-K6 `int8` dec / `int8` pre (early floating-600 W sweep; C4/C16 saw 425 W power-cap windows) | 54.69 | 213.86 | 433.89 | 836.57 | 1,274.13 | 1,930.35 | 4,666.2 (`3.10×` Stage A FITQ2 `bf16/bf16`) | 3,310.9 (`7.54×` Stage A FITQ2 `bf16/bf16`) | 9.89M |
| BF16 (shipping default, clean 600 W) | 24.57 | 97.89 | 195.38 | 388.33 | 739.80 | 1,412.98 | 3,751.4 (`2.65×` Stage A BF16 `bf16/bf16`) | 2,832.7 (`5.42×` Stage A BF16 `bf16/bf16`) | 5.54M |

> Wave 124 `#1148` live qualification on the default `#1221` SM120 build with
> bucketed `*_a8_decode_live` graphs and DFlash-2 passed both Scope #1 strict
> 22,882-row M5 F32 `verdict()` (`98.31%` Top-1, `0.003371` KL,
> `spec_lossless_set` PASS, `other_bytes=0`) and Scope #2 locked 425 W matched
> A/B (`+9.21%` C1 code, `+6.94%` prose, `+10.80%` json, `+8.50%` C8, `+4.75%`
> pure decode, `-6..-10 MiB` graph VRAM), flipping `EXL3_DECODE=auto` to `int8`
> by default on Muse-Glimmer FITQ2-K6 while keeping `EXL3_DECODE=exact` as the
> 16-bit oracle/fallback. Note that the historical floating-600 W table above
> predates the locked 425 W matched A/B (`5,929.3 tok/s` is single-request
> `cuteafd bench` 8K prefill, while `4,666.2` / `3,751.4` are multi-prompt
> matched 8K sweeps against Stage A `bf16/bf16`).

### Combined Stage B + DFlash-2 live 1× RTX PRO 6000 qualification (`#1085` + `#1098`, pre-Wave-117)

Measured on 1× RTX PRO 6000 with **100% shipping defaults** (`i8/i8` target KV,
`fp8` draft KV, `DECODE_GRAPH_BUCKETS=auto -> on`, `EXL3_PREFILL=auto -> int8`
on FITQ2-K6, `EXL3_DECODE=exact`, `SPECULATOR=dflash2`, `DRAFT_POLICY=history`,
`PROFILE=census`, `GRAPH_PREWARM=on`, zero `GPU_GRAPH_RESERVE` override,
`Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd`). The table below reports the
like-for-like **fixed-prompt baseline card** (`decode-fixed-v1`, identical
`prompt_sha256` and verified identical output openings across `SPECULATOR=off`
and `SPECULATOR=dflash2`). **Important caveats**: (a) the FITQ2-K6 C1 pair
below is **unmatched in GPU power budget** (`425 W` with drafts vs `534–571 W`
without drafts; see the completed post-Wave-117 matched locked `425 W` pair
below: `1.64×` at C1, `1.08×` at C4, `0.87×` at C8, `0.68×` at C16); (b) multi-concurrency aggregate throughput **regresses** with drafts at
BF16 C16 (**`0.86×`**) and FITQ2-K6 C4 (**`0.91×`**), C8 (**`0.70×`**), and
C16 (**`0.45×`**) under shared `DRAFT_POLICY=history` (`#1113`).

| Target (`1× RTX PRO 6000`, `i8/i8` KV, bucketed graphs) | `other_bytes` (`ready` / `first_req`) | Prewarmed Graphs / Drafter Arena / KV Pool | `spec_lossless_set` (C1 / C4) & `>2,112` SWA Wrap | Fixed-Prompt C1 Decode (`code` / `prose` / `json`, `off` -> `dflash2`) | Fixed-Prompt C1 / C4 / C8 / C16 Aggregate tok/s (`off` -> `dflash2`) & 8K Prefill |
|---|---:|---|---|---|---|
| **BF16** (`4bc2b405`, 425 W budget window, `#32640`) | `0` / `0` (`Δ=+2 MiB`) | `7/7` rungs (`14.0 MiB`, `5,775` nodes in `114 MiB` reserve) / `2,801,793,216 B` (`1.742 GiB` weights) / `5.13M` | C1 **10/10**, C4 **10/10** (`unrestricted`); `4,861`-tok wrap exact (`sha=b327aaddee610a30`, `+11` neural / `+65` copy drafts) | `24.23->71.52` (**2.95×**, `acc 0.533`, `3.22 tpc`) / `24.13->31.38` (**1.30×**) / `24.12->99.65` (**4.13×**, `acc 0.703`, `4.49 tpc`) | C1 `24.23->71.52` (**2.95×**), C4 `96.38->104.94` (**1.09×**), C8 `180.95->191.34` (**1.06×**), C16 `342.06->292.71` (**0.86×**); 8K `3,296–3,332` (`2.68×` Stage A) |
| **FITQ2-K6** (`dddc184f`, `EXL3_PREFILL=auto`, `#32639`/`#32669`; **unmatched power**: 425 W drafts-on vs 534–571 W drafts-off — see matched locked `425 W` pair below) | `0` / `0` (`Δ=+2 MiB`) | `7/7` rungs (`40.0 MiB`, `14,355` nodes in `158 MiB` reserve) / `2,801,793,216 B` (`1.742 GiB` weights) / `9.50M` | C1 **10/10** (`unrestricted` & `PREFILL_PACKING=exact`); C4 **6/10** shipping `unrestricted` (`#32639`, exit 1, 2 cases emitted different tokens), **10/10** `PREFILL_PACKING=exact` (`#32669` + post-Wave-117); single `>2,112` wrap run passed post-Wave-117 (`4,147` prompt + `128` exact tokens, `82` neural + `11` copy drafts accepted; see below) | `54.93->154.37` (**2.81×** unmatched power, `160.17` @ 493 W, `acc 0.539`, `3.51 tpc`) / `54.99->63.97` (**1.16×**, `66.20` clean) / `54.82->189.98` (**3.47×**, `190.45` clean, `acc 0.614`, `4.20 tpc`) | C1 `54.93->154.37` (**2.81×** unmatched; matched locked `425 W` below: **1.64×**), C4 `219.40->200.31` (**0.91×**; matched `425 W` **1.08×**), C8 `433.17->302.83` (**0.70×**; matched `425 W` **0.87×**), C16 `838.23->379.86` (**0.45×**; matched `425 W` **0.68×**); 8K `4,882–5,439` (`3.84–4.28×` Stage A) |

- **Stage B vs Stage A (`#1098`) DFlash-2 gains & acceptance parity**: relative
  to Stage A `#1098` (`bf16/bf16` KV, single fixed graph: BF16 C1 code `55.6` /
  json `81.1`, FITQ2-K6 C1 code `78.6` / json `104.4`), Stage B + DFlash-2
  delivers **`1.29×`** on BF16 C1 code (`55.6 -> 71.5 tok/s`) and **`1.96×–2.04×`**
  on FITQ2-K6 C1 code (`78.6 -> 154.4–160.2 tok/s`) with matching or higher
  DFlash-2 acceptance rates (BF16 code `0.533` vs `#1098` `0.485`, json `0.703`
  vs `0.619`; FITQ2-K6 code `0.539` vs `0.521`, json `0.614` vs `0.635`) and
  zero graph evictions, zero eager fallbacks, and zero steady-state captures
  within `<= 4,096` tokens (1-time `Body(*, 128/256)` captures only when
  requests cross `4,096` / `8,192` tokens).
- **Combined R2 `muse-glimmer-golden` pass matrix**:
  - `i8/i8` rungs `1, 4, 16, 48, 64` + concurrent multi-seq eager & graphed
    verify past 2,048 SWA wrap (`--prefix-len 2040`): **0-bit exact** on both
    FITQ2-K6 (`9ae83a8d6072...`) and BF16 (`09607b53d93b...`), plus opt-in
    `EXL3_DECODE=int8` (`d91e99aa5f13...`, with default-package fail-closed
    refusal verified).
  - `--prefix-check-at 2144` (past 2,112 SWA ring wrap): **0-bit exact** state,
    continuation logits, and final KV vs warm prefilled source on both FITQ2-K6
    (`dcc1e013e511...`) and BF16 (`a633eb1f77e3...`).
  - `--check-prefill-rounding`:
    - `rows<1024 = 64` (`diffs = 0` under `EXL3_PREFILL=exact`) and gradual
      cross-1,024 BF16 rounding growth up to `1,200` tokens (`#32541`,
      `960..1200`: `mean_cos = 0.99916` FITQ2 / `0.99945` BF16, no jump).
    - **Failed wide run (`#32547`)**: the wide `1738..2250` run **FAILED on
      FITQ2-K6** (`KL = 0.036`, `top1 = 89.06%`), was cut to `1738..1930`
      (`#32576`: `mean_kl = 0.000018` / `0.000000`, `top1 = 100.00%`), and was
      not rerun on `1738..2250`. Because `--check-prefill-rounding` cannot
      detect window/ring off-by-one errors (`2047`/`2049`/`2112`) or dropped
      keys/64-key pages, window-edge correctness is gated instead by the new
      exact synthetic **SWA `2048` window-edge kernel test**
      (`--check-swa-window-edge true`), which passed **6/6** on SM120 GPU 1
      post-Wave-117 (`i8`/`fp8`/`bf16` × `D64`/`D128`, `0.0` edge/split/page/key
      error, `rope <= 2.17e-19`, `live_checked=true`).
  - BMS 64-token page-boundary goldens (`i4mr` `a9956d823e76...` and `i8:i4m`
    `3c0d0d921157...`, `swa=i8`, 192 tokens = 3 pages): all `N=1,4,16,48,64`
    prefill/decode/graphed arms + multi-seq eager & graphed verify **0-bit
    exact**, and `prefill_unit(N=192)` verified `first_full_layer=3` 0-bit exact
    seal parity (`bms_seal_from` == `bms_seal`) with `mean_cos = 0.99985` /
    `0.99966`, `top1 = 95.31%`.
- **High-concurrency regression (`#1113`)**: under launcher defaults
  `CONCURRENCY=16`, `DECODE_ROWS=64`, and `DRAFT_POLICY=history`, drafting
  improves C1–C8 on BF16 (`2.95× / 1.09× / 1.06×`) and C1 on FITQ2-K6 (`2.81×`,
  unmatched power) but **regresses aggregate throughput at C16 on BF16
  (`0.86×`) and at C4 / C8 / C16 on FITQ2-K6 (`0.91×` / `0.70×` / `0.45×`,
  with shared `gpu-powerd` 425–572 W power-cap windows contributing)**. Shared
  `DRAFT_POLICY=history` continuing to draft at high concurrency is tracked in
  **`#1113`**; set `SPECULATOR=off` for throughput-bound C4/C8/C16 workloads
  until `#1113` lands.
- **Packed-prefill note (`PREFILL_PACKING=exact` for strict concurrent C4)**:
  under default `PREFILL_PACKING=unrestricted`, BF16 passed concurrent C4
  `spec_lossless_set` **10/10** (`#32640`), while FITQ2-K6 (`EXL3_PREFILL=auto
  -> int8`) passed **6/10** (`#32639`, exit 1): 4/10 cases diverged from row 0
  and **2 cases emitted different tokens** because packed prefill across
  concurrent requests varies batch width and is not batch-width-invariant.
  Setting `PREFILL_PACKING=exact` passed FITQ2-K6 concurrent C4
  `spec_lossless_set` **10/10** (`#32669`, 0 verify graph captures). Note also
  that the table above reports only the like-for-like fixed-prompt baseline
  card (`decode-fixed-v1`), and the FITQ2-K6 C1 pair was not power-matched
  (`425 W` with drafts vs `534–571 W` without drafts).
- **Post-Wave-117 1× RTX GPU requalification (PASS, `agy-glimmer-1085-r3` @
  `53404de4498a`, SparkInfer `36ae6875`)**: all 4 Review `#4194` R3 gates passed
  on 1× RTX PRO 6000:
  1. **Exact SWA `2048` window-edge GPU kernel check (`6/6` PASS)**:
     `{i8, fp8, bf16} × {D64, D128}` (`0.0` prefill/page/key/dec_split error,
     `rope <= 2.17e-19`, `live_checked=true`).
  2. **Post-Wave-117 goldens & ported `#1111` `EXL3_DECODE=int8` (`7/7` PASS)**:
     BF16 and FITQ2-K6 shipping defaults (`all-s1000` + `decode-prefix2144`,
     bucketed `*_live` `[4,8,16,48]` + `multi_seq_graph` 0-bit exact), plus
     opt-in `#1111` prequant `EXL3_DECODE=int8` at `D64` and 2-stripe `D128`
     (`DECODE_GRAPH_BUCKETS=auto` downgrade + fail-closed `on` refusal).
  3. **Single FITQ2-K6 `>2,112` SWA wrap run (`PASS`)**: `4,147` prompt tokens,
     `128` non-empty output tokens (`exact_match=true` vs `SPECULATOR=off`,
     `82/117` neural = `70.1%` + `11/11` copy = `93/128` accepted drafts across
     `34` rounds).
  4. **Lossless sets & matched locked `425 W` C1 FITQ2-K6 pair (`PASS`)**:
     `PREFILL_PACKING=exact` `spec_lossless_set` passed **10/10** at C1 and C4
     on both BF16 (`graph_captures 8->8`) and FITQ2-K6 (`10->10`), and a matched
     locked `425 W` C1 FITQ2-K6 off/on pair on `gpu0` under uniform
     `performance` CPU governor measured **`C1` `53.00 -> 86.99 tok/s`
     (`1.64×`)**, `C2` `1.15×`, `C4` `1.08×`, `C8` `0.87×`, `C16` `0.68×`
     (`decode_content` `1.23×–3.82×` with `8/8` matching openings: `code 2.48×`,
     `json 3.82×`, `math 3.05×`, `table 1.97×`; C8/C16 tracked in `#1113`).
  - `DECODE_ROWS=128` with drafts, media or prefix-hit turns with drafts, plain
    BF16 assistant live serving, and 2× RTX (`TP2_DFLASH=off|on`, currently
    defaulting `TP2_DFLASH=off`) remain tracked in `#1086`.

### Gate C vision-tower parity

Glimmer uses compensated temporal projection and FP32 residual accumulation
for both stills and moving video. A single frame and a pair of identical
frames produce the same patches and now use the same arithmetic through all
50 blocks.

Gate C compares the native RMS error against FP32 with the official BF16
error against the same reference. The limit is `error_ratio <= 1.10` for
each fixture or temporal group.

- Moving video passed all eight temporal groups with a worst ratio of
  `0.734222` (job #33960). Both live moving-video requests passed with the
  pinned FFmpeg image (job #39405).
- Direct stills passed at `0.631777` for portrait (336×560) and `0.907110`
  for landscape (560×336) on RTX PRO 6000 (job #39917). Both were byte
  repeatable and matched the repeated-frame input byte for byte.

The separate direct BF16 comparisons failed for both stills and video.
These diagnostics measure agreement with BF16 and are outside the FP32
yardstick used by Gate C.

### Open follow-up items

- **High-concurrency speculation regression (`#1113`)**: shared
  `DRAFT_POLICY=history` continues drafting at C8/C16 under `DECODE_ROWS=64`
  where aggregate throughput currently regresses vs `SPECULATOR=off` (Stage A
  `#1098` BF16 C16 `0.85×`, FITQ2-K6 C8 `0.90×` / C16 `0.69×`).
- **2× RTX TP2 & extended DFlash-2 live qualification (`#1086`)**: live TP2
  hardware qualification (including live-row TP2 head gather, TP2 memory
  reconciliation, TP2 `muse-glimmer-golden`, TP2 graph census to replace the
  provisional TP2 reserve envelope, TP2 `TP2_DFLASH=off|on`, and TP2
  section-join measurement), remaining untested 4-bit KV modes, and untested
  DFlash-2 regimes (`DECODE_ROWS=128`, media/prefix-hit turns, plain BF16
  assistant).

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/muse_glimmer/2026-12-31-smoke-muse-glimmer-1-5-30b-fitq2-k6-1rtx-muse-glimmer-1-5-30b-fitq2-k6-min/report.svg"><img src="../../benchmarks/muse_glimmer/2026-12-31-smoke-muse-glimmer-1-5-30b-fitq2-k6-1rtx-muse-glimmer-1-5-30b-fitq2-k6-min/card.svg" width="360" alt="Muse-Glimmer-1.5-30B-FITQ2-K6 (1× RTX)"></a> <a href="../../benchmarks/muse_glimmer/2026-12-31-smoke-muse-glimmer-1-5-30b-fitq2-k6-2rtx-muse-glimmer-1-5-30b-fitq2-k6-max/report.svg"><img src="../../benchmarks/muse_glimmer/2026-12-31-smoke-muse-glimmer-1-5-30b-fitq2-k6-2rtx-muse-glimmer-1-5-30b-fitq2-k6-max/card.svg" width="360" alt="Muse-Glimmer-1.5-30B-FITQ2-K6 (2× RTX)"></a> |
