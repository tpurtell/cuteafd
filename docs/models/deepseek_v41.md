# DeepSeek V4.1 Flash

The v9 card set moves to the official `deepseek-ai/DeepSeek-V4.1-Flash-1214`
checkpoint with `ENGRAM_PLACEMENT=auto` (`local` / `mmap classic` on min `1×3`,
`spark` RemoteArena offload on max `2×6`) and retires both v8 StridedPLE cards
(alongside the earlier v6 Flash-1017 cards). The set also includes one card for each of
the two Mia DS4.1 EXL3 quants of 1214: 2.9 bpw on 1 RTX held to 31.8 GiB with
2 Sparks, and 2.5 bpw on 2 RTX without Sparks. Serving support and historical
measurements for 1017 and StridedPLE remain; their example configs retired with
the 1017 checkpoint.

Automatic KV sizing uses the shared 2M-token target on every card, including
32 GB / RTX 5090. Placement and expert onboarding are fixed at that target;
the pool then grows into remaining admitted memory, within native encoding
limits. `KV_MAX_TOKENS` is unset by default and can explicitly cap growth.
See [memory policy](../options.md#memory-and-pools).

A core CuteAFD reference family. Releases are checked against this engine's own cards; correctness and memory safety gate, speed regressions are reported.

## Supported checkpoints / quants

- `deepseek-ai/DeepSeek-V4.1-Flash` / `deepseek-ai/DeepSeek-V4.1-Flash-1017` /
  `deepseek-ai/DeepSeek-V4.1-Flash-1214` — official releases: FP8 32x32-block
  coordinator weights (E4M3 + UE8M0 scales), native MXFP4 routed experts
  (E2M1 + UE8M0 per 32). `1214` keeps the identical checkpoint geometry and
  adds span-isolated chat control-token encoding (`encoding/encoding.py`
  `tokenize_prompt`), running directly from the official checkpoint with
  fit-driven `ENGRAM_PLACEMENT=auto` (resolves to `local` / `mmap classic` on
  the 3-Spark min layout and `spark` RemoteArena offload on the 6-Spark max
  layout) and host-budget-driven
  `HOST_CACHE_PLACEMENT=auto` (no StridedPLE repack).
- Full EXL3 quants of `1214` (MUL1; routed experts K2.5/K3, dense matrices K3–K6, vocabulary K6),
  such as `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` and
  `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000`. They carry no Engram tables: those come
  from the official checkpoint (`ENGRAM_MODEL_ID`, `ENGRAM_MODEL_REVISION`), which must be
  downloaded too. `ENGRAM_PLACEMENT=spark` and split query/output projections are refused.
- FITQ 2.0 packages of `1214`: `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` and
  `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`. They run in INT8 for prefill and decode, with their own
  Engram tables and vision tower, and draft with the official checkpoint's dSpark ([below](#fitq-20-drafter)).
- NVIDIA ModelOpt NVFP4 release: native W4A4 routed experts (E2M1 weights
  and activations with E4M3 group-16 scales). The coordinator sends BF16
  hidden rows; Sparks quantize each routed row to FP4 before the MMA.
  **Not recommended**: fails the confident-top-1 fidelity check (see Known
  limits); use the official MXFP4 release.

**Starting configs** (natural minimum and maximum; replace the placeholder Spark
hosts and addresses): Official 1214 MXFP4 (fit-driven `ENGRAM_PLACEMENT=auto`:
`local` / `mmap classic` on min, `spark` on max; host-budget-driven
`HOST_CACHE_PLACEMENT=auto`):
[min](../../examples/configs/v41-flash-1214-min.config) ·
[max](../../examples/configs/v41-flash-1214-max.config).
Full EXL3 quant of 1214 (2× RTX, no Sparks):
[max, 2.5 bpw](../../examples/configs/v41-flash-1214-exl3-max.config); see [EXL3 fidelity](#exl3-fidelity)
and [EXL3 memory](#exl3-memory). The Mia 2.9 bpw 1× RTX + 2 Sparks card and config retired for v10 (`#1625`); its v9 card stays in Retired.
The earlier 1017 MXFP4 (min/max and release-only FP8/NVFP4 reply showcase) and
StridedPLE starting configs were retired with the 1017 checkpoint while serving
support remains.
For byte-identical StridedPLE storage, its U8 rows contain 256 FP8 weight bytes followed by eight UE8M0 scale bytes.
Three row-range parts per layer form one shared mapped row space;
`MAPPED_SCALE_PRELOAD_GIB` stays `0` under `auto` (there are no separate per-row scale tensors to split-preload) and preloads both complete row tables (all parts, including embedded scales) only when an explicit numeric cap holds the full payload and available host memory; smaller caps leave them mapped.
There is no separate scale-only preload. `ENGRAM_WARM` warms the whole mapped table.

## Engineering summary

- Attention: compressed MLA with a per-layer compression ratio schedule and
  CED (compressed encoder/decoder) KV sharing across index source layers
  `[2, 8, 14, 20]`.
- Engram memory-mapped embedding tables gate layers 1 and 14, read through
  the shared `MappedTable` path (page cache, bounded prefetch, pinned
  upload ring) or via one-sided RDMA `REMOTE_READ` from Spark
  `remote-arena/engram` 2 MiB THP arenas (`ENGRAM_PLACEMENT`). Across all
  Spark topologies (`SPARK_COUNT > 0`) with supported `264 B/row` FP8 /
  StridedPLE Engram tables (including ModelOpt NVFP4 routed-expert
  checkpoints, which keep paired FP8 Engram tables), `ENGRAM_PLACEMENT=auto`
  is fit-driven: it promotes to Spark offload (`47.209 GiB/Spark` on 4
  Sparks, `31.48 GiB/Spark` on 6 Sparks) whenever tables are not fully
  preloaded locally, `ENGRAM_WARM=off`, Spark leftovers fit after
  `remote-arena/kv` (`HOST_CACHE_PLACEMENT=spark` always reserves KV first),
  and all Spark peers share one coordinator RDMA endpoint;
  if a Spark declines during startup, every sibling unmaps cleanly and
  serving falls back to mapped-only local (`preloaded_bytes=0`). Spark
  arenas populate via single-pass contiguous SparkNest bulk push on
  SparkNest checkpoints (`PairedBlocks` with 16-core in-place interleave in
  `~0.72–0.77 s`/Spark on paired FP8, cutting cold start from `173.0 s` to
  `99.5–116.4 s` vs `58.0–63.2 s` local; zero-interleave `Interleaved` on
  `StridedPLE` at `75.9 s` total / `12.5 s` push at `16.2 GB/s` aggregate)
  and via Spark-local parallel mount reads (`158.8 s` total cold start on
  local copies, including `32.2–51.9 s` THP fault-in under page-cache
  pressure and `9.8–10.7 s` read+interleave at `19.0 GB/s` aggregate with
  warmed local copies, fail-closed by missing shard path) on local/NFS
  checkpoints. Topologies whose Spark leftovers cannot fit Engram (such as
  `1× RTX + 3× Spark` on 121 GiB Sparks, or 32 GB cards when vision/experts
  leave a rank short) stay `local` naturally; hardware-verified Cell 1
  (`1× RTX + 4× Spark` FP8 / StridedPLE on 96 GB RTX PRO 6000) promotes
  silently while any other feasible topology/cell promoted to Spark emits a
  structured `[UNQUALIFIED_WORK]` warning (`target="cuteafd::unqualified_work"`),
  reserving hard local blocks strictly for genuine ABI gaps (`144 B/row`
  NVFP4 Engram table encoding not yet wired in `OfficialV41Catalog::map_engram`
  and `EXL3` V4.1 checkpoints). Sealed Cell 1 (`1× RTX PRO 6000 96 GB +
  4× Spark`, `DeepSeek-V4.1-Flash-1017`, FP8, `SparkNestPush` and
  `SparkLocalMount`) RFC `#425` qualification results: G2 exactness/fidelity
  `KL delta = 0.0` (`14/14` greedy byte-exact across varied 8K/parity prompts
  and `10/10` across `local`, `SparkNestPush`, and `SparkLocalMount`, `10/10`
  `spec_lossless_set`, `cache_exact` PASS, `other_bytes = 0`); G3 decode C1
  `1.015×` geomean (95% CI `[1.006×, 1.025×]`), C8 `1.046×` geomean (`1.030×`
  paired median), C16 `1.009×` geomean (`1.020×` paired median) with zero
  steady-state graph captures and zero thermal confounds; G3 varied-text 8K
  prefill matched pairs (`~240–249K` uncached Engram rows/prompt, `66–69%`
  cache miss rate served 100% via Spark RDMA with `0` local file misses)
  measured `0.996×` paired median / `1.012×` geomean at C1 (`8` exact-8192
  prompts, `0/0` captures, `14/14` byte-exact, look-ahead `172.5` vs
  `381.4 ms`) and `1.131×` sustained (`1.068×` paired median / `1.089×`
  geomean) at C3 (`12` exact-8192 prompts, `0/0` captures, Engram prefill
  stall `-40.8%` from `3,134.3` to `1,856.0 ms`, `gather_ns` `-34.9%`; both
  8K pairs and prior `w75` 3-pair `0.973×` geomean / `0.968×` paired median
  incurred floating-budget `sw_power_cap` with `0.0 s` thermal slowdown / hw
  brake), and 32K `0.987×` geomean / `0.977×` paired median (`w56` `0.992×`
  geomean / `0.978×` paired median); G4 interference
  `1.338 µs/rank` decode RDMA READ (`≤ 50 µs` budget), `-0.30%` Spark CPU
  delta (`< 2%` budget), `-8.11%` MoE TPOT p99 (`38.19` vs `41.56 ms`,
  `≤ +5%` budget); G5(a) mid-burst Spark kill `drain_ms = 5.25–5.36 ms`
  (`≤ 500 ms`), `0` hung requests, `0` HTTP 500s, `/health` HTTP 503;
  G5(b) real Spark memory refusal `4/4` transitions PASS (selected Spark ->
  genuine headroom decline -> siblings released `0 B` -> mapped-only local
  fallback `preloaded_bytes = 0`, `other_bytes = 0`); G6 exact accounting
  `other_bytes = 0` active and post-fallback.
- Routed experts run on 2 to 8 Spark ranks over `expertd-native` (MXFP4 or
  EXL3 K2.5/K3; ModelOpt NVFP4 on 2, 3, 4 or 6). EXL3 experts also run on
  two RTX without Sparks. mHC hyper-connections mix the
  coordinator residual stream.
- Speculator: three-stage dSpark drafter (`markov_head`, `confidence_head`,
  `main_proj`) with the full native seven-position block. The shared `history`
  policy chooses verified lengths from per-position acceptance history; the
  calibrated head only skips an explore below 0.3. No draft cost model.
- KV format: native FP4 (E2M1 + E4M3 scale per 16 coordinates, 288 B/row) for
  compressed MLA source KV, and FP8 (E4M3 + UE8M0 scale per 32 coordinates,
  528 B/row) for 128-token sliding-window and dSpark rings. Prefix cache: the
  shared engine cache (`ReuseRule::V41`: exact ancestors, official bounded
  replay for partial divergence, ranked by rows left to compute; see `PREFIX_PARTIAL`); shared
  FP4 source pages, a mark holding the window rings, odd compressor carry,
  Engram lookback and dSpark rings, snapshots at prompt end and turn end,
  shared `--prefix-cache-*`/`--host-cache-*` flags and pinned-host tier.
- RTX/Spark layouts: the v2 native MXFP4 minimum is 1 RTX + 3 Sparks;
  the v2 NVFP4 cards use 4 Sparks. Current MXFP4 and NVFP4 support TP3 as a
  fit-minimum option (see the TP3 decision in `PLAN.md`). The current MXFP4
  maximum is 2 RTX + 6 Sparks; 2 RTX + 4 Sparks is a reference layout.
  V4.1 keeps the coordinator layer-range split by default — the
  measured head-split hop cost on this fabric does not clear the bar its
  attention weights would need to win (see `PLAN.md` Phase 6).
- Vocabulary head: unset/`V41_FP8_HEAD=auto` selects `packed`, an exact
  12-bit copy of the BF16 target weights; dSpark reads its approximate coarse
  plane. A checkpoint with an EXL3 head runs it as stored. Single RTX, vocabulary-row-split dual RTX and required push loading
  are supported. The transient BF16 source is retired before graphs; one
  target arena per GPU retains the packed planes. Compared with `all`, the
  retained head costs about 303.91 MiB more in total, or 151.96 MiB per dual-RTX
  GPU. Explicit `all` uses one shared E4M3 copy for target and dSpark (FP32
  scales per row and 128-wide K block); `off` keeps BF16; `draft` retains BF16
  plus E4M3 and remains mounted-load only ([#1572](https://github.com/tpurtell/cuteafd/issues/1572)).
  Earlier releases used `all`, not BF16, as their default. Ordinary memory
  admission decides fit; the packed qualification covers RTX PRO 6000 MXFP4
  min/max, not 5090/32 GB, NVFP4 or StridedPLE performance. Packed does not
  bypass independent expert/projection or StridedPLE+NVFP4 restrictions.
- Decode lanes: unset `DECODE_LANES` resolves by coordinator RTX count at
  `DECODE_ROWS=64` — **1 lane on 1× RTX** (wins C4–C16 and 32K C8 with +20.4%
  KV pool in [#2460](https://github.com/tpurtell/cuteafd/issues/2460#issuecomment-7165698474))
  and **2 lanes on 2× RTX** (keeps the C16 win and 2.28× larger KV pool).
  Explicit `DECODE_LANES=1|2` overrides either layout; `CONCURRENCY=1` always
  resolves to one lane.
- Bundled vision tower (MoonViT-style) when the checkpoint carries
  `vision_config`. `VISION=auto` admits it whenever the KV pool still meets
  `KV_MIN_TOKENS`.

## Settings

| Setting | Default | Scope |
| --- | --- | --- |
| `DECODE_LANES` | `1` on 1× RTX; `2` on 2× RTX (`1` at `CONCURRENCY=1`) | Independent decode lanes at `DECODE_ROWS=64`. Explicit `1` or `2` overrides the layout default; plan, admission and lane-scaled graph reserve follow the resolved count ([#2460](https://github.com/tpurtell/cuteafd/issues/2460#issuecomment-7165698474)). |
| `ENGRAM_PLACEMENT` | `auto` (fit-driven `spark` across all `SPARK_COUNT > 0` topologies with `264 B/row` FP8 / StridedPLE Engram tables when un-preloaded, Spark leftovers fit, and all Spark peers share one coordinator RDMA endpoint; silent on verified `1× RTX PRO 6000 96 GB + 4× Spark` FP8 / StridedPLE, emits `[UNQUALIFIED_WORK]` on other feasible cells; `local` when Spark RAM is insufficient, peers split across coordinator RDMA endpoints, or on unsupported ABI) | Engram table placement (`auto`, `local`, `spark`). `remote-arena/kv` (`HOST_CACHE_PLACEMENT=spark`) is reserved before `remote-arena/engram`, while `HOST_CACHE_PLACEMENT=auto` protects an otherwise-fitting `ENGRAM_PLACEMENT=auto` from starvation. `auto` suppresses `MAPPED_SCALE_PRELOAD_GIB` (`auto` or scale-only cap) to `0` on Spark offload and falls back cleanly to mapped-only `local` (`preloaded_bytes=0`, staying mapped-only for admission safety rather than allocating uncharged host RAM post-admission) after confirmed all-rank cleanup on startup decline; explicit `spark` refuses `ENGRAM_WARM=on`, `SPARK_COUNT=0`, explicit nonzero `MAPPED_SCALE_PRELOAD_GIB` (`auto` and `0` are allowed), and multi-endpoint coordinator RDMA fabrics. |
| `MAPPED_SCALE_PRELOAD_GIB` | `auto` (`8 GiB` scale-only cap when Engram stays `local` and host has ≥ `64 GB` RAM installed (`MemTotal ≥ 60 GiB`); `0` below `60 GiB` `MemTotal`) | Host-RAM preload policy (`auto`, `0`, or explicit GiB cap). `auto` preloads only separate split per-row scales up to `8 GiB` (`~5.72 GiB` official FP8+UE8M0, `~1.43 GiB` FITQ 2.0 `int8row`/`fq6`) into anonymous RAM (`ResidentBytes`) when Engram stays local and scales fit both the available host budget and remaining host RAM after fixed host owners and the resolved local host cache quota (never refusing a start or pushing `HOST_CACHE_PLACEMENT=auto` to Sparks); never promotes full row tables, stays `0` on interleaved `StridedPLE` tables, and lets `ENGRAM_PLACEMENT=auto` offload to Sparks (`preloaded_bytes=0`, staying mapped-only if a Spark later declines during startup). Explicit `0` disables preload; explicit positive `N` preloads scales or all tables (`≥ 189 GiB`). |
| `HOST_CACHE_PLACEMENT` | `auto` (prefers coordinator-local pinned RAM whenever host admission fits `HOST_CACHE_BYTES` — local pinned RAM needs no network/RDMA traffic while matching Spark restore bandwidth, and Spark KV restores are not yet proven stall-free: earlier `1×6` runs restored 5 MiB at `21–23 GB/s`, while `#17665` observed a 124 ms stall on a 25 MiB `2×6` transfer, tracked separately; promotes to Spark `remote-arena/kv` when host admission cannot fit the quota locally, Spark attic fits after protecting `ENGRAM_PLACEMENT=auto`, all Spark peers share one coordinator RDMA endpoint, and every GPU passes `GpuLandingProbe::usable()`, emitting `[UNQUALIFIED_WORK]` `area="host_cache_placement"`) | Prefix-cache host tier placement (`auto`, `local`, `spark`). Explicit `local`/`spark` and `auto -> local` keep 2 device staging marks; `auto -> spark` reserves the full host-off device mark count (at least 2) so on live Spark setup or attach failure under `auto` (before Spark commit or after confirmed all-rank Spark cleanup), startup falls back cleanly to `off` (no host tier, retaining full GPU prefix snapshots, republishing `host-cache-placement=off`). Explicit `spark` preserves KV-first `SPARK_ADMISSION_ORDER` (`remote-arena/kv` reserved before `remote-arena/engram`) and fails closed without Sparks, RDMA, usable GPUDirect dma-buf, sufficient Spark RAM, or live commit. |
| `TP2_DSPARK_EXPERTS` | `on` with two RTX GPUs and dSpark; otherwise `off` | Splits dSpark routed experts across the RTX pair. `off` keeps them on the draft GPU. Explicit `on` requires V4.1, two RTX GPUs and dSpark. |

## FITQ 2.0 drafter

The packages store the dSpark drafter dequantized to BF16 (28.46 GB). The engine runs the drafter in the FP8 and MXFP4
storage of the official checkpoint, so it takes it from there. Sampled weights of the two are the same numbers. The
package's copy never serves and takes no GPU memory; the start reads only its small tensors (up to 64 KiB each), to
compare them with the drafter. Unset, `auto` and `dspark` all draft, on one and two RTX; `SPECULATOR=off` serves without.

- The default source is `deepseek-ai/DeepSeek-V4.1-Flash-1214` at its pinned revision. `SPECULATOR_MODEL_ID` and
  `SPECULATOR_MODEL_REVISION` name another one, which must store its dSpark as the official checkpoint does. With
  `SPECULATOR=off`, or for a V4.1 checkpoint that runs its own dSpark, naming one is refused.
- Five files (7.93 GB) are enough:

  ```bash
  hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 config.json model.safetensors.index.json \
    model-00044-of-00048.safetensors model-00045-of-00048.safetensors model-00046-of-00048.safetensors \
    --revision 8108c1f477ea07125394e8be834696f6f9b13cfe
  ```

- A missing file, an incomplete drafter or one of another geometry refuses the launch before a restart stops anything.
  One whose norms differ from the package's own copy is reported in the log, since it was not trained for this target.
- The drafter reads the target's embedding and vocabulary head, which these packages quantize, so its accept length can
  differ from the official checkpoint's.
- It loads by the route of its own snapshot, pushed or from the mount, whatever the package does.

Drafts do not change a reply. Checked on 2026-12-31 with both packages on 1 RTX + 3 Sparks and on 2 RTX + 6 Sparks (build
`a34db5c11b`): 16 requests at once, drafts on against off, gave the same tokens and the same 2,048 rows bit for bit. This
held for cold prompts and for prompts resumed from the prefix cache with `PREFILL_PACKING=exact`, and for requests one at
a time. `DECODE_GRAPHS=off` gave the same rows as graphs (not run for 3.25 bpw on 1 RTX).

### FITQ 2.0 speed and fidelity

Same build and date, all with dSpark, 425 W per RTX. Two starts per value. The official checkpoint on 1 RTX ran the same
night on v9.0.0 with the same prompts. On 2 RTX its column is the published v9 card of 2026-12-17, one start, which is a
less direct comparison.

| 1 RTX + 3 Sparks | FITQ 2.60 bpw | FITQ 3.25 bpw | Official 1214 |
| --- | --- | --- | --- |
| Expert layers on the RTX | 17 | 14 | 9 |
| Code / prose / JSON, start 1, tok/s | 179.4 / 83.7 / 199.3 | 142.8 / 74.5 / 170.7 | 148.8 / 61.8 / 151.4 |
| Code / prose / JSON, start 2, tok/s | 198.2 / 82.4 / 199.0 | 144.7 / 75.2 / 171.7 | 142.9 / 57.9 / 149.2 |
| 4 requests, tok/s | 176.0, 175.3 | 150.3, 156.8 | 127.2, 123.2 |
| 8 requests, tok/s | 243.9, 248.3 | 210.1, 207.9 | 161.9, 160.8 |
| 16 requests, tok/s | 318.9, 319.7 | 276.8, 282.3 | 210.2, 208.6 |
| 8K prefill, tok/s | 10,020, 10,065 | 10,127, 10,120 | 8,057, 8,082 |
| Fidelity on the card's 2,223 rows, KL / top-1 | 0.0248 / 95.0% | 0.0156 / 96.0% | 0.0119 / 96.4% |

| 2 RTX + 6 Sparks | FITQ 2.60 bpw | FITQ 3.25 bpw | Official 1214 (v9 card) |
| --- | --- | --- | --- |
| Expert layers on the RTX | 36 | 29 | |
| Code / prose / JSON, start 1, tok/s | 246.8 / 93.7 / 248.2 | 254.4 / 93.4 / 236.8 | 253.2 / 102.5 / 247.2 |
| Code / prose / JSON, start 3, tok/s | 245.2 / 92.2 / 247.4 | 243.5 / 90.7 / 230.9 | |
| 4 requests, tok/s | 248.1, 240.8 | 230.3, 214.2 | 231.3 |
| 8 requests, tok/s | 389.0, 388.8 | 351.5, 328.2 | 323.1 |
| 16 requests, tok/s | 558.5, 558.0 | 503.4, 505.1 (1) | 422.5 |
| 8K prefill, tok/s | 11,811, 11,786 | 11,612, 11,494 (1) | 10,426 |
| Fidelity on the card's 2,223 rows, KL / top-1 | 0.0258 / 95.0% | 0.0153 / 95.5% | 0.0108 / 96.6% |

(1) In start 3, a host had 7 to 10 Gb/s of SparkNest traffic during these points.

- Start 2 on 2 RTX is left out. With 2.60 bpw it ran beside build jobs on the coordinator and was up to 13% slower than
  start 1 at 1 to 8 requests. With 3.25 bpw it had SparkNest traffic during most points and gave similar speeds.
- **One request at a time on 2 RTX is not faster than the official checkpoint.** Fewer drafted tokens are accepted: 5.50
  (2.60 bpw) and 6.13 (3.25 bpw) tokens per cycle on code against 6.25, and 1.73 and 1.84 on prose against 2.02.
- With drafts off, two more expert layers fit on the RTX. On another set of prompts, dSpark gave 2.5 to 3.4 times the speed
  at 1 request, 1.6 to 2.3 times at 8, and 1.1 to 1.9 times at 16.

## Expert paging

[`EXPERT_SWAP_BOUNDARY`](../options.md#online-swaps-and-drafting) is `off` by default: the card holds whole expert layers. With `static`
and `on` all experts stay on the Sparks and the card holds copies of some experts of every layer; `on` also swaps these copies between
steps, following the requests. Both need a FITQ 2.0 package, one RTX and one decode lane.

Checked on 2027-01-01 (#1580, job #44387, build `2bc8451833`) with the 2.60 bpw package on 1 RTX PRO 6000 + 3 Sparks: INT8 prefill and
decode, the dSpark drafter, 16 request slots, 128 decode rows, a pool of 2,097,152 tokens, and about 6,180 of 15,360 experts on the card.

| Check | Result |
| --- | --- |
| Drafted against plain decode on the expert map of each step, one request | 256 kept rows, all KV and Engram state equal in every bit, over 88 steps and 695 swaps; 168 of 301 drafts kept |
| The same with four requests together | 256 kept rows and all state equal, over 30 steps and 558 swaps; 168 of 267 drafts kept |
| Rows decoded again after the next swaps | other bits in 7 of 8 requests, so the check does see a changed map |
| Eight chat requests at once with `on` | 366 swaps and 1,345 verified drafts while they ran, no failed transfer |
| `static` started twice | the same bits |
| Memory | `other_bytes=0` on the card and every Spark |

The card and the Sparks add their shares in another order than with whole layers, so the numbers move a little. Decode of 1,536 rows of
the model's own text against `off` with no expert on the card:

| Start | Mean KL | Other top token |
| --- | ---: | ---: |
| `off` with 17 whole layers on the card | 0.0062 | 39 rows (2.5%) |
| `static` | 0.0064 | 46 rows (3.0%) |
| `on` | 0.0065 | 39 rows (2.5%) |

- This sample is small: an excess of other top tokens that is 1.5 times the limit would be found in only 58% of such runs.
- **Prompts:** the first two checks used prompts of 65 to 505 tokens and 64 rows each, the table of distances three texts of 7,600 to
  13,300 tokens. All of it was greedy.
- Two runs with `on` can give different texts, because their swaps come at other times.
- **Not tested with paging:** contexts longer than these, sampling, the 3.25 bpw package, starts without the drafter, and any other number
  of Sparks. Other numbers of Sparks emit `[UNQUALIFIED_WORK]`. Speed was not measured.

## FITQ 2.0 packed prompts

Short prompts that arrive together share one prefill unit, and a FITQ 2.0 reply can then differ from that of the same
prompt sent alone. The likely cause is that INT8 prefill uses other programs in wider steps
([details](../options.md#fitq-int8-prefill)); it was not traced to a program here. Measured on the first output row of 320 prompts of
about 1,100 tokens, packed in pairs against alone (2.60 bpw, 1 RTX + 3 Sparks):

| Place in the unit | KL, median / 95% / max | Log-prob of the best token, change in nats, median / 95% / max | Other first token |
| --- | --- | --- | --- |
| First | 0.0008 / 0.044 / 0.099 | 0.003 / 0.23 / 0.38 | 4 of 160 |
| Second | 0.0004 / 0.089 / 0.146 | 0.001 / 0.28 / 0.55 | 8 of 160 |

- KL is over the 1,024 most likely tokens and one bucket for the rest, so it is a lower bound.
- A prompt sent alone twice gave the same bits each time (40 of 40).
- The neighbour's text does not matter. With another neighbour of the same length, the saved state and the first row were
  identical (160 of 160).
- The official MXFP4 checkpoint gave identical first rows packed and alone (320 of 320, v9.0.0).
- The other three cards behave alike: another first token for 16 of 320 (3.25 bpw, 1 RTX), 7 of 320 (2.60 bpw, 2 RTX) and
  14 of 320 prompts (3.25 bpw, 2 RTX), with a largest KL of 0.195, 0.187 and 0.206.
- `PREFILL_PACKING=exact` prefills each prompt alone and avoids the difference.

## EXL3 fidelity

The two full EXL3 quants against the published reference of official 1214, Standard-v2 generated rows (11,463 for decode,
10,647 for prefill), no drafter, 2026-12-16. Bits per weight (bpw) are those of the routed experts. The official MXFP4
checkpoint was scored on the same rows in its 2026-12-14 cards:

| Checkpoint | Layout | KL, decode / prefill | Top-1, decode / prefill | Limits, KL / top-1 |
| --- | --- | --- | --- | --- |
| MIN, 2.9 bpw (`1214-EXL3-v3-2.9bpw`) | 1 RTX + 2 Sparks | 0.0155 / 0.0175 | 95.6% / 95.5% | 0.08 / 90% |
| MAX, 2.5 bpw (`1214-EXL3-2xRTX-PRO-6000`) | 2 RTX | 0.0210 / 0.0229 | 95.1% / 95.0% | 0.08 / 90% |
| Official 1214 | 1 RTX + 3 Sparks | 0.0080 / 0.0083 | 97.0% / 96.9% | 0.03 / 95% |
| Official 1214 | 2 RTX + 6 Sparks | 0.0078 / 0.0084 | 97.1% / 96.9% | 0.03 / 95% |

- Both quants pass. Their limits are those for less than 3 bits per weight.
- MIN ran with every expert layer on the Sparks (`RTX_EXPERT_LAYERS=0`).
- **2 RTX with the new K5 kernels:** decode KL 0.0208 and top-1 95.21% with 16-bit prefill, 0.0209 and 95.15% with INT8.
  Measured on 2026-12-17 on a test build of v9.0.0-rc2 (dev `4244b62a17`, SparkInfer `acfab445`) with the same engine
  code, same rows, no drafter.
- **1 RTX + 2 Sparks with the new K5 kernels:** only the quick test of the v9.0.0-rc2 card, 2,223 generated rows: KL
  0.030, top-1 94.4%. The same test gives 0.040 and 93.9% on 2 RTX, so it can't be compared with the numbers above. The
  last run on these rows, also on 2026-12-17, used a build from before V4.1's own dense kernels: decode KL 0.0155 with
  16-bit prefill and 0.0152 with INT8.
- Not measured: more than one request at a time.
- Without Sparks, the routed experts prefill in INT8, with Sparks at 16 bits (#898).
  [`EXL3_PREFILL=int8`](../options.md#fitq-int8-prefill) runs INT8 on 2, 3 or 6 Sparks too, where it is not always
  faster. It is refused with 4, 5, 7 or 8 Sparks. `EXL3_PREFILL=exact` keeps 16 bits everywhere. The dense core and the
  drafter always run at 16 bits.

INT8 prefill against 16 bits, compared window by window on one build, same rows, no drafter, one start per arm,
2026-12-17. Positive means INT8 is worse. The limit is 0.005 for KL and its upper 95% bound, and 0.5 points for top-1:

| Checkpoint | Layout | KL, decode / prefill | Upper 95% bound | Top-1 loss, decode / prefill |
| --- | --- | --- | --- | --- |
| MIN | 1 RTX + 2 Sparks, every expert on the Sparks | -0.0003 / -0.0002 | 0.0000 / 0.0004 | -0.12 / +0.22 points |
| MAX | 2 RTX | -0.0002 / +0.0002 | 0.0001 / 0.0007 | -0.02 / -0.01 points |

On 2 RTX, INT8 prefill is about 4% faster (same build, drafter on, a fixed pool of 1.5 million tokens, one start per mode,
2026-12-17). Both modes need the same memory. Other CPU jobs ran on the machine in both starts, and the cards drew about
400 W:

| Prompts, one at a time | 16 bits, tokens/s | INT8, tokens/s |
| --- | ---: | ---: |
| 20 of 7,771 to 9,854 tokens | 7,867 | 8,169 |
| 5 of about 33,500 tokens | 7,553 | 7,846 |

Not checked with INT8: 3 and 6 Sparks, expert layers on the RTX of a layout with Sparks, and the drafter.

## EXL3 memory

Both full EXL3 quants, measured on v9.0.0-rc2 on 2026-12-17, one start each, with vision and the dSpark drafter on.
"In use" is the whole device after the first request, KV pool included:

| Config | Settings | Device | Capacity | In use | Free | KV pool |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MIN (2.9 bpw) | starting config: `GPU_MEMORY_CAP=31.8GiB`, 8 requests, 64 decode rows | RTX | 31.80 GiB | 31.05 GiB | 0.75 GiB | 12,115,968 tokens, 10.09 GiB |
| | | Spark 0 | 121.63 GiB | 99.84 GiB | 21.79 GiB | |
| | | Spark 1 (vision) | 121.63 GiB | 101.42 GiB | 20.21 GiB | |
| MAX (2.5 bpw) | starting config: 16 requests, 64 decode rows | RTX 0 | 94.97 GiB | 94.67 GiB | 0.30 GiB | 3,248,128 tokens, 1.66 GiB |
| | | RTX 1 | 94.97 GiB | 92.53 GiB | 2.43 GiB | same tokens, 1.11 GiB |

- **MIN** ran on an RTX PRO 6000 held to 31.8 GiB, not on a 32 GB card.
- **MAX** with `CONCURRENCY=32` has a pool of 2,252,800 tokens. Plan and measurement are the same for 16 and for 32.
- **Benchmark cards show a larger pool:** 12,140,544 tokens for min and 3,276,800 for max. They also count the pages
  that the server sets aside for the private ends of open sequences.
- **Spark figures** count the whole machine, with its system and other processes. Reclaimable page cache counts as free.
- **The decode graph reserve** is still the one measured on the FP8 checkpoint: 1,286 MiB on min, 684 and 696 MiB on
  max. With one request at a time, EXL3 graphs peaked at 936 MiB on min, and at 864 and 878 MiB on max (2026-12-16,
  32K context, larger reserve). On max, the shapes that don't fit run without a graph; decode speed was about the same.
  Graph memory with parallel requests is not measured.
- **The EXL3 kernels of the dense matrices** are tuned for the 188 SMs of the RTX PRO 6000. A 5090 with its 170 SMs
  runs the same programs by the same rule; nobody has tuned them for it.
- **max sets `PREFILL_BATCH_TOKENS=2048`** to leave more room for the KV pool. With 2,752 rows the plan has 1,839,104
  tokens instead of 3,248,128. min keeps the planner's default.
- **min with `SPECULATOR=off`** has room to spare, so the planner moves two expert layers onto the RTX
  (pool 3,768,832 tokens). `RTX_EXPERT_LAYERS=0` keeps every layer on the Sparks (pool 19,593,216). Both pools are
  plans of 2026-12-16, before rc2.
  With the drafter on, all layers are on the Sparks anyway.

## Known limits

- Opt-in `L2_PREFETCH=auto`: Hugh Madden measured +2.4% C1 on a 5090; no clear gain on the RTX PRO 6000. The default remains off.
- Opt-in `ENGRAM_WARM=on` (`serve-native --engram-warm`) reads both Engram tables (about 203 GB for the official checkpoint) once into the page cache on a background thread after readiness, for hosts with RAM for the tables whose checkpoint store has slow random reads. It costs host page cache equal to the table bytes (reclaimable; skipped when available memory is below the tables plus 16 GiB) and background read bandwidth after readiness. The default remains off.
- `MAPPED_SCALE_PRELOAD_GIB=auto|0|N` (`--mapped-scale-preload-gib`, default `auto`): `auto` applies an `8 GiB` scale-only cap when Engram stays local and the host has at least `64 GB` of RAM installed (`MemTotal ≥ 60 GiB`, accounting for firmware/kernel reservations; `0` below `60 GiB` `MemTotal`), preloading ONLY separate split per-row Engram scale tensors (`scale_bytes ≤ 8 GiB`, e.g. `~5.72 GiB` official FP8+UE8M0, `~1.43 GiB` FITQ 2.0 `int8row`/`fq6`) into anonymous host RAM (`ResidentBytes`) when they fit both within available host memory (10% headroom) and within remaining host RAM after fixed host owners and the resolved local host prefix-cache quota (so `auto` never refuses a previously-fitting start and never pushes `HOST_CACHE_PLACEMENT=auto` to Sparks); it never preloads full row tables, stays `0` on interleaved `StridedPLE` tables, and is suppressed to `0` when `ENGRAM_PLACEMENT=auto` offloads Engram to Sparks (and if a Spark declines during startup, the live fallback stays mapped-only with `preloaded_bytes = 0` for admission safety rather than allocating uncharged host RAM post-admission). Explicit `0` disables preload. An explicit numeric cap `N` preloads scales when they fit `N`, and every Engram table, rows and scales (about 189 GiB for the official checkpoint), when all of them fit `N` and available host memory. Preloaded tensors load into host memory before readiness (8 readers, releasing the page cache behind them) and are charged to the host ledger.

<!-- release-v2-limits -->
- **V4.1 NVFP4 (`nvidia/DeepSeek-V4.1-Flash-NVFP4`): current calibrated W4A4.** Per-expert FC1 calibration replaced the old layer-maximum scale in `268e2ebd`; native W4A4 runs at every row count. [The fidelity policy (#230)](https://github.com/tpurtell/cuteafd/pull/230) treats absolute BF16-root KL/top-1 as informational for this calibrated checkpoint, not a pass/fail bar. The 2026-10-15 cards at `bac064ac` report KL 0.06235 / top-1 93.79% (one RTX + four Sparks) and KL 0.06551 / top-1 93.60% (two RTX + four Sparks); both pass exact cache and lossless speculation. See the [minimum report](../../benchmarks/deepseek_v41/2026-10-15-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min/report.svg) and [maximum report](../../benchmarks/deepseek_v41/2026-10-15-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max/report.svg). This is not a claim of BF16 parity or batch invariance.
- **Historical v2 NVFP4 FAIL:** confident top-1 was 96.7% / 97.1% / 96.5% (one RTX / two RTX / simulated 5090) against the then-required 98%; KL was 0.054-0.057. Those images used layer-maximum FC1 scales, unlike today's per-expert calibration. Their original FAIL cards and v2 recommendation remain historical findings, not a current arithmetic description or a new measurement.
- **Fidelity gate:** historical v2 cards applied the shared floor (KL ≤ 0.06, top-1 ≥ 90%, the reference's own floor) and default tripwires (confident top-1 ≥ 98%, top-3 ≥ 99%). Current calibrated NVFP4 cards report these absolute reference metrics as informational under #230; exact cache and lossless speculation still gate. Other V4.1 formats retain their fidelity gates. PLAN's calibrated V4.1 expectation (top-1 ≥ 94%, KL ≤ 0.04) is a quality target, not a replacement gate.
- **Historical v2 32 GB coordinator admission:** an earlier build's `v41-flash-sim5090` startup failure (a reconnecting expert session requested 419,495,936 B of Spark rings against a 302,120,960 B budget) is fixed: replaced endpoints release their rings before admission, and V4.1 ring admission is exact per Spark (1,024,851,968 B PRO MXFP4, 1,349,910,528 B PRO NVFP4, 302,120,960 B / 337,575,936 B at 31.8 GiB with 1,024 prefill rows). The v2 simulated-5090 card passes.
- Cold-prefill non-bit-reproducibility and prefill/decode stalls remain open; prefix snapshot restore exactness does not establish batch-invariant cold prefill.
- A historical small-card host-heap abort was not reproduced or root-caused. The hunt is closed for v2 unless it recurs; MALLOC_CHECK_=3 serving soaks remain required and no memory-safety qualification is claimed. The fixed graph bank addresses graph residency, not the heap cause.
- **TP3 fit-minimum support:** current MXFP4 and NVFP4 runtimes accept TP3; the former native-only TP3 launcher restriction is gone. `PLAN.md` records matched MXFP4 measurements and independent NVFP4 correctness qualification against release TP4. TP3 is not a speed default; TP4 remains default. The historical v2 NVFP4 reference cards use four Sparks and retain their original fidelity findings.

- The FP8 vocabulary head regressed short "hello" replies in its earlier
  comparison. The release C1 recheck covers the two-RTX code workload;
  it does not close the separate short-reply limitation.
- Prompt and turn-end prefix restores are byte-exact against their own
  snapshots. Cold prefill can differ because Spark FP32 atomic expert
  reductions are arrival-ordered at 256+ rows; batch-invariant prefill and
  verify remain deferred.
- Large index-selection and attention-query graph entries can be evicted
  between encoder and replay shapes, so warmed requests can recapture graphs.
- Remote expert layers run on the shared Spark exchange (#717): the router's
  routes and input rows stage from the device, the link's worker builds and
  posts the request, and the reduce waits on the device for the reply.
- NVFP4 uses W4A4 for prefill, decode and speculative verification, with
  per-expert checkpoint `input_scale` calibration for FC1 and FC2. The old
  FC1 layer-maximum substitution is gone; BF16 wire rows preserve the
  expert-specific activation quantization. Smaller wire rows and small-row
  kernel occupancy remain optimization work, not missing calibration support.
- One-RTX startup still waits on slow Spark layer reads after the
  coordinator-first placement handoff; further load-speed work is open.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| dev | 2026-11-08 | Default exact packed target/coarse dSpark vocabulary head; push delivery and TP2 load admission. Same-seal `3515fd45ee` warmed matched code decode, 192 tokens, one launch/arm: min C1/C16 `all` 120.02/464.44 to packed 120.06/462.27 tok/s; max 202.06/916.36 to 202.20/883.98. KL min 0.014390 to 0.014034 (BF16 0.014034), max 0.014316 to 0.013902; no KV pool loss or timed throttling. Max C16 acceptance improves 79.53% to 80.93%, mean accepted draft length 2.825 to 2.830; its 3.53% speed loss is per-step cost, attribution tracked in #1573. | [Qualification and measurements #1571](https://github.com/tpurtell/cuteafd/pull/1571); no release-table refresh. |
| v2 | 2026-10-09 | Spark-rank-0 vision with independent image admission; historical 2M PRO/1M small-card KV defaults (now a uniform 2M target with leftover-memory pool growth); measured startup/graph admission, host embedding and bounded small-card graphs; unified SM120 launch sizing; Spark ring release before endpoint replacement and exact V4.1 ring admission (32 GB coordinator starts); NVFP4 scored against the official reference: FAIL, not recommended. | <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-1rtx-3spark-v41-flash-rc3-sim5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-1rtx-3spark-v41-flash-rc3-sim5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-1rtx-3spark-v41-flash-min-rc3/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-1rtx-3spark-v41-flash-min-rc3/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-2rtx-4spark-v41-flash-max-rc3/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-2rtx-4spark-v41-flash-max-rc3/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-rc3-sim5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-rc3-sim5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min-rc3/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min-rc3/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max-rc3/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-09-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max-rc3/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (2× RTX)"></a> |
| v10 | 2026-12-31 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-1rtx-3spark-v41-flash-1214-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-1rtx-3spark-v41-flash-1214-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-2rtx-6spark-v41-flash-1214-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-2rtx-6spark-v41-flash-1214-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-exl3-2xrtx-pro-6000-2rtx-v41-flash-1214-exl3-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-exl3-2xrtx-pro-6000-2rtx-v41-flash-1214-exl3-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 (exl3-k2p5) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-2-60bpw-1rtx-3spark-v41-flash-1214-fitq2-2-60bpw-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-2-60bpw-1rtx-3spark-v41-flash-1214-fitq2-2-60bpw-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw (FITQ fq0p75+FITQ fq1+FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-2-60bpw-2rtx-6spark-v41-flash-1214-fitq2-2-60bpw-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-2-60bpw-2rtx-6spark-v41-flash-1214-fitq2-2-60bpw-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw (FITQ fq0p75+FITQ fq1+FITQ fq1p25+FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-3-25bpw-1rtx-3spark-v41-flash-1214-fitq2-3-25bpw-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-3-25bpw-1rtx-3spark-v41-flash-1214-fitq2-3-25bpw-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw (FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-3-25bpw-2rtx-6spark-v41-flash-1214-fitq2-3-25bpw-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-31-smoke-deepseek-v4-1-flash-1214-fitq2-3-25bpw-2rtx-6spark-v41-flash-1214-fitq2-3-25bpw-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw (FITQ fq1p5+FITQ fq1p75+FITQ fq2+FITQ fq2p5+FITQ fq3+FITQ fq3p5+FITQ fq4) (2× RTX)"></a> |
| v9 | 2026-12-17 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-1rtx-3spark-v41-flash-1214-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-1rtx-3spark-v41-flash-1214-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-2rtx-6spark-v41-flash-1214-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-2rtx-6spark-v41-flash-1214-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-exl3-v3-2-9bpw-1rtx-2spark-v41-flash-1214-exl3-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-exl3-v3-2-9bpw-1rtx-2spark-v41-flash-1214-exl3-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw (exl3-k2p5+exl3-k3) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-exl3-2xrtx-pro-6000-2rtx-v41-flash-1214-exl3-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-17-smoke-deepseek-v4-1-flash-1214-exl3-2xrtx-pro-6000-2rtx-v41-flash-1214-exl3-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 (exl3-k2p5) (2× RTX)"></a> |
| v8 | 2026-12-05 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-12-05-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-05-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-12-04-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-12-04-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-11-28-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-28-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-28-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-28-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v6 | 2026-11-19 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-19-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v5 | 2026-11-10 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-11-10-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v4.1 | 2026-10-31 | Engram look-ahead into a bounded row cache with copy-first reads (#916), shared table look-ahead, one-L3 reader pin (#917): 8K prefill 10.3k → 11.2k (max), 7.0k → 8.2k (min). | <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v4 | 2026-10-30 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-2rtx-6spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-1rtx-3spark-v41-flash-strided-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-31-smoke-deepseek-v4-1-flash-1017-stridedple-2rtx-6spark-v41-flash-strided-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017-StridedPLE (mxfp4-g32) (2× RTX)"></a> |
| v3 | 2026-10-18 | Published benchmarks | <a href="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-rtx5090-v41-flash-5090/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-rtx5090-v41-flash-5090/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (5090)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-1rtx-3spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (1× RTX)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-2rtx-4spark-v41-flash-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-18-smoke-deepseek-v4-1-flash-1017-2rtx-4spark-v41-flash-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-1017 (mxfp4-g32) (2× RTX)"></a> |
| v1 | 2026-10-04 | Coordinator-first loading and smaller one-RTX workspaces; opt-in device exchange and default shared single-copy FP8 head; exact turn-end restore check; matched dual-RTX C1 requalification. | <a href="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-1rtx-4spark-v41-flash-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-1rtx-4spark-v41-flash-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (min)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-05-smoke-deepseek-v4-1-flash-2rtx-4spark-rc2/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-05-smoke-deepseek-v4-1-flash-2rtx-4spark-rc2/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (max)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-nvfp4-1rtx-4spark-v41-flash-nvfp4-min/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (min)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-04-smoke-deepseek-v4-1-flash-nvfp4-2rtx-4spark-v41-flash-nvfp4-max/card.svg" width="360" alt="DeepSeek-V4.1-Flash-NVFP4 (nvfp4-g16) (max)"></a> |
| v0 | 2026-10-02 | First release | <a href="../../benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-1rtx-4spark/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-1rtx-4spark/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (min)"></a> <a href="../../benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-2rtx-4spark/report.svg"><img src="../../benchmarks/deepseek_v41/2026-10-02-smoke-deepseek-v4-1-flash-2rtx-4spark/card.svg" width="360" alt="DeepSeek-V4.1-Flash (mxfp4-g32) (max)"></a> |

## Additional benchmarks

| Engine version | Date | Profile | Hardware | Report |
| --- | --- | --- | --- | --- |

_No additional benchmark reports yet._
