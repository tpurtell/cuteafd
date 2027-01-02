# Options

Every user-facing launch key and CLI option, grouped by area, with defaults and
the values each launch path accepts. The family columns in the last section are
tested against the launcher (`scripts/tests/test_options_doc.py`).

Release builds (`./build.sh`) and publication share the shipping matrix reported
by `scripts/build/release-scope.py default-matrix`. `CUTEAFD_RELEASE_MATRIX`
overrides that default; `--scope` selects families or cards for development builds,
while publication requires `all` and complete image inventories.

Spark WIP builds keep kache L1 on local NVMe. On the six RoCE Sparks,
`CUTEAFD_KACHE_REMOTE` defaults to `/mnt/sparknest/build-cache/kache`.
LAN seeds use L1 alone unless explicitly set to that path. Set the variable
to an empty string to disable L2. L2 requires a writable SparkNest directory
and the immutable ARM64 binary at `<cache root>/tools/aarch64/<SHA256>/kache`
with the digest pinned in `scripts/build/build-cache-plan.py`. A custom
`CUTEAFD_KACHE_SPARK` executable must match the same digest for L2.
Without both prerequisites builds use L1 alone. Recreate WIP containers
when changing L2 settings. To stage the verified ARM64
artifact locally on each Spark, run
`scripts/build/install-host-kache.sh --spark-immutable /path/to/kache`.
It checks the pinned digest and never replaces an existing binary. The
default stock host install remains separate.

Ling-3.3-flash (`ling33`) is qualified for serving in v10 (`RuntimeStatus::Serving`, `#1403`; `v9.0.0` release images predate this family, so use a v10/development build until v10.0.0 is published). Start with the
[pinned FITQ 2.0 examples](#ling-33-flash-serving).
Leaving `SPECULATOR` unset or choosing `auto` drafts with dSpark, on every layout and with the FITQ 2.0
packages as with the original checkpoint: `inclusionAI/Ling-3.3-flash-dspark` at
`75169994ab632375fed7c84011b090390ab04abc`. `SPECULATOR=off` serves without it, and `DRAFT_KV_CACHE` sets the format
of its rings. The launcher accepts `SPECULATOR_MODEL_ID` and
`SPECULATOR_MODEL_REVISION` for explicit drafter selection. Ling-3.3 has no native MTP.
Use `ATTENTION_PLACEMENT=auto` for KDA head splitting and alternating whole MLA
layers on two RTX cards. Leave `SPARK_COUNT` and `SPARK_HOSTS` unset to let the
planner try smaller Spark counts when the full inventory cannot serve the model.
`MLA_KV_CACHE` accepts `fp8` (default), `bf16`, `i8`,
`i8:i8`, `i4`, `i4:i8`, and the opt-in BMS pages `i4m` and `i4m:i8`, whose quality and speed have not been
measured. The launcher accepts `PREFILL_ROWS`, `PREFILL_SPAN_ROWS`,
`PREFILL_WAVES` (1–3) and `PREFILL_PACKING` (`exact` or `unrestricted`).
Decode graphs are off by default, and with `DECODE_GRAPHS=on` they are made per row bucket: `DECODE_GRAPH_BUCKETS=off`
is refused. `PREFIX_PARTIAL=off` is required.
FITQ 2.0 uses the planner's `EXL3_PREFILL=auto` and `EXL3_DECODE=auto` policies
for INT8. `VISION=auto` requests Spark-first placement. Audio is unavailable.
With the Ling-3.3 kernel sources, developers can opt into the SM120 coordinator
export with `CUTEAFD_WIP_LING33_AOT=ON` or `CUTEAFD_RELEASE_LING33_AOT=ON`.
The export covers TP1 and TP2 KDA, whole MLA layers and dSpark. It requires
`ling33` or `all` in `CUTEAFD_LIVE_ROW_FAMILIES` (`CUTEAFD_WIP_LIVE_ROW_FAMILIES`
for WIP). The default includes `ling33`. Omitting `ling33` from an explicit
`CUTEAFD_WIP_FITQ_A8_DECODE` list skips its dense INT8 decode programs. Release
checks require those programs.
FITQ 2.0 expert packages use the same slot class for `ling33_unclamped` and
`ling33_clamp10`. Four Sparks use two expert groups with two ranks each.
The pinned 2 bpw examples select slot class M and the 4 bpw examples select X.
The model page is [Ling-3.3-flash](models/ling33.md).

Ling-3.3, Ergo and NemoChonk require exact prefix restores (`PREFIX_PARTIAL=off`)
and accept `PREFILL_WAVES` from 1 to 3.

`CUTEAFD_EXPORT_MEMORY` (unset by default; no behavior change when unset outside managed durable jobs) is an
opt-in coordinator-only hard memory cap for `./build.sh`'s CPU-only AOT export
container (`--memory` and `--memory-swap` set to canonical integer bytes, no
additional swap; Spark legs are unchanged). It accepts a positive Docker byte
size (for example `16g`, `16G`, `16384m`, or `10.5g`), refuses malformed,
overflowing, or sub-`10.5g` values before `--dry-run` or staging, and derives a
conservative heuristic per-phase job budget bounded by visible CPU affinity/quota
and host/cgroup memory ceiling: dual x86 host-ISA Cargo builds run serially under
`CARGO_BUILD_JOBS` (`1 + floor((budget - 0.4 GiB - 9.9 GiB) / 2 GiB)`, min `1`,
based on an observed `cuteafd-daemon` peak rather than a universal proof), while
the native CMake/Ninja and nested Python AOT export phase bounds both
`CMAKE_BUILD_PARALLEL_LEVEL` and `CUTEAFD_EXPORT_JOBS` via
`isqrt(floor((budget - 0.4 GiB) / 3072 MiB))` (honoring any tighter explicit
`CUTEAFD_RELEASE_NATIVE_BUILD_JOBS` or `CUTEAFD_EXPORT_JOBS`, sharing one
per-build `CUTEAFD_EXPORT_SLOT_DIR`, and retaining host-wide `/export-slots`
admission). It is a hard container ceiling and heuristic throttle, not a host RAM
reservation or OOM guarantee for unrelated host workloads; cooperating release
builds already serialize via the `peerswarm` `build` lock.

`CUTEAFD_SPARK_EXPORT_MEMORY` (`auto` by default) controls the Spark AOT export
container's hard memory limit (`--memory` and `--memory-swap`, no extra swap)
inside `./build.sh`'s canonical `release-build,export-mem,build,sparks:1` lease
(see `scripts/build/spark-export-memory.py`). `auto` sets
`MemAvailable - 8 GiB` from live `/proc/meminfo` on the granted exclusive Spark;
an explicit Docker byte size (minimum `6m`, for example `64g`) is clamped to
`MemAvailable`; `off` omits the Docker memory flags. In all modes `./build.sh`
fails closed if `MemAvailable < 32 GiB` on the granted exclusive Spark and logs
the host memory state. `./build.sh` acquires `release-build,export-mem,build,sparks:1` without
`--exclusive` or legacy fallback (passing `--prefer kakapo,cassowary` by
default on `sparks:1`; `--spark-hosts HOST,...` and `--seed HOST` /
`CUTEAFD_RELEASE_SEED_HOST` apply hard `--pool-allow sparks=...` candidate
filtering intersected fail-closed, filtering default `--prefer` to the
allowlist and omitting it when pinned to a single seed host; refusing
immediately if started inside an enclosing lease, on a borrowed worker ticket,
or on a nested pass-through ticket with empty `slots` — start `./build.sh`
without `--locks`), isolates the lease holder in its own session (`setsid`) so
foreground `Ctrl-C` does not drop the Spark lease before remote cancellation
and cleanup complete, drops `export-mem`, the granted seed Spark, and `build`
as each phase completes via parent-serialized `peerswarm resource drop`
(gracefully keeping locks held on Option Z `#876` handoff-credit refusal, with
bounded pre-Phase-5 retry governed by `CUTEAFD_RELEASE_DROP_RETRY_SECONDS`,
default `120` s, `0` disables retry), stages the Spark image archive to
`release-stage/<tag>-<pid>.tar.zst` (deleted after the final target verifies
and on non-`75` `EXIT` before promotion starts, when zero complete tags have
moved; preserved on Phase 5 exit-`75` lock-wait timeout along with pending
image tags and continuation instructions), enables Spark `kache` L2,
distributes and promotes one Spark at a time under full exclusive
member+companion locks waiting up to
`CUTEAFD_RELEASE_DIST_LOCK_TIMEOUT_SECONDS` (default `14400` s = 4 hours) per
busy host, preserves pending images once Phase 5 tag promotion starts so a
single host failure cannot delete finished release images after earlier Sparks
have promoted, promotes all Spark hosts first before moving the coordinator
(`raptor`) tag last, and removes the temporary coordinator pending tag once the
final `docker tag` succeeds.

Under a newly generated PeerSwarm durable job, the coordinator export and
canonical ephemeral dev/suite containers carry exact job-generation labels and
use the job host's local Docker socket. `CUTEAFD_EXPORT_MEMORY` (coordinator
export) and `CUTEAFD_DEV_MEMORY` (dev/suite) retain explicitly requested tighter
caps; otherwise the managed container cap is the measured launch-time
`MemAvailable`, with no extra swap. A malformed cap or an explicit cap larger
than measured headroom refuses managed launch. This is one container's hard
limit, not a host reservation or aggregate OOM guarantee. Existing jobs without
a generation do not enroll in generation labels or measured `MemAvailable`
admission; nested SSH export legs and persistent WIP/serving are unchanged.
Best-effort bounded owned-container cleanup does not assert lease release.

Outside a managed durable job (`PEERSWARM_JOB_GEN` unset),
`scripts/build/cuteafd-dev.sh` and `scripts/dev/sparkinfer-suite` apply a
default `min(24g, floor(MemTotal / 2))` (clamped to at least `6m`, falling back
to `24g` if `/proc/meminfo` is unreadable; exact `24g` on hosts with at least
48 GiB RAM) hard memory and no-extra-swap cap
(`CUTEAFD_CONTAINER_MEMORY_DEFAULT` in `scripts/lib/peerswarm-ephemeral.sh`);
setting `CUTEAFD_DEV_MEMORY` to a positive Docker size at least `6m` (for
example `16g` or `48g`) overrides that default without changing
`sparkinfer-suite` resume provenance, while zero or malformed values refuse
launch. `scripts/dev/cpu-gate`'s MCQ container always applies that same default
cap.

Placement-input compilation (not metadata-only reattestation) requires a
CPU dev wrapper with `CUTEAFD_PLACEMENT_EXPORT=1`, under a durable generated
job holding the `build,export-mem` lease and qualified owned-container cleanup.
`CUTEAFD_PLACEMENT_POLICY_WORKERS` defaults to 1; set 2 only for an explicitly
approved two-worker publication. At grant the launcher reserves 32 GiB host
headroom plus 4 GiB container overhead and budgets 32 GiB per heavy compiler
worker (measured 26–31 GB RSS); it refuses zero workers. It applies the
resulting hard Docker memory/no-extra-swap cap (`36 GiB` at W1, `68 GiB` at W2),
honoring any tighter explicit cap. Inside the container the publisher verifies
the finite memory limit and cgroup headroom, and clamps `--workers` and heavy
package jobs (`exl3/*`, `fp8/*`, `v41-*`) to the resulting 1–2 worker budget.
The lightweight sharded `programs` phase (primary SM188 and secondary SM170
batches, `<= 160` catalog groups per subprocess; measured `~1.8 GiB` RSS/worker
live) budgets `6 GiB/worker` and admits up to 8 workers (`5` under `36 GiB`, `8`
under `68 GiB`, bounded by container headroom and usable CPUs) via
`--program-workers` or `CUTEAFD_PLACEMENT_PROGRAM_WORKERS` (clamped strictly by
container admission; explicit `--workers 1` without `--program-workers` keeps
single-worker serialization). Whenever the sharded `programs` and heavy worker
counts differ, the sharded `programs` phase completes and drains before heavy
package jobs start so expanded shard workers never overlap with heavy jobs
inside the unchanged container cap. Size the enclosing `peerswarm job run
--max-run` for a full cold export (for example `14400` s with
`CUTEAFD_PLACEMENT_POLICY_WORKERS=2`, `18000` s with `1`); queued `./wip.sh`
slots wait `CUTEAFD_WIP_EXPORT_WAIT_S` (default `14400` s = 4 h) on
`export-mem`. No RAM reservation for unrelated workloads or guarantee of
unchanged timing is implied.

The staging launcher detects `muse_glimmer` from the checkpoint and runs
`serve-muse-glimmer`. Set `MODEL_ID=meta-models/Muse-Glimmer-1.5-30B`,
`SPARK_COUNT=0` and `RTX_GPUS=1` or `2`. Automatic selection uses one RTX.
Two GPUs split attention heads (`ATTENTION_PLACEMENT=auto` or `heads`).
The single-RTX decode graph defaults to bucketed mode (`DECODE_GRAPH_BUCKETS=auto`
resolves to `on` on 1× RTX, 7-rung ladder `[1, 4, 8, 16, 32, 48, 64]`, and to
`off` on 2× RTX TP2 until live TP2 qualification passes in `#1086`; explicit
`DECODE_GRAPH_BUCKETS=on` remains accepted on TP2): measured SM120 working-set
reserves are **114 MiB** on BF16 (`W1=14 MiB`, soft 110 MiB, `other_bytes=0`)
and **158 MiB** on FITQ2-K6 (`W1=46 MiB`, soft 142 MiB, `other_bytes=0`) at
`DECODE_ROWS=64`, scaling to **128 MiB** / **204 MiB** at `DECODE_ROWS=128`.
Fixed-width mode (`DECODE_GRAPH_BUCKETS=off`) uses 4 MiB on BF16 (measured) and
16 MiB on FITQ2-K6 (provisional). On TP2 with BF16 and
`DECODE_ROWS=64`, explicit bucketing charges **192 MiB** per rank (88 MiB
resident, 184 MiB soft cap, 8 MiB capture headroom). The override minimum
remains 104 MiB per rank because both ranks reached 88 MiB before prewarm
finished. Use `GPU_GRAPH_RESERVE` alone to override this working-set policy.
For wider TP2 BF16 buckets, the scaled D64 working set sets a floor on the
provisional default. At `DECODE_ROWS=128` the default is **280 MiB** per rank
and explicit overrides still require at least 134 MiB per rank.
TP2 fixed-width and seven-bucket FITQ2 estimates remain provisional at
16 MiB and 158 MiB per rank respectively. The
vocabulary head (`lm_head` + softcap) always executes outside capture at exact
`live_rows`.
`GPU_GRAPH_RESERVE` overrides the total on each selected device and is checked
at plan time against the measured rung minimums (`14 MiB` BF16 / `46 MiB`
FITQ2-K6 multi-rung and `2 MiB` / `8 MiB` single-graph at `DECODE_ROWS=64`):
under `DECODE_GRAPH_BUCKETS=auto`, an explicit reserve below the multi-rung
minimum cleanly falls back to single-graph mode with a plan note if it still
fits single-graph mode (or fails closed naming the required MiB if smaller);
under explicit `DECODE_GRAPH_BUCKETS=on`, a reserve below the multi-rung
minimum fails closed at plan time naming the required MiB.
Without an explicit Spark, `VISION=auto` and `VISION=rtx` place the bundled
tower on RTX. With TP2, the planner tries both cards and chooses the larger
feasible KV pool. For equal pools it prefers the placement with more free
space on the tighter card. Pin the tower to `VISION=rtx:0` or, with TP2,
`VISION=rtx:1`. Use `VISION=off` for text only.

To place the tower on a single Spark, set `SPARK_COUNT=1` or name one host
in `SPARK_HOSTS`, with `EXPERT_BACKEND=auto` and `VISION=auto`, `spark` or
`spark:0`. Site inventory alone keeps vision local. The text model and
drafter stay on RTX. Use matching coordinator and Spark builds with Glimmer
Spark vision support. The encoder listens on `EXPERT_PORT + 1` and needs
per-process NVML memory counters for admission. For BF16, the checkpoint
index is enough to list the tower shards for staging. For FITQ2-K6, the
manifest reader needs the checkpoint shards and the Spark needs access
to the tower shards.

Both RTX and Spark towers accept `video_url` parts with MP4 or WebM clips via
`data:video/…` or the image URL fetch policy. FFmpeg samples up to 600 frames
at a target of 2 fps. Each temporal pair contributes up to 256 vision tokens.
Resized frame pairs share the 64 MiB decoded request limit with images.
`CONSOLE_TEXT=on` (default) lets unlocked console viewers see generated text.
Set `CONSOLE_TEXT=off` to hide it.
Audio resolves to off. Speculative drafting defaults to native `W4A16_NVFP4`
DFlash-2 (`SPECULATOR=dflash2`, default
`SPECULATOR_MODEL_ID=meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`,
`DRAFT_KV_CACHE=fp8|bf16|i8`, `TP2_DFLASH=off|on` on 2× RTX (`off` default
until live 2× RTX qualification `#1086`), plus BF16 assistant compatibility;
`SPECULATOR=off` disables it; see [Muse-Glimmer](models/muse_glimmer.md)). Prefix snapshots and host
offload use `PREFIX_CACHE_ENTRIES` and `HOST_CACHE_BYTES` (both `auto`).
Glimmer runs one prefill wave of up to 4,096 rows. Sliding attention appends
at most `DECODE_ROWS` rows at a time. `PREFILL_PACKING=unrestricted` (default)
combines short prompts in a unit. Use `PREFILL_PACKING=exact` to prefill each
prompt separately. On FITQ2-K6 checkpoints, `EXL3_PREFILL` defaults to `auto`,
which runs fused H128+INT8 dense prefill (`trellis_glimmer_*_fitq_q4k6_a8`),
charging the A8 scratch while shrinking the split-K partial (and refusing
packages lacking the Glimmer A8 prefill exports), and `EXL3_DECODE` defaults to
`auto`, which runs dense-core INT8 decode (`trellis_glimmer_*_fitq_q4k6_a8_decode[_live]`,
exported by default on SM120 builds, `#1221`) when INT8 decode programs are
installed, cleanly falls back to 16-bit (`exact`) with an explicit log line
when none are installed, and refuses partial builds naming the missing
program(s). Set `EXL3_PREFILL=exact` (or `core:exact`) to opt back into exact
A16 prefill across the full 4,096-row unit, and `EXL3_DECODE=exact` to force
16-bit decode. BF16 checkpoints stay exact under `auto` and `exact` and refuse
`int8` / `core:int8`.
For qualification, `muse-glimmer-golden` checks headers on CPU (`--check-headers`)
and compares `N=1` vs `N` logits and committed KV bytes (`--batch-widths`,
`--route`, `--prefill-rows`, `--check-decode-graphs`, `--check-multi-seq`,
`--check-prefill-rounding`, `--prefix-check-at`; `--exl3-prefill` and
`--exl3-decode` both default to `exact` for bytewise exact-vs-exact runs).
Stage B + DFlash-2 (`#1085` + `#1098`) live 1× RTX qualification passed
goldens (`EXL3_PREFILL=exact`), 4/4 M5 F32 fidelity, `PROFILE=census`
(`other_bytes=0`), `spec_lossless_set` 10/10 at C1/C4 (`PREFILL_PACKING=exact`),
exact `SWA 2048` window-edge checks, `#1111` INT8 decode goldens, and `>2,112`
SWA wrap runs across BF16 and FITQ2-K6; Gate C vision parity (`#1078`), `#1113`
high-concurrency drafting policy, and 2× RTX TP2 (`#1086`) remain pending (see
[Muse-Glimmer](models/muse_glimmer.md)). The Muse column in the release tables
refers to Muse Spark.

LFM3 AOT is included in complete release builds (`CUTEAFD_RELEASE_LFM3_AOT=ON`);
scoped builds derive it only when they select LFM3, and WIP builds keep
`CUTEAFD_WIP_LFM3_AOT` off unless selected ([LFM3](models/lfm3.md)).
Its `serve-lfm3` (`lfm3-serve`) command listens on `0.0.0.0:8000` by default and accepts a
local `--snapshot`, `--device`, optional `--split-device`, `--attention-placement auto|heads`,
`--prefill-rows`, `--prefill-waves` (`1`), `--decode-rows`, `--decode-graphs` (default `true`),
and `--model-id` (defaults to the snapshot's HF config identity). Its descriptor declares one
prefill wave of at most 4096 rows, so a deeper `PREFILL_WAVES` pin fails in the shared prefill
shape with a typed executor-capacity error. `PREFILL_PACKING=unrestricted|exact` defaults to
`unrestricted`. LFM3 attests no coordinator packed-route cap, so `exact` packs nothing: each
request prefills alone, the path it takes at C1, as strict `C1 == C4` checks need.
`ATTENTION_PRECISION` accepts only `bf16`: LFM3's native full and sliding attention
programs have no FP8 tier, so `fp8` refuses at the launcher and the daemon. Full attention uses
`--gqa-kv-cache bf16|fp8|i8|i8:i4|i4` and the 256-token window independently uses
`--swa-kv-cache bf16|fp8|i8`. Both default to `fp8`. `SPECULATOR` unset or `auto` drafts with
LiquidAI's DFlash2 drafter on one RTX and serves without one on two RTX and over BMS KV pages
(`i4m`, `i8:i4m`); whole-wave throughput [trails `SPECULATOR=off` at 16 requests](models/lfm3.md#speculation)
(though steady full-batch steps are close) and drafts start cold after a prefix hit, and `SPECULATOR=off` serves without it. The published release cards predate the drafter and take the
shared no-speculator Gate 4 exemption, recording `spec_lossless` as `skipped`, `spec_lossless_set` as `unsupported`,
and `speculator none`. The offline planner uses the
corresponding `GQA_KV_CACHE` and `SWA_KV_CACHE` settings. For qualification,
`lfm3-golden --prefix-check-at N` compares retained state and continuation logits
on a supplied vendor token window. Add `--check-decode-graphs` to compare
eager and graph-replayed decode on those IDs (`CUTEAFD_GPU_GRAPH_RESERVE` overrides the
default bootstrap working-set reserve). With `--draft DIR` it compares the DFlash2 drafter's rings
and drafts before and after a restore instead. Use `--ffn-control DIR` with the matching vendor window to
compare the first native W4A4 FFN's packed and single-row outputs bitwise and
measure its difference from the checkpoint producer's CPU ModelOpt control.

For LFM3 verification, use a standard SM120 coordinator build with
`CUTEAFD_ENABLE_LFM3_AOT=ON`. The shared 4,096-row programs support a
128-row LFM3 head even in a multi-family build. Run
`lfm3-golden --prefix-check-at N --head-rows 128 --prefill-chunk 4096` with
at least 128 continuation tokens. Widths 65–128 require eager execution and
non-BMS KV. Each restored row is compared bitwise with a single-token forward.
Add `--sweep-widths` with 128 head rows to check every width from 1 through 128
for both single-request verification and mixed-context decode. Each mode checks
8,256 full vocabulary rows against the same singleton continuation.
LFM3 serving defaults to 64 decode rows and supports `DECODE_ROWS=128` on one RTX with DFlash2 and non-BMS KV; two RTX, BMS KV and `SPECULATOR=off` stay capped at 64.

ERNIE 5.5 Flash AOT is included in complete release builds
(`CUTEAFD_RELEASE_ERNIE55F_AOT=ON`); scoped builds derive it only when they
select ERNIE, and WIP builds keep `CUTEAFD_WIP_ERNIE55F_AOT` off unless selected.
The native expert export scope is `ernie55f:exl3-k45-mul1`. An ERNIE-capable
image requires the complete target, drafter and expert programs in the
multi-family inventory. The example configs inherit the checkout's release
image pair rather than pinning an older qualification image.

## Spark kernel timing

For timed `scripts/bench/golden-run.py` sessions with `--sm121-host` or
`--spark-hosts`, pass `--spark-timing BASE` to repeat arm BASE as BASE-check.
Each command should warm up immediately before measurement and print one
`SPARK_TIMING_TOTAL=NUMBER` line, or use `--spark-timing-regex` with one
capture group. With `--sm121-host`, pass `--sm121-cuda-bytes N` once for
each concurrent CUDA worker, in addition to the Docker host memory cap.
The runner checks the sum against available memory before launch.

Both this mode and `scripts/bench/hy4f-sm121-decode.py --device` verify
affinity to cores `5-9,15-19` and mark the session inconclusive if the two
base totals differ by more than 0.3% of the smaller total. Hy4 Flash sums
the median graph times across row counts and caps its single PyTorch
allocator at 20% of device memory. Ordinary goldens and cards are unchanged.

## Benchmark panel configuration

Before any timed profile or sweep, the server runs one untimed, authenticated
warm prelude per serving instance: code, prose, JSON, then code, prose, JSON,
at the sweep output-token count (192 for a direct profile). The fixed prompts
and nonces are identical across arms. Existing per-point warm waves remain.
The prelude receipt is cached by the server; subsequent calls do no inference.
Missing receipts or a different server-instance identity refuse timing. The
receipt is embedded in `report.json` and `sweep.json`, including each request's
cycles, selected mean width and final policy telemetry when exposed. Profiling
windows open afterward. This is deterministic conditioning, not convergence:
K3.1 traces show initial width drift over 64-128 cycles, and about 316 cycles
for one 256-token triple; two triples provide roughly 630 cycles of conditioning.
Timed request records retain a 120-character opening without classifying it;
unknown per-request cycle counts are explicitly unavailable, not overlapping
global-counter estimates.

`cuteafd bench --panels decode_content --panel-config
'decode_content={"contents":["code"],"temperature":1.0,"top_p":0.95,"seed":42}'`
runs sampled C1 code decode. `scripts/bench/wip-cards.py` accepts the same
repeatable `--panel-config PANEL=JSON` option; smoke matrix entries/defaults use
`"panel_config":{"decode_content":{"contents":["code"],"temperature":1.0,
"top_p":0.95,"seed":42}}`. Entry settings replace defaults for the same panel.
For one Ergo Standard-v2 pass with streamed prefill, `--panel-config 'fidelity={"retain_ergo_rows":"fp8"}'`
keeps completed F32 row dumps under a fresh `PROBE_DUMP_ROOT/fp8` even on failure.
The launcher requires an existing absolute root to mount. The server creates missing
parent directories and refuses to reuse the arm directory.
Use `i8` for an i8 arm. Both KV settings must match. Allow over 32 GiB per arm.
The in-server run API accepts this same `panel_config` map. The `fidelity`, `decode_content`, `concurrency` and
`spec_lossless_set` panels accept configuration; unknown panels and fields fail before
running. This does not change the baseline or goldens.

For a published text panel, run `bench fidelity run --tier full --capture-manifest`
in a PeerSwarm job with a fresh `--dump-dir` per arm and scoring path.
Use `--api-key-file` for authentication. The private `capture.json` records the command,
job ID, resolved server settings, teacher token digests and full row hashes after
all windows succeed. Use a real directory for the dump. The job logs the SHA-256
of the completed manifest on stderr. Capture leaves the estimator and precision verdict unchanged.

For the Flash 1214 EXL3 diagnostics, run `bench fidelity diagnose-full-1214`
with `--captures DIR --source ARCHIVE --exact-job ID --repeat-job ID --int8-job ID`
and optionally `--dataset-cache DIR`. Use the original recorder directory and
the local PeerSwarm registry. Each completed job must log both paths' start
events, manifest hashes and receipt hashes. The command recomputes full-vocabulary
and published top-1024-plus-tail A/A and A/B statistics from the same generated
rows. Each path reports compact
minus full KL delta and upper-bound differences. Agreement requires both within
0.0001 nat and matching path diagnostics. Exit zero means the diagnostic completed.
Inspect each estimator’s `diagnostic_pass` and the combined `numerical_evidence`.
`within_gates` requires both default repeats and candidate comparisons to pass
on both paths with both estimators in agreement. The diagnostic cannot qualify
a precision change or alter the reference. Independent live replay is still required.

For the separate agentic replay check, use
`scripts/bench/bench-agentic-session.py replay --require-valid-tools --recording FILE --output REPORT`
on each live arm with the same recording, label and generation settings.
Use `--api-key-file` for authentication. Compare the recording SHA-256 and
per-turn request hashes across arms. This mode requires `jsonschema`, completed
streams, at least one generated tool call per run and zero invalid calls.
Retain each job's server settings and exit status alongside its report.
Teacher-forced scores cannot establish replay validity.

For matched decode-level card qualification, the card runner supports
`--adaptive-bar` and `--adaptive-margin` (one clean pair with margin, otherwise
three paired ratios); see [wip-cards](wip-cards.md) for the evidence contract.
The driver budgets the serving lease from matching current card reports or
planned decode waves, using the hard-timeout sum for unmodelled work. The
default whole-turn limit is capped at 14,400 s (4 hours). For private or
complex workloads, `--expected-job CARD=SECONDS` supplies a per-launch elapsed
estimate (all passes/retries/hooks included), with headroom. `--max-run SECONDS`
explicitly sets the whole lease's hard limit, not an individual
`--run-timeout`. See [serving-turn budget](wip-cards.md#serving-turn-budget).

For a request-level C64 diagnostic use `wip-cards.py --panels concurrency
--panel-config 'concurrency={"c64_receipts":true}' --matched-prompts` with
`CONCURRENCY=64` and speculation enabled. This runs one distinct-v2 warm-up
wave and one timed wave of 64 streams each, with 192 output tokens allowed per
request. Each stream records the engine admission hash, input and output text
digests, timings, usage and speculation counters. WIP checks each wave against
coordinator admission logs and rejects timed graph captures. Run other panels,
sustained mode and external sweeps separately. These diagnostic timings include
probe overhead and do not certify lossless speculation.

`concurrency={"sustained":true,"multiplier":4}` adds continuous-refill rows after
the existing closed-batch concurrency rows (which retain their schema and workload).
`sustained` defaults to false; `multiplier` is an integer in 2..64, default 4.
The in-server concurrency panel uses its usual levels. For an external sweep use
`wip-cards.py --levels 8,16 --panel-config 'concurrency={"sustained":true}'`
(with the usual kit/arms), or set that same `panel_config` in the smoke matrix.
`--sweep-tokens` still controls the external sweep's per-request output budget.

At level C, C workers immediately refill from a pool of N = multiplier * C
requests. The steady window starts at the first completion and ends when the
last refill is dispatched, excluding initial warm-up and final drain. Requests
are indexed before dispatch, so scheduling cannot change the prompt/nonces across
arms. The pool uses `CUTEAFD_BENCH_NONCE_SEED` (or `sustained-v1`) and records
`pool_sha256`; use a fresh shared seed for independent pairs to avoid cache reuse.
The prior untimed width warm-ups and all closed-batch points run first.

Sustained `aggregate_tok_s` is an **estimate**: exact final usage token totals are
credited pro rata by each request's first-to-last-content-token overlap with the
window, assuming uniform per-request emission (SSE text chunks are not tokens).
Only output/decode tokens enter the numerator; refill prompt/prefill work consumes
time inside the window but contributes no prompt tokens to throughput. This is
the intended under-load decode rate, not prefill throughput.
This includes boundary-crossing requests without crediting their warm-up/drain
output. `sustained` records relative window bounds, duration, initial/total/refill/
completed and overlapping request counts, fractional token credits, the explicit
accounting assumption, and every request's send/completion times, token span and
exact usage total. Errors invalidate the sustained run instead of silently
reducing concurrency. Thermal/fabric/counter observations cover the full refill
run including its warm-up and drain, not just the steady window. External sweep
rows use `phase: "sustained"`; wip-cards reports `sustained C8`, `sustained C16`,
etc., separately from `sweep C8`/`sweep C16`.

`decode_content` fields are optional: `contents` selects unique names from
`code,prose,json,math,chat,translation,summary,table` (all by default),
`temperature` is 0..2 (default 0, greedy), `top_p` is (0,1] (omitted by default,
using the server's default), and `seed` is a signed 64-bit request seed (omitted
by default). Explicit settings are recorded per content row and displayed on
the report. A seed repeats the sampling RNG; prompt nonces and dynamic scheduling
still need matching conditions for fully reproducible comparisons. Unconfigured
requests retain exactly their historical greedy body.

`cuteafd bench --panels spec_lossless_set --panel-config 'spec_lossless_set={"warm":true}'`
opts into prefix-restore qualification (default `warm:false`, the unchanged cold
probe pair). Warm sets add deterministic shared reference context, with served-tokenizer
counts proving at least 1,024 total prompt tokens and twice the configured host-retention
minimum. For each case it first primes that full prompt with a cache-eligible
speculation-on request (`cold:false`), then measures the identical full prompt
with speculation on. The comparison oracle remains the case's cold speculation-off
arm, never the priming output. Every measured restore must cover the entire
prompt-end snapshot (`cached_tokens >= prompt_tokens`); partial or absent restores fail. Strict generated-token and row-hash
comparison still applies; streamed content/reasoning bytes and tool calls must
also equal the off arm. Warm rows report cached tokens, identical generated-token
prefix length, output equality and the first differing row. Existing row dumps
capture the measured on/off arms, not the primer. `lossless_concurrency` still
bounds cases per arm; each case's prime completes before its warm measurement.
The same map works through the run API, smoke `panel_config` and wip-cards;
unknown settings fail validation. This opt-in adds no launch key or env knob.

Smoke entries take `"sweep_verify":{"shapes":["4x8","5,4x7","4x8@64"],"context":1024,
"repeats":20}` (wip-cards `--verify-shapes`, [details](wip-cards.md#subsets-traces-profiles-preflight-and-resume))
for warmed verify-only exact-shape timing on GLM Flash and GLM 5.3; it runs instead
of `levels`/`prefill_lengths`. It adds no launch key: the server takes it as an
authenticated benchmark probe (`verify_timing`) and refuses it while requests are in flight.

Draft acceptance rate remains accepted draft tokens / proposed draft tokens.
Acceptance length is **1 + accepted draft tokens / draft verify passes**: one
bonus/target token per draft pass, including passes accepting no draft tokens.
`/v1/stats` exposes `totals.draft_verify_passes`, a lifetime host-side counter
incremented once per sequence per verification step that had a proposed or
verified draft, not once per batch; anchor-only steps are excluded. No device
synchronization is added. Content rows and cold-C1 sweep counters use interval
deltas; length is absent/null when the server lacks this counter or no draft
passes occurred. Never substitute `verification_rounds` (batch steps, including
anchor-only decode) as its denominator. Existing rates remain available on old
servers. Greedy and sampled figures must be compared separately.

### ERNIE graph admission

ERNIE K8 compact core, explicit FP8 MLA and FP8 drafter, bundled dSpark, 64 decode rows
use the measured working-set census (`ernie55_graphs`), at any admitted prefill unit
and wave count (graphs hold only decode and verify sections),
for the two measured topologies: `1 RTX + 2 Sparks` (`84 MiB` live graph heap,
`14 MiB` step growth, `4 MiB` capture growth -> soft `180 MiB`, hard `188 MiB`)
and `2 RTX + 0 Sparks` (`138/136 MiB` live graph heap on ranks 0/1 across all
bucketed target + dSpark shapes, `24 MiB` single-step capture burst -> soft
`234/232 MiB`, hard `282/280 MiB`). Admission charges the hard reserve once before KV
growth/automatic expert onboarding. No startup pins/prewarm; rank-local decode
and verify target sections (`HCA` and `MLA` pre/post-selector, dense layer 0,
routed FFN frontend and local/TP2 EXL3 enqueue, `FfnLand`, head `Tail`) and
bundled `dSpark` (`DraftOne`, `DraftAttend`, `DraftOutput`, `DraftRoute`,
`DraftPrepare`, `DraftSelect`) capture across bucketed decode/verify row sizes
(`verify_bucket_rows`) with per-rank first-touch completion (no cross-rank stall
gate). Prefill, scoring, pre-layer H2D metadata uploads, token embeds,
non-deferred `commit_hca`, `mla_select`, `tap`/`project`/`prepare`/`publish`,
`WaveIo` staging/collect, TP2 `PeerExchange`/`F32Meet`/`Handoff`, and Spark
exchange `send`/`land` stay eager outside capture. Donors start at soft cap.
Unmeasured topologies, whole-lead dSpark, core views, KV formats (including default i8 MLA),
`--dspark false`, or non-default row capacities fall back to the shared `family × ranks` envelope (`188 MiB` on
1 RTX, `282/280 MiB` on ranks 0/1 of 2 RTX) and still support `POOL_TOKENS=auto` and
`RTX_EXPERT_LAYERS=auto`. `GPU_GRAPH_RESERVE` overrides the per-rank reserve; the
launcher keeps `GPU_GRAPH_RESERVE_EXTRA` and `GPU_GRAPH_RESERVE_EXTRA_CAP`
unsupported for ERNIE (direct `CUTEAFD_GPU_GRAPH_RESERVE_EXTRA`/`_CAP` apply
only in envelope fallback). `DECODE_GRAPHS=off` disables graphs with zero
charge. Retained host (two device staging marks) charges the same reserve:
decode and verify graphs capture no host offload, so graphs and retained
host combine with automatic pool and expert layers. New Spark counts (other than one RTX + two Sparks), mixed TP2 + Spark,
and whole-lead dSpark default to `DECODE_GRAPHS=off` pending a census.
Mixed TP2 + Spark requires graphs off because its target uses the eager
shared route/land path. Explicit graph opt-in on other unmeasured layouts
uses the envelope above. If TP2 fits all routed layers while Sparks are
requested, the plan refuses: use `SPARK_COUNT=0` or explicitly select
`RTX_EXPERT_LAYERS` below 42 to keep the requested Spark topology active.

With Sparks (1–8 Sparks, one or two RTX) prefill runs the shared contract: three units
cut from the reserve (`PREFILL_ROWS` 2752, `PREFILL_WAVES` 3), with or without
dSpark; each wave holds an ordinary unit slot, a Spark return slot and a dSpark
tap slot, all charged by the planner. `PREFILL_WAVES` 1-4 and `PREFILL_ROWS`
pin other shapes. Without Sparks (2 RTX) prefill holds one unit: 2048 rows
with dSpark and 4096 with `SPECULATOR=off`, unless `PREFILL_ROWS` changes it.
With dSpark, 2048 rows measured about 11% faster 8K prefill than 1024 rows, with
flat C1 decode, for about 8% of the KV pool;
`PREFILL_ROWS=1024` keeps the larger pool. Decode graphs charge the
topology's working set above at every admitted prefill shape, with retained
host off or on.

### ERNIE retained host mode

`HOST_CACHE_BYTES` defaults to `auto` with exact prefix frontiers; `0` or
zero prefix entries turn it off. Pool and expert layers stay automatic
(`POOL_TOKENS`, `RTX_EXPERT_LAYERS`), as with the tier off. The shared
retained host tier stores each rank's HCA pages/marks, layer-owned MLA/indexer
pages, and a separate dSpark ring/cursor slab. Its two device staging marks and
host quota are admitted from the same selected geometry in the plan and at
startup; live pinned owners, future selector pins and deferred score bytes
share one host admission. Captured graphs hold no mark or snapshot storage
(only rank-local FFN route/land sections), so graphs and retained host combine;
at the automatic prefill shape graph mode charges the same reserve as host off
(see ERNIE graph admission).

## Optional performance levers

For GLM 5.3 Flash FITQ 2.0, use `RTX_GPUS=2`, `SPARK_COUNT` 0 to 8, GPU embeddings
and decode graphs enabled ([when Sparks help](models/glm5_flash.md)).
One RTX card needs at least one Spark for the experts.
The standard server checks the installed routed programs and the cards’
memory budgets. A launch awaiting generated-row verification reports
`[UNQUALIFIED_WORK]`. A package that lies in SparkNest is pushed to the cards
and the Sparks instead of read from the mount; the drafter follows in a push of its own.

For private GLM-5.4 checkpoint checks, build with `dev-glm54-mtp` and pass
`--native-mtp-depth N` directly to `serve-glm54` or `glm54-golden`. Use
`1 <= N < DECODE_ROWS` and omit `--draft`. The shared draft policy controls
proposal depth. With `--decode-graphs true`, the native predictor shares
the target graph cache and prewarms its local sections for initial proposals,
index reuse and cache updates. The golden check compares committed predictor
state across restores. Spark KV tiering requires exportable draft banks and is
unavailable for native MTP. Neither command selects native MTP by default.

With `SIDECAR_LFM3` enabled, the static sidecar runs DFlash2 at full speed by default.
`SIDECAR_LFM3_SPECULATOR=off` frees drafter memory for the primary model and can
help when many requests run together. See [LFM3 speculation](models/lfm3.md#speculation).

Developer builds with `dev-asr-batch` can decode up to four greedy,
single-chunk Qwen3-ASR requests together on a static in-process RTX sidecar
without a shared GPU turn. Each request reserves its full prompt and output
budget in the existing KV pool. The default 8192-token pool and 4096-token
output cap allow only one row. For a four-row experiment, use a 32768-token
pool or a smaller output cap. Throughput and latency are unqualified.

For Muse-Glimmer Stage B builds (`#1085`), `GQA_KV_CACHE` (full attention) and
`SWA_KV_CACHE` (sliding attention) each default to `i8` (1× RTX M5 F32
strict paired non-inferiority passed on both BF16 and FITQ2-K6; expands the
admitted KV pool `1.90×` to `9.89M` tokens on FITQ2-K6 / `5.54M` on BF16).
Set either cache to `bf16` or `fp8` (`fp8` failed strict paired NI on 1× RTX).
These three formats are the only choices for `SWA_KV_CACHE`.

Only full layers (`GQA_KV_CACHE`) accept the six 4-bit modes. The plain
modes are `i8:i4` and `i4`. The `i8:i4m` and
`i4m` modes subtract block means on sealed pages. The `i8:i4mr` and
`i4mr` modes also rotate the 4-bit heads with RHT-128.
All six modes passed exact restore checks on 1× and 2× RTX (TP2).
On 1× RTX, all six passed the absolute fidelity check over 22,882 generated
positions. Each exceeded the paired top-1 loss bound of 0.005 against the
BF16 control, so all six remain opt-in. Keep `ATTENTION_PRECISION=bf16`.
Concurrency defaults to 16 and supports up to 64 sequences.
The default is one lane and 64 decode rows; serving and `muse-glimmer-golden`
both accept `DECODE_ROWS` up to 128 (`native_draft_block = 15` for DFlash-2).
`DRAFT_KV_CACHE` selects the DFlash-2 ring format (`fp8` default, `bf16`, or
`i8`), and `TP2_DFLASH` defaults to `off` on 2× RTX (keeping the whole drafter
on GPU 0 until live 2× RTX qualification `#1086`; set `TP2_DFLASH=on` to split
it across both GPUs).
`DECODE_GRAPH_BUCKETS` is qualified for `muse_glimmer` on 1× RTX (`#1085`):
`auto` (on 1× RTX) and `on` key body graphs on the shared bucket ladder
`[1, 4, 8, 16, 32, 48, 64]` (plus `[96, 128]` for wide decode), while `off`
(and `auto` on 2× RTX until TP2 qualifies in `#1086`) keeps the single
fixed-width body graph; the vocabulary head (`lm_head` + softcap) runs outside
capture at exact `live_rows`.
`PREFILL_ROWS` and `PREFILL_WAVES` request a prefill shape from the planner.
Promoted release cards remain pending Gate C (`#1078`) and 2× RTX TP2.

For internal SM120 MUL1 prefill checks, set `CUTEAFD_QUALIFY_MUL1_PREFILL=a16`
or `a8` on the coordinator binary with a K6 or K8 compact core. Leave it unset
for normal serving. Use a 2,048-row prefill unit and at least 1,536 prompt rows
for A16. Hy4 and Hy4 Flash support prefill golden runs on one or two GPUs.
Ergo supports a single GPU with no drafter. ERNIE Flash requires the private
`--ernie-mul1-qualification` flag, a loopback listener, one GPU with Spark
peers and eager decode. The placement planner keeps its default route.

NemoChonk's [target and draft KV settings](#attention-and-kv) are independent.
Each row uses 288 bytes for `i4`, 416 for `i8:i4`, 528 for FP8, 544 for `i8` or
1,024 for BF16, including scales and excluding the indexer. Serving speed and
quality with integer KV remain unqualified.

NemoChonk Nano MXFP4 builds with release reply producers can set `SPARK_PREFILL_REPLY_FORMAT`
and `SPARK_DECODE_REPLY_FORMAT` independently to `fp8` or `nvfp4`. This reduces
the bytes per latent reply at lower precision. Speed and quality are unmeasured.
Both phases default to BF16. Flash and EXL3/FITQ experts require BF16 replies.

For ERNIE-5.5 Flash K4/K5 MUL1 coordinator builds, `CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE=ON`
(CMake `-DCUTEAFD_ERNIE_PERSISTENT_DECODE=ON`) selects persistent SM120 routed decode
through 128 rows on TP1 and TP2. The default is `OFF`. Prefill and Spark packages stay
unchanged. Live fidelity, memory reconciliation and performance qualification are pending.

For private Hy4-flash coordinator builds, `CUTEAFD_WIP_HY4F_LIVE_CORE=ON` adds m80 live-row EXL3 route, core, and sum programs to K4/K5 MUL1 exports. The build default is `OFF`. Serving uses the paired programs only with `DECODE_GRAPH_BUCKETS=on` and complete rank coverage. Startup logs list the bucket widths that include experts in `expert_rungs`. Unpaired or mixed rungs retain exact expert execution.

Optional levers that are off by default and trade precision or host resources
for speed or memory at serve time. Every entry starts from the checkpoint's
native format or the most conservative behaviour; the effect is measured on the
stated hardware or marked unmeasured. Debug, profiling and capacity knobs are
documented in their own sections, not here. A PR that adds an optional,
default-off performance lever adds its row here in the same PR (AGENTS.md).

V4.1 coordinators fuse MXFP4 scoring and Top-512 selection by default
during prefill. They preload the kernels on each RTX device during admission.
Decode, speculative verification, audits and single-group followers eligible
for graph capture keep the separate scorer. The causal bypass for up to
512 candidates is unchanged.

For the separate scorer, V4.1 coordinator builds can opt into native SM120
MXFP4 overlay scoring with CMake `-DCUTEAFD_V41_INDEX_MXFP4=ON` (default OFF). This requires
`CUTEAFD_ENABLE_V41_FP8_AOT=ON`, a verified SparkInfer pin supporting
native overlay scoring and 4-byte aligned packed queries, keys and proposals.
Eager and captured launches reuse the same score and selection buffers.
The MMA accumulation order changes. Serving fidelity and speed remain
unqualified.

Ling-3.3-flash (`ling33`) and GLM-5.4 (`glm54`) FITQ 2.0 deployments can opt
into native packed GPU execution for `kv_a_proj_with_mqa` (`plain8`, `rot_in=128`,
`rot_out=64`) and 2D vision GEMMs (`fq6`, `rot_out=1`, `rot_in=16` on Ling-3.3
`linear_fc2` and `rot_in=128` on all other Ling-3.3 and GLM-5.4 vision GEMMs;
Ling-3.3 `pos_embed.weight` remains decoded BF16) with `FITQ2_NATIVE_NON128=on`
(or `--fitq2-native-non128` directly on `cuteafd`; default `off`). This
eliminates load-time `Bf16Rows` decompression and persistent BF16 weight caches
(saving ~551 MiB resident VRAM on Ling-3.3 and >1,000 MiB on GLM-5.4 in
exchange for shared native scratch). Both CMake AOT options default `OFF` and
must be enabled in the build: `-DCUTEAFD_ENABLE_FITQ2_NON128_AOT=ON` (or
`CUTEAFD_WIP_FITQ2_NON128_AOT=ON` in `./wip.sh`, coordinator-only; exports the
`plain8 rot_out=64` `kv_a` programs for `ling33`/`glm54` and V4.1 `fq6` vision
programs) and `-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=ON` (or
`CUTEAFD_WIP_FITQ2_VISION_AOT=ON` in `./wip.sh`, coordinator and Spark expert;
exports the `fq6` vision programs for `ling33`, `glm54`, `hy4f` and `nemochonk`, requiring
`CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON`); missing programs fail closed at
startup before allocation. `scripts/launch/run-family.sh` forwards
`FITQ2_NATIVE_NON128=on` as `--fitq2-native-non128` to `cuteafd plan`,
`cuteafd serve-ling33`/`serve-glm54`, and Spark `cuteafd expertd-native`
workers (including encoder-only ranks). Live SM120 (RTX PRO 6000 / RTX 5090)
and SM121 (Spark) GPU verification (serving fidelity, throughput, and vision
parity) remains outstanding; the path stays opt-in and unqualified on hardware.

NemoChonk Nano and Flash select packed Pixtral projections directly from the
FITQ 2.0 manifest, independently of `FITQ2_NATIVE_NON128`. When vision is enabled
and any Pixtral matrix uses `fq6`, WIP builds select both vision AOT groups.
Exact projections, norms and the patch convolution keep their BF16 storage.

| Lever | Families | Enable | Effect | Cost |
| --- | --- | --- | --- | --- |
| `VIDEO_BURST` | GLM-5.4 | `VIDEO_BURST=on` | Lets local video encoding progress between decode rounds. Live qualification pending. | Text tokens may arrive later. The 10 ms budget limits waiting only. Processing replies takes additional time. |
| `ATTENTION_PLACEMENT` | V4.1 | `ATTENTION_PLACEMENT=heads` on two RTX GPUs (default `auto` uses whole layers) | Each GPU computes 32 sparse attention heads and holds a full KV replica. | The layer owner gathers both halves. Full-model performance and fidelity await qualification (#1595). |
| `ATTENTION_PLACEMENT` | ERNIE | `ATTENTION_PLACEMENT=context` on two RTX GPUs (default `layers`) | Splits each MLA-DSA layer’s KV and indexer pages across both GPUs by parity. | Requires peer access for global token selection and the attention partial merge. |
| `ATTENTION_PLACEMENT` | Qwen4 | `ATTENTION_PLACEMENT=heads` on two RTX GPUs for Qwen 3.8 Flash Next (local experts) or Qwen4 MoE (requires `qwen4moe2` programs, local or Spark experts). Default `auto` keeps whole layers. | Splits every layer's attention heads, GDN heads, shared expert and local/onboarded routed experts across both GPUs (MTP layer whole on GPU 0). Flash Next measured on 2× RTX PRO 6000, EXL3-K4.25, FP8 KV, MTP3 against whole layers (#863): decode +22.5% / +17.8% / +8.1% / +23.7% at 1 / 8 / 16 / 64 requests, 8K / 12K prefill +13.7% / +11.1%. | For Flash Next, speculative decode stays bit-identical to plain decode and the KL increase against one RTX has upper 95% bounds of 0.00120 (decode) and 0.00101 (prefill). Needs peer access; each GPU keeps its own copy of the index keys and tails, so the KV pool is smaller. Flash Next requires EXL3 experts on RTX. Both require the original BF16 core, `fp8` or `bf16` KV and `DECODE_ROWS` up to 64. Qwen4 MoE excludes native FITQ 2.0. |
| `DECODE_LANES` | V4.1 | `DECODE_LANES=1` or `DECODE_LANES=2` (unset = layout default: `1` on 1× RTX, `2` on 2× RTX; `1` at `CONCURRENCY=1` or when `EXPERT_SWAP_BOUNDARY` is enabled) | Independent decode lanes (auto: 128 rows on 1 RTX with one lane, 64 otherwise): one lane runs a single batch of up to `min(CONCURRENCY, 64)` requests and returns the second lane's workspaces, graphs, Spark link and decode execution to VRAM (KV pool or an extra local expert layer). Per-layout default chosen from matched V4.1 StridedPLE A/Bs (`10fa3a8e8c` & `a5aa26864b`, post-#2760 lane-scaled graph reserve, dSpark, warmed interleaved matched-prompt launches, 2026-11-25, 0.0 s power-cap/thermal slowdown, [#2460](https://github.com/tpurtell/cuteafd/issues/2460#issuecomment-7165698474), [#2460 (1×128 vs 1×64 vs 2×64)](https://github.com/tpurtell/cuteafd/issues/2460#issuecomment-7168830736)): **1× RTX min** (1× RTX PRO 6000 + 3 Sparks, 9 local layers, graph reserve 2,466→1,286 MiB) ties at C1–C2 and wins C4–C16 and 32K C8 with 1 lane under both policies — 1L/2L C1/C2/C4/C8/C16/32K C8 is 1.01/0.98/1.12/1.06/1.18/1.13× (130.8/151.4/237.0/308.9/440.4/246.3→131.7/148.3/266.3/328.4/519.8/277.4 tok/s) under `DRAFT_POLICY=history` and 1.02/1.00/1.22/1.07/1.05/1.16× (+4.6% to +21.5% across C4–C16/32K C8) at `DRAFT_LENGTH=7`, with +20.4% KV pool (7,545,856→9,084,928 tokens) and faster readiness (29.85→27.36 s); **2× RTX max** (2× RTX PRO 6000 + 6 Sparks, graph reserve 1,444/1,452→734/738 MiB) keeps 2 lanes by default because 1 lane onboards a 23rd local TP2 expert layer (22→23) that shifts KV pool 8,347,136→3,664,384 tokens while 2 lanes win C16 (1L/2L 0.91–0.93× on `10fa3a8e8c`, 0.888× clean on `a5aa26864b`) and retain the 2.28× larger KV pool and >32K context headroom. Matched 2026-11-26 min StridedPLE (boot C64, dev `874bdbc93d` 2×64 vs `15250dbfc2` 1×128, serial strict 10/10 both): C16/C32/C48/C64 438.2/640.7/710.8/704.3 → 486.6/721.9/749.6/768.6 tok/s; 128 wins all four, zero donor updates, no thermal slowdown (both ~1 s power cap at C48). | No precision change; one lane splits the verify-row budget (configurable via `DECODE_ROWS`) across all requests and caps total configured concurrency at 64; two lanes hold up to 32 each; dSpark drafts a confidence-selected subset when the 32-request native draft capacity would be exceeded. |
| `DECODE_ROWS` | V4.1, V4, GLM 5.3 / ML4, GLM Flash, MiniMax, Inkling, Inkling Mini, Kimi K3, Qwen4, Muse, Hy4-flash, Hy4, ERNIE, Ergo, LFM3 | `DECODE_ROWS=128` or `256` (default `auto` = `64` except V4.1 one lane on 1 RTX = `128`, capped by boot demand; Inkling Mini and LFM3 with DFlash2 up to `128` on 1 GPU, LFM3 `64` on 2 GPUs or BMS KV; V4, GLM 5.3 / ML4, GLM Flash, MiniMax, Inkling, Kimi K3, Qwen4, Muse, Hy4-flash, Hy4, ERNIE and Ergo up to `128` on 1 or 2 GPUs; Kimi K3, Muse and Inkling with FP8 core projections (`CORE_VIEW=fp8-compact`) need a build that exports the `native_attention_*_m128*` decode programs of their shapes, and otherwise refuse `>64` naming the first missing one; other families refuse `>64` pending exports) | Raises the per-lane decode/verify row budget up to `CONCURRENCY × (max_draft + 1)` within the family's exported decode programs so high-concurrency batches can verify deeper drafts in one pass; effect is workload/acceptance-dependent. Measured (2026-11-23, one warmed interleaved matched-prompt launch/arm, no thermal slowdown): GLM Flash 1× RTX PRO 6000 + 2 Sparks (`glmf-exl3-min`, K3.25-Core-FP8, DFlash2, KV pool 2,375,168→2,343,168, −1.35%): on shipping pin `e1d168c7` (`a711428996`, lower-acceptance-tail prompt nonce, `pwr_cap` 1→2 s / 0→1 s) C16 312.3→305.6 tok/s (−2.1%) under `DRAFT_POLICY=history` and 281.2→260.7 (−7.3%) at `DRAFT_LENGTH=7`; on prior pin `c29797e1` (`302a6bd3cc`, higher-acceptance-tail prompt nonce) C16 300.5→313.5 (+4.3%) under `history` and 293.9→299.6 (+1.9%) at `DRAFT_LENGTH=7` (C1 flat in both sessions). V4.1 2× RTX PRO 6000 + 6 Sparks (`v41-flash-max`, dSpark, prior pin `c29797e1` at `7505936344`, 0.0 s power-cap): `DECODE_LANES=1 DECODE_ROWS=128` vs default `2×64` is 0.79/0.88/0.84× at C4/C8/C16 (442.2/605.3/891.0→349.2/532.6/745.4) under `history` and 0.80/0.95/0.97× (429.6/570.7/828.0→344.1/539.3/805.4) at `DRAFT_LENGTH=7` (recovering from #2460's 0.73× at `1×64` C16; C1 flat; KV pool 7,520,768→7,347,712, −2.30%). MiniMax M3.1 Flash 2× RTX PRO 6000 + 6 Sparks (`minimax-flash-max`, dSpark, Heads, `DRAFT_POLICY=clamped`, 2026-11-24, 0.0 s power-cap/thermal slowdown, capture-free): `DECODE_ROWS=128` vs `64` is flat on short-context sweep C1/C4/C8/C16 (76.3/175.8/261.1/332.0→73.6/178.1/255.7/329.7 tok/s) and distinct-v1 C1–C16 (67.4/117.7/157.7/213.7→66.4/116.6/157.9/213.0), and **+8.7%** at 32K C16 (224.9→244.6 tok/s, median 15.2→16.7, 32K C1 65.0→65.9; KV pool 2,089,408→2,081,728, −0.37%; 1+3 min card 1,048,576→1,048,576, 0%). Inkling 2× RTX PRO 6000 + 6 Sparks (`inkling2-exl3-max`, K4-MC original, dSpark, `DRAFT_POLICY=clamped`, 2026-11-24, `b766e8ccab`, one interleaved matched-prompt launch/arm, 0.0 s thermal/power-cap on `concurrency` and `sweep`, 32K `sw_power_cap` 7.0/2.0→6.0/2.0 s, KV pool 2,408,896→2,379,136, −1.24%): `concurrency` C1/C2/C4/C8/C16 73.9/104.7/147.0/199.1/265.0→74.0/104.5/146.4/199.3/267.4 tok/s (−0.4% to +0.9%), 32K `context_load` C1/C8/C16 42.6/202.4/296.6→42.6/200.0/301.3 (−1.2% to +1.6%), `sweep` C1/C4/C8/C16 134.5/325.1/365.1/602.7→134.3/321.8/367.9/865.0 (+43.5% at C16), readiness 33.53→32.06 s, strict lossless 10/10 at C16 on both arms. Kimi K3.1 2× RTX PRO 6000 + 6 Sparks (`kimi-k31-mc-max`, K2-MC original, dSpark, `DRAFT_POLICY=clamped`, 2026-11-24, 0.0 s power-cap/thermal slowdown, 0 captures): `DECODE_ROWS=128` vs `64` sweep C1/C2/C4/C8/C16 is 51.1/61.2/122.3/158.8/187.2→39.6/79.7/117.2/127.1/233.2 tok/s (−22.6%/+30.3%/−4.2%/−20.0%/+24.6%; `d128` C1 recorded 372 misses/eager runs vs 0 on `d64`), and 32K C1/C8/C16 is 34.4/113.4/159.4→39.6/124.3/164.2 tok/s (+15.3%/+9.6%/+3.0%); KV pool 2,224,128→2,161,024 (−2.84%; planned 2+6 max 2,225,024→2,161,024, −2.88%; planned 1+6 min 1,793,408→1,735,872, −3.21%), strict lossless 10/10 at C16 on both arms. Qwen4 1× RTX PRO 6000 + 0 Sparks (`qwen38-exl3-min`, local EXL3 K4.25, MTP ×3, `CONCURRENCY=32`, `DRAFT_POLICY=clamped`, 2026-11-24, 0.0 s thermal slowdown, 3.94→9.97 s power-cap, capture-free): `DECODE_ROWS=128` vs `64` is C1/C2/C4/C8/C16 218.0/365.4/620.1/1032.3/1485.0→217.8/363.0/605.9/997.6/1475.8 tok/s, **+25.7%** at C32 (1450.1→1822.4 tok/s, 32×4 = 128 verify rows), and 32K C1/C8/C16 205.7/870.8/1221.8→200.6/835.3/1179.6 tok/s (planned KV pool 1,114,880→1,102,336, −1.13%; live pool 1,016,064→1,003,776, −1.21%; strict lossless 10/10 on both arms; C8 `nsys` pair confirms identical GPU kernel count/geometry and −0.63% GPU kernel time). Muse Spark 2× RTX PRO 6000 + 6 Sparks (`muse-spark-exl3-k4-mc-max`, DFlash2, `DRAFT_POLICY=clamped`, 2026-11-24, one warmed interleaved matched-prompt launch/arm on `d225a2311b`, 0 s thermal slowdown, 32K `sw_power_cap` 13/12→7/20 s): plan-time KV pool unchanged at 2,010,560 tokens on 2+6 (head-owner GPU 1 +102.5 MiB, tight GPU 0 unchanged; 1+4 603,264→601,600, −0.28%; Spark +25.5 MiB/rank on 2+6); strict lossless at C16 10/10 on both arms; `concurrency` C1/C2/C4/C8/C16 40.21/48.63/74.48/101.46/132.17→40.11/48.76/73.62/101.56/130.82 tok/s, 32K `context_load` C1/C8/C16 30.35/104.15/124.20→30.15/104.44/126.13 tok/s, `sweep` C1/C4/C8/C16 73.82/187.84/287.00/264.96→72.98/180.77/290.68/203.41 tok/s (exact-row graph bank recorded 5,222 live captures in timed C16 vs 0 at 64). LFM3 1× RTX PRO 6000 (`LFM3-1.7B-NVFP4` + `LFM3-1.7B-DFlash2`, `FP8` KV, `DRAFT_POLICY=history`, 512 tokens/request, 2026-12-29, `#1542` paired with `#1547` fast GQA DFlash2 kernels, 0 s thermal slowdown, 0 late captures across 31 prewarmed graphs, `other_bytes=0`, official `spec_lossless_set` 10/10 at 128 rows both at concurrency 10 and 1): in one symmetric interleaved session (6 waves/arm, `off / 64 / 128 / 128 / 64 / off`, no throttling), C16 `off / 64 / 128` is 7,419 / 6,627 / 7,076 wall tok/s (0.89× / 0.95× of `off`; 128 is +6.8% over 64) and 7,954 / 7,910 / 8,289 steady tok/s (0.99× / 1.04× of `off`; 128 is +4.8% over 64, acc 1.405→1.482; KV pool 15,372,160→15,362,560, −0.06%), while C8 `off / 64 / 128` is 4,100 / 4,241 / 4,185 wall (med 4,148 / 4,277 / 4,364; 128 vs 64 within noise) and 4,243 / 4,757 / 4,681 steady; in a separate 6-wave/arm C64 session, `DECODE_ROWS=128` vs `64` is 16,897→10,162 wall (0.60×; `64` skips drafting and is 0.91× of the paired 18,557 `off` run, 0.85× same-session; `128` runs two 32-sequence draft passes, 5.82 ms, power-capped at 425 W; KV pool 15,075,904→15,066,624, −0.06%). Hy4-flash, Hy4 and ERNIE 128-row serving throughput is unmeasured live (SM120 per-kernel bitwise invariance verified 1..=128). Default stays `auto` (`64`). | No precision change (controlled 128-row decode-shaped fidelity passes on V4.1, GLM Flash, MiniMax, Inkling, Inkling Mini, Kimi K3, Qwen4 and Muse; strict `spec_lossless_set` 10/10 at 128 rows on LFM3, with 1..=128 bitwise head-width invariance verified in `lfm3-golden`; SM120 per-kernel bitwise verified 1..=128 on Hy4-flash, Hy4 and ERNIE); larger per-row workspaces, verify logits, replay records and Spark decode owners reduce the admitted KV pool accordingly. |
| `DRAFT_POLICY` | V4.1, V4, GLM 5.3 / ML4, GLM Flash, MiMo, Qwen4, Qwen dense, Kimi K3, Step-5, Muse, Inkling, Inkling Mini, Hy4-flash, Hy4, MiniMax, ERNIE, Ergo, LFM3, Ling-3.3 | `DRAFT_POLICY=clamped` (default `history`) | `history`'s calibrated product keep with a per-round cut clamp(K / (x + M), 0.3, 0.45), K = 2, M = 1 (`cuteafd_core::clamped`, second refit 2026-11-23 on the live 7-card traces, #2460: worst card 0.996, mean 1.0095 of `history` in counterfactual replay; the first constants K = 3.4, HI = 0.7 measured Qwen4 1+0 C4/C16 0.93/0.95 because round time is concave in rows). x = (N / requests) / e from an online least-squares line t = N + e*rows through each context band's recent per-row-count round times; no time tables or card constants; 0.3 until a band's line exists. Higher concurrency means smaller x and a stricter cut. Live 7-card A/B of the first constants vs `history` (2026-11-23, strict lossless 10/10 on all 14 arms): V4.1, Kimi and MiniMax gained up to 1.10 at C4-C8, Qwen4, Inkling and Muse lost up to 0.93 at C4-C16; the replay that priced rows by the band line (fixed-7, +14.8%) overstated the gain. Expected effect of these constants: about +1% mean, unmeasured live. Both policies share the exploration rule in the `DRAFT_POLICY` reference below. | Drafts fewer positions per request at high concurrency (higher acceptance, more target-only rounds); no precision cost. |
| `DRAFT_CONTEXT_WINDOW` | Kimi K3 | `DRAFT_CONTEXT_WINDOW=2048` (default `0`, native) | Bound full-context draft KV; unmeasured. Lithos K3.1 uses 40 MiB BF16 or 21.25 MiB FP8 per sequence at window 2048, instead of 20,480 or 10,880 bytes per token in the full-context pool. | Changes draft attention/acceptance, not verified target output. Native full context is retained at 0. |
| `GRAPH_PREWARM` | V4.1, V4, GLM 5.3 / ML4, GLM Flash, MiMo, Qwen4, Qwen dense, Kimi K3, Step-5, Muse, Inkling, Inkling Mini, Hy4-flash, Hy4, MiniMax, ERNIE, Ergo, LFM3, Ling-3.3 | `GRAPH_PREWARM=off` (default `on`; ERNIE defaults to `off`, and `GRAPH_PREWARM=on` opts in) | Skip startup prewarm of rank-local graph sites; they capture lazily on first use. On Qwen4 MoE with two RTX GPUs, no Sparks, `ATTENTION_PLACEMENT=heads` and `DECODE_GRAPH_BUCKETS=on`, startup warms the admitted decode and verify buckets across short and long page strides unless `GRAPH_PREWARM=off`. ERNIE's launcher leaves its rank-local sites lazy unless `GRAPH_PREWARM` is set (see ERNIE graph admission). NemoChonk also accepts `GRAPH_PREWARM`: under `on` it prewarms `<= 8,192`-token page-table strides (`64`/`128` pages on full pools) and runs wider contexts (or unwarmed shapes) eagerly with zero steady-state captures, while `off` captures lazily across reachable widths on first use. Spanning (cross-device) sites always prewarm, because they cannot be captured after readiness (#1878). With donor-always, V4.1 min measured graph high-water 3.114 GB to 0.902 GB; GLM Flash min 52.4 MB to 35.7 MB (2026-11-16, RTX PRO 6000, one warmed launch/arm). V4.1 max (2 RTX + 6 Sparks, dSpark): one prompt-matched launch per arm on dev `21376c2ded` (2026-11-19, no throttling), C1 173.8 → 180.6 tok/s (1.039×), C16 1010.6 → 1046.9 tok/s (1.036×), readiness 30.68 → 28.15 s, strict lossless 10/10 on both. `off` defers rank-local captures to first use in early serving, building a subset of the `on` warm set; startup graph arena fell from ~1.24 GB to 4–6 MiB per GPU. Neither arm captured during C1; C16 warm-up recorded 910 → 8,022 capture attempts and the timed wave 182 → 1,638 (#2506). Other two-GPU max cards (off/on ratios, one launch per arm on one seal, 2026-11-19, no throttling): GLM Flash C1 1.11 / C16 0.97; Kimi K3.1 MC C1 1.00 / C16 1.02; Inkling MC (split head) C1 1.12 / C16 1.05; readiness at most 1.5 s faster. Those pairs passed strict lossless 10/10 with identical fidelity. Other families unmeasured. | First-use capture latency; no intended precision change. Admission reserve is unchanged: lower physical high-water alone does not expand KV; a separately qualified lower explicit reserve is needed. |
| `GRAPH_DONOR_ALWAYS` | V4.1, V4, GLM 5.3 / ML4, GLM Flash, MiMo, Qwen4, Qwen dense, Kimi K3, Step-5, Muse, Inkling, Inkling Mini, Hy4-flash, Hy4, MiniMax, ERNIE, Ergo, LFM3, Ling-3.3 | `GRAPH_DONOR_ALWAYS=on` (default `off`) | Prefer a same-topology cold donor below the soft cap as well as above it. With prewarm off, V4.1 min C1/C16/post-C1 126.02/541.62/123.42 to 125.49/501.17/121.26 tok/s; 165,824 request-time updates/re-keys. GLM Flash min 109.41/393.98/87.17 to 109.02/397.93/87.10 tok/s; 1,270 updates/re-keys. One warmed matched launch/arm, RTX PRO 6000, no thermal slowdown, unchanged KL/top-1. | May replace a reusable cached shape and require a later update; no intended precision change. |
| `GRAPH_DONOR_COLD_LAG` | V4.1, V4, GLM 5.3 / ML4, GLM Flash, MiMo, Qwen4, Qwen dense, Kimi K3, Step-5, Muse, Inkling, Inkling Mini, Hy4-flash, Hy4, MiniMax, ERNIE, Ergo, LFM3, Ling-3.3 | `GRAPH_DONOR_ALWAYS=on GRAPH_DONOR_COLD_LAG=16` (default `0`) | Require age > K + N below the soft cap; pressure keeps age > K. V4.1 min, 1 RTX PRO 6000 + 3 Sparks, DSpark, dev `0edd9b6c4` (2026-11-17), one warmed matched launch/arm: defaults / donor-always lag 0 / lag 16 C1 132.73/125.88/132.99, C16 556.17/499.76/527.38, post-C1 124.24/117.20/123.11 tok/s. Donor arms disable prewarm. Lag 16 cuts request-time updates/re-keys 164,366 to 47,057; physical graph charge 3.043/0.935/1.669 GB (admission reserve unchanged). Its C16/default ratio 0.948 meets the experiment's stop bar, not the 0.98 recovery goal; no further tuning. No thermal slowdown; C16 power-cap seconds 1.004/0/0, max temperatures 60/57/58 C, min T.Limit headroom 38/38/37 C; donor busy clocks unavailable (default 2805 MHz). Other families unmeasured. | Lag 16 retains more graph memory than lag 0; quality unchanged (baseline KL 0.01328, top-1 96.956%). Remains opt-in; no intended precision change. |
| `L2_PREFETCH` | V4.1, MiMo, Qwen4 | `L2_PREFETCH=auto` or a MiB count (unset = off; GLM 5.3, GLM Flash, Hy4 and Hy4-flash already default it to `auto`) | Pulls the next layer's weights into L2 while a one-lane decode step waits on its Spark exchange. V4.1 1× RTX 5090 + 4 Sparks: every C1 cell +1.7–3.9%, C4/C8 and 8K prefill unchanged (#623); GLM 5.3 weighted +4.4%, GLM Flash C1 +6–15% (2026-09-30). | None in values (outputs byte-identical); only extra L2 traffic. |
| `QWEN_FP8_DECODE` | Qwen4 | `QWEN_FP8_DECODE=on` (unset = checkpoint BF16) | Holds the GDN/attention projections as one resident E4M3 copy; with `QWEN_FP8_HEAD=on`, 1× RTX code C1 222→247 tok/s, C4 441→489, 8K prefill 6100→6177 (2026-10-03). | Converts target projections to FP8 at load: golden KL 0.036→0.046, top-1 88.5%→86.7%; fails the KL gate, so opt-in only. |
| `ATTENTION_PRECISION` | V4, GLM 5.3 / ML4, GLM Flash | `ATTENTION_PRECISION=fp8` (default `bf16`) | Faster, lower-quality attention tier, only where the family has a qualified path. Model-level speed is unmeasured for this shared key. Prior SM120 MG microbench (#2146, 2752 rows, synthetic medium-entropy keys): BF16 latency / FP8 is GLM 1.07x, GLM Flash 1.03x, Kimi h96 1.08x / h48 1.03x; these are MG-only, not the shipping GLM native prefill baseline. | The optional path can add QK/PV rounding independently of KV storage loss. Same microbench output RMS vs F32: FP8 3.53-3.98% vs BF16 0.21-0.23%; not a Standard model fidelity result. |
| `CORE_VIEW` | GLM 5.3 / ML4, GLM Flash, Kimi K3, Step-5, Muse, Inkling, Hy4-flash, Hy4, MiniMax, ERNIE, Ergo | `CORE_VIEW=k8-compact`, `k6-compact` or `fp8-compact` (unset = original) | Stored MC core or generic load-time block FP8 of exactly the original variant's `core_tensors`; BF16 index only. GLM Flash K4 MC, 2 RTX PRO 6000 / 0 Sparks, DFlash2, fixed 425/425 W (2026-11-12): FP8 vs original C1/C16/8K prefill 171.12/741.93/7837.57 to 196.74/772.56/7741.92 tok/s (+15.0%/+4.1%/-1.2%); pool 1628160 to 2097152. K6 is non-inferior on both measured Standard-v2 paths, with +22.8% C1 and -12.5% 8K prefill vs original. Muse K4 MC `fp8-compact` is measured below (+15.2% C1, C16 flat, -5.1% 8K prefill; larger pool). GLM/Step whole-core FP8, 2 RTX PRO 6000 + 6 Sparks, 425 W/card (2026-11-16): GLM C1/C16/8K 49.04/180.68/3392 to 53.52/191.81/3122 tok/s (+9.1%/+6.2%/-8.0%), onboarded layers 5 to 8; Step 59.87/216.73/2740 to 68.98/266.95/2562 (+15.2%/+23.2%/-6.5%), onboarded layers 13 to 19. Both keep the 2,097,152-token pool; one warmed launch per arm, strict lossless 10/10. Step FP8 replay matches all 106 saved original prompt hashes. No thermal slowdown; prefill power-cap windows differ. Requires v52e exports. Other checkpoints unmeasured. | K8/K6 and FP8 quantize target weights. FP8 uses E4M3 + FP32 128x128 block scales. GLM generated Standard decode/prefill KL 0.03686/0.03100 to 0.04530/0.03880, top-1 94.544%/95.177% to 94.091%/94.775%; Step KL 0.01337/0.01164 to 0.01597/0.01429, top-1 96.069%/96.008% to 95.166%/95.811%. Absolute family bars pass; no paired non-inferiority claim. Original stays default. Matched Standard-v2 generated positions: FP8-minus-original KL to official BF16 ancestry +0.00289 decode/+0.00325 prefill, top-1 -0.013/-0.526 percentage points; absolute ancestry gates pass, paired decode non-inferiority passes but prefill fails (0.005 margin). Those figures ran W8A8 prefill over every group; W8A16 prefill (`FP8_PREFILL=off`) also fails prefill non-inferiority (top-1 loss 0.00263, upper95 0.00614). FP8 stays opt-in. Unsupported executor roles refuse by tensor name, never skip. Plain checkpoints refuse every compact selector, including the former plain Flash FP8 path. Standard v9+ MC release cards and MC example configs select `CORE_VIEW=k6-compact` (replacing v7/v8 `k8-compact`; `k8-compact` remains supported as an explicit opt-in and in 4-view comparisons). Qwen4 MoE MC checkpoints serve `original`, `k8-compact` and `k6-compact` (trellis core on 1 or 2 RTX, with or without Spark experts on 1, 2 or 4 Sparks, exact-row decode graphs, no native MTP; unmeasured); `fp8-compact` is refused at startup. NemoChonk MC EXL3/FITQ checkpoints accept all four views (`original` BF16 core, `fp8-compact` block-128 FP8 keep-list core, `k8-compact` and `k6-compact` dense trellis core); plain MXFP4 Nano checkpoints accept `original` (BF16) and opt-in `fp8-compact` (MXFP8 W8A8), while plain MXFP4 Flash checkpoints accept `original` only. |
| `GQA_KV_CACHE`, `SWA_KV_CACHE` | Muse | `GQA_KV_CACHE=fp8` with `SWA_KV_CACHE=fp8` (default `i8` with `SWA_KV_CACHE=i8`) | Muse K4 MC original, dev `5e28a1d30`, RTX PRO 6000 (2026-11-16): 1 RTX + 4 Sparks, speculation off, pool 510,272 to 1,056,768 tokens (2.071x), served context 510,272 to 1,048,576. Separate quiet 2 RTX + 6 Sparks pair with default NVIDIA DFlash2: C1 70.81 to 65.08 emitted tok/s (0.919x), C16 253.03 to 257.81 (1.019x), pool 2,009,216 to 2,097,152 and onboarded layers 0 to 9. One warmed launch per arm; no power-cap or thermal slowdown in timed windows. | Lossy native E4M3 target KV with per-token/head FP32 scales. Standard max generated decode: KL 0.00968 to 0.01689 (+0.00721), top-1 97.149% to 96.594% (-0.555 pp); prefill KL +0.00625, top-1 -0.716 pp. Absolute family bars pass, but paired quality and C1 default bars fail: remains opt-in. `i8` is default; drafter storage is independent. |
| `GQA_KV_CACHE`, `SWA_KV_CACHE` | Ergo | `GQA_KV_CACHE=fp8` with `SWA_KV_CACHE=fp8` (default `i8` with `SWA_KV_CACHE=i8`) | `Ergo-EXL3-K4-MC` `k6-compact`, 1 RTX PRO 6000 + 6 Sparks, `SPECULATOR=dspark`, `i6+mean` prefill / `bf16` decode replies, dev `251faaf72f79` (2026-12-15, #521): `fp8` expands `POOL_TOKENS=auto` by +1.2% with `dspark` (`1,443,776` → `1,461,056` tokens; +1.5% without drafter, `2,034,944` → `2,066,304`) and is +1.6% faster on clean cold 8K prefill (`2,267.4` → `2,304.3 tok/s`, 0 captures, 0 s thermal slowdown, `sw_power_cap` 2.0/3.0 s; decode C1/C8/C16 `45.3/120.6/163.5` `i8` vs `42.2/110.2/149.1` `fp8`, output text differs and `fp8` C8/C16 saw 31–33% CPU PSI). | Fails paired non-inferiority against `i8` on Standard-v2 generated rows (post-#838 real decode scorer, pinned `1,376,256`-token pool, `other_bytes=0`): decode KL `0.0579` (fail; confident top-1 `95.81%`) → `0.0630` (fail; confident top-1 `95.86%`; ΔKL `+0.0050`, upper95 `+0.0073`; top-1 `93.87%` vs `93.97%`, p = 0.67 — `i8` improves decode KL without bringing decode inside the 0.05 KL / 96% confident top-1 bars); prefill KL `0.0445` (pass) → `0.0603` (fail; ΔKL `+0.0158`, upper95 `+0.0212`), top-1 `94.96%` → `94.12%` (−0.84 pp, p = 5.8e-5), confident top-1 `96.52%` → `95.82%`. Only `Ergo-EXL3-K4-MC` `k6-compact` on 1 RTX + 6 Sparks was measured; `i8` is default across all Ergo checkpoints and topologies (including the vendor MXFP4 checkpoint and 2 RTX topologies, unmeasured in this run). `fp8` and `bf16` remain opt-in and `DRAFT_KV_CACHE` stays independent (`fp8` default). |
| `GQA_KV_CACHE` | Qwen dense | `GQA_KV_CACHE=i4mr` (1× RTX Qwen3.8-27B and Qwen3.5-9B only, `DECODE_ROWS <= 64`, `SPECULATOR=off` or `dspark`; default `i8` unchanged) | 1× RTX PRO 6000, 64-token RHT-128 rotated BMS pages (74,880 B/page, `SPECULATOR=off`, `DECODE_ROWS=64`, 2026-12-09 & 2026-12-13): `Qwen/Qwen3.8-27B-FP8` (3 interleaved AB/BA pairs, where Pairs 1–2 saw one 1 Hz sw-power-cap sample each, plus 2026-12-13 unthrottled 581–595 W floating-cap pair on qualification commit `f5af44a49d` / SparkInfer `eb9e8c7d`, 8,192 B `rht128-sign-tables`): expands admitted KV pool 1.767× vs `fp8` (1,484,096 to 2,622,336 tokens, +1,138,240 tokens, matching `i4m`) at 0.9954× paired-median decode speed (-0.46%; 2026-12-13 clean 0.00 s throttle/power-cap pair: 52.48 vs 52.80 tok/s, 0.9939× vs `fp8`, 0.9987× vs `i4m`, output text differs vs `fp8`); Standard-v2 generated rows pass strict tier and 0.005 paired non-inferiority vs `fp8` (decode top-1 0.981218, loss +0.002167, u95 +0.004086 <= 0.005, KL 0.003782, PPL 1.316433; cuts decode top-1 loss vs `fp8` by 52.6% and decode KL by 15.9% vs `i4m`); `spec == decode` with dSpark passes (204 drafted tokens exact); exhaustive 64/64 client & physical submitted decode widths (`1..=64`; physical-width tracing via `verify.dense_submissions` ran on private qualification commit `f5af44a49d`), coalesced `N=40` (`PREFIX_POINT_BOUNDARIES=2`, `min_hit=1136/1136`, `max_sub_w=40`, 40/40 exact), and `PREFIX_POINT_BOUNDARIES=0` cold control (`hit=0`) all pass. `Qwen/Qwen3.5-9B` (3+3 interleaved pairs, 0.00 s thermal/power-cap slowdown across all 15 launches, 4,096 B `rht128-sign-tables`): expands admitted KV pool 1.8284× vs `i8` (4,356,672 to 7,965,568 tokens, +3,608,896 tokens) and 1.7738× vs `fp8` (4,490,688 to 7,965,568, matching `i4m`) at 0.9862× paired-median decode speed vs `i8` (-1.38%) / 0.9807× vs `fp8` (-1.93%) / 0.9934× vs `i4m`; Standard-v2 generated decode passes strict tier and 0.005 paired non-inferiority vs both `i8` (top-1 0.991319, loss +0.003328, u95 +0.004743 <= 0.005, KL 0.002101, PPL 1.142396; -37.8% loss vs `i4m`) and `fp8` (loss +0.001519, u95 +0.002481 <= 0.005; -57.1% loss vs `i4m`), and strictly beats `i4m` (decode top-1 loss -0.002025, u95 -0.000665 < 0, KL -23.2%); prefill passes strict tier (top-1 0.987849, KL 0.004351) and paired vs `i4m` (winning/tying KL on 20/26 windows incl. 9/9 at 8–16K), while paired prefill vs `i8`/`fp8` exceeds 0.005 on two 0–2K windows (same as `i4m`). Both pass bitwise width parity (`1..=64` + coalesced `N=40`), `other_bytes=0`, and 8 GiB host prefix spill/restore. | 4-bit rotated BMS KV (`gqa_rows-i4mr-v1` + `/rht128=` prefix identity; never cross-restores with `i4m` or K1) plus `rht128-sign-tables` (4,096 B on 9B, 8,192 B on 27B) and Option (a) BMS staging owners; disables packed prefill. Default `i8` is unchanged. 2× RTX, other dense widths, `i8:i4mr`, `DECODE_ROWS > 64`, `SPECULATOR=mtp`, and `DRAFT_KV_CACHE=i4m`/`i4mr` remain refused. |
| `GQA_KV_CACHE` | Qwen4 MoE | `GQA_KV_CACHE=i4mr` (`1..=2` RTX, `0..=8` Sparks, `DECODE_ROWS <= 64`, `SPECULATOR=auto` resolving `dflash2` on 0-Spark layouts and `off` with Sparks, or explicit `dflash2`/`off`, `DECODE_GRAPH_BUCKETS != on`; default `fp8` unchanged; MC quants accepted, unmeasured) | 1× RTX PRO 6000 (0 Sparks, `SPECULATOR=off`, `DECODE_GRAPHS=on`, `DECODE_GRAPH_BUCKETS=off`, `DECODE_ROWS=64`, 2026-12-13, measured on qualification commit `f5af44a49d` / SparkInfer `eb9e8c7d`; `#715` / `a58cf8c9` later changed chunked GDN prefill above 64 rows while `i4mr` attention and seal kernels are unchanged), `Qwen/Qwen4-35B-A3B-FP8` (64-token RHT-128 rotated K+V BMS pages, 38,016 B/page on 2 KV heads × 256, 5,120 B `rht128-sign-tables` across 10 full-attention layers, split across ranks by global HF layer index on 2× RTX): expands admitted KV pool 1.4852× vs `fp8` (4,209,664 to 6,252,288 tokens, +2,042,624 tokens, 9,848.2 vs 14,631.1 B/tok = 0.6731×, matching `i4m`); quiet-host decode and prefill speed vs `fp8` is unmeasured (the `#14286` single pair ran under unmatched host load, with `i4mr` decode at 151.77 vs `i4m` 151.67 tok/s); Standard-v2 generated rows pass strict tier on both decode (13,663 pos: top-1 0.9559 vs `fp8` 0.9611 / `i4m` 0.9553, KL 0.0168 vs `fp8` 0.0141 / `i4m` 0.0171, confident top-1 0.9867, top-3 0.9987) and prefill (12,981 pos: top-1 0.9603 vs `fp8` 0.9613 / `i4m` 0.9581, KL 0.0155 vs `fp8` 0.0137 / `i4m` 0.0159), and pass paired `i4mr` vs `i4m` non-inferiority on both decode (ΔKL −0.00023, u95 +0.00058; top-1 +0.00059) and prefill (ΔKL −0.00037, u95 +0.00053; top-1 +0.00223); passes exhaustive 64/64 client & physical submitted widths (`1..=64`; physical-width tracing via `verify.dense_submissions` ran on private qualification commit `f5af44a49d`), multi-turn coalesced `N=40` (`max_sub_w=40`, 40/40 exact), G9 8 GiB host spill/restore (65,847,296 B post-evict restore exact, `other_bytes=0`), and G10 `N=1` vs `N` boundaries (`64/65/128/8192`). On `1× RTX` and `2× RTX` (`0` Sparks, 2026-12-14, `#788`), `i4mr` + DFlash2 (`SPECULATOR=auto` and explicit) passes `10/10` bitwise `spec == decode` lossless qualification with `other_bytes=0` and `0` steady-state graph captures; quiet-host throughput and Spark `i4mr` lossless/throughput remain unmeasured. | 4-bit rotated K+V BMS pages (`gqa_rows-i4mr-v1` + `/rht128=` prefix identity; never cross-restores with `i4m` or K1) plus 5,120 B `rht128-sign-tables` (per-rank global HF `layer_idx` tables on 2× RTX) and Option (a) BMS staging owners; reuses base `i4m` sealers; exact-row decode (`DECODE_GRAPH_BUCKETS=on` refused, `auto` resolves to `off`); disables packed prefill; `SPECULATOR=auto` resolves to cold DFlash2 (`dflash2`, clamped to `63 - p mod 64` per verify round with post-accept seal and rejected-draft rollback) on qualified `1..=2` RTX / `0`-Spark layouts (refusing a missing drafter checkpoint with its download command rather than silently serving `off`) and resolves to `off` on Spark-expert layouts (`1..=8` Sparks, never selecting native MTP), while explicit `SPECULATOR=dflash2` is accepted across `1..=2` RTX and `0..=8` Sparks using its independent `DRAFT_KV_CACHE` (`fp8`, `bf16` or `i8`) ring. Default `fp8` is unchanged. MC quants and compact views are accepted, unmeasured. `qwen4` FlashNext `i4mr`, `i8:i4mr`, `DECODE_ROWS > 64`, `SPECULATOR=mtp` (RFC #402 C2), and `DRAFT_KV_CACHE=i4m`/`i4mr` remain refused. |
| `GQA_KV_CACHE` | MiniMax | `GQA_KV_CACHE=i4mr` (`DECODE_ROWS <= 64`; default `fp8` unchanged) | 1× RTX PRO 6000 + 3 Sparks, `MiniMaxAI/MiniMax-M3.1-Flash` (64-token RHT-128 rotated K+V BMS pages, 19,520 B per plane on 4 KV heads × 128 vs 33,792 B `fp8`, 30,720 B `rht128-sign-tables` across 60 layers / 15,360 B per 30-layer Layers rank, `DECODE_ROWS <= 64`, 2026-12-10): passes G8 batch-width invariance (`4/16` vs `1`), bundled dSpark `spec == decode` bitwise exact (194 drafted tokens), G9 bounded host prefix spill/restore (`2,794/2,794` exact, 133,232,640 B restored, `other_bytes=0`), G10 `N=1` vs `N` boundaries (`256/257/320/8192`), and generated-row fidelity `verdict()` vs `fp8` (12,679 positions: top-1 0.9362 vs 0.9402, Δ −0.0040; KL 0.0416 vs 0.0421, Δ −0.0005). Matched G11 decode/prefill speed A/B unmeasured. | 4-bit rotated K+V BMS pages (`/rht128=` prefix identity; never cross-restores with `i4m` or K1) plus `rht128-sign-tables` and Option (a) BMS staging owners; reuses base `i4m` sealers; disables packed prefill. Default `fp8` is unchanged. `i8:i4mr`, `DECODE_ROWS > 64`, and `DRAFT_KV_CACHE=i4m`/`i4mr` remain refused. |
| `GQA_KV_CACHE` | MiMo | `GQA_KV_CACHE=i8:i4mr` (V-only RHT-128 on full layers, Flash & Pro, `DECODE_ROWS <= 64`; default `i8` unchanged) | 1× RTX PRO 6000 + Sparks, 64-token V-only RHT-128 rotated BMS pages on full-attention layers (same page size as `i8:i4m`; `rht128-sign-tables` 2,304 B on Flash 9 full layers / 2,560 B on Pro 10 full layers; zero `k_signs`; `DECODE_ROWS <= 64`, 2026-12-10): `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` (+ 2 Sparks) passes G8 (`4/16` vs `1`, DFlash2 `spec == decode` 232 drafted tokens), G9 bounded host prefix spill/restore (`2,305/2,305` exact, 38,516,544 B, `other_bytes=0`), G10 boundaries (`64/65/128/8192`) and generated-row fidelity `verdict()` vs `i8` (7,169 positions: top-1 0.9510 vs 0.9533, Δ −0.0022; KL 0.0237 vs 0.0205, Δ +0.0032); `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` (+ 6 Sparks) passes G8 (`4/16` vs `1`, DFlash2 `spec == decode` 218 drafted tokens), G9 bounded host prefix spill/restore (`2,306/2,306` exact, 75,359,360 B, `other_bytes=0`), and G10 boundaries & `other_bytes=0`, while generated-row fidelity vs `i8` (8,786 positions: top-1 0.9462 vs 0.9580, Δ −0.0118; KL 0.0301 vs 0.0203, Δ +0.0098) fails `verdict()`. Matched G11 speed A/B unmeasured. | 8-bit K / 4-bit V-only rotated BMS pages (`/rht128=` prefix identity; never cross-restores with `i8:i4m` or K1) plus `rht128-sign-tables` and Option (a) BMS staging owners; reuses base `i8:i4m` sealers; exact-row decode (`DECODE_GRAPH_BUCKETS=on` refused, `auto` resolves to `off`); disables packed prefill; SWA rings and drafter stay unrotated. Default `i8` is unchanged. Full K+V `i4mr` (192-dim keys), `DECODE_ROWS > 64`, and `SWA_KV_CACHE`/`DRAFT_KV_CACHE` `i4m`/`i4mr` remain refused. |
| `GQA_KV_CACHE` | LFM3 | `GQA_KV_CACHE=i8:i4m` or `i4m` (full layers, `DECODE_ROWS <= 64`, `DECODE_GRAPH_BUCKETS != on`; default `fp8` unchanged; `SWA_KV_CACHE=fp8` unchanged) | 1× RTX PRO 6000 (0 Sparks, `SPECULATOR=off`, `DECODE_GRAPHS=on`, `DECODE_ROWS=64`, 2026-12-15, `#413`), `LiquidAI/LFM3-1.7B-NVFP4` (6 full-attention layers, 4 KV heads × 128 on TP1 / 2 KV heads × 128 per GPU on TP2; 64-token BMS pages: `i8:i4m` 53,312 B/page, `i4m` 38,016 B/page): expands `POOL_TOKENS=auto` admitted KV pool `1.2677×` for `i8:i4m` (`15,525,696` to `19,682,496` tokens, `+4,156,800` tokens, `5,017.5` vs `6,360.3 B/tok` = `0.7889×`) and `1.7779×` for `i4m` (`15,525,696` to `27,603,072` tokens, `+12,077,376` tokens, `3,578.2` vs `6,360.3 B/tok` = `0.5626×`). Matched interleaved G11 speed (0.0 s thermal/power-cap slowdown, output text differs vs `fp8` so not like-for-like): 12×256-tok pair (`gpu0`, moderate host load 43.6–77.5) measures `i8:i4m` `549.10` vs `564.35` tok/s (`0.9730×`) and `i4m` `545.97` vs `564.35` (`0.9674×`); 3 interleaved AB/BA/AB pairs (`gpu1`, heavy build host load 111.6–208.8) measure paired median `0.9605×` (`i8:i4m`) and `0.9387×` (`i4m`). Full-tier 64-window generated-row fidelity (23,303 positions, full-vocabulary vs BF16 teacher; raw `verdict()` stays `Info (calibrated W4A4)` across every KV pair): `i8:i4m` beats `fp8` on decode (top-1 `93.28%` vs `93.26%`, KL `0.04569` vs `0.04648`, paired ΔKL `−0.00079`, u95 `+0.00074 <= 0.005`, top-1 loss `−0.00026`, u95 `+0.00237 <= 0.005`) and clears 0.005 paired non-inferiority on prefill (top-1 `92.87%` vs `93.09%`, KL `0.04655` vs `0.04695`, ΔKL `−0.00040`, u95 `+0.00109`); `i4m` clears 0.005 paired KL non-inferiority vs `fp8` on both decode (top-1 `92.90%`, KL `0.04824`, ΔKL `+0.00176`, u95 `+0.00354`) and prefill (top-1 `93.08%`, KL `0.04870`, ΔKL `+0.00175`, u95 `+0.00329`), strictly beating K1 `i4` (`0.05056` decode / `0.05035` prefill) on decode KL (`−0.00232`, u95 `−0.00074 < 0`, cutting KL loss vs `fp8` by 56.9%) and prefill top-1 (`+0.43 pp`) & KL (`−0.00165`, u95 `−0.00034 < 0`). Passes G8 batch-width invariance (`4/16/64` vs `1` exact, 0 steady-state graph captures on 22 prewarmed execs), G9 4 GiB host spill/restore (`other_bytes=0`, byte-exact vs chunk-1), and G10 `N=1` vs `N=4` boundaries (`64/65/128/8192`, `other_bytes=0`, zero leak). TP2 (`2× RTX`) is wired and unmeasured. | 64-token unrotated BMS pages on the 6 full-attention layers (`lfm3_gqa_shortconv_bms_v1` prefix identity; never cross-restores with K1/FP8), charging named Option (a) owners (`kv bms open pages`, `kv bms launch rows`, `kv bms seal list`); exact-row decode graphs (`DECODE_GRAPH_BUCKETS=on` refused, `auto` resolves to exact-row); disables packed prefill; SWA-256 rings keep `SWA_KV_CACHE`. Default `fp8`/`fp8` is unchanged. Rotated `i4mr`/`i8:i4mr`, `SWA_KV_CACHE=i4`/`i4m`/`i4mr`, and `DECODE_ROWS > 64` remain refused. |
| `MLA_KV_CACHE` | GLM Flash, Kimi K3, Hy4 | GLM Flash: `MLA_KV_CACHE=bf16`, `i8` or `i4`, or the opt-in BMS pages `i4m` (unset = `fp8`); Kimi K3 / Hy4: `MLA_KV_CACHE=bf16`, `i8`, `i8:i8`, `i4` or `i4:i8` (unset = `fp8`); Hy4 also `i4m`, `i4m:i8` (BMS pages: one RTX, or two with ContextSplit) | Stores the MLA layers' latent KV records (and Hy4 DFly2's recall records) in the named format. No speed, memory or quality effect is claimed. Record bytes are in [Attention and KV](#attention-and-kv). | Changes the KV records attention reads. Kimi integer KV refuses untested setups (`DECODE_ROWS > 64`, 2-RTX `ATTENTION_PLACEMENT=heads`/`layers`, 1-RTX K3 dense, K3 `original` BF16 core). Hy4 has no `layers` executor. On two RTX GPUs integer MLA KV allows `heads` except for BMS and requires `TP2_DFLASH=on` when drafting. Integer `heads` emits `[UNQUALIFIED_WORK]` pending GPU verification. |
| `SWA_KV_CACHE` | Inkling, Inkling Mini | `SWA_KV_CACHE=fp8` (default `i8`) | Each local ring row holds E4M3 K/V and 16 FP32 scales in 2,112 bytes across all heads (2,144 for `i8`). Speed and quality are unmeasured. | Small TP1 and TP2, Mini TP1. Mini BMS pages require `SWA_KV_CACHE=i8`. |
| `DRAFT_KV_CACHE` | Inkling, Inkling Mini | `DRAFT_KV_CACHE=i8` (default `fp8`) | Stores unsigned group64 K/V planes with FP16 scales. Each token uses 2,144 bytes per layer for eight 128-dimensional heads. | Inkling bundled dSpark and Mini DFlash2. |
| `DRAFT_KV_CACHE` | Kimi K3 | `DRAFT_KV_CACHE=bf16` or `i8` (`i8`: MLA DFlash2 only; unset = `fp8`) | Stores Kimi MLA DFlash2 drafter rings in the named format. No speed, memory or quality effect is claimed. Record bytes are in [Attention and KV](#attention-and-kv). | Changes draft KV records. Block dSpark takes `fp8`/`bf16` only. Kimi integer KV refuses untested setups (`DECODE_ROWS > 64`, 2-RTX `ATTENTION_PLACEMENT=heads`/`layers`, 1-RTX K3 dense, K3 `original` BF16 core). |
| `MLA_KV_CACHE`, `SWA_KV_CACHE` | Hy4-flash | `MLA_KV_CACHE=i8:i8`, `i4`, `i4:i8`, `i4m` or `i4m:i8` (BMS pages: one RTX, or two with ContextSplit) with `SWA_KV_CACHE=i8`, or matched `fp8`/`fp8` or `bf16`/`bf16` (unset = `i8` with `SWA_KV_CACHE=i8`) | Stores DSA latent KV in the selected K1 v1 integer record and SWA-512 rings in `i8` (with `i8`/`i4`) or `i8:i8` (with `i8:i8`/`i4:i8`). Record bytes are in [Attention and KV](#attention-and-kv); `i8`/`i8` is default. | Changes the KV records attention reads. Refuses untested mixed float (`fp8`/`bf16`), mixed integer/non-integer pairs, 2-GPU `ATTENTION_PLACEMENT=heads` with BMS pages, and 2-GPU DFly2 with `TP2_DFLASH=off` for integer KV before stopping any running server. |
| `MLA_KV_CACHE` | GLM 5.3 / ML4 | `MLA_KV_CACHE=bf16`, `i8`, `i8:i8`, `i4` or `i4:i8`, or the opt-in BMS pages `i4m`, `i4m:i8` (unset = `fp8`) | Stores the MLA layers' latent KV records in the named format. No speed, memory or quality effect is claimed. Record bytes are in [Attention and KV](#attention-and-kv). | Changes the KV records attention reads. GLM 5.3 checkpoints with FP8 attention weights take only `fp8`. |
| `DRAFT_KV_CACHE` | GLM 5.3 / ML4 | Mistral Large 4 only: `DRAFT_KV_CACHE=bf16` or `i8` (unset = `fp8`) | Stores Mistral Large 4's bundled `mtp_dspark` drafter rings in the named format. No speed, memory or quality effect is claimed. Record bytes are in [Attention and KV](#attention-and-kv). | Changes draft KV records. The rings take no `i4`. Ignored with `SPECULATOR=off`. |
| `QWEN_FP8_HEAD` | Qwen4 | `QWEN_FP8_HEAD=on` (unset = BF16) | Converts the shared target/MTP head to one E4M3 backing. Historical combined measurement is in the decode row; standalone effect unmeasured. | Changes target logits; the draft reads the same head, not a separate draft-only FP8 copy. |
| `MIMO_FP8_HEAD`, `MIMO_FP8_O_PROJ` | MiMo | Set either to `on` (unset/auto = checkpoint) | Explicitly converts a BF16 target head or O projection; native FP8 stays FP8. Unmeasured. | Target-weight quantization, independent of drafter precision. |
| `GLM5_FLASH_FP8_HEAD` | GLM Flash | `GLM5_FLASH_FP8_HEAD=on` (unset/auto = checkpoint BF16 on TP1 and TP2) | Converts the shared target/draft head to E4M3 on either topology; unmeasured. `packed` is a separate exact BF16 option on one GPU. | Changes target logits; metadata-selected block-FP8 and native trellis heads ignore this setting; no second copy is created. |
| `GLM5_FLASH_KDA_FP8` | GLM Flash | `GLM5_FLASH_KDA_FP8=row128` or `channel` (unset/auto = off) | Converts BF16 KDA projections outside a metadata-selected native stage to one resident E4M3 copy; MC-selected q/k/v/o already use block FP8 and need no extra key. Prior 1 RTX + 2 Sparks, with FP8 head and drafter: C4 code 113.8 to 131.8 tok/s; MC original unmeasured. | Prior top-1 89.1% to 85.7%; six-row verify/decode KL 0.0056 to 0.0121 nat. Does not change KV dtype. |
| `FP8_PREFILL` | GLM 5.3 / ML4 | Explicit projection groups or `off` (default `auto` preserves the previous native routes) | Unmeasured. GLM 5.3 can select `mla`, `index`, `ffn`, and `experts`; ML4 can select `index` and `experts`. | Selectable W8A8 prefill routes quantize activations to FP8 instead of BF16; no weight conversion. Calibrated static W8A8 and fixed native routes are unchanged. |
| `FP8_PREFILL` (KDA groups) | GLM Flash | Add `kda-in` / `kda-o` to the default `mla,ffn`; needs FP8 KDA weights (`CORE_VIEW=fp8-compact` or `GLM5_FLASH_KDA_FP8`) | Adds W8A8 KDA prefill passes over already-FP8 KDA weights. Unmeasured. The opposite direction, `FP8_PREFILL=off` (W8A16 everywhere), costs prefill: 2× RTX PRO 6000 / 0 Sparks, DFlash2, one launch per arm, power-cap 4–7 s, no thermal slowdown (2026-11-13, #1914): K3.25-Core-FP8 8K prefill 8238→7847 tok/s (−4.8%; −2.9% in a second session), quick KL 0.0360→0.0348, top-1 95.57%→95.41%; K4-MC `fp8-compact` (all groups explicitly selected) 7957→6857 (−13.8%, host page reclaim during the run), KL 0.0226→0.0215, top-1 96.62%→96.20%. | FP8 activation quantization at prefill; never converts weights. |
| `SPARK_PREFILL_REPLY_FORMAT` | V4.1, V4, GLM 5.3 / ML4, GLM Flash, MiMo, Qwen4, Kimi K3, Step-5, Muse, Hy4-flash, Hy4, NemoChonk Nano MXFP4 | `SPARK_PREFILL_REPLY_FORMAT=fp8` or `nvfp4` (unset = BF16; release builds only) | Spark expert partials return compressed instead of BF16: fewer exchange bytes per prefill wave. Merged Spark prefill waves keep merging (EXL3, native MXFP4 and FP8 experts): the wave's expert core runs once, then each unit's own FP8/NVFP4 producer writes its rows. Unmeasured. | Reply values at FP8/NVFP4 precision instead of BF16. |
| `SPARK_DECODE_REPLY_FORMAT` | V4.1, V4, GLM 5.3 / ML4, GLM Flash, MiMo, Qwen4, Kimi K3, Step-5, Muse, Hy4-flash, Hy4, NemoChonk Nano MXFP4 | `SPARK_DECODE_REPLY_FORMAT=fp8` or `nvfp4` (unset = BF16; release builds only) | Spark expert partials return compressed instead of BF16: fewer exchange bytes per decode wave. Unmeasured. | Reply values at FP8/NVFP4 precision instead of BF16. |
| `SPARK_DECODE_REPLY_FORMAT`, `SPARK_PREFILL_REPLY_FORMAT` | Ergo | `SPARK_DECODE_REPLY_FORMAT=i8`, `i6`, `fp8` or `nvfp4` (unset = BF16); prefill `bf16`, `i8`, `i6`, `fp8` or `nvfp4` (unset = `i6` with `SPARK_REPLY_TRANSFORM=mean` on EXL3 packages with a `reply_ref` sidecar, else `i8`); `i6` on EXL3 experts only, and as prefill with `mean` unless `SPARK_REPLY_TRANSFORM=off` | Fewer reply bytes per Spark wave: `i8` 8,576, `fp8` 8,448, `i6` 6,416, `nvfp4` (row-scaled) 4,624 against BF16's 16,384 per record. `ergo-mc-k8-compact-min`, 8K prefill (2026-12-10): BF16 505, `i8` 605, `nvfp4` 797 tok/s; the default `i6` with `mean` against `i8` on a later build (2026-12-15, #18093): 2,309 against 1,807 tok/s. `i6` decode replies are unmeasured. Decode `i8` is opt-in (#591): on the same card (2026-12-11, one matched pair, code sweep C1/C4/C16) it is slower at C1, `SPECULATOR=off` 16.77/31.37/74.68 to 15.85/31.20/78.17 tok/s (−5.4%/−0.5%/+4.7%); with dSpark 20.76/34.90/78.71 to 17.90/36.42/75.28 (output text differs); spec-lossless 10/10 at C1 and C8. | Standard-v2 against BF16 replies, which before #838 scored its decode section through the prefill reply format as well, so the decode-shaped numbers here measure prefill replies: `i8` decode-shaped ΔKL −0.0003, KL upper95 0.0027, top-1 loss +0.0018 (passes the extra-optimization gate); `i6` prefill replies against `i8` (2026-12-14, `ERGO_SPARK_EXL3=rank`, one launch per arm): prefill ΔKL +0.0096, KL upper95 0.0136, decode-shaped +0.0062, 0.0102 (plain `i6` fails; the default `i6` with `mean` is under `SPARK_REPLY_TRANSFORM`); `fp8` decode-shaped KL upper95 0.0058 (fails); `nvfp4` ΔKL +0.020 to +0.026 in both phases (fails). MXFP4 experts refuse `nvfp4`. MXFP4 `i8` prefill replies **fail** the gate (`ergo-mxfp4-min`, 2026-12-11: prefill ΔKL +0.0041, KL upper95 0.0084; 8K prefill 545 to 816 tok/s, 1.50x) and are the MXFP4 default anyway by TJ's decision #214; `SPARK_PREFILL_REPLY_FORMAT=bf16` opts out. |
| `ENGRAM_WARM` | V4.1, Qwen4, Hy4-flash | `ENGRAM_WARM=on` (unset = off) | After readiness, reads mapped Engram / PLE n-gram tables into page cache on a background thread so per-token table reads hit RAM on stores with slow random reads (DeepSeek V4.1 both Engram tables; Qwen4 Flash Next & Qwen4 35B MoE PLE table; Hy4-flash all 4 FP8 Engram tables). Unmeasured. | Host page cache equal to the table bytes (about 203 GB for official V4.1, the checkpoint PLE shards for Qwen4 / Qwen4 MoE, or ~61.5 GiB across the 4 FP8 Engram tables for Hy4-flash), reclaimable; skipped when free memory is below the tables plus 16 GiB. The Qwen4 families lock their table in memory without this option when there is room (see the `ENGRAM_WARM` reference row), so it helps them only when that is refused. |

Build-time pilots require a native rebuild. Configure these options with CMake.

| CMake option | Family | Enable | Effect | Cost |
| --- | --- | --- | --- | --- |
| `CUTEAFD_ENABLE_V41_PREFILL_TMA` | V4.1 | `-DCUTEAFD_ENABLE_V41_PREFILL_TMA=ON` (default `OFF`, requires `CUTEAFD_ENABLE_V41_FP8_AOT=OFF`) | Uses two bulk TMA transfers per valid aligned FP4 key for value and scale staging. Mixed window tiles and unaligned inputs retain direct loads. | Adds an 8-byte shared barrier per CTA. Experimental, pending GPU correctness and timing checks. |

Qwen 3.8 Flash Next accepts `--decode-graph-buckets on` directly on the daemon for
qualification with the `qwen4` live AOT exports. The selected weights and KV layout
must have matching live programs on each attention owner. Target layer graphs use the
shared bucket ladder. Embedding and PLE gathers, experts, MTP and logits use live token
counts. Both `auto` and `off` select exact rows while Qwen qualification is pending.

For Qwen4 MoE FP8 with DFlash2 on one RTX and one Spark, explicit
`DECODE_GRAPHS=on` and `DECODE_GRAPH_BUCKETS=on` use a 134 MiB coordinator
graph reserve for qualification (114 MiB soft limit plus 20 MiB growth
headroom). This covers all 40 expert layers on the Spark
(`RTX_EXPERT_LAYERS=0`), vision off, FP8 KV, 64 decode rows, 16 slots, an 8192-token context,
a 2,097,152-token pool and three 2752-row prefill waves. Automatic bucket
selection keeps exact rows on this layout.

For ERNIE 5.5 Flash qualification, the six MLA-DSA layers accept
`MLA_KV_CACHE=fp8`, `bf16`, `i8:i8`, `i4` or `i4:i8` in addition to the
`i8` default. The ERNIE section lists record sizes and layer ownership.

Stored `k8-compact` and `k6-compact` views are offered by
`wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC`,
`wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC`,
`wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC-MUL1`,
`wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC`,
`wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC`,
`wrldsuksgo2mars/Inkling-2-Small-EXL3-K4-MC`,
`wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC` (retired),
`wrldsuksgo2mars/Hy4-EXL3-K4-MC` and
`wrldsuksgo2mars/Step-5-Preview-EXL3-K4-MC`; `cuteafd-mc.json` declares the
views actually present at the selected revision. Step-5 and GLM 5.3 also execute
header-native K6/K8 target cores (including vocabulary heads). Repaired MC
revisions restore native BF16 MTP core matrices in `original`; stored compact
views retain their existing K4 MTP core. MTP routed experts are unchanged.
GLM 5.3 and GLM Flash use external drafters: their unused native MTP core and
experts are neither loaded nor charged, and are not converted by `fp8-compact`.
Step-5 executes its selected MTP core in one separately charged packed arena.
ML4 stays K6-only for quantized core storage;
its FP8 original has no quantized core. Plain checkpoints support only
`original`, including checkpoints that previously accepted Flash `fp8-compact`.
GLM 5.3 MC (`2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e`) and Step-5 MC
(`aedda90d25bd02bb6520bcaf88e06e6c9bc932c4`) support `original`,
`k8-compact` and `k6-compact`. Their main release cards use `k6-compact` from
v9 on; the v7 and v8 cards use `k8-compact`. Unset `CORE_VIEW` is `original` on
every checkpoint. Standard fidelity is measured for all three views on min
(1 RTX) only; on max (2 RTX) the three views have quick fidelity checks (#1906).
With the v52e coordinator exports, GLM and Step-5 execute whole-core
`fp8-compact` as an explicit quality-affecting opt-in. Max-card measurements
and generated-row quality costs are in the optional-levers table; absolute
quality and strict lossless speculation pass, but original stays the default.
GLM leaves unselected KvB/indexer and unused native MTP unchanged. Step-5
includes selected target/MTP QKV, FFN, EH and private heads; routed experts
are never converted. Both use the shared block-FP8 head executor.
Muse MC (`cc5dc2537083177e3f02ea0b2d9dfc179d40425c`) likewise offers
`original`, `k8-compact` and `k6-compact`; separate
`muse-spark-exl3-k4-mc-{min,max}.config` examples select `CORE_VIEW=original`.
`CORE_VIEW=k6-compact` on them gives the K6 core. Muse also executes the full
`fp8-compact` view: selected q/k/v/o, optional gate, pre/post-expert projections
and the vocabulary head. Enable it explicitly with `--set CORE_VIEW=fp8-compact`;
the examples and default stay `original`. The head stores 202112 output rows,
trims to the logical 202048 vocabulary, and shares that same head with the drafter.

Muse K4 MC original versus `fp8-compact`, 2026-11-15: same frozen WIP
`4e5e0dff0`, 2 RTX PRO 6000 + 6 Sparks, DFlash2, automatic pool/onboarding,
one warmed launch per arm, no host-reclaim flags. This is the W8A16 prefill
route over FP8 weights; the shared FP8-prefill resolver in #2119 is not in this
measurement. Its A8-over-FP8 route is not measured here.

| Metric | Original | FP8 compact | Change |
| --- | ---: | ---: | ---: |
| C1 code decode, tok/s | 61.77 | 71.18 | +15.2% |
| C16 aggregate code decode, tok/s | 245.64 | 244.75 | -0.4% |
| Post-load C1, tok/s | 76.44 | 75.57 | -1.1% |
| Exact 8192-token prefill, tok/s | 3371.17 | 3199.81 | -5.1% |
| Baseline 8K prefill, tok/s | 3327.74 | 3075.49 | -7.6% |
| KV pool tokens | 2009152 | 2097152 | +88000 |
| Resident target weights, GiB (both GPUs) | 40.345 | 26.214 | -14.131 |
| Generated-row KL to official BF16 root | 0.007085 | 0.008094 | +0.001009 |
| Generated-row top-1 | 97.60% | 97.33% | -0.27 pp |

Both 1832-generated-row quick quality checks pass Mid (KL <= 0.05, top-1 >=
93%). Prompt-end and turn-end restores plus cold recompute are byte-identical;
short fresh continuation coverage is not established. Speculation emits the
same 128 greedy tokens with drafts on/off. Neither arm thermally throttled.
Baseline power-cap slowdown was 0/0 s on GPU0/GPU1 for original and 7.0/6.0 s
for FP8; busy clocks were 2723/2832 versus 2720/2830 MHz, maximum temperatures
65/70 versus 66/73 C, and minimum T.Limit headroom 30/24 versus 30/22 C.
The exact-8192 prefill point had 0/0 versus 1/1 s power-cap slowdown, with
busy clocks 2647/2726 versus 2693/2752 MHz and identical 2752-row unit shapes.
The prefill cost is retained explicitly; no A8 speedup is claimed.

MC `fp8-compact` converts the original variant's `core_tensors`, except unused GLM/GLM Flash native MTP stages. Step-5's qualified native FP8 MTP executor includes its selected non-routed MTP core; published
Flash MCs include KDA and the target head. Explicit KDA/head conversion keys apply
only beyond that metadata-selected scope. No precision lever changes KV defaults.

## How options are set

A launch reads one plain `KEY=VALUE` config file (`cuteafd.config` by default):

```sh
./run.sh --config examples/configs/glm53-exl3-k4-mc-min.config --wip SLOT
./run.sh --config my.config --set CONCURRENCY=16 --set SPARK_COUNT=4
./run.sh --config my.config --dry-run --total-capacity   # validate and print the plan
./run.sh --config my.config --dry-run --card-memory-sample coordinator.log  # plan with an earlier start's card sample
```

- Keys are `[A-Z_0-9]+`. Values are unquoted; whitespace needs quotes.
- An empty value means "unset": the default applies.
- An unknown name fails at parse (`unknown configuration key`, exit 2).
- A known name the selected family's launch path never reads fails as
  `unused configuration key: KEY` (exit 2). That is the refusal mechanism every
  `✗` in the family table below means.
- `--set KEY=VALUE` appends an override to a copy of the file, so it gets the
  same validation. `SPARK_COUNT`, `SPARK_HOSTS`, `WIP_INSTANCE`, `WIP_ROOT` and
  `API_KEY_FILE` may also come from the environment.
- `CONCURRENCY` unset is a boot-time memory derivation; all C-dependent sizes
  follow it. Set it only to pin a value.

### Ling tool arguments

Ling uses GLM-style XML for tool calls. To preserve a numeric-looking ID as
text, declare it directly in the tool's `parameters.properties`, for example
`"id": {"type": "string"}`. The parser then reads `<arg_value>123</arg_value>`
as `"123"` and preserves whitespace and literal quotes inside the tags.

The parser also recognizes string declarations through local references such
as `{"$ref":"#/$defs/id"}` and single-branch `allOf`. It does not follow
remote references or combine multiple `allOf` branches. If those are the
only indication that a value is a string, the parser trims the value and
tries JSON first. In that case, `123` becomes a number and `true` a boolean.
Only invalid JSON falls back to a string.

### Kimi Request Reasoning

Kimi thinking-off is simulated with an empty, preclosed native XTML `think`
channel followed by an open `response` channel. Assistant history likewise keeps
an empty `think` channel and drops its reasoning text when thinking is disabled.
The API advertises `supports_thinking_off: true`: generated answer bytes appear
as content, with no reasoning output. This preserves the trained channel shape;
it does not use the checkpoint encoder's direct-response-only branch. Explicit
`thinking: {"type":"disabled"}` and the supported `enable_thinking: false` aliases
select this form. Thinking-on rendering and effort selection are unchanged.

### Inkling Request Reasoning

The Inkling chat adapter reads the checkpoint's own `chat_template.jinja` and
`tokenizer_config.json`. Runtime serving qualification is tracked in #1930;
these request values do not imply that a Planned checkpoint has a serving executor.

| Request Field | Default | Values | Notes |
| --- | --- | --- | --- |
| `reasoning_effort` (Inkling) | `high` (= 0.9) | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a JSON number in `[0, 0.99]` | Native template values are 0, 0.1, 0.2, 0.7, 0.9, 0.99 and 0.99, respectively. A top-level value takes precedence over `chat_template_kwargs.reasoning_effort`; explicit thinking-off resolves to `none`. Reasoning and tool calls use native message channels. Only `<|content_model_end_sampling|>` (token 200006) ends generation; `<|end_message|>` closes a channel and is not an EOS stop. |

### PE Vision Qualification

Inkling and Step-5 use the shared bundled PE tower runtime and image admission.
Step-5 defaults to `VISION=auto`: joint admission selects a Spark-first packed
owner with RTX fallback. `VISION=off` explicitly selects text-only operation.
Inkling also defaults to `VISION=auto` for a bundled tower; use `VISION=off`
for text-only qualification (#1930).
Explicit `VISION=spark[:rank]` or `VISION=rtx[:gpu]` selects the jointly admitted packed owner;
`VISION_REPLICAS=1..8` and `MEDIA_CACHE_BYTES` use the shared media options.
Each tower has one weight arena and one scratch backing per replica; tensor
views do not add another charge. Step-5 images retain ordered local crops and
the global view with native separators; the 896x812 processor case expands to
493 feature rows plus 11 native markers (504 inserted tokens; 506 tokens in
the text/image/text boundary fixture). Audio remains unsupported.

### Inkling Serving

Inkling exposes `cuteafd serve --family inkling2` and `./run.sh --wip SLOT`
for serving on one or two RTX GPUs and 2-8 Spark expert endpoints. Standard
fidelity and Release smoke qualify the official mixed NVFP4/MXFP8 and EXL3 K4
MC original checkpoints on 1 RTX + 4 Sparks, and native MXFP8 on 1 RTX + 6
Sparks. Mixed TP4 owns and stores exactly 576 intermediate columns per rank;
no checkpoint weight padding is required. Target core, RTX-onboarded experts
and every Spark rank load in one required SparkNest push transaction.

Planner reports mark admitted configurations Serving, independent of checkpoint
repository, revision, MC view or fidelity measurement. Missing formats or native
programs still refuse with their structural cause. `RTX_GPUS=2` splits target
attention and the bundled drafter across both GPUs for every core view; the
lead owns the vocabulary head and residual stream. A matching WIP build must include the
Inkling padded-transpose load export and native expert packages.

Inkling K4 MC uses `CORE_VIEW=original|k8-compact|k6-compact|fp8-compact`.
K8 and K6 execute the stored trellis attention projections, vocabulary head
and selected recurrent drafter matrices. FP8 converts those same selected
roles from original BF16 to E4M3 with FP32 block-128 scales. Embeddings,
unselected projections, routed experts and the bundled vision tower retain
checkpoint precision. Gate and performance measurements for the compact
views are pending. The cold golden accepts the same view with `--core-view`.

`ATTENTION_PLACEMENT=auto|heads` and GPU embedding/device selection are supported;
Explicit `layers` and `context` are not implemented.
Set `AUDIO=off`; bundled vision follows `VISION=auto` and normal encoder admission. `SPECULATOR=off|dspark` defaults to `dspark`
(unset/`auto` selects the bundled drafter); explicit `off` wins and passes
`--dspark=false`. Direct serving also defaults on;
`dspark` selects the bundled recurrent-hidden block drafter (seven proposals
per eight-token block), with `DRAFT_KV_CACHE=fp8|bf16|i8` (default `fp8`).
`SPECULATOR_FP8=auto|off` leaves the drafter precision to the selected core
view; it is not a separate conversion switch. `on` refuses.
Drafter weights join the target's required push transaction in their own
admitted arena. MC original EXL3 K4 on 1 RTX + 4 Sparks passes strict cold and
warm lossless with FP8 draft KV (10/10 each, exact ids, row hashes and emitted
bytes, complete prompt-end restores). BF16 draft KV also passes strict cold and warm 10/10; emitted-speed
measurement remains pending (#2320); no speed figure is claimed here. Inkling accepts the shared
`CONCURRENCY`, `DECODE_ROWS=auto|N` (`auto` = 64, up to 128 on 1 or 2 GPUs), `POOL_TOKENS=auto|N`, `MAX_CONTEXT_TOKENS`,
`PREFIX_CACHE_ENTRIES`, `HOST_CACHE_BYTES`, KV reservation and loop-abort keys,
plus `RTX_EXPERT_LAYERS=auto|all|N`, `PREFILL_ROWS` (a multiple of 64 up to
4096), `PREFILL_WAVES` (1-3), `GPU_GRAPH_RESERVE`, its extra/cap keys and
`GRAPH_TRACE`, `GQA_KV_CACHE=i8|bf16|fp8|i8:i4|i4` (global layers) and
`SWA_KV_CACHE=i8|bf16` (local rings). `PREFILL_PACKING=unrestricted` (default)
lets queued prompts share a unit. With `PREFILL_PACKING=exact`, each request
prefills alone with the planned wave count. Global KV and local rings default to `i8`,
convolution/residual state stays F32, and prefix restores
preserve captured state exactly. Report the admitted KV
pool rather than assuming the default target fits these owners.

### Inkling 2 Mini Serving

Inkling 2 Mini (`inkling2_mini`, `inkling2_loop`) exposes `cuteafd serve --family inkling2_mini`
(`serve-inkling2-mini`), `cuteafd golden --family inkling2_mini` (`inkling2-mini-golden`), and
`./run.sh --config examples/configs/inkling2-mini-1x-rtx.config --wip SLOT` on **1× RTX (0 Sparks, TP1)**.
All 24 physical routed-expert layers stay resident on GPU 0 (native NVFP4 W4A4 layers `0..20` +
native MXFP8 W8A8 layers `20..24`), executed across 48 visits with 48 distinct KV + short-conv slots
(8 global paged slots defaulting to `i8` + 40 SWA-1024 rings defaulting to `i8`; same
`GQA_KV_CACHE` and `SWA_KV_CACHE` defaults as Inkling 2 Small). `SPECULATOR=off|dspark|dflash2` defaults to
`dflash2`; `dspark` selects the bundled 3-layer recurrent Markov drafter. `dflash2` selects
`incoai/Inkling-2-Mini-DFlash2` at revision `4f9088ea66c21f2b99ed657d1941c306b03e84d2`
(or `SPECULATOR_MODEL_ID` / `SPECULATOR_MODEL_REVISION`), sharing target embedding and head.
Both accept `DRAFT_KV_CACHE=fp8|bf16|i8` (default `fp8`). `VISION=auto|rtx|off`
admits the bundled 23-layer PE-Lang tower in its own arena, `AUDIO=off`, `DECODE_ROWS=auto|N` (`auto` = 64,
up to 128 on 1 GPU), `DECODE_GRAPHS=on|off`
controls `#2697` soft-cap per-visit exact-row CUDA graphs.
`PREFILL_PACKING=unrestricted` (default) lets queued prompts share a unit.
`PREFILL_PACKING=exact` prefills each request alone and keeps the planned waves.

Mini also accepts opt-in global `GQA_KV_CACHE=i4m|i8:i4m` through the ordinary
planner and shared serving scheduler, on a matching native role (both BMS
writer/reader families and per-page seals). The supported setup is one RTX,
zero Sparks, `SWA_KV_CACHE=i8`, `DECODE_ROWS<=64`, one page-aligned prefill
wave (64–4096 rows), `DECODE_GRAPHS=off`, `VISION=off`, `HOST_CACHE_BYTES=0`,
and `SPECULATOR=off|dspark` (bundled dSpark requires `DRAFT_KV_CACHE=fp8`).
Device prefix marks carry exact open-page staging; no host restore/spec
combination, external DFlash2, vision, rotated BMS, or graph support is implied.
Standalone direct golden does not exercise the shared scheduler BMS transaction
and refuses BMS; use the shared serving qualification harness with
[the explicit qualification config](../examples/configs/inkling2-mini-bms-qual.config).
The ordinary default remains i8, and no BMS performance or fidelity
promotion is claimed.

For G9 qualification only, the harness sets `CUTEAFD_PRIVATE_MINI_G9=1` on
a Mini WIP built with `dev-mini-bms-host-qualification`. It compares the
device-only arm against a 4 GiB host cache with speculation off, four
sequences, 4096 context tokens, an 8192-token pool, 64-row decode and prefill,
four entries and a 2 GiB mark budget. Synchronous state reads invalidate timing.

### Hy4-flash Serving

Hy4-flash (`hy4_flash`, `hy_v4_flash`) exposes `cuteafd serve --family hy4_flash`
(`serve-hy4f`) and `./run.sh --wip SLOT` on one or two RTX GPUs with `0..=6`
Spark expert peers (#2478). `DECODE_ROWS=auto` resolves to 64; plan and serve
refuse larger budgets because the Hy4-flash split-K decode exports cover at
most 64 rows on either topology. Scratch is charged for the resolved budget.
Routed LatentMoE layers use MUL1 EXL3 (`hy4f:exl3-k45-mul1`), or the native FITQ 2.0 slot programs for the
codes of a FITQ 2.0 package (`hy4f:exl3-k<codes>-fitq`). Release builds newer than v9.0.0 have the
programs of slot class X, which holds every expert code. A package runs the programs of the smallest class that holds
its codes, and a build without that class refuses it by the package's name. In a slot, `./wip.sh --config CONFIG`
picks the programs from
the package, and `CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES` / `CUTEAFD_WIP_EXPERT_FAMILIES` name them by hand
([how to start one](models/hy4_flash.md#fitq-20-package)). FITQ 2.0 experts run on 1 or 2 RTX with 0 or 1 to 8
Sparks (automatic Spark selection uses the default auto counts 1, 2 or 4; explicit `SPARK_COUNT=3|5|6|7|8` runs and emits `[UNQUALIFIED_WORK]`) and decode in INT8 by default ([`EXL3_DECODE`](#fitq-int8-decode)). From a package in SparkNest the cards
receive their core and experts by push and the Sparks receive their experts by push. Both read other packages from the mount.
`EXPERT_USAGE=on` (default) counts the canonical rank-0 routes, including Spark
routes but excluding graph startup and TP2 replicas; `off` omits its owners.
`CONSOLE_TEXT=off` disables console token text even for unlocked viewers.
`L2_PREFETCH=auto|off|MiB` defaults to `auto` (3/4 of the runtime device L2) and warms the next layer's weights (or head) during single-unit Spark decode/verify exchanges.
`DECODE_GRAPH_BUCKETS=on` keys the decode/verify sections on the zero-waste ladder (local EXL3 experts stay in exact-row sections); unset/`auto` and `off` keep exact-row graphs because those expert sections cost about 7% of C16 decode on 2 RTX (#648).
The checkpoint's `engram_fp8_embedding` decides which Engram rows are read; there is no option and no fallback. `true`
(Hy4-flash): FP8 tables only (`engram-fp8-layer-*-part-*.safetensors`, 100-byte strided
E4M3 + F32 scale rows declared in `cuteafd-mc.json` or a FITQ 2.0 package's `cuteafd.json`). `false` (Hy4.1-flash): the
checkpoint's own BF16 tables, 192 bytes a row and unrounded; FP8 tables beside them are ignored. Checkpoints
lacking the rows their config asks for are refused by name in plan, serve and golden. All four Engram
layers (`[1, 11, 21, 31]`) read ahead from request admission (prefill) and immediately
when candidate tokens exist (decode/verify) onto the shared `mapped_table::lookahead`
planner and per-layer bounded `RowCache`s, with background gather (and FP8→BF16 decode)
overlapped with earlier GPU layers.

`CORE_VIEW=original|k8-compact|k6-compact|fp8-compact` selects the dense-core
view (`original` default; `k8-compact` and `k6-compact` use stored trellis cores;
`fp8-compact` converts the original BF16 core tensors at load with block-128
FP8). `MLA_KV_CACHE` defaults to `i8` (with `SWA_KV_CACHE=i8`) for absorbed
MLA KV (the RoPE key stays BF16) and keeps the FP8 indexer key cache default.
Integer KV (`HY4_FLASH_K2_MLA_KV_SERVING`) serves four pairs with
`SWA_KV_CACHE=i8`: `MLA_KV_CACHE=i8` (default; stores DSA `i8` 672 B/tok, SWA `i8` 672
B/row), `MLA_KV_CACHE=i8:i8` (stores DSA `i8:i8` 608 B/tok, SWA `i8:i8` 608
B/row), `MLA_KV_CACHE=i4` (stores DSA `i4` 416 B/tok, SWA `i8` 672 B/row), and
`MLA_KV_CACHE=i4:i8` (stores DSA `i4:i8` 352 B/tok, SWA `i8:i8` 608 B/row); the
SWA-512 ring always inherits `MLA_KV_CACHE`'s RoPE precision. Non-integer
options are matched `MLA_KV_CACHE=fp8` with `SWA_KV_CACHE=fp8` and
`MLA_KV_CACHE=bf16` with `SWA_KV_CACHE=bf16`; mixed float `fp8`/`bf16` is
untested and refused. Untested mixed
float (`fp8`/`bf16`), mixed integer/non-integer pairs (such as `i8`/`bf16`,
`i4`/`bf16`, `fp8`/`i8` or `bf16`/`i8`),
`SWA_KV_CACHE=i4`, missing integer programs, 2-GPU `ATTENTION_PLACEMENT=heads` with BMS pages,
and 2-GPU DFly2 with `TP2_DFLASH=off` for integer KV are refused by launcher,
planner and server before stopping any running service. The launcher and
planner treat an unset `SWA_KV_CACHE` as `i8`, so matched float formats (`fp8`
or `bf16`) need both `MLA_KV_CACHE` and `SWA_KV_CACHE` set. Without
`--swa-kv-cache`, a direct `serve-hy4f` uses the MLA format for the ring
instead: it accepts `i8`, `i8:i8`, `fp8` and `bf16`, but refuses `i4` and
`i4:i8`.
`ATTENTION_PLACEMENT=auto` selects whole layers
on one RTX GPU and `context` (ContextSplit, parity-owned DSA KV/index pages with
no DSA KV replication and head-split SWA-512) on two RTX GPUs; explicit
`ATTENTION_PLACEMENT=heads` replicates DSA KV and index pages on both GPUs.
It accepts BF16, FP8 and the four non-BMS integer pairs above. Integer KV with
`heads` emits `[UNQUALIFIED_WORK]` pending two-RTX verification. BMS pages
require `context` on two GPUs. `serve-hy4f` refuses `layers`. `EMBEDDING=gpu` is required
(`host` refuses). `VISION=auto` (default) serves the checkpoint's bundled
27-layer ViT (`vit.*`, 0.87 GiB packed BF16 arena plus admitted scratch) from
the jointly admitted owner: an RTX GPU, or `spark[:rank]` replicas when every
expert layer is onboarded; `VISION=rtx[:gpu]|spark[:rank]|off`,
`VISION_REPLICAS` and `MEDIA_CACHE_BYTES` use the shared media options.
Images follow Tencent's serving processor (SGLang `smart_resize`, 32-pixel
cells, 64x64 to 2048x2048 pixels, bicubic, mean/std 0.5): a `h x w` patch grid
becomes `h/2 * (w/2 + 1)` image rows, the checkpoint's `image_newline` closing
each merged row, with interleaved 3D M-RoPE positions. Up to eight images
encode in one batched tower pass. `AUDIO` accepts `auto` or `off` and starts
none. `SPECULATOR=auto` (default) uses the checkpoint's bundled five-stage
DFly2 on every layout, with or without Sparks, including two-RTX `context`
(default) and explicit `heads`. `SPECULATOR=dfly2` names it explicitly. It reuses committed target MLA KV
and compressed-indexer recall; a fully restored prefix takes one target-only
round before proposing. Proposals batch across requests; rank-local draft and
verify sections graph exact live rows. Recall gathering, metadata uploads and
TP2 head handoff remain eager. `SPECULATION_TRACE` uses the shared speculation trace.
Stored K8/K6 views load the bundled K8 MUL1 linears, except KV-B, which follows
the target's absorbed-BF16 layout. `SPECULATOR=off` admits no drafter storage. Hy4-flash uses the shared `DECODE_ROWS` budget
(up to 64 target rows, including anchors; `auto` is 64).
The minimum layout is one RTX PRO 6000 with no Sparks. In the original-core test, with the
bundled drafter enabled, its measured pool is 538,368 tokens (754,944 with the
drafter off, same 512 MiB graph reserve and KV cap). Both clear the 262,144-token
context floor. This layout intentionally falls short of the 2,097,152-token soft
placement target even without the drafter; it does not add a Spark to reach it.
`PREFILL_PACKING=unrestricted` (default) allows queued prompts to share a unit.
With `PREFILL_PACKING=exact`, Hy4-flash prefills each request alone and keeps
the configured wave count. BMS pages always prefill one request at a time.
`RTX_EXPERT_LAYERS=auto|all|N`, `PREFILL_ROWS`, `PREFILL_WAVES` (1–3),
`POOL_TOKENS`, `MAX_CONTEXT_TOKENS`, `CONCURRENCY`, `PREFIX_CACHE_ENTRIES`,
`HOST_CACHE_BYTES`, `GPU_GRAPH_RESERVE` and `GRAPH_TRACE` follow the shared
contracts. All Hy4-flash graph sites (`hy4_flash.section`) are rank-local: under
`GRAPH_PREWARM=on` (default), startup pre-captures reachable exact-row target
widths (`1..=min(DECODE_ROWS, CONCURRENCY × (draft_depth + 1))`) and DFly2 draft
counts (`1..=CONCURRENCY`) without executing kernels (`GRAPH_PREWARM=off` defers
to lazy capture on first use). On TP1 Spark DSA layers, startup prewarm covers
short-context `DsaPre` (`<= 2,048` tokens); long-context `DsaPreScored`
(`> 2,048` tokens) captures lazily on first use while SWA, `DsaSparkPost`,
local/TP2, `Tail`, and DFly2 sections stay prewarmed at every context length.
SWA sections pad `swa_cu_seqlens` and `swa_seqlens` to `min(rows, CONCURRENCY)`,
so every graph key depends only on exact width (no longer on sequence count). Every layout charges its
full-card (C1..C16, DFly2 on) working set, which is the startup prewarm arena:
initial donor pressure and the charged hard cap are 942/946 MiB on 1 RTX
(measured W1 784 MiB), 1,172/1,176 and 1,138/1,142 MiB by rank on 2 RTX (W1
976/948 MiB), 918/922 MiB on 1 RTX with Sparks (W1 764 MiB with onboarding,
658 MiB without), and 1,704/1,760 and 1,608/1,660 MiB on 2 RTX with Sparks
(W1 1,420/1,340 MiB, growth 28/26 MiB, measured before the sequence count left
the SWA keys). The 1 RTX and 2 RTX rows measured 0 captures, 0 evictions and 0
eager runs over two C1..C16 passes.
`GPU_GRAPH_RESERVE` overrides the hard cap; extra/cap overrides are not
supported for working-set layouts. Donors are used only under pressure by default.
Exact prefix restores preserve SWA ring banks, DSA
KV/indexer pages and the Engram rolling token tail byte-identically.

### Hy4 Serving

Hy4 (`hy4`, `hy_v4_vl`) exposes `cuteafd serve --family hy4` (`serve-hy4`) and
`./run.sh --wip SLOT` on one or two RTX GPUs with Spark expert peers (#2550).
`cuteafd plan --spark-range` reports `N_min=4`, `N_max=8` declared for the
347.40 GiB K4 MUL1 routed experts, with 4–6 Sparks executable today and 7–8
Sparks lacking an executable package. `DECODE_ROWS=auto` resolves to 64; plan and serve refuse
larger budgets because the Hy4 split-K decode exports cover at most 64 rows per
step. Routed direct-MoE layers use MUL1 EXL3 (`hy4:exl3-k45-mul1`, 77 routed
layers, 256 experts top-8, `swiglu_limit=10.0`). `EXPERT_USAGE=on` (default)
counts canonical rank-0 routes, including Spark routes; `off` omits its owners.
`CONSOLE_TEXT=off` disables console token text even for unlocked viewers.
`L2_PREFETCH=auto|off|MiB` defaults to `auto` (3/4 of the runtime device L2) and warms the next layer's weights (or head) during single-unit Spark decode/verify exchanges.
`DECODE_GRAPH_BUCKETS` unset/`auto` keys the decode/verify sections on the zero-waste ladder and charges the bucketed graph census (#648); `off` keeps exact-row graphs.

`CORE_VIEW=original|k8-compact|k6-compact|fp8-compact` selects the dense-core
view (`original` default; `k8-compact` and `k6-compact` use stored MUL1 trellis
cores; `fp8-compact` converts the original BF16 core tensors at load with
block-128 FP8). `MLA_KV_CACHE=fp8|bf16|i8|i8:i8|i4|i4:i8` defaults to `fp8` for
absorbed DSA MLA KV (and bundled DFly2 recall) and keeps the FP8 IndexCache
default (21 full layers, 57 shared layers); opt-in integer records
(`HY4_K2_MLA_KV_SERVING`) require installed integer programs. On two RTX GPUs
they require either `SPECULATOR=off` or DFly2 with `TP2_DFLASH=on`.
The launcher checks these requirements before stopping a running service.
BF16 and FP8 also allow `TP2_DFLASH=off` with DFly2.
`ATTENTION_PLACEMENT=auto` selects whole layers on one RTX GPU and `context`
(ContextSplit, parity-owned DSA KV/index pages with zero KV replication) on two
RTX GPUs; explicit `ATTENTION_PLACEMENT=heads` opts into replicated-KV
head-split for BF16, FP8 and non-BMS integer records. Integer head-split
emits `[UNQUALIFIED_WORK]` pending GPU verification. Plan and serve reject
`layers` for every KV format because both ranks must execute every layer.
`EMBEDDING=gpu` is required
(`host` refuses). `VISION=auto` (default) serves the checkpoint's bundled
40-layer ViT (`vit.*`, 649 BF16 tensors, 2.30 GiB packed arena plus 0.33 GiB
admitted scratch) from the jointly admitted owner (Spark-first on `spark:0` in
the 4- and 6-Spark layouts, costing zero coordinator KV tokens);
`VISION=rtx[:gpu]|spark[:rank]|off`, `VISION_REPLICAS` and `MEDIA_CACHE_BYTES`
use the shared media options. `AUDIO` accepts `auto` or `off` and starts none.
`SPECULATOR=auto` (default) enables the checkpoint's bundled 5-layer DFly2
drafter (taps `[61, 65, 69, 73, 77]`, block size 7) on every layout, including
1× RTX + Sparks and 2× RTX + Sparks (with automatic TP2 drafter splitting).
`SPECULATOR=dfly2` names it explicitly; `SPECULATOR=off` admits no drafter
storage. Stored K8/K6 views load the bundled K8/K6 MUL1 linears, except KV-B,
which converts to the target's absorbed-BF16 layout at load. `SPECULATION_TRACE`
uses the shared speculation trace.

`RTX_EXPERT_LAYERS=auto|all|N`, `PREFILL_ROWS`, `PREFILL_WAVES` (1–3),
`PREFILL_PACKING=unrestricted|exact`, `POOL_TOKENS`,
`MAX_CONTEXT_TOKENS`, `CONCURRENCY`, `PREFIX_CACHE_ENTRIES`,
`HOST_CACHE_BYTES` and `GRAPH_TRACE` follow the shared contracts. The default
`unrestricted` lets eligible prompts share a unit. `exact` prefills each request
alone and keeps the planned waves. Requests using BMS pages always prefill alone. Exact prefix
restores are pages-only (`MarkStore::None`) with host-tier paging, so `PREFIX_CACHE_MARK_MIB`
only counts for the marks of a BMS launch's open pages.

Full Hy4 (`hy_v4_vl`, not Hy4-flash) uses rank-local decode graphs
(`hy4.section`) keyed by the exact verify width (and DFly2 draft count/stage),
pre-captured at startup without executing kernels when `GRAPH_PREWARM=on`
(`off` captures lazily on first use). On TP1 Spark full-indexer `DsaSpark`
layers, startup prewarm is scoped to the base short-context page-table bucket
(`decode_page_stride`, up to 64 pages / 4,096 tokens) to stay within the
single-RTX working-set reserve without evicting base widths; contexts above
4,096 tokens capture their larger page-table bucket lazily while shared-indexer
(`table_width = 0`), local/dense, TP2 ContextSplit, `Tail`, and DFly2 sections
stay prewarmed at every context length. With DFly2, rows 1..64 are
live; the earlier no-drafter census (rows 1..16, W1 160/164/158 MiB) thrashed.
The full-card census below (K8 compact, FP8 KV, DFly2, C1..C16 over two passes,
measurement-only 4 GiB reserve) evicted nothing and ran pass 2 without captures;
W1 is its charged high-water and growth half the pass-2 margin.

| Layout | W1 / step / capture (MiB) | Initial soft / charged hard (MiB) |
| --- | ---: | ---: |
| 1 RTX + 4 Sparks, whole | 966 / 2 / 2 | 1,160 / 1,164 |
| 2 RTX + 6 Sparks, context, rank 0 | 1,436 / 12 / 12 | 1,724 / 1,748 |
| 2 RTX + 6 Sparks, context, rank 1 | 1,446 / 12 / 12 | 1,736 / 1,760 |

The shared working-set rule sets the soft cap and growth headroom; donors
are used only under pressure. `GPU_GRAPH_RESERVE` overrides the exact hard
cap; the extra/cap keys do not apply to measured working-set layouts.
Other layouts retain the zero-base policy and can opt in with an explicit
reserve. The K4 MC checkpoint does not fit either zero-Spark RTX layout.

### GLM-5.4 Serving

GLM-5.4 (`glm54`, `glm_loop`) runs from FITQ 2.0 packages with `./run.sh --wip SLOT` or `cuteafd serve-glm54`, on 1 or 2
RTX PRO 6000 with 1 to 8 Sparks (2 or 4 automatic; explicit `SPARK_COUNT` for 1, 3, 5, 6, 7 or 8 emits `[UNQUALIFIED_WORK]`). Both packages have run with real weights on 1 and 2 RTX; [its page](models/glm54.md) says what has been tested,
which layouts fit and why. These settings differ from the shared ones or have a limit:

| Setting | Default | Accepted |
| --- | --- | --- |
| `SPARK_COUNT` | set by the layout (2 or 4 automatic) | 1 to 8 (unmeasured counts emit `[UNQUALIFIED_WORK]`) |
| `ATTENTION_PLACEMENT` | `auto`: whole layers on one RTX, `context` on two | `heads` and `layers` are refused on two RTX |
| `EXL3_PREFILL` | `auto`: INT8 in the core and the experts | `int8`; `core:exact` runs the core in 16 bits |
| `EXL3_DECODE` | `auto`: INT8 in the core and the experts | `int8`; `core:exact,rtx:int8` runs the core in 16 bits |
| `MLA_KV_CACHE` | `fp8` | `fp8`, `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8`; `i4m`, `i4m:i8` on one RTX with `DECODE_GRAPHS=off` and `PREFILL_WAVES=1` (their default) |
| `DRAFT_KV_CACHE` | `fp8` | `fp8`, `bf16`, `i8` |
| `SPECULATOR` | `auto`: `Inferact/GLM-5.4-DFlash2` | `auto`, `dflash2`, `off` |
| `DRAFT_CONTEXT_SLOTS` | `max(20, DRAFT_SEQUENCES, ceil(5/4 × concurrency))` | at least `CONCURRENCY` when speculating (each concurrent request uses its own state slot as its drafter ring slot; smaller values are refused at start-up) |
| `DECODE_ROWS` | 64 | up to 128; up to 64 with `i4m` and `i4m:i8` KV |
| `DECODE_GRAPHS` | `off` | `off`, `on` |
| `GRAPH_TRACE` | off | Absolute path in an existing directory. Writes a schema-2 snapshot per coordinator GPU with decode, verify and DFlash2 graph activity. |
| `EXPERT_USAGE` | `on` | `on`, `off`; layers that run twice count in one row, see [its page](models/glm54.md#use-of-the-experts) |
| `EMBEDDING` | `gpu` | `gpu` |
| `PREFILL_PACKING` | `unrestricted` | Short prompts can share one prefill unit on one or two RTX cards. On two cards their histories must fit each card’s staging space. `exact` prefills one request at a time. |
| `PREFIX_POINT_BOUNDARIES` | `auto`: the start of the first user message and one message boundary | `auto`, `0`, `1`, `2`, see [Attention and KV](#attention-and-kv) |
| `SPARK_PREFILL_REPLY_FORMAT` | BF16 | `bf16`: INT8 prefill adds the experts up inside its own program, so there is no row to compress |
| `FITQ2_NATIVE_NON128` (`--fitq2-native-non128`) | `off` | `off`, `on`: opt-in native packed `kv_a` (`plain8 rot_out=64`) and `fq6` vision GEMMs forwarded by `run-family.sh` to plan, serve, and Spark `expertd-native`; requires `CUTEAFD_WIP_FITQ2_NON128_AOT=ON` and `CUTEAFD_WIP_FITQ2_VISION_AOT=ON` (`-DCUTEAFD_ENABLE_FITQ2_NON128_AOT=ON` / `-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=ON`); live SM120/SM121 GPU verification outstanding ([Optional performance levers](#optional-performance-levers)) |
| `SPARK_DECODE_REPLY_FORMAT` | BF16 | `bf16`, `fp8`, `nvfp4`; the last two with release builds only, not measured |

The experts have no 16-bit programs, so a setting that asks for them in 16 bits is refused.

With graphs enabled, each card uses the largest GLM-5.4 working set from the calibration runs for its RTX count and rank.
The table shows the SM120 measurements at 64 rows and the resulting limits in MiB.
Growth is the largest settled step observed by the graph cache. The initial margin is twice that growth.

| RTX count | Measured layout | Warm arena | Growth | Soft cap | Hard reserve |
| --- | --- | --- | --- | --- | --- |
| 1 | K4 with 4 Sparks | 242 | 34 | 338 | 406 |
| 2 | K4 with 4 Sparks | 418 / 416 | 56 / 56 | 530 / 528 | 642 / 640 |

K3 with 2 Sparks uses the same 406 MiB one-card reserve because its long-context trace covered only single-row requests.
Above 64 rows the planner scales the arena and step allowance with the row budget while keeping the margin fixed.
At 128 rows, two cards reserve 1,172 / 1,168 MiB, down from 1,192 MiB on the second card.
In a later 64-row K4 replay with four Sparks, the arenas at startup were 246 MiB on one card and 410 / 414 MiB on two.
Both layouts matched eager output for single requests and short and long batches.

Omit `L2_PREFETCH` for GLM-5.4. The launcher rejects any nonempty value, including `off`, before deployment.

For an additional `glm54-golden` check, pass `--check-draft-graphs --draft SNAPSHOT --decode-graphs true`.
This uses four draft sequences and a spare ring slot. It restores real prefill rings into cleared slots and requires
bitwise equality with eager drafts on replay, including the wrapped window, top-16 IDs, scores and confidence.
To check batches of 5 through 16, use `--check-draft-graphs=wide` with the same draft and graph options.
Set `--max-sequences` and `--draft-sequences` to at least 16 and `--draft-context-slots` to at least 17 for a spare slot.
Every wide batch includes a wrapped ring, so this checks the full window only. Use the four-sequence check for shorter bounds.
The check exercises the drafter independently of the target prefix cache. Serving still starts the drafter cold after a prefix hit.

`glm54-golden --map-lossless` runs one other check instead, for a launch with a drafter (`--draft` or `--native-mtp-depth`) and
`--expert-swap-boundary on`: whether drafting stays exact while experts are swapped. It drafts behind eight prompts, each alone
and then four at once, and decodes every kept row again without the drafter on the expert map of the same step. All logits and
all state must be equal in every bit. The runs of four then go once more while the experts
that the card computes in decode change as well, without being moved. The runs of one prompt and all runs of four each fail too if
no draft was kept or none rejected, if no expert was swapped, or if the swaps never
changed a bit of any answer; in the runs with that share a step boundary at which only it changed must have done so. Last, the runs of four go
once more with the server's own rule deciding on the share, beginning with every expert on the card. They fail too if the rule changes
nothing, or if no boundary at which only the rule changed the share changed a bit. The rule uses the number of active requests in
the verify step. It ignores one-row timings to exclude serial replays. If the Sparks usually finish last, the rule may leave
every expert on the card. That does not exercise the rule and cannot pass. Every summary names the part of the split waves in which the Sparks were last. The check needs `--max-sequences` of 12 or more
and cannot be combined with `--check-draft-graphs`; `--map-rows` sets the rows for each prompt (64), and `--tokens` gives it real text.

`VISION=auto` serves the package's tower from the card or the Spark that leaves more KV tokens. Images take 16 to 8,000
tokens, and video is refused. For FITQ 2.0 native packed `kv_a` and vision execution (`FITQ2_NATIVE_NON128=on` / `--fitq2-native-non128`, default `off`, pending live SM120/SM121 GPU verification), see [Optional performance levers](#optional-performance-levers).

### Ling-3.3-flash Serving

The [pinned FITQ 2.0 examples](../examples/configs/README.md#families-under-qualification) pin the published
2 and 4 bpw FITQ 2.0 checkpoints (`f78b2e2ac20f` and `d2cce50ec4e5`). Ling-3.3-flash is qualified for serving in v10
(`RuntimeStatus::Serving`, `#1403`; final locked v10 release-smoke cards pending `#1625`). `v9.0.0` release images predate
this family; until v10.0.0 images are published, build a [development slot](models/ling33.md#start-it) with
`./wip.sh --slot SLOT --role coordinator --config FILE` (local 2 bpw) or `--role both` (Spark layouts) and start with
`./run.sh --config FILE --wip SLOT`.

Ling-3.3-flash (`ling33`, `bailing_hybrid`) runs from FITQ 2.0 packages with `cuteafd serve-ling33`, on 1 or 2 RTX PRO 6000
alone or with 1 to 8 Sparks, and from the original FP8 checkpoint with 1 to 8 Sparks ([below](#the-original-fp8-checkpoint-of-ling-33-flash)).
The server also accepts still images and video with the vision tower loaded (verified on both RTX and Spark).
Both pinned packages (`2bpw @ f78b2e2ac20f` on 2× RTX and `4bpw @ d2cce50ec4e5` on 1× RTX + 4 Sparks) with `dSpark @ 75169994ab63`
passed official `standard-v2` fidelity `verdict()` against `wrldsuksgo2mars/cuteafd-fidelity @ 050aa7a54658` and `spec_lossless_set` 10/10;
`2bpw` additionally passed paired A-B-A KV comparison confirming `MLA_KV_CACHE=fp8` default, `CONCURRENCY=64`, and `DECODE_ROWS=128`,
while `4bpw` passed `129/129` gated `ling33-golden`, Spark-hosted still image + video smoke, and 1-RTX `DECODE_GRAPHS=on` W1 capture
(`208.0 MiB` arena, `0` steady-state captures; [full results](models/ling33.md#v10-hardware-qualification-2026-12-31-1403)).
The [original FP8 checkpoint](models/ling33.md#the-original-checkpoint-on-2-rtx-and-4-sparks) has run on two RTX with 4 Sparks, pushed and mounted; its other layouts are only planned.

| Option | Default | Accepted |
| --- | --- | --- |
| `--peers HOST:PORT,...` | none | 1 to 8 Sparks, which hold the expert layers the cards have no room for (automatic FITQ 2.0 selection uses 1, 2 or 4; explicit 3, 5, 6, 7 or 8 emits `[UNQUALIFIED_WORK]`). The original FP8 checkpoint also takes 1 to 8 |
| `--rtx-expert-layers` (`RTX_EXPERT_LAYERS`) | `auto`: as many as fit, from layer 4 upwards | `auto`, a number, `all`; with `all` the Sparks are not started |
| `--split-device` | one RTX | the second RTX |
| `--attention-placement` (`CUTEAFD_ATTENTION_PLACEMENT`) | `auto`: `layers` on two RTX | `layers` is the only placement on two RTX |
| `--exl3-prefill` (`CUTEAFD_EXL3_PREFILL`) | `auto`: INT8 in the core and the experts | `int8`; `exact` runs both in 16 bits, `core:exact` only the core |
| `--exl3-decode` (`CUTEAFD_EXL3_DECODE`) | `auto`: INT8 in the core and the experts | `int8`; `exact` runs both in 16 bits, `core:exact,rtx:int8` only the core |
| `--mla-kv-cache` (`MLA_KV_CACHE`) | `fp8` | `fp8`, `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8`; `i4m` and `i4m:i8` with up to 64 decode rows, one prefill wave and no decode graphs ([run on two RTX](models/ling33.md#block-formats-for-the-kv-records); quality and speed not measured) |
| `--kda-state` | `f32` | `f32`, `bf16` |
| `--max-sequences` | 16 | see [Concurrency and serving](#concurrency-and-serving) |
| `--decode-rows` | `auto` | see [Concurrency and serving](#concurrency-and-serving) |
| `--prefill-waves` (`PREFILL_WAVES`) | set by the plan: 3 with Sparks, else 1 | 1 to 4; the launcher takes 1 to 3 |
| `--decode-graphs` (`DECODE_GRAPHS`) | `false` (`off`) | `false`, `true`, `auto` (`off`, `on`, `auto`): see below |
| `--expert-usage` (`EXPERT_USAGE`) | `true` (`on`) | `true`, `false` (`on`, `off`) |
| `--embedding-placement` | `gpu` | `gpu` |
| `--prefix-partial` | `off` | `off`: a request goes on only where a snapshot was taken |
| `--prefix-cache-entries` (`PREFIX_CACHE_ENTRIES`) | `auto` | `auto`, a number; `0` keeps no snapshots and plans no marks and no main memory for them |
| `--host-cache-bytes` (`HOST_CACHE_BYTES`) | `auto` | `auto`, a size; `0` keeps the snapshots on the cards alone |
| `--prefix-point-boundaries` (`PREFIX_POINT_BOUNDARIES`) | none; the launcher passes `0` | `auto`, a number: see below |
| `--draft` (`SPECULATOR=dspark`) | none; the launcher passes the default drafter | the snapshot of the dSpark drafter: see [below](#the-drafter-of-ling-33-flash) |
| `--draft-kv-cache` (`DRAFT_KV_CACHE`) | `fp8` | `fp8`, `bf16`, `i8`: the drafter's rings, whatever `MLA_KV_CACHE` is |
| `--vision` | `auto` | After placing the KV pool and expert layers, `auto` prefers a Spark for the bundled vision tower, then an RTX card, and disables vision if neither fits. Use `off` for text-only starts. Direct starts with a Spark tower require `--vision-peers`, `--encoder-revision` and `--encoder-plan-hash` (supplied by the launcher). `rtx[:gpu]` or `spark[:rank]` requests a specific placement. Audio is unsupported. |
| `SPARK_PREFILL_REPLY_FORMAT` | BF16 | `bf16`: INT8 prefill adds the experts up inside its own program, so there is no row to compress |
| `FITQ2_NATIVE_NON128` (`--fitq2-native-non128`) | `off` | `off`, `on`: opt-in native packed `kv_a` (`plain8 rot_out=64`) and `fq6` vision GEMMs forwarded by `run-family.sh` to plan, serve, and Spark `expertd-native`; requires `CUTEAFD_WIP_FITQ2_NON128_AOT=ON` and `CUTEAFD_WIP_FITQ2_VISION_AOT=ON` (`-DCUTEAFD_ENABLE_FITQ2_NON128_AOT=ON` / `-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=ON`); live SM120/SM121 GPU verification outstanding ([Optional performance levers](#optional-performance-levers)) |

With a loaded tower, `/v1/chat/completions` accepts one `video_url` part per request, without still images.
Provide a self-contained MP4 or WebM clip under the image fetch policy. The server needs FFmpeg and FFprobe.
Ling samples at 2 fps up to 512 frames. Each temporal pair uses one vision grid and its mean timestamp.
The release image includes FFmpeg and FFprobe. A WIP image missing either program returns HTTP 503.
The decoder applies quarter-turn display rotation and uses the source rate for timestamps even below 1 fps.
Each grid must fit 4,096 vision tokens after resizing. Short 4K clips with fewer than 16 sampled frames
can exceed this limit. Downscale the source in that case. With vision enabled the plan reserves
384 MiB of host memory for RGB pairs even when idle. Concurrent requests share this space until
encoding or prefix restoration completes. If it is busy the server returns HTTP 503 with `Retry-After`.
Fetching and preparing a clip share a 60-second deadline. Each submitted pair has 60 seconds to encode.
Queued pairs time out after 60 seconds without a submission or completion on the video lane.
There is no cumulative timeout across all pair encodes.
The prompt must fit the context and the uncached grids must fit the embedding budget.

Decode graphs are off by default, because on two RTX without Sparks they gained only 1 to 2% in one
pair of starts. With four Sparks, one pair of starts measured nearly the same speeds with and without them, but other parallel answers,
and the plan's reserve for graphs left a smaller KV pool: 2,320,640 instead of 2,540,544 tokens
([measured](models/ling33.md#decode-graphs); on 1× RTX + 4 Sparks with `4bpw` and `dSpark`, W1 prewarm captured `1,386` execs / `27,839` nodes
in `208.0 MiB` of `538.0 MiB` reserved with `0` steady-state captures). With `true`, every decode step runs as CUDA graphs
of the launches between two points at which the experts, the Sparks or the other card take part: 77 graphs a step on one
card that holds its experts, up to 213 on two cards with the experts on Sparks, where there are about 1,000 launches
without. They are made at the start for every row bucket (`GRAPH_PREWARM=off` makes each at its first step), and none
depends on how long a request is, so no request waits for one. `auto` is `true` wherever the KV records have programs
for row buckets, which is every format but `i4m` and `i4m:i8`: with those it is `false`, and `true` is refused. The plan charges a graph reserve (`GPU_GRAPH_RESERVE`) and
52 MiB a card for the driver (without graphs 16 MiB on one RTX, 52 on each of two). The reserve is an estimate from Ling-3.2, and so far it was ample: on two RTX the graphs
took at most 236 of 576 MiB. If the
reserve has no room for the graphs of a bucket, the start says so and those steps run as single launches, with the same
results.

#### The drafter of Ling-3.3-flash

The default drafter is `inclusionAI/Ling-3.3-flash-dspark`, a checkpoint of its own (12.86 GB): unset, `auto` and `dspark` all
load it, on one and two RTX, with and without Sparks, with a FITQ 2.0 package and with the original checkpoint. `SPECULATOR=off`
serves without it. If the drafter isn't there, the launch is refused with its download command, and a layout without room for it is
refused with the device that lacks memory. Neither falls back to serving without a drafter. One RTX with 4 Sparks holds the
original checkpoint only with `SPECULATOR=off`. Two RTX without Sparks hold the published 2 bpw package with the drafter for up to 52
requests at once, as planned with every other option at its default. From `CONCURRENCY=53` on they need `SPECULATOR=off`, and the
refusal says so.
With the published 4 bpw package and 16 requests at once, one pair of starts for each layout measured, without and with the drafter, in tokens
per second: 121.8 and 175.9 on one RTX with two Sparks, 192.9 and 257.9 on two RTX with two, and, with other questions and settings, 189.9 and 236.5
on one RTX with four, 269.8 and 319.2 on two RTX with four. These are not the effect of the drafter alone: its memory also moved expert layers
from the cards to the Sparks, and then [the texts can differ](models/ling33.md#when-texts-repeat).
[All measurements](models/ling33.md#the-drafter), also for one request at a time.

The revision is `75169994ab632375fed7c84011b090390ab04abc`. The older `209b980dcb8f20f130dabf04f279fdb4ecfe6f0c` has the
first upload of the weights, which the authors replaced a day later: they load, and almost none of their proposals is
right. A launch that names the older revision is refused.

- It proposes up to 5 tokens for each request. The model checks them in its next step and keeps those it would have
  chosen itself, so an answer is the model's own whether a proposal is right or not.
- It is whole on one card: the only one, or the second of two. It reads the model after layers 56, 64 and 72.
- Its routed experts run as one grouped program a layer, which reads each expert that a pass uses once, not once for
  every row. With 16 requests a pass is two launches (12 and 4 requests), because the programs take 64 rows.
- It keeps the last 2,048 positions of each request in rings of 2,112 rows on three layers. `DRAFT_KV_CACHE` sets
  their format, independent of `MLA_KV_CACHE`.
- A request with fewer than 5 positions left in its context goes on without proposals.
- A snapshot of the prefix cache keeps its request's rings, so a request that goes on from it drafts with that
  context. A mark on the drafter's card is 16 bytes and three rings longer for that (4.0 MiB with `fp8`, 7.0 MiB with
  `bf16`), and a snapshot in main memory as much. A launch with a drafter doesn't read the snapshots in main memory
  of one without, nor the other way round.
- Planned with the published 2 bpw package on two RTX without Sparks, 16 requests at once and `VISION=off`: the second card holds 12.24 GiB
  for the drafter (12.29 GiB with `bf16` rings), the first 0.10 GiB for the exchange with it. The first card then has 7
  of the 9 MLA layers, not 5, and the KV pool is 3,242,240 tokens instead of 4,617,472 without a drafter. With
  `MLA_KV_CACHE=i4m` and `DRAFT_KV_CACHE=i8` it is 4,789,760 instead of 6,822,144. With `VISION=auto` the tower lies on the
  first card and the pool with the drafter is 2,876,416. With Sparks the first card keeps
  5 of the layers. Snapshots from a launch with another division of the layers are not read.
- With decode graphs a launch that drafts makes more of them: steps whose rows may be rejected have graphs of their
  own. On one card that is 145 graphs a bucket instead of 77, with nearly twice the launches in them. The graph
  reserve is the same as without a drafter. It was enough on two RTX: 1,491 graphs took 212 MiB of 576.
- A drafter from SparkNest is pushed. The plan then counts a receive ring for each card and the push's staging in
  main memory while the drafter loads (about 0.3 GiB on two cards).

The experts come in two packages, layers 4 to 63 and layers 64 to 71 with their clamp; a Spark gets the programs of the
packages whose layers it holds. A launch whose expert layers all fit on the cards starts without its Sparks and says so.
With 4 Sparks each holds a contiguous half of the experts and half of each of them (EP2xTP2), with 2 half of each expert, with 1 all, and other counts up to 8 follow `tp = gcd(N, 10), ep = N / tp` (interleaved for `ep >= 3`).

The weights are read from the mounted snapshot. A snapshot that lies in SparkNest is pushed to the cards and the Sparks
instead; a push that cannot run is refused and is not replaced by the mount. The Sparks load while the cards load. A
Spark that cannot be reached or reports another build ends the start before anything is served.

A snapshot of the prefix cache is the units of a sequence, 256 tokens of every MLA layer each, and a mark: the recurrent
states, the convolution tails and the open index blocks at its last row. A request goes on from a snapshot only where
the snapshot ends, with exactly its bytes. The server takes one where a prompt ends, where an answer ends, and where a
client left during a prefill. With main memory for snapshots, a mark leaves the cards as soon as its copy is there, and
units that the cards gave up come back from it.

`PREFIX_POINT_BOUNDARIES=auto` adds a snapshot in front of the first user message (`<role>HUMAN</role>`), so that a new
conversation with the same tools and system prompt goes on from there. It is taken when that part has at least 1,024
tokens and was not restored itself. A number adds one in front of each of the last messages as well. Each is one more
entry and one more mark, and ends a prefill call: the units are counted anew behind the first user message, so a
conversation that restores that snapshot runs the same calls behind it as the one that computed it. As in every family,
a request that goes on from any other snapshot counts its units from there, so with INT8 prefill its results can differ
from a cold run's. The launcher passes `0`. `auto` has run on two RTX without Sparks: the first token of a second conversation came
after 0.05 instead of 2.08 s ([measured](models/ling33.md#prefix-cache-and-shared-start)).

`cuteafd ling33-golden` takes the engine options of `serve-ling33`, mounts the same launch and compares it with itself:
one request and several at once, prefill units in flight and one after the other, packed prompts, decode steps of every
row bucket up to `DECODE_ROWS`, each also without graphs when the launch has them, proposed rows and reused slots. It also
goes on from snapshots on the cards and in main memory,
at rows 100, 256, 257 and 1,000, behind a prompt and behind decoded rows, one request and four at once, and compares
each with the same rows computed afresh. A tier or a length that the launch cannot run is listed as not run, with the
reason, and is no pass. `--report` and `--baseline` compare a pushed launch with a mounted one.

`--map-lossless` runs one other check instead, for a launch with `--draft` and `--expert-swap-boundary on`: whether drafting stays
exact while experts are swapped. It drafts behind eight prompts, each alone and then four at once, and decodes every kept row again
without the drafter on the expert map of the same step. All logits and all state must be equal in every bit. The runs of four then go
once more while the experts that the card computes in decode change as well, without being moved. The runs of one prompt and all runs
of four each fail too if no draft was kept or none rejected, if no expert was swapped, or if the swaps never
changed a bit of any answer; in the runs with that share a step boundary at which only it changed must have done so. Last, the runs of four go
once more with the server's own rule deciding on the share, beginning with every expert on the card. They fail too if the rule changes
nothing, or if no boundary at which only the rule changed the share changed a bit. The rule uses the number of active requests in
the verify step. It ignores one-row timings to exclude serial replays. If the Sparks usually finish last, the rule may leave
every expert on the card. That does not exercise the rule and cannot pass. Every summary names the part of the split waves in which the Sparks were last. The check needs `--max-sequences` of 12 or more; `--map-rows` sets the rows for each prompt (64), and `--tokens` gives it real text.

#### The original FP8 checkpoint of Ling-3.3-flash

`serve-ling33 --snapshot` also takes the snapshot of `inclusionAI/Ling-3.3-flash`, without converting a tensor. It has run on
two RTX with 4 Sparks, the smallest layout with two cards that holds it. Every other layout is only planned: one RTX needs 5 Sparks, or 4 without
the drafter and with almost no memory to spare. A layout without room is refused with the device that lacks memory. The [model page](models/ling33.md#the-original-fp8-checkpoint)
has the planned layouts. These options differ from a FITQ package:

| Option | With this checkpoint |
| --- | --- |
| `--peers HOST:PORT,...` | 1 to 8 Sparks |
| `--rtx-expert-layers` (`RTX_EXPERT_LAYERS`) | `auto` puts 17 layers on two cards with the drafter and 19 without it, as planned with every other option at its default. A `serve-ling33` started by hand has the same weight limit, the memory of the card. Layers of both activations (4 to 63 and 64 to 71) on the cards are refused |
| `--exl3-prefill`, `--exl3-decode` | refused: the arithmetic is that of the FP8 programs |

A snapshot in SparkNest is pushed in one group to the cards and the Sparks, any other is read through the mount, as for a FITQ package.

### ERNIE 5.5 Flash

ERNIE 5.5 Flash (`ernie55_flash`, `ernie5_5_moe`) serves the
`wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC` checkpoint
via `cuteafd serve` and `./run.sh` with the matching native image/WIP slot.
`CORE_VIEW=original|k8-compact|k6-compact|fp8-compact` selects the dense core:
the stored BF16, K8 and K6 trellis cores, or `fp8-compact` converted at load from
the target's original `core_tensors` (block-128 E4M3, `kv_a_proj_with_mqa` padded
576 to 640). The bundled dSpark drafter's dense core keeps checkpoint precision in
`fp8-compact` (BF16, as Hy4-flash keeps DFly2) and its stored K8/K6 trellis in the
compact views. `kv_b_proj`, embeddings, `lm_head`, routers, indexers, mHC, VHA U/V
and every vector stay native BF16/F32 in all four views. Routed experts are EXL3 K4
MUL1 (`ernie55f`, 2048 latent x 2048 intermediate, top-10 of 512, SiTU 4/25).

Serving layouts: 1 RTX + 1–8 Sparks (whole RTX-onboarded layers) or 2 RTX
+ 0–8 Sparks (balanced TP2 RTX-onboarded layers). Remote expert slices use
the selected Spark world; only rank 0 opens the Spark endpoint in TP2, then
broadcasts the complete FP32 sum to rank 1. `RTX_EXPERT_LAYERS=auto` onboards
after the 2M KV pool target. Spark-free TP2 keeps all 42 routed layers and
does not allocate a Spark endpoint. Each physical rank must fit its own
admitted shard; non-fitting configurations refuse admission. New layouts
are not measured card results.
`ATTENTION_PLACEMENT=auto` selects `layers`. On a pair each GPU owns the
records and indexer keys of three MLA-DSA layers. Explicit `context` assigns
the 256-token pages of all six layers to alternating GPUs. Each MLA projection
stays on its layer owner. In both modes HCA splits heads and replicates its
compressed pool, SWA-128 rings and pending compressor planes.

Prefill shapes are described under ERNIE graph admission.
`PREFILL_PACKING=unrestricted` (default) lets eligible prompts share a unit.
`PREFILL_PACKING=exact` prefills each request alone and keeps the planned waves
on both single-RTX and paired layouts. Requests using BMS pages always prefill alone.

`SPECULATOR=auto` selects the checkpoint's bundled dSpark. Use `off` to disable
it. ERNIE does not support external drafters.
On a pair, `TP2_DFLASH=on` (default) shards the bundled drafter. Explicit
`off` keeps one independent whole draft on rank 0, including full BF16
embedding and vocabulary head owners; both target ranks retain their
deferred verify rollback buffers. This avoids cross-rank proposal
handoffs but may reduce the admitted pool or resident routed layers.
The whole-lead mode remains an opt-in until measured.
The live console reports the admitted RTX/Spark layer placement, MLA-DSA
owners, HCA cache replication, dSpark placement and shared scheduler steps.
`CONSOLE_TEXT=on` (default) enables generated token text for unlocked viewers;
`CONSOLE_TEXT=off` disables it even for unlocked viewers.
The measured K8/default FP8 graph reserve admits auto onboarding and the
2M KV target. Other graph modes fall back to the shared family × ranks
envelope (188 MiB per rank on 1 RTX, 282/280 MiB on ranks 0/1 of 2 RTX) as above.
`HOST_CACHE_BYTES=auto` (default) keeps automatic pool and expert layers and
runs with decode graphs under the same graph reserve.
The min layout requires current per-rank Spark memory samples.
Serving listens on `ADDR=0.0.0.0:8000` by default; non-loopback requires a
readable `API_KEY_FILE` for API key authentication. For local serving without
API key authentication, explicitly set `ADDR=127.0.0.1:8000`. Chat tool calling, `developer`/`tool` roles, structured
outputs (`response_format` JSON object, JSON schema and regex) and the gateway
routes (`/v1/messages`, `/v1/responses`, `/v1/realtime`; `GATEWAY` defaults
on) are supported; image and audio input are not. Arguments resolve as the
checkpoint decoder does, so a call whose arguments match no reading is not a
tool call. Where a declared parameter admits a string beside another JSON type
(for example `["string","null"]`) and the decoder gives up on `null` or `42`,
that value counts, not the string. Constrained tool decoding (required or named
`tool_choice`, strict tools, or decoding assistance) refuses with HTTP 400 root
`patternProperties` that match a declared parameter. Any tool refuses `$id`, anchors, `$ref` other
than root-level local `#/$defs/...` or `#/definitions/...`, nested definitions
beside references, and the Draft 3/4 dialect. Use GPU embedding and
device token selection; Spark expert replies are native FP32 (no format
override).

KV caches. On the six MLA-DSA layers, `MLA_KV_CACHE` selects `i8` (default,
672 B/token/layer), `fp8` (656 B), `bf16` (1,152 B), `i8:i8` (608 B),
`i4` (416 B) or `i4:i8` (352 B). The planner accepts the same spellings
with `--mla-kv-cache` and charges the selected record on each owning rank.
The i8 default was selected on paired Standard-v2 K8 fidelity; both FP8 and i8 passed
generated-row decode and prefill gates, with lower decode KL for i8 (no speed claim).
Integer records use the shared per-64 asymmetric latent and keep BF16 RoPE
unless explicitly selecting `:i8`. The DSA indexer uses 132 B per token
per owned layer in every configuration.
The HCA cache has no KV key: a fixed checkpoint-native 584 B record (576 payload +
8 scale) in pages of 1,728 B per 256 tokens, plus per-slot SWA-128 rings
(37 x 128 x 584 B) and compressor pending planes (1 MiB per HCA layer). The
bundled dSpark context rings (3 x 128 x 528 B per slot) are FP8 only:
`DRAFT_KV_CACHE=bf16` is refused because `v41_dspark_attention` reads FP8 rings.
Per-slot state is charged for all 64 decode slots, not the default concurrency.

### NemoChonk Nano

The [Nano text qualification recipes](models/nemochonk.md) use one RTX,
local experts and the original core. The [Flash qualification recipes](models/nemochonk.md#flash)
use the original core and two Sparks with one RTX (min) or two RTX (max).
`CONCURRENCY` accepts 1–64 and `DECODE_ROWS` accepts 64 or 128.
`GQA_KV_CACHE` defaults to `fp8` and `DRAFT_KV_CACHE` to `bf16`. Both
accept `fp8`, `bf16` and `i8`. Keep `PREFIX_PARTIAL=off`. `SPECULATOR=auto`
uses native MTP when present, with `SPECULATOR_DEPTH` from 1 to 3.

### Amazon Ergo

Amazon Ergo (`ergo`; see [Ergo](models/ergo.md)) supports native MXFP4
(`Amazon-FMR/Ergo`) and EXL3 K4 MUL1 MC (`wrldsuksgo2mars/Ergo-EXL3-K4-MC`)
checkpoints with matching AOT exports (`CUTEAFD_ENABLE_ERGO_AOT=ON`,
`CUTEAFD_WIP_ERGO_AOT=ON` for WIP builds; release images carry them; the
`grouped` EXL3 package is for six Sparks). Coordinator exports
carry `ergo_attention`, `ergo_mxfp4`, `ergo_exl3`, `ergo_tp` and
`dense_trellis_k6`; Spark exports carry `ergo_mxfp4` and `ergo_exl3`.
`./run.sh` launches a layout that fits with native Spark expert
ranks (MXFP4 TP4 or TP6; EXL3 TP1, 2, 4, 6, 7 or 8) on one RTX or a
head-split pair; a layout without Spark expert ranks is sizing-only.

`ERGO_EXPERT_ACTIVATIONS=a8|a4` (default `a8`) selects the native MXFP4
expert activations: `a8` is W4A8, using the MXFP8 wire input as is and an
MXFP8 intermediate; `a4` (opt-in) is W4A4, with the expert input and ReLU²
intermediate re-quantized to MXFP4 and half the expert input and intermediate
scratch (see [Precision](#precision)). EXL3 experts ignore it.

`ERGO_SPARK_EXL3=grouped|rank` (default `grouped` on EXL3 TP6; `rank` on
MXFP4 and non-TP6 EXL3 worlds) selects the Ergo EXL3 Spark worker backend:
`grouped` (TP6 EXL3 K4 MUL1 only; explicit `grouped` refuses MXFP4 and
non-TP6 worlds) selects the shared grouped MUL1 K45 worker
(`exl3-ergo-k45-mul1`) with checked rotated BF16 partial epilogues
(`ergo_exl3_rot_partial_*`) and publishes installed expert grouping on the
Spark handshake; `rank` opts out to the legacy unit-major single-tier K4
`ergo_exl3_rank_*` path across all supported EXL3 worlds. Both support plain
`i6` prefill and decode replies. Both support `i6` prefill replies with
`SPARK_REPLY_TRANSFORM=mean`, the default with a `reply_ref` sidecar. Referenced
`i8` prefill requires `rank`. Decode and MtpVerify always use plain replies.
RTX local grouped
and MXFP4 paths are unaffected.

`ERGO_EXPERT_INPUT=fp8|bf16` (default `fp8`) selects the rows sent to EXL3
Sparks. `bf16` skips the FP8 K32 quantization at about twice the request
bytes and showed no clear quality gain. 8K prefill was 8 to 12% slower in one
confounded comparison made before `fp8` prefill requests were sent from GPU
memory; `bf16` requests are still staged in host memory (see
[Precision](#precision)). It is refused on MXFP4.

`CORE_VIEW=original|k8-compact|k6-compact|fp8-compact` selects the dense core
on MC checkpoints. `GQA_KV_CACHE` and `SWA_KV_CACHE` each default to `i8` and
independently accept `bf16` or `fp8` (`i4` is refused; chosen from the #521
Standard-v2 paired comparison in [Ergo](models/ergo.md) where `i8` beat `fp8`
by −0.0050 decode KL and −0.0158 prefill KL / +0.84 pp prefill top-1 with
−1.2% `dspark` pool and −1.6% 8K prefill; `i8` improves decode without bringing
it inside the absolute 0.05 KL / 96% confident top-1 bars. That comparison ran
on EXL3 with 1 RTX; MXFP4 and 2 RTX were measured with `i8` later, see
[What has been measured](models/ergo.md#what-has-been-measured)). `ATTENTION_PLACEMENT`
accepts `auto` or `heads` (`context` and `layers` are refused). `EMBEDDING`
defaults to automatic GPU/host admission when unset and accepts explicit `gpu`
or `host`. `DECODE_ROWS` accepts `auto` (64) or a positive integer up to 128
on one or two RTX with matching exports, subject to the boot verify demand
and lane member count. `PREFILL_WAVES`
accepts `1` to `3`; `PREFILL_PACKING=unrestricted|exact` defaults to
`unrestricted`. Ergo attests no coordinator or Spark expert packed-route cap,
so `exact` packs nothing: each request prefills alone through its own
multi-wave depth-three units, the path it takes at C1, as strict `C1 == C4`
checks need. `GRAPH_PREWARM`
defaults to `on`: startup runs scratch decode steps for every reachable decode row bucket
until no new graph is captured (`off` skips this rank-local prewarm; every Ergo
graph segment is rank-local). Decode graphs are charged the measured working set
(#450, 2026-12-12: graph arena high water W1 200 MiB on one RTX, 262/266 MiB per
rank on two, the maximum over padded and live buckets) through the shared policy,
W1 plus max(20%, 100 MB, 2x step growth) plus single-capture headroom: 298 MiB on
one RTX and 362/364 MiB per rank on two (was a provisional 1,536 / 1,792 MiB).
`DECODE_ROWS=128` scales it. Serving listens on
`ADDR=127.0.0.1:8000` by default with exact prefix (`PREFIX_PARTIAL=off`)
and no bundled media towers (`VISION=off`, `AUDIO=off`).

Spark experts return one record per routed expert, which the coordinator
normalizes. On EXL3 experts with a `reply_ref` sidecar in the package (the published
`Ergo-EXL3-K4-MC` has one), prefill replies default to `i6` with
`SPARK_REPLY_TRANSFORM=mean`, by operator decision 2026-12-15; without the sidecar,
and on MXFP4 experts, to `i8`. The startup log and `cuteafd plan` name the choice and
its reason. `mean` also needs the package in the Hub or SparkNest cache with its complete
sidecar file, on every host: a copy in another folder serves `i8`. An explicit `i6`
prefill also uses `mean`, or `i8` where `mean` cannot run; plain `i6` needs
`SPARK_REPLY_TRANSFORM=off`. `SPARK_DECODE_REPLY_FORMAT` defaults to `bf16`. Either
accepts `bf16`, `fp8`, `nvfp4` (the row-scaled record), `i8` or `i6` (row-scaled
signed 6-bit codes, 6,416 bytes per record), and an explicit value always wins;
MXFP4 experts refuse `nvfp4` and `i6`. On
`ergo-mc-k8-compact-min` (1 RTX PRO 6000 + 6 Sparks, 2026-12-10), `i8` prefill
replies raise 8K prefill from 505 to 605 tok/s (1.20x; `nvfp4` reaches 797) and
pass the extra-optimization gate against BF16 replies (Standard-v2 prefill
ΔKL −0.0007, KL upper95 0.0024, top-1 loss +0.0012). On `ergo-mxfp4-min`
(2026-12-11) MXFP4 `i8` prefill replies raise 8K prefill from 545 to 816 tok/s
(1.50x) but **fail** that gate (prefill ΔKL +0.0041, KL upper95 0.0084; decode
KL upper95 0.0066). They are the MXFP4 default anyway, by TJ's decision #214,
which accepts that fidelity cost for the speed; `SPARK_PREFILL_REPLY_FORMAT=bf16`
opts out and restores BF16 fidelity.

`SPECULATOR=off|dspark` defaults to `dspark` (unset and `auto` resolve to
`dspark` on every layout; `off` serves without a drafter). `dspark` drafts with
the external `Amazon-FMR/Ergo-dspark` block drafter (pinned revision
`dd6ea892381880c614a3b6167efb37ebd6dc781f`; `SPECULATOR_MODEL_ID` and
`SPECULATOR_MODEL_REVISION` override it), eight tokens per block from the
target's layers 1, 16, 31, 46 and 61. The whole drafter lives on the RTX that
holds the vocabulary head (the TP1 RTX, or GPU1 of a head-split pair); its
draft K/V pages join the target KV pool and the exact prefix cache keeps them
with each snapshot. `DRAFT_KV_CACHE=fp8|bf16|i8` defaults to `fp8` (ignored
with `SPECULATOR=off`). The drafter body's projection weights are FP8 by
default (`SPECULATOR_FP8` unset, `auto` or `on`; fc, Markov head and norms stay
BF16); `SPECULATOR_FP8=off` keeps the checkpoint BF16 body. A layout whose
drafter owners do not fit is refused, never served without the drafter, and a
missing drafter checkpoint fails the launch with its download command.

### MiniMax Serving

MiniMax M3.1 Flash supports public `cuteafd serve --family minimax_m3` and
`./run.sh` on one RTX or a two-RTX FP32 split, qualified by the 2026-11-14
trace-free serving cards (#1856).
Use a build containing MiniMax native exports: MXFP8 dense math, NVFP4 W4A4
experts, FP8 MSA KV/index, GPU embedding and device token selection.
MSA K/V use per-token, per-KV-head FP32 `amax/448` scales. Each 64-token
page keeps aligned E4M3 payload rows followed by a 16-byte-aligned scale plane
in the same backing; admission and exact prefix snapshots include both. K or V
pages occupy 33,792 bytes for whole-head ownership and 17,408 bytes per Heads
rank. There is no unscaled FP8 KV mode.
On one RTX, `ATTENTION_PLACEMENT=auto|heads` selects whole ownership. On two RTX,
`auto|heads` selects native head splitting with half KV and replicated index.
Explicit `layers` keeps contiguous attention and FP32 split FFNs. Boot-C16 split
router, FFN and fold/publication sections replay through the shared graph cache;
attention and peer receive waits stay eager. Context placement remains unsupported.
`SPECULATOR=dspark` is the default (unset/`auto` resolves to DSpark) on one RTX,
two-RTX Layers and two-RTX Heads. The checkpoint's bundled native mixed BF16/MXFP8
drafter uses shared speculation and exact window snapshots; `SPECULATOR=off`
disables it. Direct `cuteafd serve --family minimax_m3` likewise defaults on;
`--dspark=false` disables it. Plan and serve admit the same drafter owners.
Windowed block dSpark drafters (MiniMax and GLM Flash) ingest only original tap
chunks overlapping the final context window, retaining a straddling chunk whole
to preserve projection shapes and bytes. Each planned intermediate prefix mark
gets its own window; MiniMax withholds an unexpected partial-prefill snapshot
until its window is complete. Full-context paged drafters are unchanged.
`DRAFT_LENGTH` fixes the verified width within the seven-token native block;
`SPECULATION_TRACE` records each draft round. MiniMax drafts on the shared
`history` policy like every other family (see [Speculation](#speculation)); its
calibrated confidence head scores each drafted token. The example config's
explicit off remains an override until its separate line change joins the next
placement-input publication batch.
The bundled still tower serves with `VISION=auto` (`VISION_REPLICAS` and
`MEDIA_CACHE_BYTES` apply); `AUDIO` accepts `auto` or `off` and starts none.
`CORE_VIEW` selects a declared core view as for the other MC families.

Shared launch keys keep their usual meanings. MiniMax accepts
`RTX_EXPERT_LAYERS=auto|all|N`, `PREFILL_ROWS`, `PREFILL_WAVES`,
`PREFILL_PACKING=unrestricted|exact`, `PREFIX_CACHE_ENTRIES`, `HOST_CACHE_BYTES`
(default launcher `auto`), `POOL_TOKENS`, `MAX_CONTEXT_TOKENS`, `CONCURRENCY`,
`EXPERT_USAGE=on|off` (default on), `GPU_GRAPH_RESERVE` and its extra/cap keys,
and `GRAPH_TRACE`. Only BF16 Spark replies are supported; compressed reply
formats refuse before loading. Native checkpoint API encoding is mandatory.
The traced one-RTX boot-C16 graph base is 41,943,040 bytes plus the standard
2,097,152-byte tail; shared bounded runtime extra gives 88,080,384 bytes total
by default. C1/C16 decode on that bank records no steady-state captures or
evictions. The two-RTX boot-C16 split has per-rank measured bases 65,011,712 /
44,040,192 bytes (62 / 42 MiB), each plus one 2,097,152-byte tail. The unchanged
shared extra rule charges 134,217,728 / 92,274,688 bytes by default (128 / 88 MiB).
The bounded rows 1/4/16 bootstrap records no steady C1/C16 captures or evictions;
only private arithmetic/peer scratch is padded, never KV or request rows.
Untraced rank/concurrency shapes keep an unpinned bootstrap with no borrowed
measured base.
Heads boot-C16 rows1/4/16 measured82/64MiB graph owners per rank (711/540
sections), plus one2MiB allocation tail each. The shared extra rule charges
168/132MiB by default; Layers stays128/88MiB. Attention and exchange stay eager.
Native512-row graph/eager logits and repeats are byte-identical. Quick generated
fidelity uses the same Mid bars; layout-dependent reduction order can change
quantization thresholds. Two-RTX auto selects Heads (TJ, 2026-11-15); one RTX
retains whole-layer execution, represented by the single-rank `heads` API value.
The first short run measured Layers versus Heads-graphs C1/C16/8K at
33.98/157.26/2215 versus 37.57/155.70/2336 tok/s, but host page reclaim
contaminated the timing and the external cold-prefill probe aborted (#2132).
TJ selected Heads as the two-RTX default after reviewing both orders; the
reclaim flags remain recorded, not erased. Quick generated KL was
0.02346 versus 0.02469 and top-1 95.23% versus 94.94%; both pass the Mid bars.

| Metric | Layers | Heads | Heads / Layers |
| --- | ---: | ---: | ---: |
| C1 code decode (tok/s) | 34.015 | 37.820 | 1.112 |
| 8K prefill (tok/s) | 2218.95 | 2336.01 | 1.053 |
| C16 confirm, Heads first (tok/s) | 235.400 | 284.182 | 1.207 |
| C16 earlier, reclaim-contaminated (tok/s) | 226.723 | 218.695 | 0.965 |

Both orders started at CPU/memory PSI 0/0; the confirm also started with zero
page scans. Heads C16 still recorded host reclaim (13,693 pages/s confirm,
31,090 earlier); these are observations with a user-approved default, not a
reclaim-clean speed qualification. Power-cap and thermal slowdown were zero;
max temperature 63 C, minimum T.Limit headroom 32 C. Named host allocations
differ only by 120 KiB of expert-usage telemetry; both keep the same 32 GiB
prefix host cache and identical pinned staging/RDMA rings. Replicated KV/index
buffers live on-device. Startup non-file RSS differs by about 2.23 MiB;
whole-host anonymous growth cannot be attributed to this process from these logs.

`./run.sh` options:

| Option | Meaning |
| --- | --- |
| `--config FILE` | Config file to load (default `cuteafd.config`). |
| `--set KEY=VALUE` | One override, repeatable. |
| `--family ID` | Force a family instead of reading the snapshot's `config.json`. |
| `--embedding-placement host\|gpu` | Same as `EMBEDDING=host\|gpu`. |
| `--wip SLOT` | Serve a `./wip.sh` slot's artifacts. |
| `--restart [--all]` | Replace running containers; `--all` also stops other instances. |
| `--dry-run [--total-capacity] [--card-memory-sample FILE]` | Validate, plan and print without touching services. `--card-memory-sample FILE` reads the pre-weight coordinator card memory (and pending code where logged) from an earlier start's server log instead of offline planning tables and the typical card baseline (supported: `glm54`, `ergo`, `lfm3`, `ling33`, `nemochonk`, `inkling2`, `inkling2_mini`, `minimax_m3`; fails closed otherwise). |
| `--rotate-console-secret` | Re-provision the console unlock secret. |

`./stop.sh [--config FILE] [--all]` stops the containers for that config
(`--all` also removes release expert workers on the configured hosts).

A Spark worker whose coordinator goes away while it loads stops loading, exits
and releases its memory. Once it has reported Ready it stays loaded, also if
the start fails afterwards: it serves the same selection again and refuses any
other one until it is stopped. A failed `./run.sh` removes the workers it
started. Stop others with `./stop.sh`, or on the Spark itself if you started
them directly (`docker rm -f CONTAINER`, or end the `expertd-native` process).
If the coordinator's host loses power or its network, no close arrives, and the
worker loads to the end and stays loaded.

The `cuteafd` binary: `plan MODEL`, `serve` (family from `--snapshot` or
`--family`), `golden`, `expertd`, `gateway`, `usage`, `doctor`, `fabric`,
`bench [run|fidelity|publish|smoke|export|cancel|panels]`, `bench-rdma`,
`bench-rdma-ring`, `transport-capabilities`. `cuteafd plan --layout` reports fit
before any kernel work; `cuteafd bench --url URL --profile NAME` runs a profile
on a launched server. Family serve subcommands (`serve-native`, `serve-dsv4`,
`serve-glm`, `serve-glmf`, `serve-mimo`, `serve-qwen4`, `serve-qwen35`,
`serve-kimi`, `serve-step5`, `serve-muse`, `serve-inkling2`, `serve-inkling2-mini`, `serve-hy4f`, `serve-hy4`) take the flags the launcher maps the
keys below onto, and `cuteafd serve --family ID --help` lists a family's serve
flags. Users set keys, not these flags or the `CUTEAFD_*` environment variables
the launcher derives from them.

`cuteafd golden --family minimax_m3` (hidden alias `minimax-golden`) is a
native full-model qualification path. Public one-RTX serving dispatches to the
same `serve-minimax` command used by the qualified card.
Explicit two-RTX heads serving is available with half KV and replicated index
storage; `auto` stays contiguous whole attention with neuron-split FFNs on two RTX.
The two-RTX layers recipe defaults to qualified FP32 split partials. The launcher
fixes `--split-wire fp32` and the serve flag defaults to `fp32`; there is no
user-facing wire configuration key. BF16 remains an explicit golden diagnostic
(`--wire bf16`), not a serving performance lever. One-RTX arithmetic is unchanged. The fixed qualification rule prefers BF16 only when its NLL differs from
FP32 by at most 0.002 nats and their top-1 agreement is at least 99.5%. Measured
BF16/FP32 generated-row NLL delta was 0.00294317 and agreement 95.0867%, so FP32
is selected. An explicitly unselected internal wire still refuses with
"MiniMax split FFN wire precision not qualified/selected". Each rank
normalizes the broadcast FP32 residual locally; the FP32 meeting preserves the
BF16 whole-FFN boundary before the replicated residual add. GPU0 owns the sole
Spark endpoint and router; onboarded TP2 routes reach GPU1 as exact IDs/weights
on the split exchange control sequence, without GPU1 router weights or logits.
Explicit two-RTX `heads` is supported with native FP32 O/FFN partial reductions
and eager peer exchange. Decode Q/K/V/index projections, O projections, router
and half-FFNs use the shared graph cache; context-sensitive attention and peer
publish/wait/merge stay eager. `GPU_GRAPH_RESERVE=0` selects fully eager decode.
`auto` selects `heads` on two RTX; explicit `layers` remains available.
Golden requires `--nll --golden DATASET --save-logits NEW_DIR`, a checkpoint snapshot,
native library and program manifest, and four real Spark `--peers` endpoints.
`--window ID[,ID...]` selects unique sealed quick-subset windows. `--prefill-rows` defaults
to 1024 (page-aligned 256..4096); `--prefill-waves` defaults to 3 (1..4).
`--check-headers` validates the immutable reference and checkpoint/export geometry
without CUDA or workers. Scores use the shared top1024-plus-tail estimator.
`--split-device ID` selects a distinct physical peer for the diagnostic serving
split path, with `--attention-placement auto|layers|heads`.
The peer diagnostic requires explicit `--wire bf16|fp32`; omitting it refuses,
and it does not select a serving default or qualify that precision. `--decode`
uses real one-row serving decode after the prompt instead of scoring all rows
through serving prefill. Without `--split-device`, the existing one-GPU Whole
cold golden is unchanged. Existing `--save-logits` probes contain normalized
log-probabilities; optional MiniMax-only `--raw-logits` additionally writes each
window's scored raw FP32 rows to `WINDOW.raw-logits.bin` for absolute-logit
comparison (positions follow the immutable reference's scored-row order).
Split prefill/decode currently serialize on each
rank's one compute/HopLink stream; slot buffers remain independent.
MiniMax's explicit `minimax-generated-aggregate` family scoring policy (#1779,
TJ 2026-11-13) qualifies the aggregate generated rows at the expert-bpw tier:
the official NVFP4 checkpoint uses mid-tier mean KL <=0.05 and top-1 >=0.93,
without the reference-root strict-tier override. Context rows, every window
(including measured sensitivity-floor windows such as d00), confident top-1
and top-3 are reported as informational, not independent vetoes. Missing or
nonfinite rows and invalid precision/provenance still fail. Report publication
keeps this aggregate gated even for native W4A4, rather than applying the general
NVFP4 informational override. All other families retain their existing
reference-root tier, calibrated tripwires, window floor and W4A4 report policy.
Golden, CLI and panel receipts expose the policy, generated/context summaries
and per-window numbers. CPU-only `cuteafd bench fidelity rescore-golden INPUT
--out NEW_JSON` recomputes the verdict from retained native golden row records
and records the input SHA256; it never reruns the model or overwrites evidence.
Diagnostic `--tap-layers 0,1,2,3` requires `--window` and unique layer IDs
0..59. It writes F32 input/post-attention/final residuals and BF16 projected
attention/local-MLP branches in `NEW_DIR/layer-taps/ID`, with zero-based input-row
suffixes and explicit diagnostic metadata. `--tap-residual-only` omits sublayer
branches. Both modes also export the final BF16 normalized hidden before the
head. Copies drain the issuing stream and reuse one admitted host buffer; taps
are off by default and do not waive scoring. The family reference CLI's
`--layers 0 1 ...` exports residuals, branches and scored final norm;
`--residual-only` omits branches without bypassing ordinary prefix qualification.

`cuteafd kimi-golden --rtx-expert-layers auto|all|N` defaults to `auto`, using
startup's real-device admission rather than forcing zero coordinator layers.
Golden's expert-layer hint must cover the planner-selected Spark layers under
`auto`; explicit `all` or `N` requires an exact list. Only the admitted list is
sent to workers and loaded. Golden receipts record the chosen coordinator count,
Spark layer IDs and inactive hinted/loaded counts.

For Kimi K3 and K3.1, `cuteafd kimi-golden --nll --bms-prefill i4m` or
`--bms-prefill i4m:i8` scores all 93 layers on the published eight-window
quick panel. Use two SM120 RTX GPUs with Context placement, real Spark peers,
and `--decode-rows 64`. By default the scorer uses prefill chunks. Add `--decode`
to prefill each prompt and score one teacher-forced token at a time. Both
paths run eagerly without CUDA graphs. The runner writes the
generated-row verdict to `fidelity.json` under `--save-logits` and exits with
an error on failure. Omit `--mla-kv-cache` and `--window`. Serving
and speculative verification still refuse these BMS layouts.

`cuteafd kimi-golden --skip-routed-experts --nll` instead runs the router and
shared experts with zero routed contribution, no Spark peers, no expert catalog
or RTX onboarding. It accepts only a matching `cuteafd.kimi.skipped-routed/1`
reference generated by `python/reference/families/kimi_k3/golden.py
--skip-routed-experts`. The reference uses only the sealed eight-window **quick**
subset (legacy, a00, a04, a08, a20, c00, d00, e00); a20 scores beyond 8K history
and exercises sparse DSA selection. Full-model reference defaults are unchanged.
This all-layer dense/attention/DSA diagnostic is **not** a full-model golden.
The skipped-routed diagnostic is available only through the explicit golden
role; the flag is unavailable to serve and does not restrict ordinary serving.

`cuteafd glm-golden --nll --save-logits DIR` writes `tokens.bin` and all
prefill rows as F32 `logits.bin` for same-engine build or core-view comparisons.
The option is listed in CLI help so the sealed golden runner can validate it.

`cuteafd golden --family inkling2 --width-invariance 1,8 --tokens TOKENS.json
--prefill N --peers HOST:PORT,... --save-logits DIR` compares teacher-forced
serial decode with actual block verification after an identical admitted prefix.
This path loads the selected MC core view through serving startup and its
required push transaction with real Spark experts. `--rtx-expert-layers`,
`--pool-tokens`, `--max-sequences`, `--prefill-rows`, `--prefill-waves`, target
`--gqa-kv-cache`, `--draft-kv-cache` and shared prefix args select the served shape.
Widths are 1..8 total verify rows (anchor included), independently of the
64-row packed physical capacity. Exact prompt-end SWA/FIR marks are restored
before each width; width 1 repeats after the wide pass. The JSON receipt names
the first differing layer, stage and operand per row, including route ids,
weights and expert outputs; no tolerance or automatic numerical fix applies.
Add `--commit-invariance` to compare every accepted prefix (0..width) against
serial decode: live global KV rows, sliding-window KV, contiguous FIR bytes and
logical bookkeeping, followed by one more cycle's logits. Dead rejected KV
outside the committed horizon is excluded. The receipt names the first owner
and differing byte; this remains a diagnostic, not a tolerance.

For Small MC, the eager commit diagnostic also accepts `--gqa-kv-cache i4m`
or `i8:i4m` with `--core-view original --swa-kv-cache i8 --draft-kv-cache fp8
--prefill-waves 1 --host-cache-bytes 0`. Use one device or a distinct
`--split-device`, up to 64 decode rows and page-aligned prefill capacity.
Keep each width within the current 64-token page. For example,
`--prefill 120 --width-invariance 1,8 --commit-invariance` includes a page
seal. Graph replay, wide batches and Small BMS serving remain disabled.
Run through `scripts/bench/golden-run.py --family inkling2 --spark-hosts ...`.
Without `--width-invariance`, Inkling cold golden streams one native MXFP8 or MC EXL3 expert layer at a time.

`cuteafd step5-golden --golden TOKENS_DIR --nll --last-layer 91` accepts a
`tokens.bin`-only directory for same-engine core-view comparisons (2..4096 U32
tokens). No `--window` is needed; `--save-logits` retains the actual selected
view identity. This mode reports finite logits and engine NLL only, not reference
qualification, and refuses reference-dependent layer, final-norm, FP8 and prefix
checks. A present `meta.json` always selects the existing pinned-reference path
and its identity checks; missing or invalid reference fields never fall back.

`cuteafd qwen35-golden --golden DATASET --window ID` also accepts the pinned
published compact fidelity dataset for graph qualification when decode graphs
are enabled. It compares full decode logits byte-for-byte across graph-off,
graph-on warm-up and graph-on measured passes, requires measured replays and
identical NLL, and optionally runs `--verify-check` and `--prefix-check`. This
same-engine oracle does not replace the standard card's external top-1024
quality, strict lossless speculation or prefix-cache gates. Full-logits golden
inputs retain their existing reference checks; compact graph mode does not
support draft/MTP comparisons or `--save-logits`.

With `CUTEAFD_TARGET_HEAD=exact`, `--exact-head-sweep 64` checks every decode
and committed verify width against eager singleton logits. Builds with the
`dev-qwen-wide-golden` feature also accept `--exact-head-sweep 128` for dense
Qwen3.5 and Qwen3.8. Use one GPU, one state slot, non-BMS KV and decode graphs
without a drafter, `--prefix-check` or `--verify-check`. Serving remains capped
at 64 rows.

## Identity and instance

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `MODEL_ID` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | HF repo id | Checkpoint to serve; starting configs always set it. |
| `MODEL_REVISION` | `1bae0e1088993b9b82de08f59de5be5a34e42170` | empty or 40–64 lowercase hex | Empty takes the hub checkout. |
| `FAMILY` | empty | a family id (`qwen4_moe`, `glm5_flash`, ...) | Build family for a checkpoint whose metadata is not local yet (`wip.sh` scopes the build from it); the launch refuses a value that differs from the checkpoint's family. |
| `SERVED_MODEL_ID` | `MODEL_ID` | string | Public id in the API. |
| `INSTANCE` | unset | `[A-Za-z0-9_.-]` | Namespaces containers and state. |
| `WIP_INSTANCE`, `WIP_ROOT` | unset | instance / absolute path | `--wip` slot staging. |
| `WIP_BUILD_SEED` | `kakapo` | seed | Site build seed. With no explicit setting, `wip.sh` requests one RoCE Spark (`sparks:1`, across all 8 serving Sparks; set `CUTEAFD_WIP_SPARK_PREFER` to opt into preferred member ordering without changing the default pool order). Set `WIP_SEED_HOST` or `WIP_BUILD_SEED` to `kakapo` or `cassowary` for the 3-slot `lan_seeds` build pool with `rhea`/`moa` fallback. A dedicated fabric name selects the RoCE pool without preferring that host. Use `--seed HOST` to pin the WIP build. |

Dual-use 3-slot WIP build seeds (`kakapo`, `cassowary` — also serving Sparks
ranks 6–7 on 200G RoCE) are contacted only after their PeerSwarm seed lease is
granted; automatic placement uses the grant's actual winner, not a speculative
host probe. An unreachable winner fails without unleased fallback. Their
persistent build containers are CPU-only (no GPU device request); old GPU-bound
seed containers require an explicit expert-leg `--refresh-containers` before
reuse. Serving Spark containers are unchanged. When building on a 3-slot seed
(`kakapo`, `cassowary`) with remote serving targets and SparkNest available
(unless `CUTEAFD_WIP_SEED_TRANSFER=stream`), `./wip.sh` stages and seals the
finished Spark expert half onto SparkNest, replicates it to the local fabric
host, and writes `slots/NAME/seed-host` and `slots/NAME/spark-nest.json` before
releasing the build seed lease. Distribution then reads directly from SparkNest
and locks only the serving Sparks, never re-acquiring the build host; dedicated
fabric seeds (`ostrich..moa`) stream directly without SparkNest staging. Slot
cleanup (`--recreate`, failed clone rollback, and `wip-cards.py --cleanup`)
deletes the slot's SparkNest archive folder.

On raptor, the main checkout's `scripts/dev/cache-gc --hosts local --plan`
lists SparkNest slots alongside eligible local WIP removals. Only a reviewed
`--apply --plan-in` can remove those archives. The reference check covers
`builds/*/slots` in the canonical cache, including direct custom WIP roots.
Records under deeper `WIP_ROOT` paths or alternate `CUTEAFD_CACHE_ROOT` or
`PEERSWARM_CACHES` locations are outside that check and may need the seed host
again. Review shared archive use before applying the plan.

A local `scripts/build/build-dev-images.sh` rebuild immediately moves the shared
coordinator and Spark default image tags, even before its branch merges. Existing
containers retain their old images; rebuild them with `./wip.sh --refresh-containers`
when adopting the new toolchain. Each WIP build pins immutable per-host image IDs
for its entire invocation, including container creation, native cache keys and
sealed metadata, so a concurrent default-tag move cannot change its build inputs.
Versioned `tc-*` image tags remain available for older checkouts.

WIP coordinator and Spark AOT kernel exports run CPU-only (`CUDA_VISIBLE_DEVICES=""`)
with no GPU device or hardware lock required, bounded by host-wide CPU worker
admission and PeerSwarm resource locks (`build` for Cargo and `build,export-mem`
for coordinator AOT exports when `CUTEAFD_WIP_BUILD_SLOT=on` and `peerswarm.toml`
defines `export-mem`).

`CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT` sets the Docker `--memory` and
`--memory-swap` cap (canonical integer bytes, no additional swap; positive Docker
byte size >= `10.5g`) applied when `./wip.sh` creates a coordinator container.
When unset, `./wip.sh` defaults to `min(96 GiB, floor(host_total * 0.55))`
(leaving >= 85 GiB on a 183 GiB host for serving, `sparknestd`, `peerswarm`, and
the OS; Spark containers are untouched). Existing containers keep their creation
settings on incremental reuse; rerun `./wip.sh --refresh-containers` to apply a
new memory cap. At startup, `./wip.sh` validates the container cap and computes
an advisory `CUTEAFD_EXPORT_JOBS` preview (`--no-export-admission`) without
aborting `--dry-run`, cache-hit/slot-reuse/`--from-slot` runs, or a second
`./wip.sh` queueing on `build,export-mem` while host RAM is momentarily low.
Real fail-closed coordinator export admission runs at lease grant inside
`exec-with-budget` only on a native export miss (`--role coordinator|both`),
using live `allocatable_memory.host_allocatable_memory()` (`30 GiB/worker` plus
a `32 GiB` host headroom reserve, failing closed below `36 GiB` allocatable RAM
or below `34 GiB` effective container memory limit (`30 GiB/worker + 4 GiB`
container overhead), capped at `2` workers by default, and clamping even
explicit `CUTEAFD_EXPORT_JOBS` to the safe host-available and container-limit
bounds); `./wip.sh --dry-run` prints the resolved container memory flags,
advisory coordinator worker preview, and native export locks.

`./wip.sh --from-slot NAME` clones an existing slot within the selected
`WIP_INSTANCE`/`WIP_ROOT`. For `--role coordinator`, when
`slots/NAME/spark-nest.json` points to an existing sealed SparkNest archive,
the clone re-seals and stages the Spark half via SparkNest without locking or
contacting the original build host; slots without `spark-nest.json` reuse
`slots/NAME/seed-host` (older slots are located with bounded instance-container
probes), and an explicit `--seed HOST` that conflicts with the source seed
fails with the host and source path before cloning. For `--role expert` or
`--role both`, the Spark half is rebuilt on any free build host from the pool
(or explicit `--seed HOST`) without touching or locking the source slot's build
host.

Sealed `./wip.sh` slots and `--from-slot` clone destinations are immutable per
clean commit and build options. Rebuilding the exact same clean commit and build
key/options without `--from-slot` reuses the slot idempotently when the caller
owns it (matching `(PEERSWARM_PEER, PEERSWARM_ITEM_ID)` or `CUTEAFD_WIP_TASK`,
a legacy slot with matching `item_id` and no recorded `owner`, or a manual
hand-run with no owner/item on either side). Clean commits also compare
`META.json`'s `build_key` and recorded build-options key so two clean builds of
the same HEAD with different families or Cargo features do not silently swap the
slot. Dirty working trees (`<sha> dirty`) remain mutable across edit loops
(`./wip.sh` prints `# note: dirty working tree — slot <slot> is mutable across
edit loops`). Building a different commit or clean build options into an
existing slot, or cloning into an existing slot, fails closed by default and
prints the deterministic `<slot>-<sha8>` suggestion (re-running `--from-slot`
against a destination that already holds the same commit explicitly notes that
and suggests dropping `--from-slot` to reuse it). Pass `--auto-name` to opt in
to deriving a fresh immutable `<slot>-<sha8>` (clones still require a
destination slot that does not exist yet; if a `--from-slot` compile fails
before sealing, `./wip.sh` rolls back the freshly created local and Spark clone
destination so the base binary is never left sealed under the new slot's name).
`--recreate` checks the named slot's owner/peer (refusing foreign peers and
refusing unowned slots when `PEERSWARM_PEER` or `PEERSWARM_ITEM_ID` is set)
without tripping the pre-recreate commit collision check, then clears this
instance's `slots/` directory and build caches; any recorded disagreeing owner
or item on the named slot always fails closed even with `--auto-name` or
`--recreate`. `--result-json FILE` atomically writes the resolved slot JSON (and
live builds also write `<WIP_ROOT>/slot-resolve-<requested>.json` after sealing
and print `WIP_RESOLVED_SLOT=...`); `./wip.sh --dry-run` runs the identical pure
slot resolver without modifying `<WIP_ROOT>`.

The launcher binds a persistent kernel cache read-write at
`/var/cache/cuteafd/kernels` in each serving container and sets
`CUTEAFD_KERNEL_CACHE_DIR` inside it to that path. Each host defaults to
`$XDG_CACHE_HOME/cuteafd/kernels` when that base is absolute, otherwise
`$HOME/.cache/cuteafd/kernels` under its own login. To relocate it, export `CUTEAFD_KERNEL_CACHE_DIR` in the launch environment
with an absolute path on the coordinator and all Sparks. Paths must omit
`.` and `..` components, commas, double quotes and line breaks. Use a dedicated
directory owned by and writable by the local launch user. It survives
`--restart` and image changes. This mount alone does not enable compilation.

For internal coordinator preflight, `cuteafd plan --layout --expert-aot-bundle FILE`
takes a JSON object with `schema` equal to `1` and a nonempty `packages` array.
Each entry names a `family` (`exl3` or `fp8`), embeds its exporter’s Stage A
`metadata` object, and lists matching build `options` as strings without role,
output or toolchain arguments. The planner resolves the selected packages in
`CUTEAFD_KERNEL_CACHE_DIR` before admission and holds their pins until it exits.
Set `CUTEAFD_AOT_OFFLINE=1` to require cache hits. This requires the installed
coordinator compiler kit and leaves serving defaults unchanged.

For V4.1 native EXL3 on local RTX, use `cuteafd plan --layout --expert-aot-discover FILE`
with `--spark-ranks 0 --speculator off --exl3-prefill exact --exl3-decode exact`.
This internal preflight derives the coordinator package from checkpoint headers,
TP width and resolved prefill capacity. It runs metadata prediction in an export
slot, admits against that prediction, then resolves and pins the verified package.
It writes the bundle to a new file for Python-free offline replay with
`--expert-aot-bundle FILE`. Discovery requires Python and online cache mode.
Serving and the default planner still use installed manifests.

The host-only environment overrides `CUTEAFD_SPARKNEST_RUN_DIR` and
`CUTEAFD_FUSE_SYSFS_ROOT` select the source directories for the optional
read-only SparkNest control and FUSE connection mounts (defaults
`/srv/sparknest/run` and `/sys/fs/fuse/connections`). Container destinations
remain unchanged. Tests seed private directories through the shared fixture;
these are not `KEY=VALUE` launch-config keys.

## Hardware placement

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `RTX_GPUS` | `auto` | `auto`, `1`, `2` | Coordinator GPUs the layout may use. On DeepSeek V4.1, `auto` prefers two P2P-connected cards when a non-occupied partner has enough free memory and otherwise falls back to one card; explicit counts and `COORDINATOR_GPUS` pairs pass straight to planner admission. |
| `COORDINATOR_GPUS` | lowest index | ordered ids, primary first | Explicit GPU pair. |
| `COORDINATOR_SPLIT` | `auto` | `auto`, `heads`, `off` | Split a two-GPU layout by heads; `off` serves from the primary. |
| `SPARK_COUNT` | every available | `0`–`8` | Upper bound on physical Spark ranks available to the deployment (experts, media or drafter); the planner may use fewer when ranks have no role. `0` is accepted for every family when the planner can fit all owners on the selected RTX GPUs. Only ranks assigned a role start containers, using their configured host indices (unused indices may be skipped); expert peers include expert ranks only. |
| `SPARK_HOSTS` | pool order | comma list | Explicit rank order, same length as `SPARK_COUNT`. |
| `SPARK_<rank>_HOST` | pool host | hostname | Ranks 0–7; required for a host outside the pool. |
| `SPARK_<rank>_LANE_A` | pool value | IPv4 | Rail A address for that rank. |✓ |
| `SPARK_<rank>_LANE_B` | unset | IPv4 | Rail B; all active ranks or none. |
| `EXPERT_BACKEND` | `auto` | `auto`, `local`, `spark` | `local` requires `SPARK_COUNT=0`. Dense Qwen is local-only; the planner admits other families by fit. |
| `RTX_EXPERT_LAYERS` | `auto` | `auto`, `all`, `N` | Pool-first onboarding of routed-expert layers on the RTX pair. |
| `RTX_EXPERT_PEER` | `off` | `off` | `on` is refused; TP2 halves replaced it. |
| `EMBEDDING` | `gpu` | `host`, `gpu` | Untied token-embedding placement. Kimi, Step-5, Muse and Qwen4 MoE accept `gpu` only; plan and serve refuse `host`. Qwen4 MoE host embedding requires separate physical qualification; the existing GPU-only measured graph reserves (exact or live) do not qualify it. |
| `EXPERT_PORT` | `19441` | 1–65535 | Expert-worker port. |
| `HOST_ISA` | `auto` | `auto`, `x86-64-v2`, `x86-64-v4` | Native library ISA. |
| `RDMA_BOND_BALANCE` | `off` | `off`, `labels`, `probe` | RoCE v2 flow-label placement on a coordinator bond. |
| `MAPPED_SCALE_PRELOAD_GIB` | `auto` | `auto`, GiB | Host-RAM policy/cap for preloading mapped tables (V4.1 Engram and any checkpoint with separate split per-row scale tensors). `auto` (default) applies an effective `8 GiB` scale-only cap whenever mapped tables stay local and the host has at least `64 GB` of RAM installed (`MemTotal ≥ 60 GiB`, accounting for firmware/kernel reservations; below `60 GiB` `MemTotal` the auto cap is `0`), preloading ONLY separate split per-row scale tensors (`scale_bytes ≤ 8 GiB`, e.g. `~5.72 GiB` on official V4.1 FP8+UE8M0, `~1.43 GiB` on FITQ 2.0 `int8row`/`fq6`) into anonymous host RAM (`ResidentBytes`) when they fit both within the admitted host budget (10% headroom) and within remaining host RAM after fixed host owners and the resolved local host prefix-cache quota (so `auto` never refuses a previously-fitting start and never pushes `HOST_CACHE_PLACEMENT=auto` from local RAM to Sparks). `auto` never promotes full row tables, stays `0` on interleaved tables without separate scales (`StridedPLE`, Qwen4 PLE, Hy4-flash), lets `ENGRAM_PLACEMENT=auto` promote to Spark RemoteArena (suppressing local preload to `0`), and is accepted with explicit `ENGRAM_PLACEMENT=spark`. If `ENGRAM_PLACEMENT=auto` selects `spark` at admission and a Spark declines during startup, the live fallback stays mapped-only (`preloaded_bytes = 0`) for admission safety rather than allocating uncharged host RAM post-admission. Explicit `0` disables preload unconditionally; explicit positive GiB preserves the numeric cap (scales when they fit `N`, or full row tables when all tables fit `N` and available host RAM, e.g. `≥ 189 GiB` on V4.1 FP8/StridedPLE). Explicit `ENGRAM_PLACEMENT=spark` refuses explicit nonzero numeric values. |
| `ENGRAM_WARM` | `off` | `on`, `off` | DeepSeek V4.1, Qwen4 Flash Next (`qwen4`), Qwen4 35B MoE (`qwen4_moe`), and Hy4-flash (`hy4_flash`): read mapped Engram / PLE n-gram tables into page cache after readiness (keeps `ENGRAM_PLACEMENT=auto` local in both `cuteafd plan` and serving; refused with `ENGRAM_PLACEMENT=spark`). The kernel can drop these pages again when other programs need memory. Qwen4 Flash Next and Qwen4 35B MoE therefore also lock a coordinator-served PLE table in memory after readiness, without an option: the whole table or nothing, and only while the host and every container limit keep the larger of 16 GiB and a quarter of their memory available on top of it and of what the prefix and media embedding caches may still take. The table is unlocked at once, for the rest of the run, as soon as that margin is touched. It needs a memlock limit (`ulimit -l`) of at least the table. The log says `mapped table locked in memory`, `not locked` or `unlocked` with the reason, and the table stats show `locked_bytes`. For these two families `on` adds nothing once the table is locked; it still fills the page cache when locking is refused. |
| `ENGRAM_PLACEMENT` | `auto` | `auto`, `local`, `spark` | DeepSeek V4.1, Qwen4 Flash Next (`qwen4`: `160 B/row` FP8 or `320 B/row` BF16 PLE), Qwen4 35B MoE (`qwen4_moe`: `128 B/row` FP8 PLE), and Hy4-flash (`hy4_flash`: 4 layers × 16 heads = 64 columns, `100 B/row` row-interleaved FP8 Engram; BF16 Engram tables, as Hy4.1-flash has them, stay `local` and explicit `spark` is refused): Engram / PLE n-gram table placement. `auto` is fit-driven across all Spark topologies (`SPARK_COUNT > 0`) — including table-only Spark topologies where RTX GPUs hold 100% of routed experts and Sparks host only the RemoteArena table: it promotes to Spark RemoteArena (`remote-arena/engram`, populated via single-pass contiguous SparkNest bulk push on SparkNest checkpoints or Spark-local parallel mount read on local/NFS checkpoints; LPT-sharded across the table's head columns and sized from `EngramColumnMap::per_rank_arena_bytes()`) whenever local preload leaves table bytes un-preloaded, `ENGRAM_WARM=off`, Spark leftovers fit after any higher-priority `remote-arena/kv` (V4.1) and routed experts, all Spark peers share one coordinator RDMA endpoint, and every Spark commits — falling back cleanly to mapped-only `local` (`preloaded_bytes=0`, staying mapped-only for admission safety rather than allocating uncharged host RAM post-admission even under `MAPPED_SCALE_PRELOAD_GIB=auto`, and reverting coordinator host `RowCache`(s) to non-THP and `0` registered scratch) after confirmed all-rank cleanup if a Spark declines. Topologies whose Spark leftovers cannot fit or whose Spark peers split across multiple coordinator RDMA endpoints stay `local` naturally with an explicit reason. Hardware-verified V4.1 cells (`1× RTX + 4× Spark` FP8 / StridedPLE on 96 GB RTX PRO 6000) promote silently; any other feasible V4.1, Qwen4 (`qwen4`, `qwen4_moe`), or Hy4-flash (`hy4_flash`) topology, card class, or encoding promoted under `auto` emits a structured `[UNQUALIFIED_WORK]` warning (`target="cuteafd::unqualified_work"`, `area="engram_placement"`, emitted on live Spark attach or final admitted `cuteafd plan`). Hard blocks remain only for genuine ABI incompatibilities (V4.1 `144 B/row` NVFP4 Engram tables and EXL3 V4.1 checkpoints). Explicit `spark` refuses `ENGRAM_WARM=on`, `SPARK_COUNT=0`, explicit nonzero `MAPPED_SCALE_PRELOAD_GIB` (V4.1; `auto` and `0` are allowed), insufficient Spark headroom, and multi-endpoint coordinator RDMA fabrics. |
| `ENGRAM_MODEL_ID` | V4.1 EXL3: `deepseek-ai/DeepSeek-V4.1-Flash-1214`; Hy4-flash FITQ 2.0: `wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC` (retired) | HF repo id | The checkpoint the Engram tables come from when the served one has none the engine runs: V4.1 EXL3 quants carry none, Hy4-flash FITQ 2.0 packages without FP8 tables of their own have BF16 ones, which are neither read nor charged (Hy4.1-flash reads its own BF16 tables and takes no second checkpoint). For Hy4-flash it needs FP8 tables made from the same original checkpoint and revision as the package (else the start is refused) and also supplies the vision tower when the package stores its own encoded, unless `VISION=off`; without a tower there, `VISION=auto` serves text only and images are refused by name. The tables stay with the coordinator (`ENGRAM_PLACEMENT=spark` is refused), and so does a tower taken from it. The plan and the log name the source, and the plan lists the tensors taken from it. Refused for a checkpoint with its own tables. |
| `ENGRAM_MODEL_REVISION` | pinned for the default source, else its `refs/main` | 40–64 lowercase hex | Revision of `ENGRAM_MODEL_ID`. Both revisions are part of the prefix-cache identity. |
| `CUDA_MODULE_LOADING` | CUDA default (`LAZY`) | `LAZY`, `EAGER` | V4.1 and GLM Flash; `EAGER` costs startup time and memory (about 212 MiB more on RTX 5090), avoids first-shape hangs. Whenever any in-process sidecar (`SIDECAR_LFM3`, `SIDECAR_ASR`, or `SIDECAR_TTS`) is active on any primary family, both `run-family.sh` and `cuteafd` process startup (before Tokio runtime spawn or any CUDA call) automatically switch `CUDA_MODULE_LOADING=EAGER` so CUDA modules load before primary KV sizing and never deadlock a live primary decode behind a stream wait; explicit `CUDA_MODULE_LOADING=LAZY` with an enabled sidecar fails closed. |
| `SPARK_INTAKE` | `auto` | `auto`, `gpu`, `pinned`, `host` | How routed partials reach the coordinator GPU. |
| `SPARK_PREFILL_REPLY_FORMAT` | unset (BF16; Ergo EXL3 `i6` with `mean` when the package has a `reply_ref` sidecar, other Ergo `i8`) | `bf16`, `fp8`, `nvfp4`; Ergo also `i8`, and `i6` on EXL3 experts | Spark prefill replies. NemoChonk Nano MXFP4 supports FP8 and NVFP4 in either phase. NemoChonk Flash and EXL3/FITQ experts require BF16 in both phases, except GLM-5.4, whose decode replies can be `fp8` or `nvfp4`. FP8/NVFP4 exported only in release builds (Ergo exports every format). `i8` and `i6` are refused outside Ergo, and `i6` on Ergo MXFP4 experts. |
| `SPARK_DECODE_REPLY_FORMAT` | unset (BF16) | `bf16`, `fp8`, `nvfp4`; Ergo also `i8`, and `i6` on EXL3 experts | Same for decode replies. |
| `SPARK_REPLY_TRANSFORM` | unset (`off`; `mean` for Ergo EXL3 `i6` prefill, explicit or by default) | `off`, `mean` (Ergo EXL3 only); `svd` refused until its derivation is bound | Reference transform on compressed Spark partial replies: each record is sent against its rank's unit direction with an exact F32 gain, and the coordinator adds the gain back (`cuteafd_core::reply_ref`). `mean` needs the package in the Hub or SparkNest cache with its complete `reply_ref` sidecar file, and applies only to Ergo EXL3 `i6` or `i8` prefill replies; decode, MtpVerify and scored decode-section replies stay plain in their own format. Referenced `i8` records grow by a 16-byte gain trailer (8,576 to 8,592 bytes at width 8192); `i6` keeps 6,416. Full tier on `ergo-mc-k8-compact-min` (2026-12-14, one launch per arm, 21,695 generated rows), grouped `i6` with `mean`: against grouped `i8` ΔKL +0.0013, KL upper95 0.0043, top-1 loss +0.0010, upper95 0.0032 (within the 0.005 limits); against `rank` `i8` ΔKL +0.0029, KL upper95 0.0059 (over the limit), top-1 loss +0.0022, upper95 0.00498. It is the default by operator decision 2026-12-15, with that miss known; `SPARK_PREFILL_REPLY_FORMAT=i8` or `SPARK_REPLY_TRANSFORM=off` restores `i8`. This covers prefill replies only. Speed on the same card (one pair, #18093): 8K prefill 2,309 tok/s against 1,807 with `i8` (1.28x); decode replies are unchanged. Refused (fatal at startup and in `cuteafd plan`): with `ERGO_SPARK_EXL3=grouped` unless prefill uses `i6`, for an explicit `mean` without a usable sidecar, on MXFP4 experts, with a `bf16`, `fp8` or `nvfp4` prefill format, and outside Ergo. Charges, only when on: the coordinator's direction staging and pinned host table, and on each Spark its directions plus, at load, their RemoteArena and the sidecar mean slice. |
| `MIMO_WEIGHT_POLICY` | `auto` | `auto`, `checkpoint` | MiMo weight precision policy. |
| `EXPERT_SWAP_BOUNDARY` | `off` | `off`, `static`, `on` | GLM-5.3-Flash, GLM-5.4, Hy4-flash, NemoChonk, Ling-3.3-flash, Qwen4 MoE, and DeepSeek-V4.1-Flash FITQ 2.0 + Spark launches (1×RTX on GLM-5.3-Flash, GLM-5.4, Hy4-flash, Ling-3.3-flash, and Qwen4 MoE; 1×RTX and 2×RTX TP2 (`static` and `on`) on DeepSeek-V4.1-Flash with a single decode lane (`DECODE_LANES=1`, chosen automatically on 2×RTX when `DECODE_LANES` is unset; explicit `DECODE_LANES=2` is refused) and `RTX_EXPERT_LAYERS=0` permitted when paging populates a paired partial cache — with `RTX_EXPERT_LAYERS=0` and an automatic KV pool (`POOL_TOKENS` unset), the KV pool grows first, so set a fixed `POOL_TOKENS` if you want a larger expert cache; 1×RTX and 2×RTX TP2 on NemoChonk, with ragged FITQ 2.0 checkpoints remaining 1×RTX. NemoChonk pages compact layers by width class when routed decode and prefill both resolve to INT8. Otherwise compact layers stay whole. Compact paging emits `[UNQUALIFIED_WORK]`; `--expert-swap-boundary`, forwarded by `run.sh` / `scripts/launch/run-family.sh` to `cuteafd plan` and coordinator `serve` when `static` or `on`; Spark `expertd-native` workers construct `#1518` pull export unconditionally and do not take this key). `off` keeps v10 whole-layer onboarding unchanged; `static` enables balanced partial-layer RTX expert caching overlapped with masked Spark decode waves on 1×RTX (and 2×RTX TP2 on NemoChonk and DeepSeek-V4.1-Flash, holding identical residency maps across both cards) + Sparks FITQ 2.0 slot-ABI checkpoints (prefill of such layers runs on the Sparks, see `EXPERT_PREFILL_ON_CARD` below); `on` adds step-boundary lossless online expert swapping over `#1518` expert pull (`EXPERT_SWAP_BOUNDARY=on` supports 1×RTX + 1 to 8 Sparks — including `EP×TP` — on Hy4-flash and Ling-3.3-flash, 1×RTX or 2×RTX TP2 + 1 to 8 Sparks — including `EP×TP`, with each card pulling only its overlapping Spark TP ranks into its own pull area and publishing synchronized step-boundary swaps — on NemoChonk, 1×RTX or 2×RTX TP2 + pure-TP (`EP=1`) Sparks on DeepSeek-V4.1-Flash, and 1×RTX + pure-TP (`EP=1`) Sparks on GLM-5.3-Flash, GLM-5.4, and Qwen4 MoE; speculative drafting is supported under per-step lossless pinned-map invariance — see [online swaps and drafting](#online-swaps-and-drafting); qualified `1×RTX + 2×Sparks` cells are `static` and `on` without drafting on GLM-5.3-Flash, Hy4-flash, Ling-3.3-flash, and Qwen4 MoE plus `static` with a drafter on Hy4-flash (`#1573`), Ling-3.3-flash (`#1571`), and Qwen4 MoE (`#1577`), and all four on NemoChonk-Flash, `on` with MTP included ([results](models/nemochonk.md#expert-paging), `#1575`), and `on` with dSpark on Ling-3.3-flash ([results](models/ling33.md#expert-paging), `#1651`, `#1659`); DeepSeek-V4.1-Flash is qualified with `static` and `on`, both with dSpark, on `1×RTX + 3×Sparks` ([results](models/deepseek_v41.md#expert-paging), `#1580`). `on` + drafting emits `[UNQUALIFIED_WORK]` on the other families until `#1520` Step 4 live GPU fixed-snapshot `R_t` verify-vs-serial-decode bitwise qualification clears each family, and GLM-5.3-Flash `static` + drafting, GLM-5.4, NemoChonk-Nano, 2×RTX NemoChonk, 2×RTX DeepSeek-V4.1-Flash (`#1750`/`#1756`), DeepSeek-V4.1-Flash without a drafter, and other Spark counts on GLM-5.3-Flash / Hy4-flash / Ling-3.3-flash / Qwen4 MoE / NemoChonk-Flash / DeepSeek-V4.1-Flash also emit `[UNQUALIFIED_WORK]` until live GPU qualification clears them). Other families, non-FITQ2 checkpoints, and unknown values fail closed. |
| `EXPERT_PREFILL_ON_CARD` | `none` | `none`, `all` | NemoChonk, Ling-3.3-flash and GLM-5.4 with `EXPERT_SWAP_BOUNDARY=static` or `on` (`--expert-prefill-on-card`). Test switch, not for normal use: who computes the prefill of an expert that the card and the Sparks both hold, see below. |

`/v1/stats` reports the route hits of every masked decode wave under `expert_cache` for `static` and `on` (`hit_rate`,
`hot_routes`, `cold_routes`, `waves`, and the swap counts of `on`), and `static` logs its hit rate every 10 seconds.
A route is hot if the card computes its expert. With `on`, `finish` counts the decode waves by what is known of when the card and the Sparks were done. `both` have two
times: the Sparks were later in `sparks_last` of them, `tied` are too close to tell apart and get equal times, and in
`bounded` only the order is certain and the card's time is a bound that makes the distance too small. In `no_spark_route`
the card computed every expert. `missing` have no times: in `unordered` both sides finished during one pause of the
worker, and in `overdue` the card's time never came.

A server of NemoChonk, Ling-3.3-flash, GLM-5.4 or DeepSeek-V4.1-Flash (1×RTX) with `on` also decides which of the experts
the card holds it computes in decode. The Sparks hold them as well, so nothing is moved for it: where the card is done last,
it leaves its most used experts of that layer to the Sparks, and it takes them back where it waits for the Sparks. The rule
learns from the finish times above while the server runs, per layer and per number of requests (1, 2, 3 to 4, 5 to 8, ...),
and starts with every expert on the card. There is no option for it, and nothing is stored. Which experts are swapped does
not depend on it, as an expert's use counts wherever it is computed. `decode_share` shows `kept`, the part of the use of the
card's experts that the card is meant to keep (mean of the layers), `sparks_last_target`, the part of the waves in which the
Sparks are meant to be last, and `sets_changed`, how many times a layer got another set. A low `hit_rate` is therefore no
fault with `on`. The set changes only between steps, never within a drafting round.

With `static` and `on`, a server starts with the experts on the card that earlier servers of the same instance used
most. Both save how many decode waves used each expert, wherever it was computed, in `expert-use-<org>--<model>.json` in
the instance's usage folder (`~/.cache/cuteafd/instances/<instance>/usage/`, `--usage-dir` of the coordinator): once a
minute while they decode, as soon as the signal to stop arrives, and when they end in order. They share the file, so either
learns from the other. `static` keeps its map until it ends; what it counted only helps its next start. It counts on the thread that sends the waves
to the Sparks, after a wave is out, and writes on another one: no step waits for it and the card does nothing for it.
With a pair of RTX cards and `static`, the two halves use the same slots. The cache ranks experts across unpinned
layers by the fraction of decode waves that used them. Ties favor a balanced fill. A layer with no slots can still
earn slots on the next start through its Spark waves.
Without a file the start is the one it always was: the lowest expert numbers of each layer. A file is
left out with one warning in the log if it is damaged, belongs to another package or another build of it, or counts in
another unit than waves. It never stops a start, and the next save replaces it. It holds numbers of experts and waves,
no text and no tokens.

- Older use counts half after 5 million decode waves of a layer. At 13 to 30 ms per step that is 18 to 42 hours of
  uninterrupted decoding, for every model. An afternoon on another topic therefore changes little, and a lasting change
  wins within days.
- `cuteafd plan --usage-dir DIR` ranks by the same file, and the launcher gives the plan the folder if it has a file.
  The server reads the file itself and plans its memory from what it read. If the file changed after the plan, the
  server's own plan counts.
- `off` neither reads nor writes the file. `USAGE=off` is about requests and doesn't turn it off.
- Two servers that share a folder don't damage each other's file, but the one that saves last wins: what the other one
  counted since its start is lost. Give each its own `INSTANCE`, and both keep their use.
- `--restart` lets the old server end in order before the new one is planned, so that its last use is saved and read. An idle
  server ends within seconds. Running requests get 10 seconds to finish, and after 30 seconds at the latest the server is killed;
  then only the use since its last save is missing.
- If you stop the container yourself, give it at least 30 seconds: `docker stop -t 30`. Docker's default of 10 can be too
  short for the save at the end: in our runs it came 2.4 to 8.5 seconds after the signal. The launcher already waits 30 seconds.

What it brings depends on how much the work resembles the earlier work. Measured with Ling-3.3-flash 2bpw on 1 RTX +
2 Sparks without a drafter, 8 requests at a time, against a start without a file (4 starts each, #1744):

| Saved from | `static`, tok/s | `on`, tokens in the first 30 s |
|---|---|---|
| similar work | +30 % | +14 % |
| other work | -1.6 % | no loss |

With `on` this is a head start: after about a minute and a half of decoding the swaps had caught up. With `static` the experts stay as they
are, so a file from other work keeps costing a little: technical prompts ran 1.6 % slower with a file from
non-technical ones, and humanities prompts about 3 % slower with a file from technical ones.

**Comparing speed**: the start map follows from the package, the settings and this file, so two runs are only comparable
if they start from the same file. Each run changes it, and two instances have two folders and thus two
histories. Before each run, delete the file, put the same copy in place, or name another folder with `CUTEAFD_USAGE_DIR`
in the environment of `run.sh`. The server logs `expert paging: saved use found` with the file, the time it was saved
and its waves, and `expert_cache.start` in `/v1/stats` says what the start map follows: `none`, `saved_use` with its
`saved_at`, or the diagnostic `ranking`. `cuteafd bench smoke`, and with it `scripts/bench/wip-cards.py`, takes care of this: every start gets a
new usage folder, which its result names as `usage_dir`. An arm starts from a saved file only if you name one
(`--expert-use ARM=FILE`, or `expert_use` in a smoke matrix), and then each start gets its own copy. The run keeps the
file it began with and refuses a resume with another content, and a start that did not take the file fails.

With `on`, an admin can read and steer a running server over HTTP. The routes take the
[console cookie](usage-and-console-access.md#the-dashboard-and-console-access), never an API key.

| Route | Body | |
|---|---|---|
| `GET /console/expert-paging` | | The state: mode asked for and in force, map epoch, moves left, what is under way |
| `GET /console/expert-paging/map` | | `{"epoch": ..., "map": ...}`: per paged layer the experts on the card and those it computes in decode |
| `PUT /console/expert-paging/mode` | `{"mode": "hold"}` | `run` moves experts as ever, `hold` orders no more moves, `locked` also fixes which experts the card computes |
| `POST /console/expert-paging/goal` | `{"goal": {"map": ...}, "then": "locked"}` | Moves to the map of another server. `{"goal": "current_use", ...}` moves to the experts that `run` would work towards with the use counted so far. `then` is the mode afterwards. With `"dry_run": true` it only answers `{"moves": n}` |
| `DELETE /console/expert-paging/goal` | | Calls the goal off. The mode asked for with it stays |
| `POST /console/expert-paging/use/save` | | Saves the use now instead of within the minute |

A change answers with the state without waiting for its effect, which comes between two steps, also on an idle server. It is done when
`pending_request` is false and `settled_epoch` is a number. With `hold` and `locked` the experts then stay as they are;
with `locked` two servers with the same map also compute alike. `run` never settles; there a goal is reached once
`has_goal` is false. An idle server in `run` works off the use counted so far, but leaves a goal it has reached only for new
use. A save is done once `use_saved_at_ms` is later than the request. `null` there means that there is no file, as no
use was counted yet: a save has nothing to write then, and there is nothing to wait for. Nothing of this outlasts a restart.

A map fits every server with the same package and revision that holds as many experts per layer on the card. A package in a
folder of your own has no revision; there the folder's name, not its path, and the number and bytes of the tensors in its index
have to be equal. Any other map is refused with the reason (409), and nothing changes. The map, a dry run and `current_use`
wait up to 2 seconds for the end of a step, then they answer `busy` (503); so does any goal while four such requests wait. Ask
again then. The 2 seconds limit this wait, not the whole answer, which can take longer on a server busy with other requests.

A server without online paging says so: `static`, `off`, families without it, and DeepSeek V4.1, whose own scheduler does not
take these requests yet.

```bash
# On each server: run.sh prints its unlock link, which sets the cookie.
curl -s -c a.jar -o /dev/null "$UNLOCK_LINK_A"; curl -s -c b.jar -o /dev/null "$UNLOCK_LINK_B"
curl -s -b a.jar http://a:8000/console/expert-paging/map | jq '{goal: {map: .map}, then: "locked"}' |
  curl -s -b b.jar -H 'x-cuteafd-console: 1' --json @- http://b:8000/console/expert-paging/goal
```

`CUTEAFD_EXPERT_SWAP_TRACE=FILE` is a coordinator process environment diagnostic, not a launch configuration key; off by
default, and it costs a few percent of decode speed while it is on. It writes JSON lines: every swap from order to
publication with its bytes and its repack time on the card, what each swap was worth after 4 seconds, the host cost at
the step boundary, and for a quarter of the masked waves the experts on each side and when the card's and the Sparks'
part of the layer finished by the card's clock, beside the finish times above. While it is on, the first word of
`FILE.mode` steers a running server: `run`, `hold` (no new swaps), `freeze` (no work at the boundary) or `pull`
(transfers without publication); `run` and `pull` take a rate in swaps per second as a second word.

`EXPERT_PREFILL_ON_CARD` (`--expert-prefill-on-card`, values `none`, `all`; default `none`) is a test switch for comparing
the two ways to prefill partially cached layers. Leave it alone in normal use: the engine is meant to balance this by itself
(#1649). It says who computes an expert in prefill when the card(s) and the Sparks both hold it. It needs NemoChonk (1×RTX
or 2×RTX TP2), Ling-3.3-flash (1×RTX) or GLM-5.4 (1×RTX) with `EXPERT_SWAP_BOUNDARY=static` or `on`; everything else is
refused. It is a launcher key and an option of `cuteafd plan` and the coordinator, like `EXPERT_SWAP_BOUNDARY`.

- `none`: the Sparks compute the whole prefill wave of these layers. The card(s) use their experts in decode only.
- `all`: the card(s) compute every expert they hold, the Sparks the others, and the two sums are added in FP32. This takes
  card memory from the expert cache for an expert workspace of prefill size, and one buffer of `PREFILL_ROWS` x the width of
  the experts' rows per prefill wave (BF16 on 1×RTX; FP32 on each card plus one BF16 reduced staging buffer on GPU 0 on 2×RTX TP2). With
  `on`, a prefill call counts as one step for the swaps: all its layers and waves compute on one expert map. A long prompt
  may take several calls, and swaps may commit between them, so its parts can use different maps, like the steps of decode.
  The same prompt can therefore give logits that differ in the last bits from one time to the next.
  A wave that uses none of the card's experts still starts the card's program, which then adds zero.

The two values may give logits that differ in the last bits, because the split rounds the card's part to BF16 once more.

Neither value is faster in every case (#1645, NemoChonk-Flash, 1 RTX + 2 Sparks):

- With `none`, the card waits for the Sparks in almost every prefill wave, about 4 ms in a wave of 2,752 rows and 6 ms in a
  prompt of 1,000 tokens. `all` helps most there: a short prompt alone is one wave.
- With `all`, the card no longer waits in full waves, because three are in flight. It is then the slower side, so more
  experts on the card cost time, and so does a lower clock. `all` also makes the card draw more power: under sustained
  prefill it reaches its temperature limit and slows down, and `all` can then be slower than `none`.

The best share therefore depends on the rows of a wave, the waves in flight, the experts the card holds and its clock at that
moment. That is a choice for the running engine (#1649), not for this switch.

## Memory and pools

One memory policy covers every family
([`cuteafd-core/src/memory_policy.rs`](../rust/crates/cuteafd-core/src/memory_policy.rs)).
Each device has one cap, and weights, KV, workspaces and the reserve all live inside it.
The planner fixes the layout (layer placement, onboarding, buffers) for `KV_TARGET_TOKENS`;
the pool then grows into what the fixed layout leaves, up to `KV_MAX_TOKENS`, and the launch
is refused below `KV_MIN_TOKENS`. The reserve breakdown includes named, measured components
(CUDA context and cuBLAS, loaded code, graphs, runtime growth, Spark worker process residency)
plus `FAMILY_RESERVE` and the explicit per-coordinator-GPU `release padding` allowance.
`GPU_RESERVE` and `SPARK_RESERVE` replace policy reserves. Physical occupancy and startup graph owners
(including node padding) remain charged. On coordinator GPUs this includes the CUDA context and
program code, whether the planner estimates them or the server samples them.
Startup and `cuteafd plan` print one line per device with the cap,
weights, workspaces, every reserve component and the KV target, min, max and pool.
A server samples what its cards hold before the weights. `cuteafd plan` cannot: that needs a CUDA context and
the loaded programs, and an old server may still be on the card. It counts 559 MiB for the context, the program
code by formula, and per card a `typical card baseline beyond the tables` of 68 MiB (110 MiB for NemoChonk,
whose tables have no program code). That comes from cards we measured, so the pool is an estimate: on a card that nothing
else uses the server's own is usually slightly larger, but what an idle card holds can vary. `--card-memory-sample FILE` plans with a real sample instead.
Sparks use each host's idle `/proc/meminfo` `MemAvailable` (GB10 unified
memory reclaims clean file cache; neither `MemFree` nor CUDA free is capacity).
The launcher refreshes a host-local idle sample when no GPU compute process is
resident. A busy host, including a server about to restart, uses only the last
idle sample from its current boot ID; missing or reboot-stale samples fail
closed with a stop-first hint. On `--restart`, this coordinator and selected
host/port workers stop before the idle probe, even if subsequent admission
refuses. Dry runs skip teardown and live probing. Plans retain sample
timestamps, uptime and age.
Offline and simulated plans use the provenance-stamped per-host
`serving_capacity/spark_memory.json` inventory in configured rank order; unknown
hosts require an explicit cap or live measurement. Direct `plan --config` resolves
named hosts in config rank order; `REPLACE-ME` placeholders or no host list use
labelled simulated canonical inventory. Rank-to-host order is not
rearranged. Workers also check live allocatable memory before loading weights.
`--spark-memory-samples` is the launcher's JSON measurement handoff to plan and
serve, not a user policy knob. Explicit `SPARK_MEMORY_CAP` /
`--spark-memory-cap` wins over measurements.
The historical single-RTX Kimi K3 EXL3 K2 + Core-K6 six-Spark min recipe
now leaves the cap unset and retains automatic pool sizing. A matched
2026-12-01 run admitted 2,196,864 KV tokens versus 640,704 with the former
110 GiB cap; the retired v5 card still records its original capped run.

The coordinator charges the SM121 worker process census (1,596,606,464 B,
moa/driver 580.178.04, 2026-11-07, #1454) inside `SPARK_MEMORY_CAP`:
steady anonymous PSS + file PSS + context-phase consumption, subtracting
context-phase file PSS growth to avoid overlap. The worker's live admission
checks future allocations against `MemAvailable`, so it does not charge that
already-resident process/context a second time. The historical 109,760,512-B
unattributed startup remainder is not an owner and is not charged.
`driver page tables` is one opaque runtime owner with distinct backing models,
not a tracked workspace or replaceable reserve. RTX portable pinned backings pay
ceil(bytes/512) per mapping coordinator context; aliases do not pay again.
Spark expert arenas pay 48 B per 4096-B page
(40 B vmalloc metadata + 8 B secondary page tables), rounded once per backing.
This is calibrated from real-worker kernel fields at 40.508, 75.059 and
103.652 GiB (zero-intercept fits 10.052338 + 1.949590 MiB/GiB).
Source attributes 16 B/page to `nvidia_pte_t` and 8 B/page to the retained DMA
page array; 16 B/page of vmalloc remains unattributed. Neither the fit's
intercept nor whole-host reclaim residuals are charged as fixed allowances.
Driver bytes survive `GPU_RESERVE` / `SPARK_RESERVE`, including zero. Ring, workspace,
validation and upload owners also stay separate and are charged once.
Memory sizes take `B`, `MB`, `GB`, `MiB` or `GiB` (a bare number is bytes), not percentages.
`GRAPH_NODE_PADDING` adjusts graph-node and executable rates and accepts percentages.
`MEMORY_PADDING` defaults to `100MiB` (104,857,600 B) per coordinator GPU, inside
`GPU_MEMORY_CAP`. This visible release allowance covers still-unattributed memory;
each release lowers it as owners are attributed. It is charged once, separately
from measured owners and `FAMILY_RESERVE`. `MEMORY_PADDING=0` removes only padding;
`GPU_RESERVE` replaces the whole reserve including padding, even when set to zero.
Sparks are unchanged and use `SPARK_RESERVE`, not `MEMORY_PADDING`.

`GRAPH_NODE_PADDING` is separate: by default it adds **2.5% to both measured
coefficients**, bytes per kernel node and bytes per graph executable, rounding each
adjustment to the nearest whole byte. The model sums `nodes * (a + pad_a)` and
`executables * (c + pad_c)`, then packs once per physical device into 2 MiB chunks.
Both counts come from the declared set; rates are per family and architecture.
It applies even with `GPU_RESERVE` or `SPARK_RESERVE`. An integer adds that many
bytes to each coefficient (per node and per executable); per-architecture values
may mix forms, e.g. `rtx=2.5%,spark=100`. Missing Spark rates require a Spark census,
never an RTX substitution. Whole-byte GLM SM120 coefficients reproduce the 1M
calibration exactly; the independent 128K prediction is one 2 MiB chunk above
measurement (within the independent-validation bar of plus or minus one chunk).
Flash's archived calibration also retains a one-chunk overprediction; it has no
independent context validation yet.

For the archived GLM 5.3 count this adds 74,660,034 B (about 71 MiB) before chunk
rounding; Flash adds 57,692,320 B (about 55 MiB). Together with `MEMORY_PADDING`'s
100 MiB default this is explicit driver-drift headroom, not a second graph charge.
Successful captures above the prediction warn and continue; actual allocation
failures stop. This shared model is staged: existing whole-capture families do
not charge the node padding until their admission is migrated.

Each key is also a global `cuteafd` flag (`--gpu-memory-cap`, `--kv-max-tokens`, ...).

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `KV_TARGET_TOKENS` | 2M on every card | positive count | KV the layout is sized for: layer placement, onboarding, buffers. |
| `KV_MIN_TOKENS` | min(256K, model max context, KV target), on every layout | positive count | Refuse automatic pools below this; missing the target is fine down to it. Automatic context serves min(model max context, admitted pool); an explicit context still requires the pool to cover it. |
| `KV_MAX_TOKENS` | unbounded (all remaining memory) | positive count, at least the target | After the target-sized layout and expert onboarding are fixed, the pool takes the remaining admitted memory, bounded by native encoding limits. An explicit value caps this growth. A pinned `RTX_EXPERT_LAYERS` already makes the pool the output (it fills what is left). |
| `GPU_MEMORY_CAP` | full device | size | Total per-GPU ceiling for plan, serve and golden; leaves SM count and L2 unchanged. |
| `SPARK_MEMORY_CAP` | each host's measured idle `MemAvailable` | size | Explicit total per-Spark engine ceiling overrides measured capacities, including worker process residency and routed weights. No extra margin. |
| `GPU_RESERVE` | auto | size | Replaces the GPU policy reserve, including release padding. The planned or sampled card baseline, pending program code, driver page tables and bounded graph-cache reserve stay charged inside the cap, even at zero. |
| `SPARK_RESERVE` | auto | size | Replaces Spark reserve components, not arena driver metadata or actual ring/workspace/staging owners; these survive even a zero override. |
| `SPARK_CARVEOUT` | `auto` | `auto`, `off` | Spark routed-expert weights in the GB10 display carveout lent by a validated [spark-attic](https://github.com/bertholomus/spark-attic) `atticd` (#2546), about 2,044 MiB per Spark on driver 580.178.04. `auto` uses it where present and runs exactly as without it otherwise, logging one line why (not installed, root-only install, refusing, unknown version). Stock interface only: socket `/run/spark-attic/attic.sock`, key `/etc/spark-attic/key`, or the project's own `SPARK_ATTIC_SOCK` / `SPARK_ATTIC_KEY_FILE`. Non-root serving containers need the project's documented step (spark-attic INSTALL.md §6): atticd `--socket-group <group>` plus the key `chgrp <group>`, mode 0640; the launcher mounts the socket directory and key read-only and adds the socket's gid. The idle probe credits each rank's `largest_mib` (outside `MemAvailable`) only when the daemon is ready, validated, fresh, unlent and reachable; the worker maps it carveout-first into its routed-expert arena (one range, carveout then ordinary tail, owner `experts/spark-carveout`, charged once against the lendable bytes). Offline planning uses the measured idle census and its carveout allowance only on expert ranks; live startup samples supersede the census. `off` never connects and plans without it. Global flag: `--spark-carveout`. |
| `MEMORY_PADDING` | `100MiB` | size | Explicit per-coordinator-GPU release padding, inside the cap; `0` disables only padding. `GPU_RESERVE` replaces it. Global flag: `--memory-padding`. |
| `GRAPH_DISABLE_LOW_MEM` | half of `MEMORY_PADDING` (50 MiB by default) | size or `gpuN=size,...` | Coordinator-only physical free-memory floor after the estimated graph and existing instantiate headroom. `0` disables the check. Uses the latest boundary or periodic sample minus ledger and pending graph growth, without a new miss/replay CUDA query; a skip runs eagerly without a ticket or OOM cooldown. Each GPU decides independently; all-rank admission is follow-up work. Independent of `GPU_RESERVE`. Global flag: `--graph-disable-low-mem`. |
| `GPU_GRAPH_RESERVE` | trace-derived family base + bounded extra | size or `gpuN=size,...` | Optional **whole** coordinator graph reserve per device; a user value is charged exactly, without extra, and conflicts with either extra key for that device. Unspecified devices usually use the checked-in prewarm arena plus its 2 MiB tail as the base, then add `min(GPU_GRAPH_RESERVE_EXTRA, GPU_GRAPH_RESERVE_EXTRA_CAP)`. **Fallback:** with decode graphs on, a layout, view, onboarding count, concurrency, wire or checkpoint without its own measured entry charges the family × ranks envelope (`graph_reserve::ENVELOPES`: the largest measured default charge of that family at that coordinator rank count, per rank; dense Qwen 2× borrows its 1× value on each rank) and captures lazily with no prewarm or pins; with no user key the envelope is the whole charge, and an explicit extra adds to it. Envelopes (MiB, rank 0 / rank 1): Muse 1,487 · 1,707/1,721; Kimi K3 2,225 · 1,945/1,949; MiMo 808 · 1,095/1,041; dense Qwen 1,051 · 1,051/1,051; Step-5 3,729 · 3,183/2,987; V4 1,117 · 1,387/1,387; V4.1 3,952 · 1,626/1,636; MiniMax 84 · 168/132; GLM 5.3 278 · 454/458; Mistral Large 4 300 · 396/394; GLM Flash 178 · 198/198; Qwen4 134 · 116/120; Hy4-flash 1,550 · 1,760/1,692; Hy4 1,164 · 1,748/1,760; Inkling 398 · 454/240; Inkling Mini 1,238. A 0 reserve comes only from `DECODE_GRAPHS=off` or an explicit `GPU_GRAPH_RESERVE=0`; no family keeps an eager default (ERNIE requires DECODE_GRAPHS=off for an eager zero reserve). GLM 5.3, Mistral Large 4, GLM Flash, Qwen4, measured Hy4-flash DFly2, measured Hy4, Inkling 2 Mini, measured ERNIE, and measured V4.1 layouts instead use working-set sizing: the initial soft cap is `max(1.2 × W1, W1 + 100 MB, W1 + 2 × step)` rounded up to 2 MiB, where W1 is the measured C1 working set and step is the largest new-capture growth in a decode step. Admission charges the hard cap: soft plus twice the largest measured single-capture growth rounded up to 2 MiB (one-chunk minimum, headroom capped at half of hard). An explicit total is the exact hard cap; the initial soft cap is total minus that same growth headroom, capped at half the total. Neither extra key applies in these working-set layouts. The runtime can lower the initial soft cap if live capture growth exceeds the census before ARC calibration. V4.1 scales the lane-local working-set and step allowance with resolved `DECODE_ROWS`; the one-lane 64-row C1 working sets are 1,064 MiB (1 RTX) and 604/608 MiB (2 RTX). At 128 rows the no-churn StridedPLE census (#2460, 2026-11-25, C1–C16) retained 3,286 MiB and 1,348/1,356 MiB respectively; these high-water working sets (not C1-only measurements) seed the 128-row reserve. Shared bytes remain fixed, per-lane bytes interpolate/extrapolate with row count, and the 4 MiB maximum single capture is unchanged. Resolved checkpoint/layout defaults: GLM 5.3 and Mistral Large 4 use rank-local decode and verify graphs (`glm5.decode_local`, covering dense, local/TP2 MoE, context/heads/layers attention, adopt, and head) with zero startup prewarm, donors used only under pressure by default, and mode-dependent reserves sized through the shared working-set rule (4 MiB max single-capture growth per rank). Exact-row launches (`DECODE_GRAPH_BUCKETS=off`, or `auto` on `ATTENTION_PLACEMENT=layers` or static per-tensor W8A8 dense FFN) keep the measured short + 32K C1 working sets: GLM 5.3 TP1 174 MiB (step 24 MiB, soft/hard 270/278 MiB), GLM 5.3 TP2 350/354 MiB (step 38/40 MiB, soft/hard 446/454 and 450/458 MiB), and Mistral Large 4 TP2 292/290 MiB (step 34/36 MiB, soft/hard 388/396 and 386/394 MiB; scaled/unmeasured TP1 196 MiB, soft/hard 292/300 MiB). Zero-waste bucketed launches (`DECODE_GRAPH_BUCKETS=auto|on` on eligible rank-local layouts) charge the Stage 2 measured `C1..C16` bucketed plateaus (#315) with the exact-row step/capture upper bounds: GLM 5.3 TP1 76 MiB (soft/hard 172/180 MiB, -98 MiB), GLM 5.3 TP2 146/142 MiB (soft/hard 242/250 and 238/246 MiB, -204/-212 MiB), Mistral Large 4 TP1 74 MiB (soft/hard 170/178 MiB, -122 MiB), and Mistral Large 4 TP2 216/212 MiB (soft/hard 312/320 and 308/316 MiB, -76/-78 MiB); explicit `GPU_GRAPH_RESERVE` overrides still apply verbatim, and startup fails closed if runtime `auto` falls back to exact-row graphs under a smaller bucketed reserve; GLM Flash uses exact live-row keys at rank-local decode and verify sites, with donors used only under pressure by default. No measured shape accounts for at least half the cycles in a band, so startup pins and prewarm are empty. Its C1 working sets are 74 MiB on TP1, 94/94 MiB on TP2 with split DFlash, and 94/92 MiB on TP2 with a whole or disabled drafter. With 4 MiB maximum single-capture growth per rank, soft/hard caps are 170/178 MiB on TP1, 190/198 MiB on both split-DFlash ranks, and 190/198 and 188/196 MiB on whole/off TP2. Explicit `layers` attention placement keeps decode eager because its layer segments contain peer waits; V4 selects `v4_prewarm.json` by resolved shape (coordinator GPU count x Sparks attached: `rtx1-spark`, `rtx1-local`, `rtx2-spark`, `rtx2-local`); a traced shape's base is its startup warm's measured arena plus its 2 MiB tail — 671,088,640 bytes on `rtx1-spark`; 954,204,160 on each `rtx2-spark` rank; 914,358,272 and 924,844,032 on `rtx2-local`, charged 1,171,088,640 / 1,454,204,160 / 1,414,358,272 and 1,424,844,032 bytes at the default extra — covering the replayed width-0 startup rows and 53 / 42 / 37 recurring verify geometries out of the traces' 5,476 / 5,169 / 5,264 verify keys (a width-0 row the trace never replayed, or a verify geometry used only inside one sampling interval such as a single panel or the 32K context pass, stays lazy under the extra), and an untraced shape keeps its provisional numbers (charged 751,619,276 bytes on `rtx1-local` at the default extra) and logs that its shape has no trace card. Qwen4 uses exact live-row keys on rank-local `qwen4.segment` (`Scope::Local`, 0 spanning bytes) with donors used only under pressure by default and empty startup prewarm and pins; its C1 working sets from the donor-off census (`qwen38-exl3-min` / `qwen38-exl3-2rtx`) are 30.08 MiB on 1 RTX (step growth 6.96 MiB, largest capture 4 MiB; soft/hard 126/134 MiB) and 15.25 / 14.69 MiB on 2 RTX (step growth 3.53 / 3.39 MiB, largest capture 2 / 4 MiB; soft/hard 112/116 MiB and 112/120 MiB). Qwen4 MoE (`qwen4_moe`) uses exact live-row keys on rank-local `qwen4_moe.segment` (`Scope::Local`, 0 spanning bytes) with empty startup prewarm and pins and donors under pressure only; its calibrated 1-RTX 0-Spark working set (SM120 RTX PRO 6000 census, 284 execs `W1Full` = 38 MiB, step growth 8 MiB, largest capture 2 MiB; bootstrap 149,797 B/exec) resolves to soft/hard 134/138 MiB (growth headroom 4 MiB), and 1 RTX with Sparks charges the same. On 2 RTX with the measured 12/28 layer cut, soft/hard are 104/108 and 122/130 MiB by rank without Sparks and 106/114 and 122/130 MiB with Sparks; any other cut charges 134/142 MiB per rank. V4.1 sizes its measured layouts from the shipping-settings C1 working set scaled by `DECODE_LANES` (`W1 = lanes × W1_lane + shared`, `step = lanes × step_lane`, `capture_growth = 4 MiB` across all ranks): one-rank GPU 0 `W1 = lanes × 984 + 80 MiB` (`step = lanes × 27 MiB`), soft/hard 1,278/1,286 MiB (1 lane) and 2,458/2,466 MiB (2 lanes); two-rank GPU 0 `W1 = lanes × 592 + 12 MiB` and GPU 1 `W1 = lanes × 594 + 14 MiB` (`step = lanes × 11 MiB`), soft/hard 726/734 and 730/738 MiB (1 lane) and 1,436/1,444 and 1,444/1,452 MiB (2 lanes). These are the exact-row figures. Launches run bucketed graphs up to 160 rows (`DECODE_GRAPH_BUCKETS=auto` or `on`). They charge less on 1 RTX above 64 and up to 128 rows (1,380/1,388 MiB with 1 lane at 128 rows), and on 2 RTX below 128 rows (676/684 and 688/696 MiB with 2 lanes at 64 rows); elsewhere they charge the exact-row figures. Startup prewarm inventories remain in `v41_prewarm.json`. An unmeasured V4.1 rank count borrows neither another layout's base nor its pins and charges the V4.1 envelope. MiMo selects `mimo_prewarm.json` by checkpoint variant, coordinator rank count and Spark attachment: Flash `mimof-48` 1 RTX + Sparks has a 423,624,704-byte base including its 2 MiB tail, charged 847,249,408 bytes. Pro `mimop-70` 2 RTX + Sparks uses its own per-rank measured row shares and tails; an untraced checkpoint/layout uses unpinned bootstrap, never another key's evidence. Charged once before KV, independent of `GPU_RESERVE`; cache bound equals charged total. V4 warms every geometry its list holds that its pool can express. Skips warn and become runtime misses. Zero runs eagerly. A scalar applies independently to each GPU; unspecified `gpuN` selectors retain defaults. Startup, Ready and `/v1/stats` report charge and policy sources. Kimi K3 selects the per-physical-rank base in `kimi_prewarm.json` by checkpoint-native core format (`k6` or `bf16`) and coordinator rank count, plus the same fixed tail and bounded extra; untraced core views use bootstrap keys. BF16 2 RTX + 6 Sparks uses measured bases 1,281,359,872 / 1,279,262,720 bytes, charged 1,783,457,024 / 1,781,359,872 bytes including one 2 MiB tail and 500 MB extra; its coverage-1 adaptive trace selects 168 geometries with 21 pins. Untraced core/layout combinations use unpinned bootstrap geometry and a provisional census base, never another key's measured base, list or pins. Kimi startup fits indivisible pinned geometries first, then replay-hot unpinned geometries using measured per-rank capture shares within the base, never runtime extra. Kimi prefill remains eager and startup expands only replayable rows 1..64. Dense Qwen uses checkpoint/quant/KV-specific single-RTX inventories in `qwen35_prewarm.json`; other variants and both 2× ranks capture unpinned within the envelope. Muse uses `muse_prewarm.json` per rank count and resolved onboarded-layer prefix: (1,2) measured base 1,056,964,608 bytes, charged 1,559,061,760 bytes; (2,0) measured bases 1,287,651,328 / 1,302,331,392 bytes, charged 1,789,748,480 / 1,804,428,544 bytes (each includes one 2 MiB tail and 500 MB extra); the shipping K4-MC placements use their full-card working-set census first (1 RTX + 4 Sparks onboard 0: W1 1,026 MiB, soft/hard 1,232/1,268 MiB; 2 RTX + 6 Sparks onboard 0: W1 948/950 MiB, 1,138/1,170 and 1,140/1,172 MiB), and any other (ranks, onboarded layers) charges the Muse envelope with no prewarm or pins. Step-5 EXL3 K4+Core-K6 inventories in `step5_prewarm.json` have measured bases 3,407,872,000 bytes (1 RTX + 3 Sparks) and 2,835,349,504 / 2,629,828,608 bytes (2 RTX + 6 Sparks); each adds one 2 MiB tail and the shared 500 MB extra when `DECODE_GRAPHS=on`. Other EXL3 K4 cores (the shipping K4-MC views) at 1 RTX + 3 Sparks and 2 RTX + 6 Sparks use their full-card working-set census (W1 2,506 MiB, soft/hard 3,008/3,120 MiB; W1 1,900/1,688 MiB, 2,280/2,368 and 2,026/2,106 MiB) with no pins; any other Step-5 layout charges the Step-5 envelope. Inkling EXL3 K4 MC original lag-8 working sets (1 RTX + 4 Sparks; 2 RTX + 6 Sparks) were 302 MiB and 358/144 MiB; admission charges 398 MiB and 454/240 MiB by RTX rank respectively, including one 96 MiB margin per rank and no startup pins. Inkling 2 Mini sizes its 1× RTX monolithic `inkling2_mini.step` working set from the resolved key space (`Decode 1..=clamp(CONCURRENCY, 1, 64)` plus `Verify 1..=64` when `SPECULATOR=dflash2|dspark`) at the measured boot-C64 rate of `8,306,688` bytes/key (`1,014 MiB` across all 128 keys: `508 MiB` decode + `506 MiB` verify; largest single capture and step growth `10 MiB`, headroom `20 MiB`), rounded up to 2 MiB: e.g. C16 speculating (80 keys) `W1=634` / soft `762` / hard `782 MiB`, C64 speculating (128 keys) `W1=1,014` / soft `1,218` / hard `1,238 MiB`, C64 `off` (64 keys) `W1=508` / soft `610` / hard `630 MiB`. Explicit reserve and headroom keys still override. MiniMax charges its measured C16 bases (1× heads 84 MiB; 2× heads 168/132 MiB; 2× layers F32 128/88 MiB) and the envelope at any other concurrency or split. Hy4 and Hy4-flash charge their censuses (Hy4-flash 2 RTX + Sparks: full-card W1 1,420/1,340 MiB, soft/hard 1,704/1,760 and 1,608/1,660 MiB) and otherwise the envelope. NemoChonk (`nemochonk`, `DECODE_GRAPHS=on` and `GRAPH_PREWARM=on` default, rank-local `nemochonk.segment` covering decode, exact-row verify, fused head, and device-side MTP drafts; under `GRAPH_PREWARM=on` startup prewarms `<= 8,192`-token page-table strides `64`/`128` on full pools and seals the bank so wider contexts or unwarmed shapes run eagerly with zero steady-state captures; `GRAPH_PREWARM=off` defers capture lazily on first use) sizes via the shared working-set rule from its SM120 C16 census: 1× RTX 0-Spark W1 214 MiB (soft/hard 310/326 MiB), 1× RTX + Sparks W1 468 MiB (soft/hard 564/592 MiB), 2× RTX 0-Spark W1 462/478 MiB (soft/hard 558/594 and 574/614 MiB), and 2× RTX + Sparks W1 584/546 MiB (soft/hard 702/750 and 656/700 MiB), with envelope 592 MiB (1×) and 750/700 MiB (2×). |
| `GRAPH_PREWARM` | on | `on`, `off` | `off` skips startup prewarm only for rank-local graph sites, which then capture lazily on first use. Accepted by every family on one and two GPUs (including NemoChonk, where `on` prewarms `<= 8,192`-token strides `64`/`128` and runs wider contexts eagerly with zero steady-state captures, while `off` captures lazily). ERNIE's launcher defaults to `off` when the key is unset; an explicit value is passed through. Spanning sites (a peer wait, peer copy or second-device kernel inside the graph) always prewarm whatever the value: after readiness they run eagerly on a miss, because runtime cross-device instantiation can deadlock behind a peer wait (#1878). Each family classifies its sites in a checked-in table with source evidence; an unclassified site counts as spanning. Does not reduce the admitted graph reserve. CLI: `--graph-no-prewarm`. |
| `GRAPH_DONOR_ALWAYS` | `off` | `on`, `off` | Off by default: keep graphs on a miss below the soft cap; reuse the oldest safe same-topology donor only under pressure. `on` also reuses below the soft cap: owner age must exceed K (V4.1 K=2, other families K=1), with matching native topology. Spanning sites never donate, including prewarm, because their missing shapes cannot be recaptured after readiness; their update safety under peer waits is unproven. CLI: `--graph-donor-always`. |
| `GRAPH_DONOR_COLD_LAG` | `0` | Non-negative integer | Extra idle cycles N for donor-always below the soft cap: donor age must exceed K + N. Non-zero requires `GRAPH_DONOR_ALWAYS=on`. At or above the soft cap (including hard-cap pressure), age > K is unchanged. CLI: `--graph-donor-cold-lag N`. |
| `GPU_GRAPH_RESERVE_EXTRA` | 500 MB; Inkling 96 MiB | size, percentage or `gpuN=value,...` | Runtime capture headroom beyond the family prewarm base, coordinator GPUs only. MB is decimal: 500 MB = 500,000,000 bytes (MiB is binary). Percentages are of the base. An explicit value has no implicit cap; otherwise the default cap is 100% of the base. Not supported in working-set layouts (GLM 5.3, Mistral Large 4, GLM Flash, Qwen4, measured Hy4-flash DFly2, measured Hy4, Inkling 2 Mini, ERNIE, and measured V4.1). Conflicts with an explicit `GPU_GRAPH_RESERVE` total on that device. |
| `GPU_GRAPH_RESERVE_EXTRA_CAP` | 100% of base for default extra; no cap for explicit extra | size, percentage or `gpuN=value,...` | Upper bound on extra runtime headroom; percentages are of the family base. Charged total = base + min(extra, cap). Not supported in working-set layouts. Conflicts with an explicit `GPU_GRAPH_RESERVE` total on that device. No Spark extra keys: workers have no graph owner. |
| `SPARK_GRAPH_RESERVE` | worker family default | size | One graph reserve per Spark worker, matching the scalar `SPARK_RESERVE` convention. For GLM 5.3, GLM Flash, Qwen4, V4.1 and MiMo, the launcher forwards an explicit value to the deployment planner and each Spark worker. The live native worker currently runs eagerly with no capture/replay sites, so no worker graph owner is active. Enabling worker capture requires admission ownership and bounded-cache integration together. |
| `GRAPH_TRACE` | off | absolute path | GLM 5.3 / GLM Flash / Mistral Large 4 / V4 / V4.1 / MiMo / Kimi K3 / dense Qwen / Muse / Hy4-flash / Hy4 / ERNIE schema-2 graph identity, per-cycle/lifetime hit counts, eviction/recapture/ghost counts, first/last-hit time, rolling 60 x 10 s hit intervals, measured boundary capture-byte shares, permanent node/exec cost basis, width/device-span and device high-water snapshots, written as `<stem>.device-N.json`; parent directory must exist. A multi-GPU shape writes one file per coordinator GPU, and its V4 trace invocation passes every rank's file. `scripts/dev/graph-prewarm-from-trace.py --family glm5 --layout 1|2 --trace FILE --output FILE` (GLM 5.3 coordinator rank count; pass both device traces for layout 2, whose half-table keys are doubled to the built width), `--family glm5_flash --layout 1-sparks|2 --trace FILE --output FILE` (GLM Flash, per resolved card layout), or `--family mistral_large4 --layout 1 --trace FILE --output FILE` (one rank; `--layout 2` takes both devices' traces and doubles each traced half table back to the built width), `--family deepseek_v4 --layout rtx1-spark|rtx1-local|rtx2-spark|rtx2-local --list rust/crates/cuteafd-loader/src/serving_capacity/v4_prewarm.json` instead replaces that one shape's per-rank arrays and marks it traced, printing each heat class's keys and arena bytes (sustained pins; plain C1 and the layout's highest-lifetime-hit verify geometry pin whatever their heat; other regular and single-interval rows are prewarmed and stay evictable; rare stays lazy; a width-0 startup row needs a replayed hit like any other geometry; entries are ordered pinned first, then lifetime replay hits descending). `--family deepseek_v41 --layout 1|2 --prefill-rows N --trace FILE --output FILE` generates the V4.1 rank inventory; `--family qwen4` generates shape-keyed entries. `--family mimo_v2 --ranks N --variant mimof-48\|mimop-70 --sparks yes\|no --trace FILE --output FILE` generates MiMo row-only entries, priced from every selected row's indivisible segment/head siblings; capture-only rows remain lazy. Kimi pins plain C1, the dominant verify width and its speculative siblings, and each device/operation lifetime-hit top tier carrying 50% of replay hits (ties included); sustained rolling heat and repeated recapture can also pin. Startup `Other` counts never create request heat. The checked-in Kimi adaptive fixture selects every replayed geometry with coverage 1; zero-replay geometry stays lazy. Kimi uses `--family kimi_k3 --variant bf16\|k6 --ranks N --layout NAME` with every physical device trace for that layout; it sums completed-boundary capture shares for the selected operation/row/speculative geometries, including startup-only siblings, and rounds once per logical rank. Missing shares fail generation; zero shares are valid allocator reuse. `--family qwen3_5 --variant h5120-l64-bf16-kvfp8-rtx1 --trace FILE --output FILE` generates checkpoint/quant/KV-specific dense Qwen entries from replayed complete-layer geometries, including their zero-hit segment siblings in the price. `--family muse_spark --ranks N --onboard-layers N --trace FILE --output FILE` generates Muse row geometries and measured sibling costs, ordered pinned first then replay heat. Runtime headroom comes from the shared extra keys, not the trace. Pinned-hit times are boundary-attributed; ARC-hit times use the cycle/boundary clock. V4.1 combines same-layout snapshots by device/site/bank/geometry and key-order ordinal, summing replay evidence and taking the largest measured capture share per identity; identities never measured in any snapshot are refused. Other families use their latest complete device snapshots. A layout without a checked-in trace prewarms the family bootstrap set unpinned and warns; only trace-derived entries pin. `/v1/stats` exposes top-16 hit/churn identities and per-key telemetry payload bytes without tracing; review and qualify the proposal before checking it in. |
| `GRAPH_NODE_PADDING` | `2.5%` | percentage, integer bytes per coefficient or `rtx=VALUE,spark=VALUE` | Added to both measured node and executable rates, packed once per device into 2 MiB chunks. Independent of `GPU_RESERVE`, `SPARK_RESERVE` and `MEMORY_PADDING`; included once in the graph owner, not a reserve. Global flag: `--graph-node-padding`. |
| `FAMILY_RESERVE` | per-family constant (0 in every family) | size | A named per-GPU reserve added to the measured components; `GPU_RESERVE` overrides it. One key for coordinator GPUs only: no family keeps a per-family Spark margin (Sparks use `SPARK_RESERVE`). |
| `KV_POOL_SIZE` | unset | `B/MB/GB/MiB/GiB` | V4.1 only: fixed KV pool size. |
| `POOL_TOKENS` | `auto` where offered | `auto` or count | Automatic pool uses memory left after target-sized placement and onboarding; a number pins it. |
| `HOST_CACHE_BYTES` | `auto` (`0` on NemoChonk) | `auto`, `0`, byte size | Prefix-cache host tier; `0` disables it. Requests that go on from the same cached prefix, such as the snapshot in front of the first user message (`PREFIX_POINT_BOUNDARIES`), share its host pages. Requests that each compute the same tokens keep their own, because prefill in other steps can give other last bits. Every non-zero quota must be large enough to store at least one conversation in whole chunks across all active slab classes (for example, at least `512 MiB` for target pages and positional marks, or `768 MiB` when drafter slabs or large marks need another chunk); explicit non-zero values below that minimum are refused in both `cuteafd plan` and server startup with the smallest usable size reported in the error, while `auto` cleanly disables the host tier (`0`, retaining prefixes on device) in both `cuteafd plan` and server startup whenever the automatic host RAM cap falls below that minimum. The daemon's `--host-cache-min-tokens` (512) is the shortest snapshot it keeps, except in families with positional marks (recurrent or sliding-window state): with the host tier on, explicit `local`/`spark` and `auto -> local` keep two device staging marks (on DeepSeek V4.1 `auto -> spark`, admission reserves the full host-off mark count, at least two, so a live Spark KV attach fallback to `off` retains full GPU prefix snapshots), so while the host tier is active a retained mark lives on the host or nowhere, and their host minimum is clamped to `--prefix-cache-min-tokens` (64). Pages-only families keep 512; their short snapshots stay on the device. Host eviction is byte-accounted least-recent (leaves before reusable ancestors), so short snapshots cost only their own pages and mark ([#2582](https://github.com/tpurtell/cuteafd/issues/2582)). NemoChonk defaults to `0` in the launcher, planner and direct daemon. Set `HOST_CACHE_BYTES=auto` or a byte size (for example `768MiB`) to retain prefixes in coordinator RAM with two device staging marks. `PREFIX_CACHE_ENTRIES=0` disables retention even with a byte budget. NemoChonk accepts `auto` and `local` placement only. |
| `HOST_CACHE_PLACEMENT` | `auto` | `auto`, `local`, `spark` | Prefix-cache host tier backing (`--host-cache-placement`). `auto` and `local` are accepted across all families (`local` pins coordinator host RAM; non-V4.1 families always resolve `auto` to `local`). On DeepSeek V4.1, `auto` prefers `local` whenever coordinator host admission fits the `HOST_CACHE_BYTES` quota (using the exact same host budget as the admission solver): local pinned RAM needs no network/RDMA traffic while matching Spark restore bandwidth, and Spark KV restores are not yet proven stall-free (earlier `1×6` runs restored 5 MiB at `21–23 GB/s`, while `#17665` observed a 124 ms stall on a 25 MiB `2×6` transfer, tracked separately). When coordinator host admission cannot fit the quota locally, `auto` promotes to 2 MiB-striped Spark `remote-arena/kv` if Spark attic has headroom for the full stripe-aligned quota after protecting an otherwise-fitting `ENGRAM_PLACEMENT=auto` (or explicit `spark`), all Spark peers share one coordinator RDMA endpoint, and every participating coordinator GPU passes `GpuLandingProbe::usable()`, emitting a structured `[UNQUALIFIED_WORK]` warning (`target="cuteafd::unqualified_work"`, `area="host_cache_placement"`) on every `auto -> spark` promotion and staying `local` with an explicit reason whenever Spark attic is short, Engram would be starved, or RDMA/GPUDirect prechecks fail. If live Spark `remote-arena/kv` setup or attachment fails under `auto` before any Spark commit or after confirmed all-rank Spark cleanup, startup falls back cleanly to `off` (no host tier, retaining full host-off GPU prefix snapshots via the full host-off device mark slot count — at least 2 — reserved when `auto` promotes to `spark`, emitting a warning and republishing `host-cache-placement=off`). Explicit `spark` is supported for DeepSeek V4.1 only (rejected fail-closed for all other families), keeps 2 device staging marks, preserves KV-first `SPARK_ADMISSION_ORDER` (`remote-arena/kv` reserved before `remote-arena/engram`), and fails closed unless Sparks are present, every participating coordinator GPU passes `GpuLandingProbe::usable()`, snapshot allocations are 4 KiB dma-buf exportable, and every Spark rank commits its `remote-arena/kv` grant. |
| `KV_TIER` | `off` | `off`, `spark`, `spark-ddr5` (`spark_ddr5`), `host-ddr5` (`host_ddr5`, `ddr5`) | Opt-in `#1521` Landing 1 exclusive whole-page KV tiering (`--kv-tier` / `CUTEAFD_KV_TIER`). Default `off` keeps zero runtime overhead, unchanged v10 placement plans and memory owners, zero `[UNQUALIFIED_WORK]` warnings, and unchanged `/v1/stats`. Each of the 22 model families declares an explicit `FamilyKvTierSpec` on `PrefixFamily`: `hy4` (non-BMS MLA-DSA, Uniform and Parity ContextSplit), `minimax_m3` (non-BMS with `SPECULATOR=off`), `glm54` (Uniform and Parity ContextSplit, non-BMS and BMS `CarriedByMark`, with or without DFlash2), `nemochonk` (1×/2× RTX `Whole`/`Layers`, non-BMS and BMS `CarriedByMark`, with native MTP off via `--mtp 0`), `hy4_flash` (1×/2× RTX Uniform/Parity ContextSplit/Heads/Layers, non-BMS and BMS `CarriedByMark`, with or without DFly2), `ling33` (1×/2× RTX MLA+GDN/conv hybrid, non-BMS and BMS `CarriedByMark`, with or without dSpark), and `qwen4` / `qwen4_moe` (1×/2× RTX Layers/Heads, FlashNext, MC/FP8 MoE, and native FITQ 2.0, non-BMS and BMS `CarriedByMark`, with `SPECULATOR=off` or cold `dflash2` and `ELASTIC_VMM=off`) wire `KV_TIER=spark` (`#1519` Spark RDMA `SparkPrefixServingVault` over post-admission Spark `remote-arena/kv` + `remote-arena/registration` with `other_bytes == 0`), `KV_TIER=spark-ddr5` (Spark primary + pinned coordinator host DDR5 fallback within `HOST_CACHE_BYTES`), and `KV_TIER=host-ddr5`/`ddr5` (`CudaPrefixHostVault` strictly within `HOST_CACHE_BYTES`); `lfm3` (RTX-only, 0 Sparks, 1×/2× RTX, non-BMS and BMS `CarriedByMark`, `ELASTIC_VMM=off`) wires `KV_TIER=host-ddr5`/`ddr5` (refusing `spark`/`spark-ddr5`). Every enabled launch emits a structured `[UNQUALIFIED_WORK]` warning (`target="cuteafd::unqualified_work"`, `area="kv_tier"`, tracking `#1521`) until live GPU verification completes. Mark-bearing families (`glm54`, `nemochonk`, `hy4_flash`, `ling33`, `qwen4`, `lfm3`) vault exact positional mark side-payloads (including BMS open-page rows under `CarriedByMark`) strictly within `HOST_CACHE_BYTES` (`other_bytes == 0`, fail-closed on `HOST_CACHE_BYTES=0` even under `KV_TIER=spark`; pass `HOST_CACHE_BYTES=auto|<size>` on `nemochonk`, whose default is `0`). Both `cuteafd plan`/admission and runtime `KvTierRuntime` share one authoritative byte-based sizer (`cuteafd_core::prefix::plan_kv_tier_host_vault`, `#1623`) so `cuteafd plan` charges the exact pinned host bytes and chunk layout allocated at startup and runtime verifies non-tautological plan-vs-receipt parity. Under `KV_TIER=spark`, `HOST_CACHE_BYTES=auto` bounds the mark side-vault by both a byte-based ceiling (`min(4 GiB, HOST_CACHE_BYTES / 4, Spark KV vault bytes)`) and the ~1 mark per 2048 tokens of Spark KV capacity target (clamped to the physical `min_tokens` snapshot ceiling and at least 1 mark slot when `HOST_CACHE_BYTES >= mark_bytes`), preventing heavy-mark families (such as Ling-3.3 `135 MiB` BF16 / `261 MiB` F32 KDA marks) from pinning the entire 32 GiB `auto` host quota; passing an explicit `HOST_CACHE_BYTES=<size>` overrides both the byte ceiling and the 2048-token cap up to the physical `min_tokens` ceiling. Startup logs the resolved `mark_slots`, `mark_budget_bytes`, `sizing_mode`, and `effective_tokens_per_mark` so early mark-vault LRU drops are immediately diagnosable. Unsupported mark/recurrent/SWA/draft modes (including NemoChonk and Qwen4 native MTP, Qwen4 `PREFIX_DRAFT=on` warm DFlash2 rings — on Qwen4, where draft rings are not vaulted, `PREFIX_DRAFT=auto` resolves to off / cold DFlash2 when `KV_TIER` is enabled, whereas families that vault draft rings inside the positional mark such as LFM3 keep `PREFIX_DRAFT=auto` enabled under `KV_TIER`, `ELASTIC_VMM=on`, and golden commands), custom-scheduler families, 0 Spark peers under `spark`/`spark-ddr5`, and `HOST_CACHE_BYTES=0` under `host-ddr5`/`spark-ddr5` fail closed with an actionable reason. |

## Attention and KV

NemoChonk Nano and Flash accept `fp8`, `bf16` or `i8` independently for
`GQA_KV_CACHE` (DSA target, default `fp8`) and `DRAFT_KV_CACHE` (native MTP,
default `bf16`). For four-bit values, use `GQA_KV_CACHE=i8:i4` with eight-bit
keys or `GQA_KV_CACHE=i4` with four-bit keys. Both work with `DRAFT_KV_CACHE=i8`.
BMS remains unsupported. Each active integer cache requires its
own K1 writer and sparse attention programs in the installed build. Startup
refuses incomplete packages and warns about unqualified serving settings.

The old `-HQA` checkpoints were withdrawn from Hugging Face. Historical results remain in the [benchmark archive](../benchmarks/README.md#v5-hqa-comparison).

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `CORE_VIEW` | unset (= `original`) | `original`, `k8-compact`, `k6-compact`, `fp8-compact` | Immutable MC dense-core view. Plain checkpoints support original only. FP8 converts exactly original `core_tensors` from its BF16 index with the shared block-128 recipe; no alternate index reads. Flash supports its full MC core. Muse supports its full MC selection (q/k/v/o, optional gate, pre/post-expert projections and padded vocabulary head); it stays explicit, not default. For Kimi K3.1, this conversion covers the selected KDA/MLA projections, shared FFN, routed latent projections and vocabulary head. Two-GPU FP8 compact serving awaits qualification. GLM/Step support their selected target core; Step includes MTP core, never routed experts. Unselected operands stay native. GLM and Step require v52e coordinator exports. Qwen4 MoE MC checkpoints serve every view: K8/K6 trellis keep-lists, and `fp8-compact` converts the whole keep-list (LM head, GDN `in_proj_qkv`/`in_proj_z`/`out_proj`, attention `q`/`k`/`v`/`index_qk`/`o_proj`, shared-expert `gate`/`up`/`down_proj`) for the shared native FP8 projections between the compact-core stage programs; unmeasured. Measured speed/quality costs are in Optional performance levers; unset `CORE_VIEW` stays `original` for plain-checkpoint compatibility, standard v9+ MC release cards and MC example configs select `k6-compact` (with `k8-compact` supported as opt-in and in 4-view comparisons), and FP8 stays opt-in. Already-FP8 sources refuse. |
| `ATTENTION_PLACEMENT` | `auto` | `auto`, `context`, `layers`, `heads` | Per-family defaults and refusals are in the table below. |
| `ATTENTION_PLAN_ROWS` | `auto` | `auto`, positive int | Decode/verify reduction plan rows. GLM Flash uses 8 for `auto` with or without a drafter. |
| `ATTENTION_PRECISION` | `bf16` | `bf16`, `fp8` | Shared MLA quality tier for prefill, decode and verification. The default `bf16` uses the fastest qualified kernel that meets BF16-tier accuracy, regardless of operand format. The opt-in `fp8` selects a faster, lower-quality route where available. Neither GLM 5.3 nor GLM Flash has a separate lower tier for native prefill: GLM 5.3 uses native BF16 and GLM Flash uses two-term E4M3 Q2P2 under both settings. The key still selects the qualified split-decode tier. Neither tier changes projection or weight precision or KV storage. Kimi K3 compact-record native prefill already widens to BF16 and uses BF16 MMAs: both settings keep it, and K3 prefill has no lower tier. K3.1 sparse MLA keeps its qualified attention under either setting. V4.1 accepts `fp8` but resolves it to `bf16`; it has no FP8 attention tier. Non-MLA families without an FP8-tier program keep their native attention under either setting, except LFM3, which refuses `fp8`. Plan, serve and golden use `--attention-precision`. |
| `MAX_CONTEXT_TOKENS` | `auto` | `auto`, 1–1048576 | `auto`: serve min(model maximum context, admitted pool). A number pins context and requires the pool to cover it. Plan and every serve command use `--max-context-tokens` with `auto` or a number; explicit CLI overrides the config. Compiled workspace/table extent is internal, not a user context setting. |
| `MAX_OUTPUT_TOKENS` | `131072` | integer | Generation cap. |
| `MLA_KV_CACHE` | family default | `content[:rope]`: content `bf16`, `fp8`, `i8`, `i4`; RoPE `bf16`, `i8` (integer content only) | Main-model MLA layers (GLM 5.3 / ML4, GLM Flash DSA layers, Kimi K3, Hy4, Hy4-flash, ERNIE 5.5 Flash MLA-DSA layers). A bare value keeps the BF16 RoPE key (`fp8` is `fp8:bf16`, `i8` is `i8:bf16`). The integer records are the K1 v1 per-64 asymmetric records (FP16 scale + `u8`/`u4` zero point per 64 latent dims; an `i8` RoPE key adds one FP32 scale and offset): per token and layer `i8` 672 B, `i8:i8` 608 B, `i4` 416 B, `i4:i8` 352 B, and on NoPE layers (GLM Flash, ML4 NoPE owners) `i8` 544 B, `i4` 288 B, against FP8's 656/528 B and BF16's 1152/1024 B. GLM Flash defaults to `fp8` and also serves `bf16`, `i8` and `i4` (`GLM_FLASH_K2_MLA_KV_SERVING`); its records are NoPE, so a non-`bf16` RoPE component is refused. Fidelity results never decide whether one of its records is allowed. Its serve takes only the record its plan sized, every program must be that record's own, and an image without the record's programs is refused before the launcher stops anything. Kimi K3 / K3.1 defaults to `fp8`, serves `bf16`, and also serves opt-in `i8`, `i8:i8`, `i4` and `i4:i8` (`cuteafd_core::KIMI_K2_MLA_KV_SERVING`) on qualified setups; untested integer-KV setups (`DECODE_ROWS > 64`, 2-RTX `ATTENTION_PLACEMENT=heads`/`layers`, 1-RTX K3 dense, and K3 `original` BF16 core) and images without the record's programs are refused before the launcher stops anything, and serve checks that the deployment plan sized the exact target and draft records requested (BF16 and FP8 routes are unchanged). Hy4-flash defaults to `i8` (with `SWA_KV_CACHE=i8`), serves opt-in integer pairs (`i8:i8`, `i4`, `i4:i8` with `SWA_KV_CACHE=i8`, under `HY4_FLASH_K2_MLA_KV_SERVING`; the SWA-512 ring stores `i8` for `i8`/`i4` and `i8:i8` for `i8:i8`/`i4:i8`), and serves matched `fp8` (`MLA_KV_CACHE=fp8` with `SWA_KV_CACHE=fp8`) and `bf16` (`MLA_KV_CACHE=bf16` with `SWA_KV_CACHE=bf16`); untested mixed float (`fp8`/`bf16`), mixed integer/non-integer pairs, missing integer programs, 2-GPU `ATTENTION_PLACEMENT=heads` with BMS pages, and 2-GPU DFly2 with `TP2_DFLASH=off` for integer KV are refused before the launcher stops anything, and serve checks that the deployment plan sized the exact MLA and SWA records requested. Hy4 defaults to `fp8` and serves `bf16` plus opt-in `i8`, `i8:i8`, `i4`, and `i4:i8` (`HY4_K2_MLA_KV_SERVING`); target and bundled DFly2 resolve the same record, installed `PROGRAMS.json` coverage is checked early before stopping any running service or allocating GPU memory, serve checks that the deployment plan sized the exact MLA record requested, and both ranks must execute every layer, ruling out `ATTENTION_PLACEMENT=layers` in all formats. On two RTX GPUs `ATTENTION_PLACEMENT=heads` replicates all non-BMS KV formats and only `fp8` and `bf16` allow DFly2 with `TP2_DFLASH=off`. GLM 5.3 / ML4 default to `fp8` and also serve `bf16`, `i8`, `i8:i8`, `i4` and `i4:i8` (`K2_MLA_KV_SERVING`); ML4's NoPE layers have no RoPE key, so `i8:i8` stores `i8` records there and `i4:i8` stores `i4`. Fidelity results never decide whether one of their records is allowed. Serve takes only the record its plan sized. The launcher refuses an image without the record's programs before it stops anything. It also refuses a GLM 5.3 checkpoint whose attention weights are plain FP8 (such as `zai-org/GLM-5.3`), which takes only `fp8`; trellis cores, `CORE_VIEW=fp8-compact` and BF16 attention weights take every record. `cuteafd plan`, `serve-glm` and `glm-golden` refuse that checkpoint too. ERNIE defaults to `i8` for its six MLA-DSA layers and also accepts explicit `fp8`, `bf16`, `i8:i8`, `i4` and `i4:i8`, and the opt-in BMS pages `i4m` and `i4m:i8`; its 37 HCA layers and FP8 drafter rings are fixed. GLM-5.4 has [its own table](#glm-54-serving). Values per family: [KV cache keys](#family-support-option-values). |
| `GQA_KV_CACHE` | family default | `k[:v]`: `bf16`, `fp8`, `i8`, `i8:i4`, `i4` (family-dependent; opt-in BMS `i4m`, `i8:i4m` on MiMo, Muse, MiniMax, Qwen4, dense Qwen, Inkling Mini, and Step-5; opt-in rotated BMS `i4mr` on 1× RTX Qwen3.8-27B, 1× RTX Qwen3.5-9B, Qwen4-MoE, and MiniMax, and V-only `i8:i4mr` on MiMo) | Main-model full-attention GQA layers (Qwen4, dense Qwen, Step-5, Muse, Inkling, MiMo, MiniMax). A bare value names both halves (`i8` is `i8:i8`). MiMo (`i8` signed per-32 default, `bf16`, `fp8`, `i8:i4`, `i4`, opt-in BMS pages `i4m`, `i8:i4m`, and V-only rotated BMS `i8:i4mr` on full layers; `i4mr` stays refused for 192-dim keys), Step-5 (`fp8` default, `bf16`, `i8`, `i8:i4`, `i4`, and the opt-in BMS pages `i4m`, `i8:i4m` on CSA layers) and Muse (`i8` default, `bf16`, `fp8`, `i8:i4`, `i4`, and the opt-in BMS pages `i4m`, `i8:i4m` on full layers) support integer and split full/SWA records. Dense Qwen (`qwen3_5`/`qwen3_8`) and Inkling (Small and Mini) default to `i8` (`bf16`, `fp8`, `i8:i4`, `i4`); dense Qwen also takes the opt-in BMS pages `i4m`, `i8:i4m`, and rotated `i4mr` (1× RTX Qwen3.8-27B and Qwen3.5-9B only, `DECODE_ROWS <= 64`, `SPECULATOR=off|dspark`; 2× RTX, other dense widths, and `i8:i4mr` stay refused; `DRAFT_KV_CACHE` stays independent). Qwen4 (`qwen4`/`qwen4_moe`) defaults to `fp8` and also supports `bf16`, `i8`, `i8:i4`, `i4`, and the opt-in BMS pages `i4m` and `i8:i4m`; Qwen4 MoE (`qwen4_moe`) additionally takes opt-in rotated BMS `i4mr` (1–2× RTX, 0–8 Sparks, `DECODE_ROWS <= 64`, `SPECULATOR=auto` resolving `dflash2` on 0-Spark layouts and `off` with Sparks, or explicit `dflash2`/`off`, `DECODE_GRAPH_BUCKETS != on`; `qwen4` FlashNext `i4mr`, `i8:i4mr`, and native MTP on BMS stay refused). MiniMax defaults to `fp8` and also supports `bf16`, `i8`, `i8:i4`, `i4`, opt-in BMS pages `i4m`, `i8:i4m`, and rotated BMS `i4mr` (`DECODE_ROWS <= 64`; `i8:i4mr` stays refused). |
| `SWA_KV_CACHE` | family default | one value | Main-model sliding-window layers only (Step-5, Muse, Inkling, Hy4-flash, MiMo); drafter windows follow `DRAFT_KV_CACHE`. MiMo (`i8` default, `bf16`, `fp8`), Step-5 (`fp8` default, `bf16`, `i8`), and Muse (`i8` default, `bf16`, `fp8`) select sliding-window storage independently of full-attention GQA; all windowed SWA rings refuse `i4`. Inkling (Small and Mini) local rings accept `i8` (default), `bf16` and `fp8`. Hy4-flash's SWA-512 ring is an MLA record of its own: `SWA_KV_CACHE` names its latent (`i8` default, `bf16`, `fp8`; no `i4`, and `fp8` only together with `MLA_KV_CACHE=fp8`) and the RoPE key follows `MLA_KV_CACHE`'s RoPE component (`MLA_KV_CACHE=i8`/`i4` with `SWA_KV_CACHE=i8` stores `i8` ring records; `MLA_KV_CACHE=i8:i8`/`i4:i8` with `SWA_KV_CACHE=i8` stores `i8:i8` ring records). Each layer kind has its own record, writer and readers. With `HY4_FLASH_K2_MLA_KV_SERVING` on, integer KV requires integer records on both MLA and SWA layers (only `i8`/`i8:i8`/`i4`/`i4:i8` paired with `SWA_KV_CACHE=i8`); non-integer launches require matched `fp8`/`fp8` or `bf16`/`bf16`, while untested mixed float (`fp8`/`bf16`), mixed integer/non-integer pairs, 2-GPU `ATTENTION_PLACEMENT=heads` with BMS pages, and 2-GPU DFly2 with `TP2_DFLASH=off` for integer KV are refused before stopping any running service. |
| `DRAFT_CONTEXT_WINDOW` | `0` | Nonnegative token count | Kimi K3.1 DSpark context override (other launcher families reject this key). Unset/0 preserves native attention (full context for Lithos K3.1 DSpark, trained window for Inferact); a positive value selects a window, e.g. 2048. It never changes target KV or target taps. |
| `DRAFT_KV_CACHE` | family default | `bf16`, `fp8`, `i8` (family-dependent; one value) | Drafter ring storage (GLM 5.3, GLM Flash, MiMo, Muse, Kimi GQA block dSpark and MLA DFlash2, Inkling, dense Qwen, MiniMax, Qwen4 MoE external DFlash2, LFM3 DFlash2 with `fp8` default). Every selectable drafter chooses independently of target KV and body weights; GLM, Muse, Kimi, and Inkling default to FP8, MiMo DFlash2 and dense Qwen external dSpark default to `i8`, and dense Qwen native MTP and MiniMax default to BF16. Direct `cuteafd plan --draft-kv-cache` applies the same family-specific precision checks as the config key. MiMo DFlash2 defaults to `i8` windowed K/V planes with FP16 scales and zero points per 64 values (`bf16` and `fp8` remain explicitly selectable); Muse DFlash2 supports opt-in `i8` (default stays `fp8`), and windowed rings refuse `i4`. Kimi's MLA DFlash2 drafters (K3's full-context plus 4096-window layers, K3.1's causal 1024-window layers) store MLA records with a BF16 RoPE key and serve opt-in `i8` (a windowed ring has no `i4`) subject to the same untested-setup refusals as integer `MLA_KV_CACHE` (`DECODE_ROWS > 64`, 2-RTX `ATTENTION_PLACEMENT=heads`/`layers`, 1-RTX K3 dense, K3 `original` BF16 core); the block dSpark's GQA planes take `bf16`/`fp8` only. When Kimi's resolved drafter is `off`, supported `DRAFT_KV_CACHE` values are ignored (no drafter ring is allocated); when a drafter is active, its resolved checkpoint config and ring format are verified before `--restart` stops anything. Mistral Large 4's bundled `mtp_dspark` is an MLA drafter: its windowed rings take `fp8` (default), `bf16` or `i8` (the MLA records above, BF16 RoPE key; a windowed ring has no `i4`), whatever the target's records are. The launcher, `cuteafd plan`, `serve-glm` and `glm-golden` share one check (`cuteafd_core::MlaKvLayout::ml4_draft`), and the launcher refuses an image without the ring's programs before it stops anything. With `SPECULATOR=off`, ML4 has no ring: `fp8`, `bf16` and `i8` are ignored (`bf16` was refused before), need no ring programs and aren't named in the plan. `i4` and unknown values are still refused. With `SPECULATOR=dspark`, a `bf16` or `i8` launch also checks the checkpoint's real drafter (`params.json`) and ring format, whole or TP2, before it stops anything. Dense Qwen external dSpark defaults to `i8` GQA planes (with `bf16` and `fp8` explicitly selectable); Inkling Small/Mini support opt-in `i8` (default `fp8`). Dense Qwen native MTP defaults to `bf16` (accepting `bf16` and `fp8`, and refusing explicit `i8`); MiniMax bundled dSpark accepts `bf16` (default) and `fp8`. Ergo's external dSpark stores paged GQA planes in `fp8` (default), `bf16` or `i8`; ignored with `SPECULATOR=off`. Qwen4 MoE's external DFlash2 (`qwen4_moe`, 1× or 2× RTX) stores its windowed GQA rings in `fp8` (default), `bf16` or `i8`, forwarded to plan and serve only when the drafter is served (validated but ignored with `SPECULATOR=off` or `mtp`). |
| `PREFIX_CACHE_ENTRIES` | `auto` | `auto`, non-negative | Snapshots kept per bank; there are two banks, prompts and answers. `auto`: 20 up to 16 concurrent requests, 5/4 of `CONCURRENCY` above (40 at 32). One bank may take every prefix mark there is, so `auto` never leaves a mark unused. Without marks (GLM 5.3, MiniMax M3.1 and Hy4 with their default settings) `auto` keeps one per 16384 pool tokens if that is more ([rule](#snapshots-without-prefix-marks)). A number, 0 included, is used as given. |
| `PREFIX_CACHE_MARK_MIB` | unset | MiB | Device budget for prefix marks, the recurrent/ring state a request needs to go on from a snapshot. Unset: 2048 MiB, or more when the launch plan finds that marks are short while the KV pool is large ([rule](#prefix-marks-and-the-kv-pool)). A number, including 2048 and 0, is used as given. Without a host tier, `0` keeps no marks on the cards; NemoChonk and Ling-3.3 refuse that unless `PREFIX_CACHE_ENTRIES=0`. With host retention, explicit `local`/`spark` and `auto -> local` keep 2 device staging marks; on DeepSeek V4.1 `auto -> spark`, admission reserves the full host-off mark count (at least 2) so a live Spark KV attach fallback to `off` retains full GPU prefix snapshots. |
| `PREFIX_DRAFT` | `auto` | `auto`, `on`, `off` | Whether prefix marks hold the DFlash2 drafter's context rings, so that a request that goes on from a snapshot drafts at once with what the drafter had seen. Without them the drafter starts empty at the restored row and accepts fewer drafts until it has seen some hundred new rows. `auto` keeps them with a host tier, where a mark costs main memory (with `DRAFT_KV_CACHE=fp8` GLM 5.3 Flash 21.6 MB beside 147.6 MB, MiMo V2.6 Pro 10.8 MB, Qwen4 MoE 5.6 MB, LFM3 10.8 MB beside 1.7 MB) and only the two staging marks on the card grow, and leaves them out with `HOST_CACHE_BYTES=0` or under `KV_TIER != off` on families whose drafter rings are not vaulted inside the positional mark (such as Qwen4 MoE, where explicit `PREFIX_DRAFT=on` is refused; families that vault drafter rings as part of the mark, such as LFM3, keep `auto` enabled under `KV_TIER`). It goes by that setting: if `HOST_CACHE_BYTES=auto` finds too little main memory and the host tier stays off, marks still hold the rings and take that much more on the card, so fewer fit. The text is the same either way. Works for GLM 5.3 Flash, MiMo, Qwen4 MoE and LFM3 on one RTX; no other drafter than DFlash2 (MiMo: DFlash) is kept. Other families refuse `on`; Kimi K3 and Ergo always keep their drafter's state with a snapshot and need no option. |
| `PREFIX_PARTIAL` | `off` | `on`, `off` | MiMo approximate partial reuse; off keeps exact restores only. V4.1 always uses its official bounded replay for partial divergence (approximate encoder SWA; 128 tokens, extended before overlapping images). Both pick the snapshot that leaves the fewest rows to prefill or replay; an exact restore wins a tie. A retained entry whose positional mark is gone restores by bounded replay from its own pages. Approximation is a label only (`ApproximateReplay`, `approximate_lineage_hits`), scoped to the replay's shared frontier: pages before it are exact. Exact restores copy the retained state byte-exactly. Other families restore exact snapshot frontiers only and refuse `on`. |
| `PREFIX_POINT_BOUNDARIES` | `1`; Hy4-flash, GLM Flash, GLM 5.3, GLM-5.4, MiMo, Qwen4 MoE, Muse Glimmer, NemoChonk, ERNIE 5.5 Flash, Step-5 and Kimi K3.1 / K3 `auto`; every other family that accepts it `0` | `auto`, `0`, `1`; GLM-5.4 also `2` | A number asks for a snapshot in front of each of the last messages, `auto` for none of those, on GLM-5.4 for one; both ask for the one in front of the first user message where the family has it. `serve` takes the same values as `--prefix-point-boundaries`; without it, the one in front of the first user message is on for Hy4-flash, dense Qwen, GLM Flash, GLM 5.3, GLM-5.4, MiMo, Qwen4 MoE, Muse Glimmer, NemoChonk, ERNIE 5.5 Flash, Step-5 and Kimi K3.1 / K3 only. On GLM-5.4, `auto` and `1` take one in front of the start of the answer, and `2` also one in front of the last message; each costs up to one more prefill unit and 3.5 MB (one card, FP8 KV). In 18 recorded Claude Code requests `1` and `2` computed the same tokens, `2` with 17 more units and snapshots. `1` gives up one case: if a long document stands in an earlier message and only the last question changes, the document is computed again. Dense Qwen and Flash Next retain the exact state before the generation message so chat histories can omit prior reasoning. This splits prefill and costs one extra snapshot per eligible prompt (about 115 MiB of additional host writes on Flash Next with MTP and FP8 KV). **Hy4-flash, dense Qwen, GLM 5.3 Flash, GLM 5.3, GLM-5.4, MiMo, Qwen4 MoE, Muse Glimmer, NemoChonk, ERNIE 5.5 Flash, Step-5 and Kimi K3.1 / K3** also keep a snapshot in front of the first user message, so that a new conversation with the same tools and system prompt goes on from there (#1298, #1304). It is on unless this key is `0`, is taken only when that part has at least 1,024 tokens and was not restored, and costs one more prefill unit and one mark (9.9 MiB on Hy4-flash, 147 MiB on Qwen3.8-27B, 141 MiB on GLM 5.3 Flash, 14 to 21 MiB on MiMo, 62 MiB on Qwen4 MoE with FP8 KV, 41 MiB on Muse Glimmer with INT8 KV, 56 MiB on NemoChonk Flash, 40 MiB on ERNIE 5.5 Flash, 53 MiB on Step-5, 450 MiB on Kimi K3.1, none on GLM 5.3 and 3.5 MB on GLM-5.4 with FP8 KV) per distinct system part. Prefill units are cut there and counted anew, so a prompt with such a system part can give slightly different results than in releases without this snapshot; all other prompts keep their units. A prompt that goes on from this point runs the same units after it as a cold run. After a hit on a shorter prefix, the units up to the point can be cut differently from a cold run; from the point on they are the same. A prompt that goes on from a later snapshot counts its units from there, in every family; with INT8 prefill that can change the wording of an answer, not its quality (#1416 measured it on GLM-5.4). On GLM-5.4 the one in front of the first user message is on by TJ's decision (Ask #428), with these numbers (K3 package, one RTX and two Sparks, prompts of about 11,500 tokens with 9,300 in front of the first user message, run with `2`, #1304): a later session took 28.7% of the time of a cold prompt (2.1 instead of 7.3 s), and the first prompt with a new system part took 8.2% (0.56 s) longer than one of the same length without. These are medians of 19 pairs; the power limit of the card moved during most of them, so the test's own limits (45% and +5%) were not judged. A later start with the default `auto` (#38409, same package, hosts and prompt lengths) gave 28.5% (2.1 instead of 7.4 s) and 6.6% (about 0.5 s), medians of 8 pairs, with the power limit moving during some of them. An explicit `1` was not run; it gives the same setting as `auto` on GLM-5.4. Not measured on GLM-5.4: prompts with images, two RTX and the K4 package. On Step-5 it is on by decision too (Ask #435): the first prompt with a new system part took 5.4% (0.24 s) longer, a later session 27.5% of the cold time ([its page](models/step5.md#shared-start-of-new-conversations)). On Kimi it is on by decision too (Ask #437): on K3.1 the first prompt with a new system part took 7.4% (0.76 s) longer, a later session 25.4% of the cold time; K3 has not been measured ([its page](models/kimi_k3.md#shared-start-of-new-conversations)). Set `0` to keep only the usual prompt and turn snapshots. The families whose default is `0` can take the same snapshot with `auto` (#1389). It has not run on their hardware yet. Ling-3.3-flash is one of them ([its section](#ling-33-flash-serving) says what a snapshot costs there). Mistral Large 4 shares GLM 5.3's keys but has no such point, so the key does nothing there. |
| `GLM5_FLASH_PREFIX_MARKS` | unset | `arena`, `pool` | GLM Flash KDA state marks. A pool mark takes pages of the KV pool: 94, or 108 (169 MB instead of 148 MB) if it also holds the FP8 rings of the DFlash2 drafter (`PREFIX_DRAFT`). A pool of 2,645,248 tokens then has room for at most 95 instead of 109 marks. `arena` marks take no pool pages. |
| `GLM5_FLASH_KDA_STATE` | `f32` | `f32`, `bf16`, `bf16-tile` | GLM Flash only. Both BF16 modes require one GPU without a head split. `bf16-tile` rounds the recurrent state after each 16-row prefill tile. |
| `GLM5_FLASH_INDEX_CACHE` | `auto` | `keys`, `compact` | GLM Flash index cache; auto picks compact on one GPU (`keys` under 2-GPU `heads`/`layers`; `context` always uses `compact`). Explicit `compact` is also supported under 2-GPU `heads` and `layers`. |
| `DECODE_ROWS` | `auto` (64; V4.1 single RTX one lane 128) | `auto`, `1..=CONCURRENCY×(max_draft+1)` | Global decode/verify row budget per decode lane for every family. `auto` resolves to `64` except V4.1 on 1 RTX with one lane: 128, capped at max(64, boot concurrency × (max draft + 1)). Values above `64` require exported coordinator decode programs for that family and topology (V4.1 up to `256` on 1 or 2 GPUs, including native MXFP4 Spark TP4/TP6/TP8 m128 and m256 on the decode recipe; Inkling Mini up to `128` on 1 GPU; V4, GLM 5.3 / ML4, GLM-5.4, GLM Flash, MiniMax, Inkling, Kimi K3, Qwen4, Muse, Hy4-flash, Hy4, ERNIE and Ergo up to `128` on 1 or 2 GPUs; above `64`, Kimi K3, Muse and Inkling with FP8 core projections need the exported `native_attention_*_m128*` decode programs; other families refuse `>64` naming the missing exports). Admission charges the applicable row owners once, reducing KV headroom as needed. Step-5 honors an explicit budget of 1..64 (at least the configured concurrency) while retaining its existing M64 native, prefill-scoring, cache and Spark owners; only the selector/sampler follows the narrower budget. Dense Qwen3.5/3.8 accepts a narrower live budget up to 64 without changing the compiled M64 head, graph or prefill scoring extents. |
| `DECODE_LANES` | unset (`1` on 1× RTX, `2` on 2× RTX for V4.1; `1` for others) | `1`, `2` | Independent decode lanes, each with its own workspaces, graphs, Spark link and decode execution. V4.1 resolves by coordinator RTX count (`1` lane on 1× RTX, `2` lanes on 2× RTX) at auto `DECODE_ROWS` (128 on one RTX with one lane, 64 otherwise), honors explicit `1` or `2` overrides, and always resolves `1` lane at `CONCURRENCY=1` or when `EXPERT_SWAP_BOUNDARY` is enabled (where explicit `DECODE_LANES=2` is refused); one lane holds up to `min(CONCURRENCY, 64)` requests in one batch within the `DECODE_ROWS` budget, returning the second lane's bytes to VRAM. Every other family runs one lane and refuses `2`. |
| `DECODE_SHARE` | `0.2` | `[0, 1)` | Share of time running requests keep while prompts prefill; 0 prefills whole prompts. |
| `DECODE_GRAPHS` | `on`; GLM-5.4 and Ling-3.3-flash `off` | `on`, `off`; Ling-3.3-flash also `auto` | One typed engine flag (`--decode-graphs` on serve, golden and `cuteafd plan`) for every family (V4.1, V4, GLM 5.3 / ML4, GLM Flash, MiMo, Qwen4, dense Qwen, Kimi K3, Step-5, Muse, Inkling, Inkling Mini, Hy4-flash, Hy4, MiniMax, ERNIE, Ergo, LFM3, Ling-3.3 and NemoChonk); the launcher forwards it to serve and plan. `off` charges no graph reserve and runs decode/verify eagerly; there is no environment fallback. GLM-5.4 keeps graphs off by default and uses its [measured graph reserves](#glm-54-serving) when enabled. With graphs on, every family and rank count charges a nonzero reserve (see `GPU_GRAPH_RESERVE`): the family's exact measured entry when its layout has one, else the family × ranks envelope (ERNIE unmeasured regimes require explicit totals and fixed placement or graphs off). Prefill stays eager everywhere. Dense Qwen captures complete rank-local decode/verify layers on one or two RTX GPUs; shared residual hops between whole-layer owners stay eager. MiMo replays bounded per-layer graphs keyed by checkpoint and layout. Step-5 bounds decode/verify sections around eager KV staging and host joins and selects trace-owned row geometries from `step5_prewarm.json` (the shipped EXL3 K4+Core-K6 1 RTX + 3 Sparks and 2 RTX + 6 Sparks traces select 58/59 replayed rows; min pins row 46). Inkling uses exact live-row rank-local attention and FFN sections; peer exchanges and expert dispatch stay eager. A layout without its own trace has no prewarm list or pins and captures lazily. GLM Flash TP2 experts require `on`. Qwen4 MoE admits exact-row decode graphs across all four calibrated SM120 topologies (#324): 1× RTX 0-Spark and 1× RTX + Sparks (134/138 MiB working-set reserve), 2× RTX 0-Spark (104/108 and 122/130 MiB on the measured 12/28 cut, 134/142 MiB cut-safe upper bound on other cuts), and 2× RTX + Sparks (106/114 and 122/130 MiB on the measured 12/28 cut, 134/142 MiB cut-safe upper bound on other cuts; Spark ranks carry zero graph reserve); the private v9 qualification configs keep `DECODE_GRAPHS=off` until live serving qualification and placement-input re-attestation. NemoChonk captures rank-local `nemochonk.segment` decode, exact-row verify, fused head, and device-side MTP sections on 1× and 2× RTX; under `GRAPH_PREWARM=on`, startup prewarms `<= 8,192`-token page-table strides (`64`/`128` pages on full pools) and seals the bank so wider contexts (or unwarmed shapes) run DSA/MTP eagerly with zero steady-state captures while non-DSA sections keep replaying, and `GRAPH_PREWARM=off` captures lazily on first miss. |
| `DECODE_GRAPH_BUCKETS` | `auto` | `auto`, `on`, `off` | Zero-waste `*d_live_rows` decode/verify graph bucketing (`--decode-graph-buckets`, `#300`): keys rank-local decode/verify CUDA graphs on the shared bucket ladder `[1, 4, 8, 16, 32, 48, 64]` (plus `[96, 128]` with `DECODE_ROWS=128`), uploads one 16-byte `DecodeStepHeader` per step before graph launch, and skips padded rows inside every kernel (0% padded attention, MoE, norm, and exchange work). Qualified families (currently GLM Flash `#299`; Phase 2b GO: `10/10` cross-arm parity, `10/10` lossless `C=1`+`C=5`, `15/15` `0.000e+00` probe, bitwise-identical fidelity, `36.5x` fewer captures, `-78 MiB` VRAM, neutral-to-faster ABBA; MiniMax `#321`: `10/10` bitwise parity with drafts on and off, `minimax-m31-flash-max` paired medians C1 `0.992`, C8 `1.009`; DeepSeek V4 Flash/Pro `#317`: `10/10` bitwise parity, `v4-pro-exl3-max` paired medians C1 `0.990`, C16 `0.986`; V4.1 `#383`: load-matched ABBA paired medians at `0.98` or better on `v41-flash-strided-min` (C1 `1.031` to C16 `1.014`) and `v41-flash-strided-max` (C1 `0.996`, C4 `0.986`, C8 `1.003`, C16 `1.017`); GLM 5.3 / Mistral Large 4 `#315`: `10/10` bitwise parity, Stage 2 matched ABBA `16/16` identical-prompt cells `0.9816`–`1.0071` across `glm53-mc-original-{min,max}` and `ml4-exl3-{min,max}`, `0` Pass-2 captures, `0` eager fallbacks, `-37.6%` to `-73.6%` graph arena VRAM; Step-5 `#319`: `10/10` bitwise and lossless parity at C1 and C5, `step5-mc-k8-compact-min` paired medians C1 `0.994`, C16 `0.996` and `step5-mc-k8-compact-max` C1 `0.981`, C16 `0.989`; MiMo V2.6 Pro `#312`: `10/10` bitwise parity with drafts on and off at C1 and C5, `mimo-pro-max` paired medians C1 `0.994`, C5 `0.991`, C8 `0.992`, C16 `1.072`; Kimi K3 / K3.1 `#316`: `10/10` lossless + 4-way cross-arm bitwise parity at `C=1`+`C=5` across K3 Core-K6 and K3.1 `mc-k8`, Stage 2B balanced 4-pair ABBA `kimi-k3-max` C1 `1.0024` / C4 `0.9957` (clean `1.0035`) / C8 `1.0106` / C16 `1.0166` (`-81.0%` / `-2,270 MiB` graph arena) and `kimi-k31-mc-k8-compact-max` C1 `0.9924` / C4 `0.9919` / C8 `0.9950` / C16 `0.9990` (`-50.5%` / `-560 MiB` graph arena), plus Stage 2 `kimi-k31-mc-k8-compact-min` `1.0013`–`1.0209`, `0` Pass-2 captures/eager; ERNIE 5.5 Flash `#314`: `10/10` bitwise parity with drafts on and off at C1 and C5 on both cards, `ernie55f-mc-k8-compact-min` paired medians C1 `0.999`, C5 `0.980`, C8 `1.009`, C16 `1.005`, `ernie55f-mc-k8-compact-max` C1 `0.989`, C5 `1.035`, C8 `1.032`, C16 `1.000`; Muse Spark `#649`: `10/10` lossless with bitwise off/on parity and an identical fidelity verdict on both cards, `muse-spark-exl3-k4-mc-min` paired medians C1 `1.030`, C4 `1.026`, C8 `1.002`/`1.034`, C16 `0.992` (`-89%` graph VRAM, `1,020` to `114 MiB`) and `muse-spark-exl3-k4-mc-max` C1 `0.981`, C4 `0.997`, C8 `0.985`, C16 `1.015` (`-83%`); Qwen4 / Qwen4 MoE `#313`, Ergo `#651`, Hy4 `#648` and Inkling 2 Small `#650` in their measured scopes, described below) default `auto` to ON when the build exports the family's `*_live` decode programs and native ABI symbols and thresholds align (staying on exact-row graphs otherwise); `on` requires `DECODE_GRAPHS=on` plus all `*_live` programs/ABI and aligned thresholds, failing closed otherwise; `off` (`DECODE_GRAPH_BUCKETS=off`) forces exact-row graphs as an explicit escape hatch and matched A/B baseline. With `DECODE_ROWS > 64`, explicit `DECODE_GRAPH_BUCKETS=on` admits `65..=128`-row two-stripe (`64+64`) verify routes across `dense_trellis` non-fused `*_live` callers (while `auto` remains gated at `<= 64` until each family and topology qualifies); wide two-stripe admission is currently qualified only on `GLM-5.3 k6-compact TP1`, where in isolation the `>64`-row bucketed verify step measured `4.5–6.7%` slower than exact-row graphs (end-to-end serving within `1.9%`). Kimi K3 / K3.1 (`kimi_k3`) buckets capture rank-local attention (uniform grouped `_g4_live` KDA across `1..=64` under `auto`/`on`, plus `65..=128` under explicit `on` via two-stripe `64+64` + MLA/Context split), FFN (`cuteafd_interleave_bf16_live_async` + `cuteafd_peer_push_planes_live`; non-fused `dense_trellis` `*_live` supports `1..=64` under `auto`/`on` and `65..=128` under explicit `on` via two-stripe `64+64` over exact-64-row twins; `auto` stays exact-row above 64 rows until Kimi wide qualification clears), and residual segments on the shared ladder while the vocabulary head runs outside capture at exact rows; `on` fails closed and `auto` stays exact-row when a required `kimik3` `*_live` program/native symbol is missing or a route threshold is straddled. V4.1 buckets capture its bucketed per-primitive banks; `on` fails closed and `auto` stays exact-row when a V4.1 `*_live` symbol is missing or a V4.1 route threshold is straddled. V4.1's `*_live` entry points are native kernels in every build, so it needs no `CUTEAFD_LIVE_ROW_FAMILIES` namespace. GLM 5.3 / ML4 (`glm5`) buckets capture rank-local decode/verify segments on the `[1, 4, 8, 16, 32, 48, 64]` ladder (plus `[96, 128]` with `DECODE_ROWS=128` under explicit `on`; `auto` stays exact-row above 64 rows until wide qualification clears, and wide modes scale the exact-row graph reserve rather than reusing `m64` bucket plateaus) while drafter taps, LM head, ML4 logit softcap, and greedy selection run outside capture at exact rows; `on` fails closed and `auto` stays exact-row when a required `glm`/`ml4` `*_live` program or native symbol is missing, static per-tensor W8A8 FFN or non-core ML4 attention is selected, or a projection threshold is straddled. Planning and serving charge GLM 5.3 / ML4's bucketed working-set reserve (`GPU_GRAPH_RESERVE`) for eligible `<=64`-row `auto`/`on` launches (exact-row for `off`, `ATTENTION_PLACEMENT=layers`, and static W8A8 dense FFN; scaled wide exact-row reserve for `DECODE_ROWS > 64`); `on` fails closed at planning and admission on ineligible layouts, and engine attach fails closed if runtime `auto` falls back to exact-row graphs under a smaller bucketed reserve (use `DECODE_GRAPH_BUCKETS=off` or an explicit `GPU_GRAPH_RESERVE`). GLM 5.3 Flash buckets only cores whose projections all have live twins: FP8 cores and the fused K8 trellis (`k8-compact`, 128-wide and wide-rotation FITQ). With a `k6-compact` core or the BF16 `original` core of an MC package, `auto` logs the reason and keeps exact-row graphs until buckets are measured there, and `on` runs them (`#882`). With an NVFP4 dense FFN or `ATTENTION_PLACEMENT=layers`, `auto` does the same and `on` is refused. In its eligible scope `auto` buckets wide decode (`DECODE_ROWS > 64`, up to 128 rows) on 1× RTX; on 2× RTX it keeps exact-row graphs above 64 rows until measured while accepting explicit `on` (wide modes charge scaled wide reserves). MiniMax buckets key its Router, FFN, join and Heads projection sections on the shared ladder with `*_live` router select, MXFP8 projections and add/narrow/fold kernels; `off`, and `auto` without every MiniMax `*_live` program and symbol, keep its padded `[1, 4, 16, 64]` ladder plus the admitted width. On the measured DeepSeek V4 Pro EXL3 K2 max card (2 × 188-SM RTX, 6 Sparks, context attention, C16, 64 decode rows, 16 onboarded layers), `auto` and `on` use the measured 392/368 MiB bucket arenas as reserve bases. With the existing 2 MiB tail and default extra, admission charges 788/740 MiB. A native probe that falls back to exact rows requires re-admission with `off` when either charged reserve is too small. MiniMax retains its measured reserve policy. DeepSeek V4 buckets capture its per-layer decode segments at the bucket rungs (`<=64` for `auto`/`on`, plus `[96, 128]` under explicit `on` with `DECODE_ROWS=128`; `auto` stays exact-row above 64 rows until wide qualification clears, and wide modes charge scaled provisional graph reserves); `on` fails closed and `auto` stays exact-row when a V4 `*_live` program or native symbol is missing, `DECODE_ROWS` exceeds 128 or the token embedding is row-FP8; the tail (head, taps, drafter KV) and expert graphs stay exact-row. Step-5 buckets key its rank-local decode/verify sections on the rung ladder (sections launch their `*_live` twins; KV commits, TP2 joins, the head and MTP stay eager); `on` fails closed and `auto` stays exact-row when a Step-5 `*_live` program, the live router symbol or an aligned route threshold is missing. MiMo V2.6 Pro buckets preload its `*_live` twins, key its rank-local attention and FFN segments on the ladder and keep Spark/TP2 exchanges, routed experts, draft taps and the head eager at exact rows. `on` fails closed on V2 / V2.6 Flash, a zero `GPU_GRAPH_RESERVE` or a missing twin or ABI symbol. `auto` checks the same conditions at startup, before any module loads (the build exports every twin and live symbol, `DECODE_GRAPHS=on` with a non-zero `GPU_GRAPH_RESERVE`, no expert window, skipped experts or layer cap) and resolves like `on` when all hold; otherwise it starts exactly like `off`, keeping its exact-row graphs and loading no twin, and never fails startup. LFM3 `auto` enables whole-step live buckets only for the measured LFM3-1.7B-NVFP4 snapshot with the matching SM120 programs, two head-sharded RTX ranks, FP8 full and sliding KV, 262144 context, 4096 prefill rows and 64 decode rows (`#358`). Its soft cap is 206 MiB per rank and its hard reserve is 218 MiB on rank 0 and 214 MiB on rank 1. `on` requires that profile. `off` keeps padded graphs, as does `auto` for other profiles or builds without the measured twins. The match is by program digest, so a build whose LFM3 programs changed after the measurement (SparkInfer `72e78e58` is one) also keeps padded graphs until the profile is measured again. `on` runs such a build with a warning if the shape, the checkpoint and the live twins match the measured launch; the same holds for Qwen4 MoE (`#881`). TP1 keeps padded graphs and a 122 MiB reserve. Release and WIP builds export the LFM3 live twins by default (`lfm3` in `CUTEAFD_LIVE_ROW_FAMILIES`). TP2 peer reductions and the head gather still transfer bucket rows. Release and WIP builds export the qualified families' `*_live` twins by default (`CUTEAFD_LIVE_ROW_FAMILIES` / `CUTEAFD_WIP_LIVE_ROW_FAMILIES` default `glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo,inkling2,glimmer,ling33`). For Qwen4 MoE, `plan --layout --decode-graph-buckets on` requires a sealed live-capable coordinator ProgramKit and charges the selected live modules on each RTX rank. Live graph admission requires the measured single SM120 RTX, zero Sparks, all-local Qwen4-35B-A3B-FP8 original core with FP8 KV, 64 decode rows, 128 prefill rows, one wave, eight slots, 8,192 context and 32,768 pool tokens, with MTP and vision off. The named rank-0 live graph owner resolves to 114 MiB soft and 122 MiB total under the shared decimal 100 MB slack rule. With exact prefill packing and explicit VISION=off, Auto uses that measured owner when every selected object matches the calibrated role. The B15 coordinator and Qwen4 FP8 checkpoint revision `96ea0a85` have a separate measured 16-slot, 65,536-token pool launch at the same 8,192 context and row geometry. Its exact-row graph reserve is 186 MiB (170 MiB soft) and the matched live reserve is 122 MiB (114 MiB soft). On this selection, `auto` and `on` use live buckets with exact prefill packing, `VISION=off` and no external drafter. Use `off` to select the measured exact-row route. The B15 exact-row reserve applies across vision choices, including Auto fallback to Off. An external drafter uses the existing exact-row reserve policy. B15 qualification checks the published HF revision together with the config and tensor index, which describes tensor placement. Other live layouts require their own census. Encoder Auto (including Off fallback) retains exact-row decode; BMS KV stays exact-row and explicit live BMS is refused. The C1/C5/C8 paired decode rates were 0.9921×, 1.0038× and 0.9951× exact-row throughput, with all 72 windows clean. Both measured selections are pinned to the digests of the programs they were measured on, so a build with a later SparkInfer pin (`72e78e58` is one) matches neither: there `auto` logs an uncalibrated selection and keeps exact-row graphs, and `on` is refused. FlashNext adds a 24-row bucket at the PLE KV boundary. Its qualified single-RTX local EXL3 launch uses the FP8 PLE table, FP8 KV, exact packing, 128 decode rows, 32 slots, 4,096 prefill rows, MTP depth 3 and the checkpoint’s BF16 projection/head representation. `DECODE_ROWS=auto` resolves to 64, so this scope needs an explicit `DECODE_ROWS=128` with `CONCURRENCY=32`; a launch with default keys keeps exact rows. MTP3 and ordinary decode matched on all ten hosted cases, with 108 MiB of resident exact graphs and 60 MiB of live graphs. Auto uses exact rows outside the qualified scope or when a required live program is unavailable. ERNIE Flash buckets key its rank-local decode/verify sections on the shared ladder once its live ABI and thresholds pass: MLA and FFN-landing sections bind their `*_live` twins, while sections without live twins (HCA, the tail with its resident experts and head, dSpark) capture their exact programs at bucket rows as `off` does, so `auto` and `on` charge the same graph reserve as `off`; `on` fails closed and `auto` keeps its padded ladder on context-split attention, a missing ERNIE `*_live` program or symbol, a straddled route threshold or `DECODE_ROWS` above 64, and a 2-RTX pair goes live under `auto` only when both ranks resolve live; `off` keeps the padded ladder. Ergo (`#300`, `#651`) is qualified: unset, `auto` and `on` key every rank-local decode/verify section except the head on the shared ladder (clamped at `DECODE_ROWS`) with `*_live` attention, norm, residual, static BF16 core, router select, local MXFP4/EXL3 expert and TP2 combine kernels, ship only live rows over every TP2 peer exchange and run the head eagerly at exact rows. `on` fails closed on `DECODE_GRAPHS=off` or a zero graph reserve, when an Ergo `*_live` program or symbol is missing, on the static FP8 `fp8-compact` and static trellis MC core views (including the `k8-compact` cards), which have no live route yet, and on a straddled EXL3 row edge; `auto` keeps the padded ladder in those cases and above 64 decode rows, where explicit `on` still admits a lane. `off` keeps the padded ladder and loads no `*_live` module. The graph reserve is the measured working set of both modes (`#450`), so `auto`, `on` and `off` charge the same reserve. Qualification (default `auto` against `off`, one interleaved pair per card, drafts on): `10/10` lossless on both arms, bitwise-identical output at C1 to C16 and an identical fidelity verdict on both cards; `ergo-mxfp4-min` (1 RTX + 6 Sparks) C1 `0.987`, C2 `1.016`, C4 `0.986`, C8 `0.986`, C12 `0.997`, C16 `0.984` (an earlier `#450` pair: `0.966`–`1.010`) and `ergo-mc-original-max` (2 RTX + 6 Sparks) C1 `1.022`, C2 `0.965`, C4 `0.959`, C8 `1.010`, C12 `1.001`, C16 `1.000`; `0` graph evictions, graph arena `200` MiB (1 RTX) and `254` / `254` MiB (2 RTX) within the measured reserve. Hy4 (`#648`) is qualified and Hy4-flash is wired: their rank-local decode/verify sections key the shared ladder with `*_live` MLA/DSA/SWA attention, iHC, Engram, indexer, norm, router, BF16/FP8/trellis projection and TP2 reduce kernels, local EXL3 experts run in separate exact-row sections by default, and the head, `Tail`, DFly2, top-k joins, peer and Spark exchanges stay at exact rows. Hy4 resolves unset/`auto` to buckets and charges the bucketed graph census (138 MiB on 1 RTX + 4 Sparks, 222 / 198 MiB on 2 RTX + 6 Sparks, against 970 and 1,436 / 1,446 MiB exact-row); Hy4-flash buckets only on `on` (444 MiB on 1 RTX, 444 / 416 MiB on 2 RTX, against 784 and 976 / 948 MiB), because its per-layer exact-row expert sections cost decode on 2 RTX (C16 about 7%; 1 RTX stays within the 5% bar). `on` fails closed on `DECODE_GRAPHS=off`, a zero graph reserve, `DECODE_ROWS` above 64, BMS `i4m` KV, `--skip-routed-experts`, a missing twin or symbol, or a straddled route edge. Muse Spark (`muse_spark`, `#649`) is qualified: `auto` and `on` key the rank-local attention, frontend and residual sections of every Spark-expert layer on the shared ladder with `*_live` norm, gated residual, router, selection, q/k writer, decode attention, ring commit, output gate, wire quantizer and section core projection twins (BF16, FP8 and K6/K8 trellis), one 16-byte `DecodeStepHeader` per step in the decode metadata bank; the Spark send, land and combine, TP2 exchanges and K-split meets, onboarded layers (whose shared EXL3 executor has no live route) and the head stay eager or exact-row. `on` fails closed on `DECODE_GRAPHS=off`, a zero graph reserve on every GPU, `DECODE_ROWS` above 64, BMS full pages (`i4m`, `i8:i4m`), a missing Muse `*_live` program or a straddled route threshold, where `auto` keeps exact-row graphs instead; `off` keeps exact-row graphs. Inkling 2 Small (`inkling2`, `#650`) is qualified: unset, `auto` and `on` bind its `*_live` twins before any module loads and key every rank-local decode/verify section (attention, routes and expert join; one GPU or the TP2 head split) on the shared ladder with `*_live` producers, FIR, attention, expert-input quantizer, BF16/FP8/trellis projections and narrow/add/copy kernels, uploading one admitted 16-byte step header per rank and step; packed metadata uploads, peer pushes and head reductions, Spark expert dispatch, the head and drafter taps stay at exact rows, and the relative-bias 64->1024 BF16 projection and its pad copy run their exact programs over the bucket's rows. Every non-BMS record buckets, including the `GQA_KV_CACHE=i8` / `SWA_KV_CACHE=i8` defaults (global `bf16`, `fp8`, `i8`, `i8:i4`, `i4`; SWA `bf16`, `fp8`, `i8`). `on` fails closed on `DECODE_GRAPHS=off` or a zero graph reserve, BMS KV (`i4m`, `i8:i4m`), `DECODE_ROWS` above 64, a missing `*_live` program or ABI symbol, or a straddled route threshold, where `auto` keeps exact-row graphs instead; `off` keeps exact-row graphs and loads no `*_live` module. Release and WIP builds export the twins by default (`inkling2` in `CUTEAFD_LIVE_ROW_FAMILIES`). Planning and serving charge the bucketed graph census when the launch buckets (`152` MiB on 1 RTX + 4 Sparks against `302` MiB exact-row; 2 RTX keeps the exact-row `358` / `144` MiB as an upper bound); the planner and startup read one proof from `PROGRAMS.json`: every section, BF16, FP8 and trellis projection twin the launch needs and every route edge. Startup also binds the twins before admission fixes the graph reserve, so a twin that fails to load leaves `auto` on exact rows, charged as such; a gap found after admission refuses to start and names `DECODE_GRAPH_BUCKETS=off`. A `k8` compact core buckets like the others since its fused trellis projections gained `*_live` exports (`#526`); the speed pair below was not run on it. Measured on `inkling2-exl3-min` (1 RTX PRO 6000 + 4 Sparks, dSpark, one matched pair of two-pass sweeps, floating power, no throttling): identical output text at C1, C8 and C16; C1 104.1 to 103.1 tok/s on the first pass and 114.6 to 114.5 on the second; first-pass C8 334.8 to 334.7 and C16 341.1 to 335.9 (the second-pass C8 and C16 of the exact-row arm overlapped storage traffic and are not compared). Exact rows filled their graph cache (392 MB) and kept evicting and re-keying at C8 and C16; buckets stayed at 143 MB with no captures. Lossless 16/16 at C16 and quick fidelity are the same on both arms (KL 0.005949, top-1 0.978). Inkling 2 Mini (`inkling2_mini`, `#650`) is wired but off by default: buckets keep output and fidelity unchanged but decode 1.02% slower at C1 after the `#728` live-kernel fix, just over the 1% bar (median of the second passes of two matched pairs, 283.8 to 280.5 and 282.5 to 280.1 tok/s, the first flagged for a rerun over uneven unrelated network traffic; the `#650` kernels were 2.3% slower over three pairs), for a graph reserve of 204 MiB instead of 782 MiB, worth 0.8% more KV pool on one 96 GB card. Unset and `auto` keep exact-row graphs; `on` binds its `*_live` twins before admission and keys the monolithic 48-visit decode/verify graph on the shared ladder, with `*_live` fused glue, loop controller, attention-input projections, `attn_prep` (SWA `bf16`, global `bf16` / `fp8`) or the BF16 clip / value-norm / KV-writer / `h1024` FIR chain (the integer records, including the `i8` / `i8` defaults), FIR residuals, router, gate, attention, expert-input quantizer, BF16 projections and narrow/add/copy kernels, uploading one admitted 16-byte step header per step after the packed metadata (padded rows at position 0 with no KV, ring or FIR commit). The routed NVFP4/MXFP8 experts run their exact package at the bucket (padded rows route to no expert; capacity and route edges must sit on the ladder), the relative-bias 64->1024 BF16 projection and its pad copy run their exact programs over the bucket's rows, and the dSpark entry taps narrow and copy on the live kernels inside the graph; the head, greedy selection and the drafter forward stay at exact rows. `on` fails closed on the same conditions as Small (including BMS `i4m` / `i8:i4m`, `DECODE_ROWS` above 64 and a twin that fails to load), all settled before admission. The twins are an opt-in export (`inkling2_mini` in `CUTEAFD_LIVE_ROW_FAMILIES`, or `CUTEAFD_WIP_LIVE_ROW_FAMILIES` for WIP builds). The graph census charges one key per distinct rung instead of one per row (C16 with a drafter: 11 keys, `204` MiB hard reserve against `782` MiB exact-row). Muse-Glimmer (`muse_glimmer`, `#1085`) is qualified on 1× RTX (`auto` resolves to `on` on 1× RTX TP1, and to `off` on 2× RTX TP2 until `#1086` clears; with opt-in `EXL3_DECODE=int8` or `core:int8` on FITQ2-K6, striped in exact 64-row chunks up to 128 `DECODE_ROWS`, `auto` and `on` run zero-waste bucketed decode graphs via `#1147` `*_a8_decode_live` twins exported by default on SM120 coordinator builds (`glimmer` in `CUTEAFD_FITQ_A8_DECODE` and `CUTEAFD_LIVE_ROW_FAMILIES`), or fail closed on `DECODE_GRAPH_BUCKETS=on` / drop `auto` to fixed-width on packages built without `*_live` twins; bucketed INT8 decode with these kernels has not run on hardware yet); `on` keys the 52-layer body graph (`Key::Body(rows)` on TP1, 104 rank-local `Key::Attention`/`Key::FeedForward` sections on TP2) on the shared ladder clamped to `DECODE_ROWS` while keeping `lm_head` + softcap outside capture at exact `live_rows`, and fails closed on `DECODE_GRAPHS=off`, missing `*_live` twins (including `EXL3_DECODE=int8` on packages without `*_a8_decode_live` twins), a zero graph reserve on every rank, or a straddled projection route threshold. Other families not yet qualified accept unset, `auto`, and `off` (staying on exact-row graphs) and fail closed on `on` until their family qualification clears, in the launcher and in serve alike (`cuteafd serve` and each family's serve command refuse `--decode-graph-buckets on` when the family's serve does not resolve it). GLM-5.4 and Ling-3.3 have nothing to choose: their decode graphs are section graphs recorded per row bucket (GLM-5.4 at exact rows with a BMS KV format, which Ling-3.3 refuses with graphs), so unset, `auto` and `on` say what they do, and `off` is refused with `DECODE_GRAPHS=on`, in the launcher and in GLM-5.4's serve (Ling-3.3's serve has no such option). The `DECODE_GRAPH_BUCKETS` row of [Family support: launch keys](#family-support-launch-keys) shows each family's status. |
| `KV_DECODE_RESERVE_CHUNK` | unset | tokens | Decode-chunk KV reserve top-up. |
| `KV_RESERVE_DRAIN_BUFFER` | unset | 0 = whole remaining output | Drain buffer. |
| `KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS` | unset | `-1` or non-negative | Early termination floor. |

### Prefix marks and the KV pool

A family with recurrent or ring state (NemoChonk, Qwen4 MoE, Ling-3.3, MiMo, LFM3 and others) can only go on
from a snapshot that has a prefix mark. Without a mark the snapshot's KV pages are of no use, so many marks can
matter more than the last tenth of the pool. When `PREFIX_CACHE_MARK_MIB` is unset, the launch plan decides, and
the launcher hands its answer to the server (`PREFIX_CACHE_MARK_MIB=auto -> N` in the launch log):

- It starts from the marks that 2048 MiB hold. Up to `min(2E + 2, 2C + 2 + pool tokens / 131072)` marks can be of
  use, with `C` concurrent requests and `E` entries (`PREFIX_CACHE_ENTRIES`) per bank.
- It takes as many of them as cost at most 10 % of the KV pool. If that is fewer than the `2C + 2` that active
  requests need, it takes `2C + 2` for at most 20 %.
- The pool never falls below one request of the full context with 1 % to spare, or below its size with 2048 MiB
  if that was smaller. So a pool that could not hold a full context before does not shrink at all.
- Expert layers, both media encoders, the drafter and the prefill shape stay as they were. Attention layers may move
  to the other card. The plan is made again with the larger budget, and the pool it then has is what the marks cost.

Nothing changes when a host tier holds the marks. What counts is whether that tier is really on in the plan, not what
`HOST_CACHE_BYTES` asks for: with `auto` and too little main memory it stays off, and the rule applies. Nothing changes
either with `KV_TIER`, without retention, or for a budget that is set. DeepSeek V4.1 and Hy4 take a set budget but
never raise it by themselves, because 2048 MiB hold more marks than they use. `cuteafd serve` without the launcher uses
2048 MiB.

### Which prefix mark goes first

Nothing is dropped while marks are free. When they run out, or a bank is full, a shared prefix (a system prompt, a fork, an
edited message, or a shared point inside a prompt) stays as long as a mark that is not shared goes on from it, and no longer
shared prefix lies between the two. So a conversation that branches at every turn does not hold all its older turns. Among the
other marks:

1. The least recently used mark goes if it has been idle longer than each of the latest follow-ups took to come back, counted
   in uses of the cache. Its conversation is over. Follow-ups that found their mark gone count too.
2. Otherwise every mark may still be needed, and the least recently used spare one goes, answers of older turns before all
   other spare marks. Without a spare one it is the least recently used of all.

Spare are:

- the marks of older turns, once the conversation has a newer prompt mark. A mark that more than one prompt went on from
  (a system prompt, a fork, an edited message) is never spare for this reason.
- of each prompt and its answer, the one that the conversation does not go on from: the answer, or the prompt once a request
  of the conversation went on from an answer. A client that leaves out the reasoning of earlier turns only ever matches the
  prompt.

When the pool runs out of pages, the least recently used snapshot goes, spare or not.

Limits:

- With more live conversations than half the marks, a conversation whose first answer mark went before its second request
  can compute each answer again, though not the whole prompt.
- An answer that was cut off while the model was still thinking has no text. A client that leaves out the reasoning sends it
  back as an empty message, which some prompt formats drop. The next prompt then differs from the last one before its end and
  matches neither of its marks.

### Snapshots without prefix marks

GLM 5.3, MiniMax M3.1 and Hy4 need no marks with their default settings (`i4m` KV, for example, brings them back). There a
snapshot is only its KV pages, and any number of them can share the pool. With
`PREFIX_CACHE_ENTRIES=auto` the server then keeps up to `pool tokens / 16384` snapshots per bank, but never fewer than the
`auto` number for the concurrency. 16384 tokens per conversation is a rule of thumb, not a measurement: with longer
conversations the pool is full first, and the least recently used snapshot goes. With shorter ones the limit is
reached first; set a number then. GLM 5.3 with a pool of 2.8 million tokens keeps 170 per bank instead of 40 at 32 requests.

The plan and the pool stay as they were. In main memory a snapshot costs up to one row of logits (vocabulary × 4 bytes, 0.6 MB
on GLM 5.3) and its token numbers. The server logs the number when it is higher than the plan's. DeepSeek V4.1, whose plan
reserves card memory per entry, keeps the `auto` number for the concurrency.

## Speculation

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `SPECULATOR` | family default | `auto` (V4.1/Qwen4/Kimi/LFM3), `off`, `dflash2`, `dspark`, `mtp`, `dfly2` | On DeepSeek V4.1, omitted or `auto` selects `dspark`; a FITQ 2.0 package drafts with the [official checkpoint's dSpark](models/deepseek_v41.md#fitq-20-drafter), which must be downloaded too. Two RTX cards require at least one local routed layer unless `EXPERT_SWAP_BOUNDARY=static` populates a paired partial expert cache. Use `RTX_EXPERT_LAYERS=auto` or `1`, enable `EXPERT_SWAP_BOUNDARY=static`, or select `RTX_GPUS=1`. An eligible Kimi/GLM Flash automatic external drafter must be installed, including its config; a missing checkpoint fails with a `nest hf download` command rather than silently serving without speculation. Explicit `off` and unsupported automatic targets remain off. For Qwen4 MoE (`qwen4_moe`), the launcher prefers DFlash2 on 1 or 2 RTX with local experts with either BMS or non-BMS KV. The planner’s `auto` selects native MTP (depth 3 unless overridden by `SPECULATOR_DEPTH`) only for the FP8 publication with exactly one MTP layer and non-BMS KV. This applies on 1 RTX with local experts (#551) and, for `Qwen/Qwen4-35B-A3B-FP8` with FP8 GQA KV, `DECODE_GRAPHS=off`, `VISION=off` and `AUDIO=off`, on 2 RTX with zero Spark ranks or 1 RTX with 2–6 explicit Spark ranks and `RTX_EXPERT_LAYERS=0` (#557). With the same FP8 text settings, 1 RTX, `RTX_EXPERT_LAYERS=0` and exactly 1 Spark, the planner and launcher select the pinned DFlash2 drafter (#732). At 2,097,152 KV tokens, DFlash2 delivered 141.0 tok/s at C1 and 233.4 at C8 against 126.2 and 212.6 for MTP depth 3. With `POOL_TOKENS=auto`, DFlash2 retained 667,648 more tokens than MTP. With the default `DECODE_GRAPHS=on`, `SPECULATOR=auto` resolves to `off` on these 1–6 Spark layouts. Other non-BMS layouts resolve to `off` in the planner. The default applies at every `CONCURRENCY`. Measurements for #557 compared native MTP with speculation off at C1 and C8 only. On the 2 RTX local example, direct planning with `auto` budgets for MTP while the launcher selects DFlash2. Plan with the launcher’s drafter to match its memory forecast. Explicit `SPECULATOR=mtp` remains available wherever admitted. A Kimi K3 (non-K3.1) target defaults to `dflash2` with `lightseekorg/kimi-k3-dflash2` pinned at `e77935fb4804e17eb55085bffd045eae1d779769` (the revision the K3 cards run; `SPECULATOR_MODEL_ID` / `SPECULATOR_MODEL_REVISION` override it); K3.1 targets default to `dspark`. K3.1 pairing reads verifier model/architecture declarations and target hidden/vocabulary/tap/mask dimensions from checkpoint metadata, including MC source identity; no checkpoint revision or core-view allowlist is used. Pairing mismatches name the field and refuse launch. Qwen4 MoE (`qwen4_moe`) on its qualified 0-Spark layouts (1× or 2× RTX, `SPARK_COUNT=0`, both non-BMS and BMS `i4m`/`i8:i4m`/`i4mr` `GQA_KV_CACHE`) defaults to `SPECULATOR=dflash2`: the launcher selects the external `RadixArk/Qwen4-35B-A3B-Dflash2` drafter, pinned at `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` (`SPECULATOR_MODEL_ID` / `SPECULATOR_MODEL_REVISION` override it), which drafts seven tokens a block (clamped to `63 - p mod 64` per verify round on BMS pages, with post-accept seal and rejected-draft rollback); `SPECULATOR=mtp` (non-BMS only; native MTP is refused on BMS per RFC #402 C2) or `off` overrides the default, and a missing drafter checkpoint fails the launch with its download command rather than serving without speculation. On 1× RTX PRO 6000 with three interleaved rounds (2026-12-10, `DECODE_GRAPHS=on`, `fp8` KV, not a quiet-window qualification) it delivered a median 390.8 tok/s at C1 and 1392 tok/s at C8, against 241.4 and 1054 for native MTP and 149.4 and 758.9 with speculation off, ahead of MTP in every round. On 2× RTX the drafter stays with the embedding and head on the first card, and layers on the second card write their taps into its rows over peer access, ordered by the step's exit hop; on two RTX PRO 6000 (whole-layer split, three interleaved rounds, 2026-12-10, `DECODE_GRAPHS=on`, `fp8` KV, no power-cap or thermal slowdown, identical output text in every arm) it delivered a median 513.2 tok/s at C1 and 1860 tok/s at C8, against 220.6 and 1232 for native MTP and 147.2 and 873.5 with speculation off, ahead of MTP in every round. BMS (`i4m`, `i8:i4m`, `i4mr`) launches resolve `SPECULATOR=auto` to `dflash2` on qualified `1..=2` RTX / `0`-Spark layouts (refusing a missing drafter checkpoint with its download command rather than serving without speculation, and never selecting native MTP), while BMS Spark-expert layouts (`1..=8` Sparks) resolve to `off`. Explicit `SPECULATOR=dflash2` is accepted on 1×/2× RTX with `0..=8` Sparks across non-BMS and BMS KV caches (1×/2× RTX 0-Spark `i4mr` lossless `spec == decode` passed `10/10` in `#788`; Spark lossless and quiet-host throughput remain unmeasured). Ergo defaults to `dspark` (`Amazon-FMR/Ergo-dspark`, pinned at `dd6ea892381880c614a3b6167efb37ebd6dc781f`; `SPECULATOR_MODEL_ID` / `SPECULATOR_MODEL_REVISION` override it) on every layout, and `off` serves without it; a missing drafter checkpoint fails the launch with its download command. LFM3 defaults to `dflash2` (`LiquidAI/LFM3-1.7B-DFlash2`, pinned at `2e5428869729d8afd7824b06d88c531d06593a92`; `SPECULATOR_MODEL_ID` / `SPECULATOR_MODEL_REVISION` override it) on one RTX, and to `off` with a note that says why on two RTX or with BMS KV pages (`GQA_KV_CACHE=i4m`, `i8:i4m`), where explicit `dflash2` is refused; `off` serves without it, and a missing drafter checkpoint fails the launch with its download command (#1581). |
| `SPECULATOR_MODEL_ID` | family default | HF repo id | External drafter checkpoint. V4.1 takes one for FITQ 2.0 packages only (default `deepseek-ai/DeepSeek-V4.1-Flash-1214`, of which three shards are enough). |
| `SPECULATOR_MODEL_REVISION` | empty; pinned for V4.1's default source | 40–64 lowercase hex | Drafter revision. |
| `SPECULATOR_DEPTH` | 3 for local Qwen/Step-5, else 1 | positive int | Native MTP draft depth. |
| `DRAFT_LENGTH` | unset (follows `DRAFT_POLICY`) | positive int | Measurement override: verify a fixed number of draft tokens per step, min(value, the drafter's native block), further capped by the row budget at high concurrency. Overrides `DRAFT_POLICY`; acceptance history is still recorded. Every family and speculator (DFlash2, dSpark, MTP, Markov). Without a speculator it is ignored with one startup log; reports and cards say `no speculation`. |
| `SPECULATOR_FP8` | `auto` | `auto`, `on`, `off` | GLM/Qwen/MiMo/Kimi/LFM3 drafter precision: unset, `auto` and `on` select single-copy FP8 body linear projection weights; `off` keeps BF16. Rust resolves the same MiMo precision for planning and serving, independent of checkpoint alias or core view. Kimi block DSpark supports TP1 and physical TP2 with native BF16 norms/Markov tensors; FP8 applies to content-paired K3.1 DSpark in every core view and layout. Kimi MLA includes QKV-A, Q-B, absorbed UK/UV and output; embeddings, norms, codebooks and prediction heads remain native. Independent of `DRAFT_KV_CACHE`. Inkling accepts `auto` or `off` only (checkpoint native). Ergo: unset, `auto` and `on` select FP8 dSpark body projection weights (fc, Markov head and norms stay BF16); `off` keeps the checkpoint BF16 body. |
| `DRAFT_POLICY` | `history` | `history`, `clamped`, `off` | How many drafted positions each request verifies. `history` keeps the leading drafts while the product of their calibrated per-position probabilities stays above 0.3. Both `history` and `clamped` share one scored neural explore row per round or lane. Choose the least recently judged position/score bin, then nearest the joint keep cut, then ticket order. Skip it if it would grow the padded verify shape into a bucket larger than eight rows; exact-row paths allow it within their verify budget. Token-only and copy tracks keep per-request exploration. With a drafter that scores its tokens, a draft pass covers at most half as many requests as `DECODE_ROWS` leaves rows free after one per active request; the others wait for their turn, longest waiting first. With 64 rows that starts above 21 requests at once, with 128 above 42 (#1589). From there on the pass itself is skipped while the tokens it adds, as a share of the active requests, are fewer than the time it adds, as a share of a round without one; every 32nd round is of the other kind (#1627). A request past the drafter's last block takes no turn. `clamped` is `history` with each round's cut set to clamp(2 / (x + 1), 0.3, 0.45), where x is the round's non-row time per request over its per-row time, learned online per context band from the engine's own round times (0.3 until the band's line exists); see Optional performance levers. `off` verifies no drafts. See the score sources and verify-row budget below. |
| `DRAFT_CONTEXT_SLOTS` | GLM 5.3 / ML4 / GLM-5.4: `max(20, DRAFT_SEQUENCES, ceil(5/4 × concurrency))`; GLM Flash: `concurrency`; MiMo: `max(DRAFT_SEQUENCES, concurrency)` | positive int | Drafter context ring slots (`--draft-context-slots`). GLM Flash defaults to one slot per request (`CONCURRENCY`), capping the draft batch to the slot count; explicit smaller overrides leave excess concurrent requests undrafted (counted in `draft_ring_misses`). MiMo covers every target ring (`max(DRAFT_SEQUENCES, CONCURRENCY, --rings)`), raising smaller explicit values to the ring count. GLM-5.4 assigns each concurrent request its own state slot as its drafter ring slot, so explicit values below `CONCURRENCY` are refused at start-up in both planner and server. |
| `DRAFT_SEQUENCES` | engine default | positive int | Maximum drafts in one batch. More GLM 5.3 or GLM Flash requests draft in turn. |
| `SPECULATION_TRACE` | unset | absolute path | JSONL speculation trace. Shared `draft_round` records include each request's numeric engine ticket and HTTP `request_id` (the identity in `usage.speculation`), per-position history probabilities/counts, the per-token `score` the policy keys on, the drafter's raw per-token `head` and its engine-calibrated `calibrated` probability (one online per-position calibration trained on verifier-reached positions, for dSpark heads, DFlash2 candidate probabilities and Inkling's candidate probability), exploration and verifier outcomes. Scores are read back under `history` or whenever this trace is open, so fixed `DRAFT_LENGTH` traces carry them too. V4.1, MiMo and GLM Flash rounds also carry `lane`, the host-clock `round_us`/`draft_us`/`verify_us` their console round measures, and each request's committed `context`; the shared scheduler's `cycle` record and GLM 5.3's `cycle` lines carry the same times. |
| `GLM5_FLASH_DRAFT_LINEAR` | auto by drafter | `w8a16`, `wide`, `w8a8` | GLM Flash drafter GEMM; Rust resolves `w8a8` with an external FP8 drafter, `w8a16` otherwise. |

`history` uses one keep rule for every family and score source (#2460): keep
the leading drafts while the cumulative product of their calibrated
per-position acceptance probabilities is strictly greater than 0.3, the
estimated chance the whole prefix survives verification. The probabilities:

- Per-token score: a trained confidence head (dSpark), a raw candidate-token
  probability (DFlash2), or Inkling's recurrent-head candidate probability (its
  argmax log-softmax). Every score goes through one online, per-position Platt
  fit; only positions reached by the verifier train it. A cold fit is the
  identity.
- No per-token score (MTP): that track's per-position history estimate. The
  estimate uses the request's accepted/reached counts over its last 8 verify
  rounds, shrunk toward the server-wide rate over the last 256 rounds that
  reached the position. The prior starts at 8 and fades linearly to zero over
  the request's first 3 completed verify rounds. An unreached position stops
  the plan after the fade; the cold server rate is 1 for neural drafts and
  0.25 for copies.
- History copy drafting is enabled uniformly for every speculating family under
  `history` and `clamped` (no per-family switch): when a greedy request's kept
  neural draft (at least 3 tokens, and at least 7 anchored tokens together with
  the matched 4–8-token history suffix) matches the continuation of the latest
  earlier occurrence in the request's own history, the policy extends it by up
  to 32 copied tokens within the verify-row budget. Each copy position keeps its
  per-position rule: it is kept while its own history estimate exceeds 0.3, plus
  per-request exploration on the copy track.

Scored drafters can propose their full native block (7 drafts for V4.1).
The plan includes the first position past the kept prefix as an explore if
that position exists; there is no separate head skip. If the round's verify-row
budget cannot fit the plan, the next position of each request's prefix competes
for rows by the same score or history estimate, highest first.

With a drafter and an enabled draft policy, responses include request-local
`usage.speculation` counters (`request_id`, `proposed`, `accepted`, `cycles`),
including zero counters when the request proposed nothing. The field is absent
when the server has no drafter or its effective draft policy is `off`.

## Prefill

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `PREFILL_PACKING` | engine default | `unrestricted`, `exact` | Pack short prompts directly; `exact` preserves expert arithmetic routes. GLM Flash uses this option alone (default `unrestricted`), currently on one RTX only; TP2 packing is tracked in #1865. Qwen4 MoE packs on one RTX and, with local experts, no Sparks and no MTP, across a 2-RTX whole-layer split: both attention owners lease their decode page tables and each pack crosses the cut through the admitted residual hop. NemoChonk packs across its multi-wave prefill pipeline on 1×RTX and 2×RTX TP2 (with or without Sparks and native MTP) using `unrestricted` by default; `exact` runs singletons (`C1 == C4`). With local RTX experts `exact` packs nothing (the RTX expert trait publishes no route-boundary metadata), so each request prefills alone. |
| `PREFILL_BATCH_TOKENS` | `2048` | 80–4096 | Prefill chunk size. GLM 5.3 / ML4 use `PREFILL_ROWS` for per-unit rows. |
| `PREFILL_ROWS` | planner | multiple of 64, ≤4096 | Per-unit rows override. |
| `PREFILL_WAVES` | planner | 0–4 | Units in flight. |
| `PREFILL_SPAN_ROWS` | planner | positive int | GLM/MiMo shared span. |
| `TARGET_HEAD` | `tensor` | `tensor`, `exact` | BF16 target head: tensor cores with FP32 accumulation, or the exact FP32 diagnostic, which on the shared variable-width head runs one GEMM per row to preserve singleton reductions and can be slow for batches. DeepSeek V4.1 retains its separate batched diagnostic. ERNIE requires `tensor`; its diagnostic GEMM is measurably row-count dependent and is refused to preserve strict speculative parity. Ergo always runs its native head program (no cuBLAS head) and refuses `exact`. |
| `FP8_PREFILL` | unset (= `auto`) | `auto`, `off`, comma-separated projection groups | Shared prefill activation policy over already-resident FP8 weights; never converts BF16/K6/K8. GLM Flash groups: `mla`, `ffn`, `kda-in`, `kda-o`, `experts`. Auto preserves W8A8 MLA+FFN and leaves KDA opt-in. Missing W8A8 geometry falls back to W8A16 with a plan hint. Quantization scratch aliases the admitted program workspace, charged once. Experts auto preserves native input-format defaults; explicit `experts` selects W8A8 for FP8 experts, global `off` selects W8A16. Experts groups not named keep their native default; `experts` must be named to force W8A8. MXFP4, NVFP4 and BF16 expert math is untouched. GLM 5.3 has selectable `mla`, `index`, `ffn`, and `experts` routes; ML4 has selectable `index` and `experts` routes. Both refuse unavailable explicit groups and preserve calibrated or fixed native precision. Other dense-family routes follow incrementally. |
| `EXPERT_INPUT` | family default | `fp8`, `bf16`, `bf16-decode` | MiMo Spark expert inputs. |
| `EXPERT_PARTIAL_BF16_MAX_ROWS` | engine | row count | BF16 expert partials up to this row count. |
| `GLM5_FLASH_EXL3_SCHEDULE` | `default` | `default`, `gb10` | GLM Flash Spark EXL3 decode schedule. |
| `GLM5_FLASH_EXL3_WORKER_PATH` | `async` | `async`, `blocking` | GLM Flash Spark EXL3 upload/wait path. |
| `GLM5_FLASH_EXL3_ROUTE_DUMP` | unset | absolute dir | Per-Spark EXL3 route dump. |
| `GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS` | `200000` | positive int | Dump call cap. |
| `GLM5_FLASH_REPLAY_RECORDS` | `auto` | `shared`, `own` | GLM Flash replay records (`auto` selects `shared` on one GPU with an automatic pool and admitted Spark experts, else `own`). |

### FITQ INT8 prefill

FITQ 2.0 INT8 programs use one activation scale per row and 128 columns. In `fitq_manifest.json`,
`meta.a8_block_size` must be 128 or omitted for these programs. With another size or `null` (whole rows),
`EXL3_PREFILL=auto` and `EXL3_DECODE=auto` use 16 bits. Explicit INT8 requests for the core or experts are refused.

`EXL3_PREFILL` sets whether an EXL3 checkpoint prefills with INT8 or 16-bit (A16) activations:

| Value | What runs |
| --- | --- |
| `auto` (default) | INT8 where its quality is checked and the installed package has the programs. Today that is FITQ on GLM Flash and Qwen4 MoE, FITQ 2.0 packages of Hy4-flash, GLM-5.4, NemoChonk (RTX dense core and routed experts on RTX and Sparks, with a warning for unverified expert programs), Muse-Glimmer FITQ2-K6 (which refuses to start when required Glimmer A8 programs are missing, with no 16-bit fallback; set `EXL3_PREFILL=exact` or `core:exact` to run 16-bit prefill), and DeepSeek V4.1's EXL3 checkpoints on launches without Sparks. Everything else prefills at 16 bits. |
| `int8` | INT8, or the launch is refused. `cuteafd plan`, and so `./run.sh --dry-run`, refuses it for every family and checkpoint without INT8 prefill, with or without Sparks, and for an RTX expert package without the programs. The server refuses the same before it loads any weight. The message names the model. It never falls back to 16 bits. |
| `exact` | 16 bits, with one exception: beside INT8 decode, routed experts can still run INT8 in short prefill steps ([how a step picks its program](#fitq-int8-decode)). |

Hy4-flash split-K decode programs cover at most 128 rows. Larger `DECODE_ROWS` values are refused for every
`EXL3_PREFILL` mode. At `DECODE_ROWS=128`, FITQ 2.0 experts still use INT8 under `auto` for prefill steps above
128 rows when the programs are installed.

To set the dense core and the routed experts apart, give `part:mode` items separated by commas, such as
`EXL3_PREFILL=core:int8,rtx:exact`. The parts are `core`, `rtx` and `sparks`, and the modes are `auto`, `int8` and
`exact`. A part not named is `auto`. `rtx` and `sparks` set the one mode of the routed experts, so giving them different
modes is refused. Unknown parts and modes are refused, and so is an `int8` part without INT8 programs, as with `int8`.
For GLM 5.3 Flash and Qwen4 MoE MUL1 multi-core checkpoints, `core:int8` requires `CORE_VIEW=k6-compact` or
`k8-compact`. The `original` and `fp8-compact` views refuse a named `core:int8`, including `core:int8,rtx:int8`.
Plain `int8` can run just the routed experts on those views. `auto` keeps MUL1 dense prefill at 16 bits.
With `--restart`, the plan checks the selected view and its MUL1 INT8 programs before stopping the running deployment.

On GLM 5.3 Flash K4 or Qwen4 MoE K2/K4 MUL1, `EXL3_PREFILL=rtx:int8` selects experimental INT8 routed programs
above 128 rows on one or two RTX cards. Qwen4 MoE K4 also applies this setting to experts on 1, 2 or 4 Sparks.
Every active rank needs the matching INT8 programs. GLM 5.3 Flash has them on RTX only.
These programs keep FP16 FC2 rows for a separate top-k sum. `auto` keeps A16 pending fidelity and performance qualification.

On the RTX (SM120), a GLM 5.3 Flash or Qwen4 MoE dense core that is all MUL1 over 128-wide rotations prefills on the
shared V4.1 MUL1 programs when its dense trellis package lists them (`v41_programs`; #912, #1025). At 16 bits a prefill
unit of at least 1536 rows runs the matrices with at least as many outputs as inputs on them (split-K packed GEMM,
unpacked weights in 4096-row units); shorter units and the other matrices keep the exact chain, which stays faster
there (measured on every Qwen4 MoE and GLM 5.3 Flash layer: never slower than the chain, 3% faster at 1536-2048 rows,
5% at 3072, 11% at 4096). With `core:int8` every matrix takes the INT8 route at every width. One 64 KiB-aligned
scratch and one counter buffer per GPU serve every routed matrix of the prefill slot, sized for its rows and the GPU's
SM count, plus the raw F32 rows of the split matrices at TP2; at 16 bits they come on top of the exact chain's prefill
scratch, under INT8 they replace it. Decode and the LM head keep their own programs. A package without the programs
keeps the exact chain at 16 bits, and `core:int8` is refused for it.

A Spark worker that prefills in INT8 does not merge prefill waves: the merged-wave program is a 16-bit one, so each
unit runs its own INT8 program. When the Sparks run a separate build, `auto` decides from the coordinator's package
alone and never falls back to 16 bits for an older Spark build: such a Spark refuses to start before it loads any
weight, names its missing `m<capacity>-a8` programs, and asks to rebuild the Spark half at the coordinator's revision
or to set `EXL3_PREFILL=exact`.

Benchmark cards report what ran as `exl3-prefill`: `int8`, `exact`, or each part by name when they differ, such as
`core:int8,rtx:exact` for a compact FITQ core beside an expert package without INT8 programs. A card shows it as a
changed option only when it is not what `auto` would have run.

DeepSeek V4.1's EXL3 checkpoints (MUL1, K2.5 and K3 experts) take the setting too, for their routed experts only
(#898). `auto` runs them in INT8 without Sparks and at 16 bits with Sparks. `int8` runs them on the RTX cards
and on 2, 3 or 6 Sparks. With 4, 5, 7 or 8 Sparks it is refused: their compact expert slices have no INT8 kernel. It also
needs `DECODE_ROWS` of at most 128: with wider decode lanes, decode itself would run the INT8 programs. The dense core
and the dSpark drafter always run at 16 bits, and the startup log says so.

For V4.1, the following ratios give INT8 time divided by 16-bit time for the routed experts
(2026-12-17, #898 on RTX and #935 on GB10). Lower is faster. Each cell shows uniform routes first,
then skewed routes. The mix uses 8 layers at K2.5 and 32 at K3 except on 2 RTX.

| Experts on | 2048 rows | 2752 rows | 4096 rows |
| --- | --- | --- | --- |
| 1 RTX | 0.85 / 0.88 | — | 0.80 / 0.82 |
| 2 RTX (all 40 layers at K2.5) | 0.87 / 0.87 | — | 0.81 / 0.83 |
| 2 Sparks | 0.97 / 0.99 | 0.99 / 0.96 | 0.90 / 0.92 |
| 3 Sparks | 0.99 / 0.97 | 0.96 / 0.94 | 0.93 / 0.91 |
| 6 Sparks | 0.98 / 0.98 | 1.01 / 0.97 | 0.92 / 0.96 |

The Spark rows use the #935 hybrid kernel on one GB10 at each layout's expert width, with each
capacity timed against adjacent 16-bit runs. V4.1 defaults to at most 2752 rows per launch with Sparks.
At that capacity the six-Spark slice was about 1% slower with uniform routes. The default stays at
16 bits pending whole-prompt timing and generated-row fidelity checks.

With INT8 prefill, FITQ and FITQp checkpoints use INT8 activations in two places. Both depend on how many rows a prefill step has, so INT8 prefill is not bit-stable across
step sizes:

- The routed experts run INT8 in steps of more than 128 rows and exact A16 arithmetic in shorter ones. Beside INT8
  decode, prefill steps of up to 64 rows run the INT8 decode programs and all wider ones the INT8 prefill programs
  ([how a step picks its program](#fitq-int8-decode)). FITQ 2.0 routed-expert INT8 prefill programs (#1062) also select
  between FP16 and scaled-INT10 (`s10`) gate-projection arithmetic by program and exported capacity, so the last
  BF16 bit can differ across step capacities (each capacity matches its own CPU reference).
- The dense core of the `k8-compact` and `k6-compact` views runs INT8 in every prefill step. A step too small to
  fill the GPU adds up the same products in another order, which changes the last bits.

Decode and verify run the same programs, at 16 bits or in INT8 ([`EXL3_DECODE`](#fitq-int8-decode)), so drafts on or off
never change a reply. How a prompt is cut into steps can:

- **Short prompts that arrive together** are packed into one larger step. The reply to a short prompt can therefore
  differ slightly depending on what else arrives at the same moment.
- **After a prefix-cache hit** only the rest of the prompt prefills, often in a short step. The restored state is
  byte-identical, but the logits after it can differ from those of a fresh prefill of the whole prompt.
- **Prompt length and `PREFILL_ROWS`** decide where a long prompt is cut and how small its last step is. Compare
  fidelity cards only at the same `PREFILL_ROWS`.

The effect is small. With FITQp K4 at `k6-compact` on 1 RTX, going from 4096 to 2752 `PREFILL_ROWS` moved the output
by a mean KL of 0.0054 on one fidelity text (512 scored rows), against 0.0088 between INT8 and exact prefill. GLM
Flash runs the same INT8 core programs at `k8-compact` and `k6-compact`; for it this is read from the code, not
measured.

With INT8 prefill the wider programs differ among themselves as well: a prompt can get other bits in a step of up to 256
rows than in one of 1,024. `EXL3_PREFILL=exact` removes both dependences, at lower prefill speed. Beside INT8 decode,
short prefill steps then leave the INT8 decode programs; the exception is under
[how a step picks its program](#fitq-int8-decode). `PREFILL_PACKING=exact` avoids the first case, because it keeps a
short prompt out of a larger step: with FITQp K4 on 1 RTX, four prompts sent together then all got the same 64 tokens as
alone, against none of four with the default. MCG, MUL1 and FP8 checkpoints don't have these two dependences. On Qwen4
MoE the recurrent layers have a switch of their own at 64 rows, with every checkpoint and setting, so a reply after a
cache hit can still differ there ([Qwen4 MoE](models/qwen4_moe.md)).

### V4.1 encoder prefill

In windowed prefill at layers 0–19, V4.1 fuses the mHC attention output with
the next collapse by default. It writes the rounded BF16 residual directly
into the FFN window, saving one 40,960-byte copy per row per layer. Short
windows still use the existing AOT normalization when available. Decode,
verify and graph replay keep their existing paths.

### V4.1 MUL1 decode exports

The build-only CMake option `CUTEAFD_V41_MUL1_A8_DECODE=ON` adds INT8 routed decode programs
for 1, 16 and 64 rows to ordinary V4.1 RTX and Spark packages. It defaults to off and requires
a SparkInfer revision with MUL1 INT8 slots. For WIP, set `CUTEAFD_WIP_V41_MUL1_A8_DECODE=ON`
on `./wip.sh --role both` to build both packages with EXL3 enabled. This switch is independent
of `CUTEAFD_WIP_FITQ_A8_DECODE`. Compact Spark layouts and dSpark keep their existing
programs. With these exports installed, set `EXL3_DECODE=rtx:int8` to run routed decode and
verify on RTX and Sparks for up to 64 rows. Compact Spark slices are unsupported. The dense
core and drafter stay at 16 bits. Both `auto` and `exact` keep 16-bit routed decode.

### FITQ INT8 decode

`EXL3_DECODE` sets whether decode and verify steps of a FITQ 2.0 checkpoint run INT8 or 16-bit activations. It is
independent of `EXL3_PREFILL` and takes the same form:

| Value | What runs |
| --- | --- |
| `auto` (default) | GLM-5.4 uses INT8 for the dense core and the experts and has no fallback: a build that lacks any required program is refused, even if it has none of them. The joined programs of `gate_proj` and `up_proj` are required too. Qwen4 MoE uses INT8 for the dense core and for the routed experts, on the cards and on Sparks, when the launch supports it and the scratch fits. If only the core or only the experts can't run INT8, only that part goes back to 16 bits. Muse-Glimmer FITQ 2.0, NemoChonk and Hy4-flash use INT8 for the dense core. Hy4-flash and NemoChonk experts use it too on RTX and Sparks where the launch supports it. GLM 5.3 Flash FITQ 2.0 uses INT8 for the dense core and the experts, and decides on each separately. For the INT8 paths of these other families, a build with none of the required programs runs at 16 bits and logs the reason. If only some programs are present, startup fails and names the missing ones. Required programs include Qwen4 stacks and active expert capacities, and Muse-Glimmer `*_a8_decode_live` twins when bucketed graphs are active. Hy4-flash and NemoChonk charge INT8 scratch without a memory fallback. Ling-3.3-flash uses INT8 for the dense core and for the experts, on RTX and Sparks; a part whose programs the build lacks runs at 16 bits. Other families use 16 bits. |
| `int8` | INT8 in the dense core (and in the routed experts on MoE models), or the launch is refused. It never falls back to 16 bits. |
| `exact` | 16 bits. The launch is the same with or without INT8 decode programs in the package. GLM-5.4 refuses it, because its experts run in INT8 only; `core:exact,rtx:int8` decodes its dense core in 16 bits. |

The plan resolves `auto` once: `resolved_settings.exl3_decode` holds the result and, for 16 bits, the reason. The
launcher prints both and passes the result to the server. A server started without the launcher resolves `auto` with the
same check and logs the result as `EXL3 decode`, but it does not fall back for memory: if INT8 doesn't fit, it stops and
names `EXL3_DECODE=exact`. A package that can't be read is an error, not a reason for 16 bits.

`part:mode` items set the parts apart, such as `core:int8,rtx:exact` or `rtx:int8`; a part not named is `exact`. On
Qwen4 MoE, NemoChonk and GLM 5.3 Flash, `core:int8` selects only the dense core and `rtx:int8` selects only
the routed experts, as on Hy4-flash. On dense-only Muse-Glimmer,
`int8` or `core:int8` selects dense-core INT8 decode and `rtx:int8` / `sparks:int8` are refused.

- **Where it exists:**
  - **Qwen4 MoE:** FITQ 2.0 checkpoints on 1 or 2 RTX cards, with or without 1 to 8 Sparks (dense core and routed
    experts, `DECODE_ROWS=64`). The experts of one launch all decode alike, on the cards and on
    the Sparks (`#1377`). They decode every code in INT8. The plan refuses a
    build that lacks some of the Sparks' programs and names them. A server build without the Sparks'
    programs goes by its own expert programs; each Spark then checks its own at the start and refuses if one is missing. `EXL3_DECODE=core:int8,rtx:exact`
    runs such a build. Measured once on 1 RTX PRO 6000 and 2 Sparks (3 bpw, every expert on the Sparks, DFlash2), INT8 in
    core and experts against 16 bits: the text is the same with and without drafts in both. On 3,072 decode positions of
    the quick fidelity tier KL changes by +0.0001 (95% -0.0017 to +0.0021) and the first choice by +0.23 points (95%
    -0.13 to +0.98). A decode step takes 12.7% less time at 2 to 16 rows and 15.4% less at 17 to 64 (one start each; the
    host was busier during the 16-bit one). That run used programs for two fixed codes. The current expert programs on
    Sparks, other Spark counts, and experts split between card and Sparks are unmeasured.
  - **Muse-Glimmer:** dense-only FITQ2-K6 checkpoints (`#1085`, `#1148`). `EXL3_DECODE=auto` defaults to dense-core
    INT8 decode when INT8 decode programs are installed (striped in exact 64-row chunks up to `DECODE_ROWS=128`,
    running on zero-waste bucketed `DECODE_GRAPH_BUCKETS=auto|on` decode graphs via `#1147` `*_a8_decode_live` twins
    exported by default in SM120 coordinator builds, `#1221`). When **none** of the required INT8 decode programs are
    installed (e.g., older pre-`#1221` builds or non-INT8 placement inputs), `auto` cleanly falls back to 16-bit
    (`exact`) with an explicit log line explaining why; when only **some** required INT8 decode programs (or live-row
    twins under bucketed graphs) are present, `auto` refuses fail-closed naming the missing program(s) rather than
    silently falling back to 16 bits (and packages carrying exact INT8 decode without `*_a8_decode_live` twins fail
    closed on `DECODE_GRAPH_BUCKETS=on` and drop `DECODE_GRAPH_BUCKETS=auto` to fixed-width). `EXL3_DECODE=exact`
    forces 16-bit decode cleanly; explicit `int8` / `core:int8` requires all INT8 decode programs and refuses if any or
    all are missing.
  - **NemoChonk** uses INT8 by default on native FITQ 2.0 checkpoints. `auto` checks the dense core and routed
    experts independently. If the checkpoint or build lacks INT8 support for one part, that part uses 16 bits and
    the plan reports why. An incomplete set of programs for a part fails startup. Use `exact` for 16 bits throughout.
    - **Dense core (`EXL3_DECODE=core:int8`, `#1148`):** runs stacked 4-matrix GDP `(wq, wk, wv, wo_gate)` INT8 decode
      plus single-matrix INT8 decode (with DSA `wq -> wk -> wv` shared input-rotation reuse) on 1 or 2 RTX cards, with
      or without Sparks, any routed codes, and `DECODE_ROWS` up to 128 (striped in exact
      64-row chunks above 64). Regular SM120 coordinator builds export the exact-row dense INT8 decode and 4-matrix GDP
      stack programs by default.
    - **Routed experts (`EXL3_DECODE=rtx:int8`, `#1115`, `#1477`):** the experts run the FITQ 2.0 slot INT8 decode
      programs on the RTX cards (1 or 2, with or without Sparks) and on Sparks, for the trunk and for a FITQ 2.0 MTP
      drafter, with `DECODE_ROWS` up to 128 and every code (slot classes M and X). SM120 and SM121 builds export them
      by default (`nemochonk_nano` and `nemochonk_flash` in `CUTEAFD_FITQ_A8_DECODE`). The experts of one launch all
      decode alike. Spark workers need 128-wide activation blocks and BF16 outputs. Nothing has run these programs
      on NemoChonk's experts on hardware yet: a launch that uses them warns (`fitq2_slot_int8_decode_rtx` for experts
      on the cards, `fitq2_slot_int8_decode_sparks` for experts on Sparks) until one run of each has passed.
  - **GLM 5.3 Flash** serves FITQ 2.0 targets, mounted or pushed, on two RTX cards, with or without Sparks, or on one card with Sparks, by default with its DFlash2 drafter. Regular SM120
    coordinator builds export its exact-row stacked dense INT8 decode (`core:int8`, `#1148`) and routed INT8 decode
    (`rtx:int8`, `#1115`, `#1193`) programs by default (`glmf` in `CUTEAFD_FITQ_A8_DECODE`) for 1 or 2 RTX cards.
    Up to 128 rows run in stripes of at most 64.
    Routed INT8 (`rtx:int8`) and combined INT8 (`int8`) run on the cards and on
    Sparks, with `DECODE_ROWS` up to 128, and decode every code in INT8, `fq5` and `fq5p5` included. `auto` decodes the
    dense core and the experts in INT8, and decides on each separately. The LM head stays at 16 bits. A part runs at 16
    bits if the build has none of its programs, and the plan and the server log give the reason. The same holds for
    experts with a code that the installed programs (`m1`, `m16` and `m64-a8-decode`) lack, for a core whose joined
    matrices have different `sign_in` records, and for the core with `DECODE_GRAPH_BUCKETS=on`, because it has live-row
    programs at 16 bits only; INT8 experts run with bucketed graphs. A build with only some of a part's programs is
    refused, with the names of the missing ones. With `RTX_EXPERT_LAYERS=0`, `auto` still goes by the cards' programs;
    if only the Sparks have INT8 ones, name `int8` or `rtx:int8` to use them. At 64 rows the INT8 core takes 6 MB more
    scratch per card than at 16 bits, or 9 to 11 MB with whole MLA layers on one card.
    Measured on two RTX PRO 6000 (`GLM-5.3-Flash-FITQ2-4bpw-cal-v5`, historical — checkpoint retired from local storage #1621, no drafter, build `82520dbdb3`), INT8 in core and
    experts against 16 bits on 7,500 generated positions of Standard-v2 (2026-12-27): KL 0.0244 against 0.0245, and
    first choice 95.47% against 95.51%. That is -0.04 points, with a 95% interval of -0.41 to +0.36. A decode step took
    10.7% less time at one row and 13.5% less at 9 to 16. On an earlier build (2026-12-25), INT8 in the experts alone
    lost 0.47 points on 7,500 positions: 95.15% against 95.61%, with a KL of 0.0253 against 0.0246. With the bundled
    drafter, the text is the same with drafts on and off in both modes (10 of 10).
  - **Hy4-flash:** FITQ 2.0 checkpoints on 1 or 2 RTX cards, with or without Sparks. `auto` decides on the dense core and
    on the experts separately. A part runs in 16 bits where the launch or the whole build has no INT8 decode for it, and
    the plan and the server log name the part and the reason. A build with only some of a part's programs is refused.
    - Dense core: with or without Sparks, `DECODE_ROWS` up to 128 (launches of at most 64 rows).
    - A bundled DFly2.1 drafter's packed fq6 projections follow the dense core's decode precision.
      INT8 uses up to seven 64-row launches per matrix and one native 576-output launch for each `kv_a`.
      The installed programs must cover the selected precision. BF16 drafter weights remain BF16.
    - Experts: every code, `fq5` and `fq5p5` included, on the RTX cards (`#1193`) and on 1 to 8 Sparks (`#1246`, `#1505`), up to
      `DECODE_ROWS=128`. The experts of one launch all decode alike. Builds from before `#1246` lack the Sparks' programs:
      with `RTX_EXPERT_LAYERS=auto` the plan then keeps every expert layer on the RTX cards if they fit and notes why. A
      launch that needs layers on the Sparks is refused with the missing program's name. A server build without the Sparks'
      programs can't check them; each Spark then checks its own at the start and refuses. Rebuild the Sparks' programs, or
      set `EXL3_DECODE=core:int8,rtx:exact`. Measured on 1 RTX and 2 Sparks: [quality and speed](models/hy4_flash.md#int8-experts-on-sparks).
    - Decode graphs run exact rows; with `DECODE_GRAPH_BUCKETS=on`, `auto` keeps 16 bits and INT8 by name is refused.
  - **GLM-5.4:** FITQ 2.0 packages with 1 to 8 Sparks, `DECODE_ROWS` up to 128, in every expert code. The routed
    experts, on the cards and on the Sparks, run INT8 only; `core:exact,rtx:int8` runs the core in 16 bits.
  - Asked for by name, routed INT8 is refused with Spark experts outside GLM-5.4, NemoChonk, Hy4-flash and Qwen4 MoE, on other
    families and codebooks and with unsupported `DECODE_ROWS`, with a message that names the reason; nothing falls back to 16 bits.
    A build whose installed INT8 programs lack one of the experts' codes refuses them by name: slot class M ends at
    `fq3p5`, class X has every code.
- **The expert programs** read each layer's codes at launch, up to four codes in a layer. Prefill follows `EXL3_PREFILL` as for other FITQ 2.0
  checkpoints. Qwen4 MoE, NemoChonk, Hy4-flash, GLM 5.3 Flash, GLM-5.4 and Ling-3.3 have these programs.
  Other families refuse such a checkpoint by name. On Qwen4 MoE, Hy4-flash, GLM 5.3 Flash and Ling-3.3 they have the same choices for
  `EXL3_DECODE`; GLM-5.4's experts run in INT8 only. On
  NemoChonk the routed experts have them on the cards and on Sparks too, awaiting a first hardware run. A bundled MTP drafter picks its
  programs by its own experts' codes; it stays at 16 bits on Qwen4 MoE and decodes as the trunk does on NemoChonk.
- **Programs:** the package must carry them, and regular and WIP SM120 coordinator builds export them by default for
  every supported FITQ 2.0 family (`#1221`), as SM121 Spark builds do for the experts. `CUTEAFD_FITQ_A8_DECODE`, or `CUTEAFD_WIP_FITQ_A8_DECODE` for a WIP slot,
  names the families that get them (default `qwen4moe;glmf;nemochonk;nemochonk_nano;nemochonk_flash;glimmer;hy4f;glm54;ling33;v41_fitq`), and an
  empty value leaves them out (`nemochonk` exports NemoChonk's dense-core INT8 decode + 4-matrix GDP stacks alone;
  `nemochonk_nano` / `nemochonk_flash` export both NemoChonk's dense-core INT8 decode and the variant's routed
  INT8 decode). They are one dense core program per projection shape and one input step per input width
  (`trellis_..._a8_decode`), the programs that run several matrices of one input in one launch, and the routed exports
  `m1-a8-decode`, `m16-a8-decode` and `m64-a8-decode`.
  With a package that lacks all of them `auto` decodes at 16 bits and `int8` is refused; one that has only some is refused.
  FITQ 2.0 uses FP32 row scales and requires programs tagged with `fitq_abi=1`.
- **How a step picks its program:** the dense core goes by phase, so every decode and verify step runs the INT8 core and
  prefill keeps its own. The routed experts go by row count, as at 16 bits: steps of up to 64 rows run the INT8 decode
  exports, so the short last step of a prompt does too, and wider prefill steps run the smallest prefill export that
  holds them (`m256` and up, also with `PREFILL_ROWS=128`). A decode or verify step of 65 to 128 rows runs the decode
  exports twice, first on 64 rows and then on the rest; each row gets the bits it gets in a narrower step. With 16-bit
  prefill (`EXL3_PREFILL=exact`, or `auto` where it resolves to 16 bits) a short prefill step
  runs the 16-bit `m256` instead. With `PREFILL_ROWS=64` the Sparks load no export for that, and the cards only if
  `DECODE_ROWS` is above 64; without it, every prefill step runs the INT8 decode ones.
- **Stays at 16 bits:** the LM head and an external drafter.
- **One launch for matrices with the same input:** on Qwen4 MoE, the shared expert's gate and up run together, and so
  do the attention's `q`, `k`, `v` and `index_qk`. On NemoChonk (`#1148`), every GDP layer's four ingress matrices
  (`wq`, `wk`, `wv`, `wo_gate`) run together as one 4-matrix stacked INT8 launch (zero-copy directly into contiguous
  `[mixed_qkv | gate]` at 1 row, or into `scratch` + 2 strided D2Ds above 1 row), while DSA's `(wq, wk, wv)` reuse
  `wq`'s rotated+quantized INT8 scratch across `wk` and `wv`. GLM 5.3 Flash stacks the KDA `q`/`k` pair
  and each dense or shared gate/up pair. KDA `v` runs separately. For up to 64 rows it reuses the pair's INT8
  input when the signs and input program match. MLA `kv_a` can reuse `q_a`'s input under the same conditions.
  On Qwen4 MoE and GLM Flash, a group with mixed codes runs one matrix at a time. On Hy4-flash, gate and up of the dense
  layer and of each shared expert run together where they have one code and one `sign_in` record, and one after the other
  elsewhere; the shared expert reuses the INT8 input of the latent down projection, in any code, for up to 64 rows.
  NemoChonk runs the four GDP projections together when their codes match. For mixed codes it launches each projection separately. Matrices
  that run as one launch must name the same `sign_in` record in the checkpoint, as they do in every FITQ 2.0 checkpoint
  so far; if they don't, `auto` decodes at 16 bits and `int8` / `core:int8` is refused. On Qwen4 MoE, the start-up line
  `Qwen4 trellis input rotations` counts the groups that run as one launch (`int8_decode_stacks`).
- **Memory:** on Qwen4 MoE (when dense-core INT8 decode is active), the decode slot of each card gets one INT8 scratch
  buffer sized for 64 rows, and its row buffer grows to the widest of these launches. On Muse-Glimmer and NemoChonk, the
  64-row INT8 decode scratch shares `"route arena"` at offset 0 with `"partial"` (adding zero extra bytes to NemoChonk's
  trunk body scratch at `PREFILL_ROWS=4096`, and growing MTP's `"route arena"` to cover the shared input-step owner
  width, charged directly by the planner). GLM Flash uses separate decode and prefill slots. The decode slot
  shares INT8 scratch with the split-K partial and stores joined stack output in the BF16 rotation buffer.
  For routed experts, the INT8 decode programs
  (`m1/m16/m64-a8-decode`) reuse the 16-bit decode scratch; when `PREFILL_ROWS=128`, routed INT8 decode also loads the
  `m256` prefill program (which increases prefill scratch compared with `m128`, e.g., 23.4 -> 46.7 MiB on 1 RTX and
  12.9 -> 25.7 MiB/card on 2 RTX on the synthetic Nano package), and the planner charges it directly. So do the decode
  lanes of the Sparks with `DECODE_ROWS` above 64, although only prefill runs it.

A row's result does not depend on how many rows run beside it, so speculative decoding stays lossless. On Qwen4 MoE,
against 16-bit decode on 13,663 generated tokens per checkpoint, INT8 moved KL from 0.0316 to 0.0314 at 3 bpw, 0.0226
to 0.0230 at 3.5 and 0.0175 to 0.0182 at 4, and top-1 agreement by at most 0.13 points (#1057, Standard-v2, 1 RTX). At 3,
3.5 and 4 bpw, with 1 and with 16 requests, it took 12 to 14% less time per step on 1 RTX and 11 to 16% less on 2 RTX
(#1128, Qwen4 35B at 425 W, DFlash2). At 3.5 bpw with 1 request on 2 RTX the gain was larger, but the two 16-bit starts
were 14% apart. On Muse-Glimmer FITQ2-K6 (`#1085`, `#1148`, 1× RTX PRO 6000, Wave 124 `#1221` default SM120 build with live-row
bucketed graphs and DFlash-2), `int8` passed strict 53-window M5 F32 generated-row `verdict()` (`98.31%` Top-1,
`0.003371` KL across 22,882 generated positions, `spec_lossless_set` PASS, `other_bytes=0`) and locked 425 W matched
A/B (`+9.21%` C1 code, `+6.94%` prose, `+10.80%` json, `+8.50%` C8, `+4.75%` pure decode, `-6..-10 MiB` graph VRAM),
so `EXL3_DECODE=auto` now defaults to INT8 decode when INT8 programs are installed while `EXL3_DECODE=exact` (`98.265%`
Top-1, `0.003223` KL) remains the 16-bit oracle/fallback.

### FITQ dense core codes

A FITQ 2.0 package may store every dense core matrix in a code of its own. Every coordinator build has the dense
programs of `fq6` and `plain8`. Additional dense codes are a build option for Hy4-flash, GLM 5.3 Flash, GLM-5.4,
Ling-3.3, Qwen4 MoE, NemoChonk and Muse-Glimmer. `CUTEAFD_FITQ_DENSE_CODES`, or `CUTEAFD_WIP_FITQ_DENSE_CODES` for a WIP slot, lists the codes to add, such as
`"fq5;fq5p5"` or `"fq1p5"`. The default is empty. A release image that has one of these families has the programs of
all codes below for it, and its inventory check refuses an image without one of them. Builds with matching SparkInfer kernels export dense programs for
`fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5` and
`fq5p5`. `fq0p5` through `fq1p75` are CPU-tested and offline-AOT-verified in CuteAFD so far (not yet GPU-qualified in
the engine; SparkInfer verified their SM120/SM121 kernels independently). `fq0p5` through `fq3p5` remain unsupported by
the host BF16 head decoder.
Qwen4 MoE reads each target and bundled MTP projection's own FITQ code. The two MTP feedback matrices
can also stay in BF16 together. Bundled FITQ MTP is limited to planning and private qualification.
Public FITQ launches use `dflash2` or `off`.
NemoChonk reads the code of each core matrix independently, including the MTP drafter.
Each requested code must be supported by at least one selected family. On GLM 5.3 Flash
the codes cover the core, the vocabulary head and the bundled MTP drafter. Only developer builds can
activate that drafter.

- **What a code adds:** for each matrix shape one 16-bit program and one INT8 prefill program (plus a 16-bit live-row
  twin on Hy4-flash and GLM 5.3 Flash): 41 programs and 19 twins for Hy4-flash, 37 programs and 18 twins for GLM 5.3
  Flash, 25 programs (13 16-bit, 12 INT8 prefill) for GLM-5.4, and 29 programs (15 16-bit, 14 INT8 prefill) for
  Ling-3.3. Qwen4 MoE adds 15 programs (8 16-bit, 7 INT8 prefill), NemoChonk adds 80 (42 and 38), and
  Muse-Glimmer adds 20 (10 and 10) plus 10 live-row twins. Hy4-flash's `kv_b`, which is decoded once while loading, and the vocabulary head have neither a twin nor an
  INT8 program.
- **INT8 decode:** regular SM120 coordinator builds (`glmf`, `hy4f`, `glm54`, `ling33`,
  `qwen4moe`, `nemochonk` and `glimmer` in `CUTEAFD_FITQ_A8_DECODE`
  by default) also add the INT8 decode programs of each code: 34 more for Hy4-flash and GLM 5.3 Flash, 48 more for
  GLM-5.4 (24 exact plus 24 live-row twins, covering both single matrices and stacked `gate_proj`/`up_proj` launches),
  and 54 more for Ling-3.3 (27 exact plus 27 live-row twins). In separate family builds Qwen4 MoE adds 13,
  NemoChonk adds 61 and Muse-Glimmer adds 15, each with as many more live-row twins when enabled. Matrices that share a launch (KDA `q` and `k`, gate and
  up) must have one code for it; in different codes each runs alone, with the same bits.
- **What runs:** decode and verify steps run the same programs at every row count, at 16 bits unless
  [`EXL3_DECODE`](#fitq-int8-decode) asks for INT8, and prefill follows `EXL3_PREFILL`, as for `fq6`. The memory plan
  counts each matrix at the size of its own code.
- **Missing programs:** the launch is refused before any weight is loaded. The message names a matrix without a program
  (Hy4-flash: all of them) and the option with every code the package needs. A WIP build for a package with a
  core matrix in a code that `CUTEAFD_WIP_FITQ_DENSE_CODES` does not name is refused before it starts.
- **Speed:** `fq4p5`, `fq5` and `fq5p5` run general kernels, without the tuned RTX decode and wide prefill kernels of
  `fq4`, `fq6` and `plain8`. One 16-bit decode launch of a matrix with 16384 inputs and 3072 outputs takes 41 us for 1
  row, 42 us for 16 and 72 us for 64 in `fq5p5`, and 30, 30 and 41 us in `fq6` (one RTX PRO 6000, #1183). Extrapolated
  from this shape, two such matrices in `fq5p5` add about 20 us to a decode step with up to 16 rows and about 60 us with
  64. A matrix with 3072 inputs and 16384 outputs differs by less at 16 rows (42 and 35 us). `fq0p5` through `fq3p5`,
  `fq4p5`, `fq5`, prefill and INT8 decode were not timed.
- **Check a build before a package uses it:** the ignored test `fitq2_dense_programs_match_the_host_decoder` in
  `cuteafd-daemon-shared` compares every program of the codes in `CUTEAFD_DENSE_CODES` (`fq0p5` through `fq1p75`, `fq4`
  through `fq6` and `plain8`) with a decoder on the host, at the shapes the build has, INT8 decode included.
  `fitq2_stacked_int8_decode_has_the_bits_of_single_launches` checks the shared INT8 launches against single launches
  for every dense code in `CUTEAFD_DENSE_CODES` (`fq0p5` through `fq6` and `plain8`). Both need one RTX.

## Media

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `VISION` | `auto` | `auto`, `off`, `rtx[:gpu]`, `spark[:rank]` | Vision tower placement; `auto` enables the family's bundled tower (including NemoChonk's bundled Pixtral 30L tower, Spark-first with RTX fallback; see [its image tower](models/nemochonk.md#images)) unless it would drop the KV pool below `KV_MIN_TOKENS`; then the plan and the server's log say why, how many bytes are missing if that is known, and what frees them. On two RTX, `auto` and `rtx` take the card that keeps the most free memory once everything is planned; differences of up to 256 MiB between the cards do not count. V4.1 prefers the first card on a tie. `spark[:rank]` may use a media-only Spark when every expert layer is on RTX (include it in `SPARK_COUNT`); that rank starts only the tower, not expert transport. GLM Flash passes physical tower ranks independently of expert peers, including sparse ranks and replicas. |
| `AUDIO` | `auto` (V4.1: `off`) | `auto`, `off` (V4.1: `off` only) | Bundled audio tower. V4.1 has no audio encoder. |
| `VISION_REPLICAS` | `1` | 1–8 | Vision replicas. |
| `MEDIA_CACHE_BYTES` | engine | byte size | Host embedding-cache quota for an enabled media tower (`0` encodes without retaining embeddings across requests, bounding live in-flight and active request embeddings to 512 MiB). On the GLM engine this applies to ML4 vision only (default min(8 GiB, 5% of host RAM)); the same quota goes to plan and serve. |
| `VIDEO_BURST` | `off` | `off`, `on` | GLM-5.4 only. Passes `--video-burst` to `serve-glm54`. With local RTX vision and active decode, wait for successive video pairs within a shared 10 ms budget per scheduler iteration. Requires a build with `dev-glm54-video`. Without video support or local RTX vision, or with paired GPU turns or a sidecar scheduler, the server warns and skips the wait. |
| `MEDIA_FEATURES_DIR`, `AUDIO_FEATURES_DIR` | unset | absolute dir | Encoder feature caches. |
| `CHAT_TEMPLATE_FROM` | checkpoint | snapshot dir | GLM Flash template source when the checkpoint's template cannot mark images. |

`./run.sh --dry-run` and serving both verify the native AOT exports on the
planned media owners, without starting CUDA work. A slot or image that lacks
required exports is refused rather than silently changing placement. Rebuild
with `CUTEAFD_WIP_VISION_ATTENTION_AOT=ON` / `CUTEAFD_WIP_AUDIO_AOT=ON` (or the
corresponding `CUTEAFD_RELEASE_` flags), or turn the unavailable tower off.

The direct daemon's `--max-image-tokens` accepts an explicit 1-16384 per-image
LM span cap. Omission uses the processor's default span, limited by its
architectural ceiling: existing families default to 4096 (Qwen capped at 1024,
Mistral at its checkpoint span), MiniMax to 576, and Kimi to 16698. Spark encoder workers accept this full native ceiling; each
checkpoint tower contract still validates its own smaller shape limit. An explicit
cap can only lower a declared ceiling; it never changes vendor resize geometry
or silently truncates feature rows. Kimi's full default is intentionally above
the CLI's largest explicit value. These registration limits do not qualify an
otherwise inactive tower for serving. `detail=low` remains capped at 256.

Kimi K3.1 (`kimi_k31`) uses the shared Kimi engine. MC `original` (BF16),
MC `k6-compact` and standalone native Core-K6 are launchable with real Spark
experts after accepted full-model fidelity and partial paired scoring proof
(#1777/#2128: 77 exact windows, zero mismatches, explicitly accepted by TJ).
The [max example](../examples/configs/kimi-k31-exl3-k2-mc-max.config) selects
MC `CORE_VIEW=original`, 2 RTX + 6 Sparks and automatic pool/onboarding.
With measured idle Spark capacities (#2082), MC `k6-compact` plans on
1 RTX + 6 Sparks with an automatic 2,081,152-token pool and no RTX expert
onboarding; this is a CPU placement result, not a new serving benchmark.
K8 compact serves under the same structural and memory admission as original
and K6; fidelity measurements are reported separately, never a launch gate.
`fp8-compact` is opt-in and converts the original MC selection to E4M3 with FP32 block-128 scales. MLA KV-A pads 576 output rows to 640 for storage; attention consumes the same logical 576 channels. The published K3.1 MC leaves the layer-zero dense FFN, absorbed KV-B, indexer, router and recurrence weights native. Unsupported selected roles refuse by tensor name before loading. Requires matching coordinator FP8 exports; hardware performance and Standard fidelity are not yet measured.
All accepted views retain native BF16 indexer weights. K3 DFlash2 hidden-state
compatibility is independently unqualified. `SPECULATOR=dspark` selects the
checkpoint-native Inferact K3.1 block drafter (override with `SPECULATOR_MODEL_ID`
and `SPECULATOR_MODEL_REVISION`), with BF16 or opt-in FP8 projection weights (`SPECULATOR_FP8=on`) and independent
`DRAFT_KV_CACHE=fp8|bf16` window rings (default FP8). One coordinator runs TP1;
two coordinators split query/KV heads and FFN neurons across both devices,
with per-rank packed arenas, local rings and exact local prefix marks. FC and
norms are replicated; only the head GPU owns Markov/confidence and borrows the
target vocabulary head. The shared GQA TP2 reduction uses drafter-private
exchange flags, never target exchange slots. Unset/`auto` `SPECULATOR` selects DSpark
for K3.1 targets, whatever the core view, GPU count or KV format. K3 targets
default to the `lightseekorg/kimi-k3-dflash2` DFlash2 drafter and refuse
`dspark`. Planning checks the drafter's
`config.json` against the target's metadata: architecture, hidden and vocabulary
sizes, the target layers it reads, and mask token. Speculators-format drafters
must also name the same model (ignoring organization). Native-format drafters
must match its layer count and BOS, EOS and PAD IDs. A missing drafter or
mismatch refuses the launch; it never falls back to `off`. Revisions, digests,
core views and Spark counts aren't compared. This default doesn't mean every
setup works: view, KV, placement and memory checks still apply.
The independent defaults are
`SPECULATOR_FP8=auto` (FP8 projection weights) and `DRAFT_KV_CACHE=fp8`;
explicit `SPECULATOR=off`, weight precision or draft KV overrides win.
The max example uses this automatic selection, not an off pin.
Cold and full-prompt warm strict sets passed 10/10 on the qualified TP2 views;
TP1 K6 is separately gated. FP8 weights save 1.227 GB net per coordinator versus
BF16 after scratch, independently of draft KV. Closed-batch C16 has a substantial
uneven-completion drain penalty; sustained C8/C16 measurements in #2261 select
the throughput arm. Sampled acceptance is not directly comparable to Inferact's
reported 4.16 because its draft sampling/rejection method differs (#2312). `TP2_DFLASH` does not select this GQA split.
The optional causal `RadixArk/Kimi-K3.1-Dflash2-Preview` MLA drafter verifies
8 tokens (current token plus 7 drafts). Its checkpoint `block_size=5` describes
the trained block; causal path sampling extends it to width 8. Admission and
startup graph inventories use the full verification width. Noncausal DFlash2
block-8 drafters are unchanged.

MiniMax and Kimi default to their bundled still-image towers (`VISION=auto`), placed
Spark-first with RTX fallback by joint admission. The tower can reduce the KV
pool below its target, but not below `KV_MIN_TOKENS`. `VISION=off` keeps text-only
serving and rejects image chat. Dense Qwen has automatic media off. Kimi and MiniMax `plan --layout` reserve their bundled
still-image tower as an independent packed arena plus phase-peak scratch,
Spark-first with RTX fallback in the joint admission solve. Native still-image serving uses the admitted owner through the shared vision
runtime; the numerical drift diagnostics remain on #1984 and #1779. GLM 5.3 / ML4,
GLM Flash, MiMo, Qwen4 and Muse carry their own towers.

## Precision

Target weights keep checkpoint precision unless an explicit conversion option is
selected: unset = checkpoint/native format. This includes ordinary BF16
checkpoints and the MC `original` view. Native FP8 checkpoint weights remain
FP8. Drafters may retain their qualified FP8 defaults: target verification
controls output. Qwen has one shared target/MTP head: BF16, the draft reads it;
there is no extra draft-only FP8 copy. KV cache dtype is independent and unchanged.

Keys here that are optional and off by default are also listed under
[Optional performance levers](#optional-performance-levers).

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `EXL3_DECODE` | `auto` | `auto`, `int8`, `exact`, or `part:mode` items (`core:int8,rtx:exact`, `rtx:int8`) | Int8 decode of [V4.1 MUL1 experts](#v41-mul1-decode-exports) and FITQ 2.0 checkpoints ([what the values do](#fitq-int8-decode)). Regular and WIP SM120 coordinator builds export INT8 decode programs by default for the supported FITQ 2.0 families and V4.1 (`CUTEAFD_FITQ_A8_DECODE` default `qwen4moe;glmf;nemochonk;nemochonk_nano;nemochonk_flash;glimmer;hy4f;glm54;ling33;v41_fitq`, `#1221`). `v41_fitq` adds dense decode programs only for V4.1 FITQ builds. V4.1 FITQ 2.0 defaults to INT8 for dense projections except the head and for routed experts on RTX and Sparks. Missing required programs fail planning. Set `EXL3_DECODE=exact` for 16-bit decode. In a per-part decode request, omitted parts use `exact`. V4.1 FITQ 2.0 drafts with dSpark by default ([drafter](models/deepseek_v41.md#fitq-20-drafter)). At runtime, `auto` runs INT8 for GLM-5.4, whose experts run INT8 on the Sparks too and have no 16-bit programs, for Ling-3.3-flash's dense core and experts, each where the build has the programs, for Qwen4 MoE (experts on Sparks included, with a package that has the programs), for Muse-Glimmer FITQ2-K6 (when INT8 decode programs are installed, cleanly falling back to 16 bits with an explicit log line when none are installed and refusing partial/broken builds naming the missing program(s); striped in exact 64-row chunks up to 128 `DECODE_ROWS`, running on zero-waste bucketed `DECODE_GRAPH_BUCKETS=auto|on` decode graphs via `#1147` `*_a8_decode_live` twins exported by default, or failing closed on `DECODE_GRAPH_BUCKETS=on` / dropping `auto` to fixed-width on packages built without `*_live` twins; `EXL3_DECODE=exact` forces 16-bit decode; explicit `int8`/`core:int8` refuses if any or all INT8 programs are missing), for Hy4-flash's dense core and experts, those on Sparks included, each where the launch can and the build has the programs, and for NemoChonk FITQ 2.0 on the dense core and the experts, each where supported. GLM 5.3 Flash FITQ 2.0 defaults to INT8 for the dense core and the experts, each where the build has the programs. NemoChonk also accepts explicit stacked dense-core INT8 decode via `core:int8` (`#1148`, 1–2 RTX with or without Sparks, striped in exact 64-row chunks up to 128 `DECODE_ROWS`); its routed experts decode in INT8 on the RTX cards and on Sparks where the build has the programs (`rtx:int8` by name, `#1477`). GLM 5.3 Flash exports stacked `core:int8`, `rtx:int8` and combined `int8` by default in `glmf` builds, for experts on the cards and on Sparks. Hy4-flash FITQ 2.0 packages take `core:int8`, `rtx:int8` and `int8`, with or without Sparks. INT8 by name is refused where it can't run: on other families, routed INT8 with experts on Sparks (except DeepSeek V4.1 MUL1, GLM-5.4, GLM 5.3 Flash, Ling-3.3-flash, NemoChonk, Hy4-flash, Qwen4 MoE and V4.1 FITQ 2.0 planning) or with expert codes that the installed programs lack, above supported `DECODE_ROWS`, or without the programs. |
| `EXL3_PREFILL` | `auto` | `auto`, `int8`, `exact`, or `part:mode` items (`core:int8,rtx:exact`) | Int8 prefill of EXL3 checkpoints ([what the values do](#fitq-int8-prefill)). V4.1 FITQ 2.0 uses INT8 for dense projections except the head and for routed experts on RTX and Sparks under `auto` or `int8`. Missing required programs fail planning. Use `exact` for 16-bit prefill or `core:exact,rtx:int8` for routed INT8 alone. Omitted prefill parts use `auto`. V4.1 FITQ 2.0 drafts with dSpark by default ([drafter](models/deepseek_v41.md#fitq-20-drafter)). V4.1 (MUL1) checkpoints: the routed experts' prefill units above 128 rows, when the package has `m<capacity>-a8` programs; `auto` takes those on launches without Sparks and keeps A16 with them (#898). GLM Flash MC-FITQ checkpoints: dense core prefill (attention, dense and shared FFN; never the LM head) quantizes activations per (row, K128) to INT8 on INT8 IMMA tensor cores, with FITQ weights decoded with no weight error (#491). `exact` keeps A16 prefill. Routed experts on every lane also run their prefill capacities (above 128 rows) on the #490 FITQ WS A8 fused direct-reduce exports (`m<capacity>-a8`): the 2-RTX TP2 ranks (`rtx-tp2`), the 1-RTX whole layer and onboarded layers (`rtx-tp1`), and the Spark expert workers (`tp<world>-rank<r>`, SM121, BF16 replies; the coordinator's plan seals the mode it priced into the workers' selection, so both sides run the same one). These use INT8 activations, a fixed-point FC2 shift certified per layer at load from the resident FC2 scales, and one zeroed private accumulator per prefill capacity (RTX: 4 MiB at m256 to 64 MiB at m4096 per rank; Spark: 0.5 to 8 MiB). They replace the A16 FC2 and rotation scratch, so the TP2 expert workspace shrinks from 943 to 642 MiB per rank. Spark FITQ prefill units reply BF16 token sums: `SPARK_PREFILL_REPLY_FORMAT=fp8` or `nvfp4` is refused with either setting. Qwen4 MoE MC-FITQ checkpoints: prefill units above 128 rows on the 1-RTX whole layer (`rtx-tp1`), the 2-RTX TP2 ranks (`rtx-tp2`) and the Spark expert workers (`tp<world>-rank<r>` at 1, 2 or 4 Sparks, BF16 replies, with the #622 shared FC1 rotation and dynamic tile claims) run the routed `m<capacity>-a8` exports (`serve-qwen4 --exl3-prefill` reads the same setting); on compact trellis views (`CORE_VIEW=k8-compact` and `k6-compact`), FITQ dense core projections (GDN `qkv`/`z`/`out`, full-attention `q`/`k`/`v`/`index_qk`/`o`, and shared-expert `gate`/`up`/`down`; never the LM head) also switch to `FitqPrefillA8` (`prefill_128_a8` + `h128_quantize_a8_k128`), while `CORE_VIEW=original` (BF16 core) and `fp8-compact` (block-FP8 core) have no FITQ dense prefill and take only the routed part. Shared-rotation INT8 prefill requires the same gate and up input signs across experts in a layer. Use `EXL3_PREFILL=exact` for per-expert signs. Spark workers run the mode the coordinator planned: A8 only when its Spark census row (`spark_slot_census.json`, `a8_manifests`) or the Spark package beside its `PROGRAMS.json` lists the A8 programs, otherwise A16. Set `EXL3_PREFILL=exact` on the same build for the A16 control. Use `CORE_VIEW=original` to isolate routed prefill with a BF16 dense core. On the RTX, the INT8 prefill programs read one SUH for every expert (#750). A checkpoint whose experts' gate and up SUH differ is refused at load, as on the Sparks. Decode and verify run exact A16 unless `EXL3_DECODE` asks for INT8. MCG experts, MUL1 experts outside V4.1, GLM Flash K4 RTX, Qwen4 MoE K2/K4 RTX and Qwen4 MoE K4 on 1, 2 or 4 Sparks, and other cores have no INT8 programs: they stay A16, and `int8` is refused. Charges one prefill-only dense A8 scratch per rank (76 MiB at 1 RTX, 43 MiB per rank at TP2). On the RTX, a routed FITQ package with no A8 prefill programs uses A16 under `auto`. If only some required A8 programs are present, startup names the missing file. Qwen4 MoE FITQ 2.0 checks RTX and eligible Spark programs separately across all active ranks and prefill capacities, running INT8 on Sparks under `auto` whenever SM121 A8 programs are present (falling back to 16 bits under `auto` only when an installed Spark layout has no A8 programs). Use `EXL3_PREFILL=exact` to run in 16 bits. A Spark worker never decides from its own package, and it has no setting of its own (`CUTEAFD_EXL3_PREFILL` and `--exl3-prefill` exist on the coordinator only, #830): when the plan chose INT8 and the worker's package lacks the A8 programs, the worker refuses to start and names `EXL3_PREFILL=exact`; it does not fall back to A16. Measured vs `exact` on 1 RTX + 2 Sparks at K8 (#587, Standard-v2 generated rows, paired by the engine): with every routed expert on the Sparks, prefill-path top-1 loss 0.0036 and KL +0.0002 (KL upper95 0.0021), decode-path 0.0005 and -0.0010; with default onboarding, 0.0042 and +0.0009 (upper95 0.0027). 8K prefill is 1.04x the exact rate with all experts on the Sparks and 1.10x with default onboarding; on 2 RTX it is about 1.26x (#491). NemoChonk FITQ 2.0 checkpoints (`#1477`): `auto` prefills the routed experts in INT8 on the RTX cards and on Sparks when the build has their `m<capacity>-a8` programs and the package has 128-wide activation blocks, and at 16 bits otherwise; a build with only some of the programs is refused. An INT8 launch does not load the 16-bit prefill programs. `rtx:int8` (or `int8`) asks for it by name, the RTX dense core defaults to INT8 with omitted or 128-wide activation blocks (use `core:exact` for 16 bits or `core:int8,rtx:exact` for dense INT8 alone), and the MTP drafter runs decode programs only. The INT8 programs take less workspace. For Flash with INT8 decode at the default `PREFILL_ROWS=2752`, the planner counts 193 instead of 595 MB on each of 2 RTX cards (302 instead of 989 MB on one card), and 168 instead of 540 MB on each of 2 Sparks (79 instead of 237 MB on each of 8); what it frees goes to the KV cache. Nothing has run them on NemoChonk's experts on hardware yet: a launch that uses them warns (`fitq2_slot_int8_prefill_rtx` for experts on the cards, `fitq2_slot_int8_prefill_sparks` for experts on Sparks) until one run of each has passed. NemoChonk's MCG and MUL1 checkpoints prefill at 16 bits and refuse `int8`. Muse-Glimmer FITQ2-K6 checkpoints select dense FITQ A8 prefill (`trellis_glimmer_*_fitq_q4k6_a8`) under `auto`, `int8`, and `core:int8` across the full prefill unit while `EXL3_DECODE=auto` defaults to dense-core INT8 decode when INT8 programs are installed (`EXL3_DECODE=exact` forces 16-bit decode), refusing packages lacking Glimmer A8 prefill programs with no 16-bit fallback; pass `exact` or `core:exact` to run exact A16 prefill, while BF16 checkpoints stay exact under `auto`/`exact` and refuse `int8` / `core:int8`. Hy4-flash FITQ 2.0 packages prefill the dense core and the experts on the RTX and Sparks in INT8 under `auto` (falling back to 16 bits only when an installed Spark layout has no A8 programs); its other checkpoints prefill at 16 bits and refuse `int8`. |
| `FITQ2_NATIVE_NON128` | `off` | `off`, `on` | Opt-in `#1405` native packed GPU execution for Ling-3.3 (`ling33`) and GLM-5.4 (`glm54`) FITQ 2.0 `kv_a_proj_with_mqa` (`plain8`, `rot_in=128`, `rot_out=64`) and 2D vision GEMMs (`fq6`, `rot_in in {16, 128}`, `rot_out=1`), eliminating load-time `Bf16Rows` decompression and persistent BF16 weight caches (saving ~551 MiB on Ling-3.3 and >1,000 MiB on GLM-5.4). Forwarded by `run-family.sh` as `--fitq2-native-non128` to `cuteafd plan`, coordinator serve, and Spark `expertd-native`. Requires builds with `CUTEAFD_WIP_FITQ2_NON128_AOT=ON` (`-DCUTEAFD_ENABLE_FITQ2_NON128_AOT=ON`) and `CUTEAFD_WIP_FITQ2_VISION_AOT=ON` (`-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=ON`); fails closed when programs are absent; live SM120/SM121 GPU verification outstanding. |
| `ERGO_EXPERT_ACTIVATIONS` | `a8` | `a8`, `a4` | Ergo native MXFP4 experts (RTX-onboarded and Spark TP4/TP6 ranks): `a8` keeps the expert input and the ReLU² intermediate as MXFP8 (the input exactly as the MXFP8 wire carries it, BF16 onboarded input quantized with the wire's rule) on E4M3 × E2M1 MMAs over the same MXFP4 weights; `a4` (opt-in) re-quantizes both to MXFP4 (W4A4, E2M1 × E2M1 MMAs) and halves the per-rank expert input and intermediate scratch. Coordinator and Spark workers read the same key (#556). |
| `ERGO_EXPERT_INPUT` | `fp8` | `fp8`, `bf16` | Ergo EXL3 rows sent to the Sparks: `fp8` is FP8 K32 (8,448 bytes a row), `bf16` sends the normed rows unquantized (16,384 bytes, about twice the request traffic). Refused on MXFP4, whose Spark programs read FP8 only. Measured on Ergo-EXL3-K4-MC (1 RTX, 6 Sparks, `grouped`, Standard-v2): no clear quality gain. KL changed by -0.0025 in decode (95% -0.0059 to +0.0010) and +0.0010 in prefill (95% -0.0030 to +0.0053). Cold 8K prefill, confounded (host load was not recorded and the GPU touched its power cap in every arm): 871 to 770 tok/s (-12%) with `grouped`, 821 to 757 (-8%) with `rank` (median of 3 prompts, one launch per arm, commit 8963168227, before #820: both formats were sent from host memory). Since #820, `fp8` prefill requests go to the Sparks straight from GPU memory and `bf16` requests are still staged in host memory, so a slower `bf16` is no longer the cost of the format alone. With `fp8`, 8K prefill on this card rose in three sessions of one launch per arm, identical output in each pair: 1,454 to 1,815, 674 to 1,197 and 1,124 to 1,730 tok/s with i8 replies; the second session shared raptor with a job on the other GPU and the third had CPU pressure and page-cache reclaim, so read these as a range (#819, #820). |
| `ERGO_SPARK_EXL3` | `grouped` (EXL3 TP6; `rank` elsewhere) | `grouped`, `rank` | Ergo EXL3 Spark backend: `grouped` (default on TP6 EXL3 K4 MUL1; explicit `grouped` refuses MXFP4 and non-TP6 worlds) selects the shared grouped MUL1 K45 worker (`exl3-ergo-k45-mul1`) with checked rotated BF16 partial epilogues (`ergo_exl3_rot_partial_*`); `rank` opts out to legacy unit-major K4 `ergo_exl3_rank_*`. Coordinator and Spark workers read the same key (#574, #597). Measured vs `rank` on `ergo-mc-k8-compact-min` (1 RTX + 6 Sparks, `k8-compact`, dSpark on, 2026-12-13, one matched pair): 8K prefill 829.2 -> 856.6 tok/s (1.03x; sweep 8192: 813.5 -> 860.7 tok/s, 1.06x; 8K w/tail: 774.2 -> 834.2 tok/s, 1.08x), baseline C1/C8 20.4/32.0 -> 48.3/76.8 tok/s (2.36x/2.40x), sweep C1/C8/C16 19.5/46.3/75.2 -> 43.8/109.7/146.0 tok/s (2.25x/2.37x/1.94x; output text differs across modes), verify median 111.1 -> 50.5 ms (2.20x), readiness 142.6 -> 61.1 s (2.33x), spec-lossless 10/10, quick-fidelity KL 0.0583 vs 0.0596, identical 1,324,736-token KV pool and `other_bytes=0`. |
| `V41_FP8_HEAD` | `auto` (engine `packed`) | `auto`, `off`, `draft`, `all`, `packed` | V4.1: unset/`auto` selects the exact packed BF16 target head and coarse dSpark plane on single/dual RTX, including push loading. `all` uses E4M3 for both; `off` keeps BF16; `draft` keeps BF16 plus E4M3 and requires mounted loading. Packed adds about 303.91 MiB total over `all` (151.96 MiB/GPU on dual RTX); ordinary admission decides fit. A checkpoint with an EXL3 head runs it as stored, and the key has no effect. |
| `FP8_SCALES` | `amax` | `amax`, `pow2`, `best` | Scale rule for FP8 copies made at load. |
| `L2_PREFETCH` | `off` | `off`, `auto`, MiB | Pull the next layer's weights into L2 during one-lane decode. |
| `QWEN_FP8_DECODE` | unset | `on`, `off` | Qwen GDN/attention projections to resident E4M3. |
| `QWEN_FP8_HEAD` | unset (BF16) | `on`, `off` | Explicit conversion of the shared target/MTP head to resident E4M3. |
| `MIMO_FP8_HEAD` | unset (= `auto`, checkpoint) | `auto`, `on`, `off` | Target head FP8 is opt-in; native FP8 stays FP8. Drafter defaults are independent. |
| `MIMO_FP8_O_PROJ` | unset (= `auto`, checkpoint) | `auto`, `on`, `off` | Explicit BF16 target O-projection conversion; native FP8 stays FP8. |
| `GLM5_FLASH_FP8_HEAD` | unset (= `auto`, checkpoint BF16 on 1 or 2 GPUs) | `auto`, `on`, `off`, `packed` | GLM Flash BF16 checkpoint head: FP8 copy, BF16, or an exact 12-bit operand copy (one GPU). Metadata-selected block-FP8 and native K6 heads ignore this conversion setting. |
| `GLM5_FLASH_KDA_FP8` | unset (`auto` = `off`) | `auto`, `off`, `row128`, `channel` | Explicit BF16 KDA projection conversion to resident E4M3; metadata-selected native KDA stages supersede this key without duplicate residency; auxiliary gates keep BF16. Recurrent state and KV defaults are independent. |
| `GLM5_FLASH_KDA_SPLIT` | `auto` | `auto`, `partials` | GLM Flash KDA split output. |
| `GLM5_FLASH_TARGET_HEAD` | `auto` | `auto`, `tensor`, `exact` | GLM Flash's `TARGET_HEAD` spelling. |
| `TP2_ATTENTION`, `TP2_QUERY_PROJECTION`, `TP2_OUTPUT_PROJECTION` | `off` | `on`, `off` | V4.1 `TP2_ATTENTION=on` selects `ATTENTION_PLACEMENT=heads` on two RTX GPUs. Explicit `heads` also enables it with the default `off`. Query and output projection splitting remain unavailable at startup. |
| `TP2_DSPARK_EXPERTS` | `on` with dual RTX + dSpark, otherwise `off` | `on`, `off` | V4/V4.1 TP2 draft experts; requires two RTX GPUs and dSpark. Explicit `off` retains GPU0-only draft experts. |
| `TP2_DFLASH` | GLM 5.3/GLM Flash/MiMo/Muse dual-RTX DFlash2, Mistral Large 4/ERNIE dual-RTX dSpark and Hy4/Hy4-flash dual-RTX DFly2: `on`; Kimi: checkpoint geometry; otherwise: `off` | `on`, `off` | Drafter tensor parallelism on an active two-RTX split with DFlash2, Mistral Large 4/ERNIE bundled dSpark (`SPECULATOR=dspark`), or Hy4/Hy4-flash DFly2. ERNIE explicit `off` admits a full rank-0 draft arena and head (including full outer weights), not a target-only rank's partial head; both target ranks retain exact rollback owners. GLM 5.3 defaults to `on` with two RTX GPUs and DFlash2 (explicit `off` keeps the whole movable drafter; `--drafter-gib` forces whole placement): query/KV heads and MLP neurons split across both GPUs over the target peer exchange, residual/convolution/norm owners stay replicated, and selector weights and vocabulary head stay on GPU0. Mistral Large 4 defaults to `on` with two RTX GPUs and bundled `dspark` (explicit `off` keeps the whole movable drafter; `--drafter-gib` forces whole placement): 32 MLA heads and half dense FFN intermediate per rank over the target peer exchange, replicated context projection/norms/656-byte FP8 window cache, and RNN Markov head/masks on GPU0. Muse defaults to `on` with dual-RTX DFlash2 (`off` remains available): rank-local query/KV heads and MLP neurons use the existing target peer exchange; selector and vocabulary head stay on GPU1. Hy4 and Hy4-flash default to `on` with dual-RTX DFly2 (`off` retains the whole GPU0 drafter for `fp8`/`bf16`, and is refused on Hy4 and Hy4-flash with integer `MLA_KV_CACHE`): attention heads and MLP neurons split across both GPUs using the existing target `PeerExchange`, each rank gathers target DSA KV following the active target placement (local+peer parity under ContextSplit, local under Heads), norms and small projections replicate, and `mtp_fusion`, `hidden_correction`, `final_norm`, and argmax stay on GPU0. GLM Flash defaults to the head split with two RTX GPUs and DFlash2, regardless of admitted KV pool size; explicit `off` keeps the whole drafter on GPU0. `--drafter-gib` forces whole placement because TP2 requires checkpoint-derived physical owners. GLM Flash selector weights and head-only workspace stay on GPU0. Plan accepts `--draft-fp8 true|false` (omission defaults to FP8 for GLM 5.3 and GLM Flash) and `--draft-linear w8a16|wide|w8a8` and charges the same representation and scratch as serve. GLM 5.3, MiMo and GLM Flash split query/KV heads and MLP neurons, retaining replicated residual/convolution owners. Kimi derives Context support from checkpoint geometry: noncausal h64 defaults to split cache/attention with producer weights and FFN on GPU1; causal h96 defaults to the admitted whole-drafter home because its Context partial kernel is absent. Explicit `on` for h96 names the missing kernel and refuses before allocation. CLI false overrides config on. |

Benchmark cards report the resolved drafter placement, process CUDA owner and lead ranks, and admitted bytes per owner, not just the requested launch settings. The JSON report also records the physical GPU UUIDs when the launcher supplies them.

## Concurrency and serving

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `ADDR` | `0.0.0.0:8000` | `HOST:PORT` | Listen address. |
| `CONCURRENCY` | boot-time derivation | 1–64 | Decode batch concurrency; every C-dependent size follows it. |
| `HTTP_QUEUE_DEPTH` | `CONCURRENCY` | positive int | Accepted request queue; GLM 5.3 / ML4 accept 1–4096. |
| `HTTP_QUEUE_WAIT_MS` | `25000` | ms | Queue wait before refusal. |
| `API_KEY_FILE` | unset | readable file | API key; env `API_KEY_FILE` also works. |
| `ENABLE_BENCH` | `on` | `on`, `off` | In-server bench endpoints and the `/bench` page; `off` removes them. This is the launcher default; a direct daemon/CLI run keeps bench off unless it passes `--enable-bench`. |
| `GATEWAY` | binary default `on` | `on`, `off` | Messages/Responses/Realtime routes. Messages and Responses use the same native structured-output constraints and completion validation as Chat Completions, including strict function tools and JSON schema where supported by the served encoding; Realtime does not expose those schema features. `/v1/models` reports `capabilities.json_schema` and `capabilities.strict_tools`; unsupported family/schema combinations remain refused by native validation. |
| `SIDECAR_DEVICE` | `auto` | `auto`, `rtx`, `spark`, `spark-idle` | Global sidecar placement policy across GB10 Sparks and coordinator RTX GPUs. `auto` places SM121-capable sidecars on idle/non-expert Sparks (`--sidecar-only`) first, falling back to coordinator RTX without reducing the primary KV target (shared-expert `auto` promotion awaits unthrottled contention qualification). `spark-idle` requires an idle/non-expert Spark and fails closed if none fit. `spark` requires Spark hosting (idle Sparks first, then shared expert Sparks via deterministic fixed-order greedy placement) and fails closed if any enabled sidecar lacks SM121 support (`LFM3` Phase B / PR 2c) or Spark headroom. `rtx` forces coordinator RTX hosting. Overridden per sidecar by `SIDECAR_*_GPU`. |
| `SIDECAR_LFM3` | unset (`off`) | `off`, `on`, HF repo ID, or absolute snapshot path | Opt-in in-process `LFM3-1.7B-NVFP4` sidecar sharing the primary server's CUDA context, HTTP listener, auth, and single usage accounting (`off` by default: zero overhead and unchanged `/v1/models`). `on` selects `LiquidAI/LFM3-1.7B-NVFP4` at its pinned revision (`cfe4b5eabe33e828256f760f72c0af600ceff0ad`). Automatically sets `CUDA_MODULE_LOADING=EAGER` in both `run-family.sh` and `cuteafd` process startup before Tokio/CUDA init (~212 MiB eager module memory overhead on RTX; refusing explicit `CUDA_MODULE_LOADING=LAZY`) so CUDA modules load before primary KV sizing and never deadlock a live primary decode behind a stream wait. Runs unthrottled at full speed behind a pre-endpoint model-name router across `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/responses`, and `/v1/models` (reporting each model's own limits, capabilities, and `"role": "primary" \| "sidecar_llm"`). Faulted sidecars fail closed with HTTP `503` without affecting the primary model or falling through. Refused on `lfm3` itself and refused at startup when remaining RTX headroom cannot fit the primary model's fixed owners plus minimum KV floor. |
| `SIDECAR_LFM3_REVISION` | unset | 40–64 lowercase hex | Explicit revision for `SIDECAR_LFM3`; unset uses the pinned revision for `LiquidAI/LFM3-1.7B-NVFP4` or resolves `refs/main` from the local HF cache. |
| `SIDECAR_LFM3_SPECULATOR` | `auto` | `auto`, `off`, `dflash2` | The static LFM3 sidecar uses the pinned `LiquidAI/LFM3-1.7B-DFlash2` on its own single RTX rank, even with a two-card primary. This setting is independent of the primary's `SPECULATOR`. A missing drafter stops startup before restart with a download command. The sidecar uses its own graph reserve. The launcher charges the drafter’s cuBLAS handle and any EAGER initialization bytes the primary plan does not already cover. With `ELASTIC_VMM=on`, `auto` serves without a drafter and `dflash2` is refused. |
| `SIDECAR_LFM3_POOL_TOKENS` | `131072` | positive multiple of 64 | Pinned KV pool for the LFM3 sidecar. The default takes 792 MiB of full-attention FP8 KV. For a static sidecar, `cuteafd plan --deployment --sidecar-lfm3-snapshot PATH` lists retained device owners and graph reserve per logical coordinator GPU in `lfm3_sizing`. For DFlash2 the launcher supplies physical SM counts in that order (`--sidecar-lfm3-sms`) so mixed cards have distinct scratch budgets. The launcher passes the same pool, concurrency, prefill rows and optional `--sidecar-lfm3-draft PATH` to plan and serve. |
| `SIDECAR_LFM3_MAX_CONCURRENT` | `8` | 1–64 | Maximum concurrent sequences admitted by the in-process LFM3 sidecar (`--sidecar-lfm3-max-sequences`). |
| `SIDECAR_LFM3_PREFILL_CHUNK` | unset (unthrottled `4096`) | 64–4096 | Optional `--sidecar-lfm3-prefill-rows` cap for the in-process LFM3 sidecar; unset runs full unthrottled 4096-row prefill units. |
| `SIDECAR_LFM3_GPU` | `auto` | `auto`, `rtx`, `rtx:0`, `rtx:1` | Per-sidecar device override for `SIDECAR_LFM3` (`auto`/`rtx` pick the coordinator RTX GPU with larger remaining primary KV headroom; explicit `spark*` fails closed until LFM3 SM121 Spark AOT export lands in PR 2c). |
| `SIDECAR_LFM3_ALIAS` | unset | comma-separated patterns | Extra exact aliases or trailing-`*` prefix patterns routed to the LFM3 sidecar (`--sidecar-lfm3-alias`, e.g. `claude-haiku-*,fast` or `claude-haiku-*=lfm3`; the canonical ID and short alias `lfm3` are always registered and matched ahead of primary model aliases). |
| `SIDECAR_ASR` | unset (`off`) | `off`, `on`, HF repo ID, or absolute snapshot path | Opt-in `Qwen/Qwen3-ASR-0.6B` STT sidecar hosted either in-process on coordinator RTX or on a GB10 Spark inside `expertd-native` over HMAC-authenticated `CAFDSC03` TCP RPC (`off` by default: zero overhead and unchanged `/v1/models`). In-process RTX hosting supports single-GPU (`1xRTX`) and 2-card TP2 (`2xRTX`) primary launches across all 21 multi-RTX serving commands via the shared process-wide `GpuTurn` fairness coordinator (`>2` coordinator RTX GPUs fail closed, and paired turns fail closed if no primary scheduler attaches); Spark-hosted ASR also supports 2-card TP2 launches with `0 B` RTX KV delta. Live 2× RTX PRO 6000 TP2 verification covers `LiquidAI/LFM3-1.7B-NVFP4` (`ATTENTION_PLACEMENT=heads`, `DECODE_GRAPHS=on`, concurrent 60 s and 300 s `/v1/audio/transcriptions` plus live `/v1/realtime` 24 kHz PCM16 transcription and muted `idle_timeout_ms` handling) and `GLM-5.3-Flash-EXL3-K4-MC` (`serve-glmf` custom scheduler loop, one run measured before the prefill-offer deduplication: 2 concurrent primary requests + ~1.9 s transcription of 60 s real speech with byte-identical output, 1:1 turn alternation, and 43 / 48 concurrent output-token gaps — not a measurement of the prefill path — `p50=41.01 / 41.03 ms`, `p95=83.76 / 45.34 ms`, `max=90.17 / 79.58 ms` for `req_a / req_b`). Enabling any in-process coordinator RTX sidecar automatically switches `CUDA_MODULE_LOADING=EAGER` on (~212 MiB eager module overhead on RTX) and refuses explicit `LAZY`; Spark `expertd-native` sidecar workers keep CUDA's default `LAZY` loading (zero graph capture sites on Spark, full 1 s startup warm-up pass, avoiding ~1.60 GiB of eager `libcublasLt`/`libcufft` UMA bloat on GB10). `on` selects `Qwen/Qwen3-ASR-0.6B` at its pinned revision (`5eb144179a02acc5e5ba31e748d22b0cf3e303b0`). Serves `POST /v1/audio/transcriptions` (WAV/FLAC/MP3 and bounded M4A/MP4/Ogg/WebM decoded on the coordinator to canonical 16 kHz mono f32le up to 1200 s / 64 MiB per upload, 300 s per inference; `json`, `text`, `srt`, `vtt`, and `verbose_json` response formats (`verbose_json` adds task, language or null, duration in seconds, and optional chunk timestamps); multipart `stream=true` with `json` or `verbose_json` returns SSE on RTX and Spark. Each completed nonempty inference chunk (up to 300 s of audio) emits `transcript.text.delta` with `delta`. Short clips can have just one delta at completion. `transcript.text.done` carries the full transcript in `text` (replace accumulated deltas), including any truncation fields and requested verbose metadata. After streaming starts, a terminal `error` event replaces success on failure. Closing the stream cancels pending work. Buffered requests retain finish and timing headers; pads valid clips `< 0.5 s` to 8,000 samples @ 16 kHz; short-circuits near-silent clips cleanly even with forced `language`; coexists cleanly with `SIDECAR_LFM3` and `SIDECAR_TTS`), automatically wires the in-process `/v1/realtime` WebSocket `Transcriber` (zero HTTP loopback hop, supporting 24 kHz / 16 kHz mono PCM16 and 8 kHz G.711 μ-law/A-law, returning `""` cleanly on empty/sub-10 ms commits and preserving ASR token usage records), and advertises `"role": "sidecar_asr"` in `/v1/models`. Chat/Messages/Responses POSTs naming the ASR model return HTTP `400`; faulted ASR returns HTTP `503` (`sidecar_unavailable`) without touching primary `/health`. |
| `SIDECAR_ASR_REVISION` | unset | 40–64 lowercase hex | Explicit revision for `SIDECAR_ASR`; unset uses the pinned revision for `Qwen/Qwen3-ASR-0.6B` or resolves `refs/main` from the local HF cache. |
| `SIDECAR_ASR_POOL_TOKENS` | `8192` | multiple of 64 in 4096–65536 | The launcher passes this capacity to `cuteafd plan --deployment --sidecar-asr-pool-tokens N` to size the native ASR ledger for RTX and Spark admission. Pinned BF16 KV pool token capacity for the Qwen3-ASR sidecar (`8192` = 128 × 64-token pages = 896.00 MiB BF16 KV, fitting up to 300 s unsplit (`3900` audio tokens) plus up to `4096` output tokens; ~2.45 GiB on RTX or ~2.74 GiB solo / ~2.59 GiB shared BLAS on SM121 Spark with exact `57,600,000 B` RPC byte semaphore). |
| `SIDECAR_ASR_MAX_NEW_TOKENS` | `4096` | 1–4096 | Default output token cap per transcription chunk (`--sidecar-asr-max-new-tokens`); dynamically bounded by remaining KV pool capacity (`<= 8192`) and marks truncated replies explicitly (`truncated: true` / `finish_reason: "length"`). |
| `SIDECAR_ASR_GPU` | `auto` | `auto`, `rtx`, `rtx:0`, `rtx:1`, `spark`, `spark:<0..7>` | Per-sidecar device override for `SIDECAR_ASR`. `auto` inherits `SIDECAR_DEVICE`; `rtx`/`rtx:0`/`rtx:1` target coordinator RTX; `spark` / `spark:<0..7>` admit SM121 GB10 Spark hosting (idle Sparks first, then shared expert Sparks inside `expertd-native` with `0 B` RTX KV loss). |
| `SIDECAR_ASR_ALIAS` | unset | comma-separated patterns | Extra exact aliases or trailing-`*` prefix patterns routed to the Qwen3-ASR sidecar (`--sidecar-asr-alias`, e.g. `whisper-1,gpt-4o-transcribe`; the canonical ID and short alias `qwen3-asr` are always registered). |
| `SIDECAR_TTS` | unset (`off`) | `off`, `on`, HF repo ID, or absolute snapshot path | Opt-in `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` text-to-speech sidecar (`POST /v1/audio/speech` and `/v1/realtime` `Synthesizer`) hosted either in-process on coordinator RTX or on a GB10 Spark inside `expertd-native` over HMAC-authenticated streaming `CAFDSC03` TCP RPC (`off` by default: zero overhead, unchanged `/v1/models`, and `/v1/realtime` audio output disabled). The launcher passes `--sidecar-tts` to `cuteafd plan --deployment` so exact RTX owner bytes (`2,845,968,640 B`) and SM121 Spark pricing come from a single Rust source of truth. `on` selects `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` at its pinned revision (`85e237c12c027371202489a0ec509ded67b5e4b5`). Serves 24 kHz mono PCM16 (`wav` default buffered RIFF, `pcm` raw s16le streamed incrementally per frame group over chunked HTTP) or raw 8 kHz mono G.711 (`g711_ulaw` / `audio/pcmu`, `g711_alaw` / `audio/pcma`) across 9 built-in speakers (with `eric` → `sichuan_dialect` and `dylan` → `beijing_dialect` on `chinese`/`auto`), 12 languages/dialects, and deterministic OpenAI Speech/Realtime voice aliases; automatically wires `GatewayMount.synthesizer` (zero HTTP loopback) so `/v1/realtime` sessions stream incremental PCM16 or G.711 audio deltas with 4-phase cooperative barge-in cancellation (`OP_TTS_CANCEL` when Spark-hosted); advertises `"role": "sidecar_tts"` in `/v1/models` and coexists with `SIDECAR_LFM3` and `SIDECAR_ASR` (including co-hosting ASR + TTS on one Spark or spreading across separate Sparks). HTTP also supports buffered mono `flac`, `mp3`, `aac` (ADTS) and `opus` (Ogg) through the release image’s FFmpeg. Up to four compressed requests can run concurrently, each with up to ten minutes of audio, a ten-minute synthesis timeout including queueing and a 30-second encoding timeout. In `/v1/models`, `sample_rate` is native PCM (24000 Hz) and `response_format_sample_rates` gives decoded Hz by format (8000 for G.711, 48000 for Opus, 24000 otherwise). HTTP `speed` accepts 0.25 through 4.0. Omitted or 1.0 passes PCM through unchanged. Other values adjust tempo with pitch-preserving overlap-add before encoding, with up to 40 ms of PCM lookahead. Extreme speeds can introduce audible artifacts. Sample rates and realtime synthesis stay unchanged. Buffered WAV and compressed requests return HTTP `503 sidecar_unavailable` if native or speed-adjusted audio exceeds ten minutes. Streamed PCM and G.711 have no duration cap because they retain only a bounded audio window between chunks. Unsupported formats, out-of-range speeds, empty or `> 4096`-char inputs, non-empty `instructions`, `stream_format=sse`, or chat/messages/responses requests naming the TTS model return HTTP `400 invalid_request_error` (non-faulting on Spark); faulted TTS returns HTTP `503 sidecar_unavailable` (and `sidecar_unavailable` on `/v1/realtime`) without affecting primary `/health` and recovers automatically via `HEALTH` polling on dedicated Sparks. For in-process RTX hosting, the launcher passes per-owner byte counts to the daemon, checks weights/KV/workspace/graphs against the plan and warmed engine before readiness, requires ~2.65 GiB RTX headroom, enforces `CUDA_MODULE_LOADING=EAGER` (refusing explicit `LAZY`), and refuses 2-card DeepSeek V4.1 (`serve-native --rtx-gpus 2`) and DeepSeek V4 (`serve-dsv4 --split-device`) until their custom schedulers wire `GpuTurn`. Spark-hosted TTS charges `0 B` to coordinator RTX KV, acquires zero coordinator `GpuTurn`, keeps `CUDA_MODULE_LOADING=LAZY` on Spark `expertd-native` workers (with full startup warm-up and `other_bytes == 0`), does not force coordinator `CUDA_MODULE_LOADING=EAGER`, and supports 1-card and 2-card TP2 primaries including DeepSeek V4.1 and DeepSeek V4. |
| `SIDECAR_TTS_REVISION` | unset | 40–64 lowercase hex | Explicit revision for `SIDECAR_TTS`; unset uses the pinned revision for `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` or resolves `refs/main` from the local HF cache. |
| `SIDECAR_TTS_GPU` | `auto` | `auto`, `rtx`, `rtx:0`, `rtx:1`, `spark`, `spark:<0..7>` | Per-sidecar device override for `SIDECAR_TTS`. `auto` inherits `SIDECAR_DEVICE` (preferring an idle GB10 Spark `--sidecar-only` first, falling back to coordinator RTX); `rtx`/`rtx:0`/`rtx:1` target coordinator RTX; `spark` / `spark:<0..7>` admit SM121 GB10 Spark hosting (idle Sparks first, then shared expert Sparks inside `expertd-native` with `0 B` RTX KV loss). |
| `SIDECAR_TTS_DEFAULT_VOICE` | `vivian` | built-in speaker or OpenAI voice alias | Default speaker for `POST /v1/audio/speech` and `/v1/realtime` when `voice` is omitted or `"alloy"` (`serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`, or OpenAI aliases `alloy` → default, `ash`/`onyx`/`verse` → `aiden`, `ballad`/`echo` → `ryan`, `cedar`/`sage` → `uncle_fu`, `coral` → `ono_anna`, `fable`/`shimmer` → `serena`, `marin` → `vivian`, `nova` → `sohee`). |
| `SIDECAR_TTS_ALIAS` | unset | comma-separated patterns | Extra exact aliases or trailing-`*` prefix patterns routed to the Qwen3-TTS sidecar (`--sidecar-tts-alias`, e.g. `gpt-4o-mini-tts`; the canonical ID plus `qwen3-tts`, `tts-1`, and `tts-1-hd` are always registered). |
| `ELASTIC_VMM` | `off` | `off`, `on` | Opt-in CUDA Driver VMM (`cuMemCreate` / `cuMemMap`) elastic primary-KV-backed residency for in-process RTX sidecars (`LFM3`, `Qwen3-ASR`, and `Qwen3-TTS`, `--elastic-vmm off\|on`). Default `off` keeps zero overhead, unchanged static sidecar VRAM carveouts, and untouched `RefPagePool` LIFO behavior. When `on`, currently admitted **only** for `qwen4`/`qwen4_moe` on a single discrete NVIDIA RTX PRO 6000 (refuses all other families, WSL, RTX 5090, TP2 `PageOwners::Parity`, and `HOST_CACHE_PLACEMENT=spark` at startup; Spark-hosted `SIDECAR_DEVICE=spark` ASR/TTS remain untouched). Holds packed sidecar weights in pinned host mirrors (`sidecar/lfm3/host-weights`, `sidecar/asr/host-weights`, `sidecar/tts/host-weights`, `0 B` physical VRAM while `Cold`), lends 16 MiB-aligned cold primary KV slabs on demand into permanently invariant sidecar VAs (`0` primary or sidecar CUDA graph recaptures), enforces voice priority (`Qwen3-ASR`/`Qwen3-TTS` > `LFM3` > `Resident` warm LRU), returns zero-scrubbed slabs deterministically on primary pressure or idle timeout, fails closed with HTTP `503` + `Retry-After: 1` (`sidecar_busy` / `evicted_for_primary_kv`) and `/v1/realtime` `response.cancelled` (`reason: "evicted"`) + `response_generation_id` ordering, and publishes live `/v1/stats` `"elastic_vmm"` telemetry with `other_bytes == 0`. |
| `ELASTIC_VMM_SLAB_MIB` | `16` | multiple of 16 (`>= 16`) | Physical elastic VMM slab and read-only dummy-handle granularity in MiB (`--elastic-vmm-slab-mib`). Refuses `< 16` MiB (2 MiB slabs are 6–8× slower to remap). |
| `SIDECAR_PREFIX_FLOOR` | `0.25` | `0.05`–`0.80` | Minimum fraction of the primary KV pool protected from cold prefix-cache eviction when reclaiming slabs for a cold sidecar wake (`--sidecar-prefix-floor`). Slab 0 is additionally pinned permanently. |
| `SIDECAR_STAGE_TIMEOUT_MS` | `2000` | `50`–`30000` | Bounded wait in milliseconds for an elastic sidecar cold wake (`Cold` → `Waking` → `Resident`, including 32 MiB chunked H2D staging and persistent state reinit) before failing closed with HTTP `503` + `Retry-After: 1` (`--sidecar-stage-timeout-ms`; defaults to `2000` ms for LFM3 and `500` ms for realtime voice ASR/TTS when unset, or overrides both when set explicitly). |
| `ELASTIC_VMM_MIN_DWELL_MS` | `5000` | `500`–`300000` | Minimum residency dwell time in milliseconds before idle/LRU eviction can reclaim a resident sidecar (`--elastic-vmm-min-dwell-ms`); urgent primary KV demand always overrides dwell. |
| `ELASTIC_VMM_IDLE_EVICT_MS` | `60000` | `0` or `>= 1000` | Idle timeout in milliseconds after a sidecar's last completed request before proactively returning its borrowed slabs to the primary KV pool (`--elastic-vmm-idle-evict-ms`; `0` holds slabs until primary KV pressure). |
| `USAGE` | `on` | `on`, `off` | Usage history tier. |
| `EXPERT_USAGE` | `on` | `on`, `off` | Device-side executed expert routes, separate prefill/decode tallies and 5 s / 60 s / total windows at `/v1/stats`. Active for V4.1, V4, MiMo, Kimi K3, GLM 5.3 / ML4, GLM-5.4, Hy4-flash, Hy4, MiniMax and Ling-3.3 by default; `off` disables counting and telemetry owners. Families without an adapter remain effectively off and show the `/experts` placeholder. V4/GLM 5.3/ML4 `--skip-routed-experts` and MiMo `--skip-experts` disable telemetry before admission, even with `on`. Direct engine/plan CLI uses `--expert-usage=false` to opt out. Shared adapters extend coverage. Each canonical producer GPU owns counters; one worker merges their aggregate snapshots into one bounded engine history. `/experts` uses the console's admin cookie. Rejected speculative verification rows count; GLM 5.3/ML4 startup warm-up and graph-capture replays are excluded; graph padding and TP2 replicas do not. Window and benchmark phase boundaries are approximate asynchronous samples; short phases can share a sample. A 5 s snapshot-completion timeout logs an error and leaves history stale without stopping serving. Totals saturate at u64 limits; merged-counter overflow stops sampling with an error. No disk persistence. |
| `CONSOLE_ASSETS` | `off` | `on`, `off` | Serve console pages from a checkout; `on` needs `--wip`. The `/memory` dashboard uses the same admin console cookie as `/experts`; its read-only `/console/memory` snapshot combines all accepted Growth owner forms (including deferred owners), reconciled worker workspace and future-ring owners, background allocation inventory and published KV/prefix/graph counters. Named-owner bars use exact capacity scales; the domain selector expands non-weight/non-KV owners on a subtotal scale. It polls each second and retains five minutes only while open. Allocation inventory refreshes every 10 s; reconciliation remains stage-sampled, with Spark launch-relative figures diagnostic only. Missing fields are unavailable, never zero. |
| `CONSOLE_TEXT` | `on` | `on`, `off` | Live console token text for unlocked viewers. |
| `HOST_WAIT` | `block` | `spin`, `block` | Serving host-thread wait mode. |
| `IDLE_PARK_SECONDS` | `30` | positive number | Park polling threads after this idle time. |
| `THERMAL` | `on` | `on`, `off` | NVML thermal sampling for stats/bench reports. |
| `LOOP_ABORT_RUN`, `LOOP_ABORT_COPIES`, `LOOP_FAST_SPAN`, `LOOP_FAST_COPIES` | 512, 8, 1024, 8 | integers | Loop-abort rule guards; 0 disables (suppressed under `ignore_eos` or below `min_tokens`). |
| `PROBE_DUMP_ROOT` | unset | existing absolute dir | Remote bench probe dump root. |
| `COORDINATOR_DOCKER_INFERENCE`, `COORDINATOR_DOCKER_DEV`, `SPARK_EXPERT_DOCKER_*` | release/dev image names | image ref | Image selection. |

In addition to WAV, FLAC and MP3, `SIDECAR_ASR` accepts M4A, MP4, Ogg and WebM uploads
with the same 64 MiB and 1200 s limits. The server decodes the first audio track with
FFmpeg under `timeout` and `prlimit`. These containers require a recognizable file
signature, even when the filename or MIME type identifies the format.

Offline transcription also limits decoded source PCM to 256 MiB before resampling.
A 1200 s mono 16 kHz PCM16 WAV fits. For stereo recordings the PCM
limit is about 699.05 s at 48 kHz or 760.87 s at 44.1 kHz. The first of the
encoded byte, decoded PCM and duration limits applies. Up to 300 s runs as one inference. For longer uploads the coordinator
searches the final five seconds before each 300 s limit for the quietest 100 ms
and splits at its quietest sample, reserving at least 0.5 s for the tail.
Both RTX and Spark process the chunks sequentially with the same request settings.
Text is concatenated in order without added separators. In `verbose_json`, `language` is a
single string such as `"English,Chinese,English"` when the detected language
changes across chunks. Empty entries and consecutive duplicates are omitted.
If no language is available the value is null. Any truncated chunk
sets `X-Cuteafd-Truncated: true` and `X-Cuteafd-Finish-Reason: length` for the
whole response. A failed chunk fails the request. Sidecar stats report
completed chunks of failed or cancelled requests separately in `partial_usage`
(requests, truncated requests, prompt and output tokens, and audio seconds).
Realtime commits retain their 300 s limit.

For coarse subtitles, set multipart `response_format=srt` or `response_format=vtt`
on a buffered request. Each nonempty inference chunk produces one cue with
times rounded to milliseconds. A clip up to 300 s produces at most one cue.
Times span the original 16 kHz chunk including silence, excluding model padding.
These boundaries give no word, phoneme or speech onset alignment. Blank cues
are skipped and line breaks become spaces. SRT preserves literal `&`, `<` and
`>` characters. WebVTT escapes them as character references.

For exact chunk boundaries in seconds, send `timestamp_granularities[]=segment`
(or `timestamp_granularities=segment`) with `response_format=verbose_json`.
The response or final SSE event adds `segments` with zero-based `id`, `start`,
`end` and `text`. Concatenating the segment texts reproduces the transcript.
Empty chunks leave gaps. Other granularities, including `word`, return HTTP 400.

## Profiling

| Key | Default | Values | Notes |
| --- | --- | --- | --- |
| `PROFILE` | unset | comma list of `census`, `ernie-startup-attribution`, `transport-timing`, `expert-timing`, `expert-routes`, `draft-timing`, `nsys`, `ncu` | Enables profiling for one launch; nsys and ncu are exclusive. `ernie-startup-attribution` is an explicit default-off ERNIE startup diagnostic (additional phase-scoped ledger snapshots and native memory queries on preweight-witnessed coordinator devices; logs raw deltas, not new owners). It is independent of `census` and intended for untimed diagnosis, not performance-card runs. For GLM 5, GLM 5 Flash, MiMo V2, Step-5 and Qwen4 MoE (FP8, EXL3 or FITQ), `transport-timing` also forwards host environment variables `CUTEAFD_VERBS_HOST_RING_DEPTH` (1–8, default 8) and `CUTEAFD_VERBS_HOST_RING_SLOT_BYTES` (positive floor, default 8388608) to the deployment plan and both roles. Blanks use defaults. MiMo decode retains one slot. The coordinator records the connected geometry and acknowledged worker ring bytes. |
| `PROFILE_DIR` | unset | absolute dir | Report destination; also runner-owned for `wip-cards --probe memory` without a profiler. |
| `PROFILE_NCU_KERNEL` | unset | kernel regex | Required by `PROFILE=ncu`; each match is replayed. |
| `PROFILE_NCU_COUNT`, `PROFILE_NCU_SET`, `PROFILE_NCU_SKIP` | 1, `full`, 0 | 1–9999 / section set / integer | ncu replay count, section set, warm-up matches skipped. |
| `PROFILE_NSYS_GPU_METRICS`, `PROFILE_NSYS_CPU`, `PROFILE_NSYS_GRAPH_TRACE` | unset | GPU list / `on`/`off` / `node`/`graph` | nsys extras. `PROFILE_NSYS_CPU=on` adds CPU sampling and context switches; the profiled container alone gets `--cap-add PERFMON` (seccomp denies `perf_event_open` without it), and it refuses to start, printing nsys's environment check, if nsys cannot sample (#1700). Graph trace defaults to `node` (each kernel inside a graph replay is timed). A layout that captures graphs with kernels on both coordinator GPUs (V4.1 on two GPUs with TP2 dSpark experts) resolves to `graph` and refuses `node` when the coordinator's nsys is older than 2026.5.2 or its version cannot be read: older nsys node tracing faults when such a graph is instantiated (#2094; 2026.2.1 and 2026.3.2 fault, 2026.5.2 passes). Dev and release images pin Nsight Systems 2026.6.1, so their default remains `node`; the fallback stays active for older custom images. The launch logs the detected version. Under the fallback, each graph replay is one span; eager kernels keep per-kernel timing. |
| `PROFILE_NSYS_ROOT` | unset | absolute dir | Dev and profiling only: run `DIR/nsys` (mounted read-only at its own path) instead of the image's Nsight Systems, to try another version without rebuilding the dev image. Requires `PROFILE=nsys`; coordinator only. |
| `PROFILE_EXPERT_INPUT_SAMPLE`, `PROFILE_EXPERT_ROUTE_WEIGHTS` | unset | row count / `on`/`off` | Require `PROFILE=expert-routes`. |
| `PROFILE_SPARK`, `PROFILE_SPARK_RANKS` | unset | `nsys`, `ncu` / rank list | Profile Spark workers instead of the coordinator. |
| `PROFILE_SPARK_NCU_*`, `PROFILE_SPARK_NSYS_GPU_METRICS` | unset | as above | Spark-side profiling. |

With `PROFILE=census` and `PROFILE_DIR`, each Spark worker appends its first
completed expert request after connection admission to
`spark-census-HOST-rankN.jsonl`. `wip-cards` collects these files. Match
`worker_session_id` to the coordinator's admission snapshot. The worker's
`runtime_detail` includes steady process samples. EXL3 and FP8 `owners` list
device views that can share storage. Count each backing allocation ID once
within its record and leave ambiguous candidates unresolved.

The memory probe publishes measured per-logical-GPU sampler context bytes in
`PROFILE_DIR/observer-context.json`. The launcher declares that file to the
coordinator only; startup waits at most 30 seconds for the measurement and fails
if it is missing or invalid. Logical memory samples exclude those bytes from
used memory and from physical capacity, so the context owner is production-only
and an uncapped census leaves exactly the observer's bytes out of the pool.
An explicit smaller `GPU_MEMORY_CAP` uses existing physical headroom instead.
Raw physical samples and `memory.jsonl` remain unchanged. No observer declaration
means no adjustment.

`CUTEAFD_DIAG_KIMI_STARTUP_MEMORY` is a private coordinator-only Kimi
process environment diagnostic, not a launch configuration key. Pass it through
`wip-cards --arm-env`; unset or `off` does not sample or synchronize.
`pre-capture` samples in-process raw CUDA memory and native backing changes at
at most 64 synchronized phase boundaries, logs signed used/tracked/unclassified
deltas, then intentionally exits before target graph capture or Ready. It adds
no external observer, request probes, admission adjustment or automatic allowance.

`CUTEAFD_KIMI_DSA_DUMP`, `CUTEAFD_KIMI_DSA_SCORES` and `CUTEAFD_KIMI_DSA_KEYS`
are private coordinator-only Kimi K3.1 diagnostics for the DSA index route, not launch
configuration keys; pass them through `golden-run --arm-env`. Only golden runs
attach them: a serving engine logs a warning and ignores a stray variable.
`CUTEAFD_KIMI_DSA_DUMP=DIR` writes every launched layer's post-selector token
indices to `DIR/layer-NN.bin` (`KDSA0001`, one record per batch row),
and `CUTEAFD_KIMI_DSA_DUMP_FROM=N` restricts records to engine positions at or
after `N`. `CUTEAFD_KIMI_DSA_SCORES=DIR` additionally launches the scored
selector after the plain one on the same stream and writes the per-slot scores
aligned with those ids (`KDSAS001`, descending, `-1` tails preserved);
`CUTEAFD_KIMI_DSA_SCORE_LAYERS=3,59` restricts which layers pay the extra
launch and `CUTEAFD_KIMI_DSA_SCORE_FROM=N` the positions. The scored launch
must select exactly the plain route's set; otherwise it fails with the layer
and position and writes no score file. `CUTEAFD_KIMI_DSA_KEYS=DIR` reads the
stored index key the selector actually scores: for each token in the required
`CUTEAFD_KIMI_DSA_KEY_TOKENS=...` list it resolves the physical page through the
same live page table row and writes that page's E4M3 codes and FP32 UE8M0
scales (`KDSK0001` records, `KDSKP001` content-interned pages), with
`CUTEAFD_KIMI_DSA_KEY_LAYERS=3,59` and `CUTEAFD_KIMI_DSA_KEY_FROM=N` restricting
the readback. All three diagnostics refuse attached CUDA graphs and startup
capture, so run them on eager arms only. Unset: no readback, no extra launch,
no stream drain.

`CUTEAFD_DIAG_SELECTION_DUMP=DIR` is a private coordinator-only diagnostic for the
sparse-selecting families (GLM 5.3, GLM Flash, GLM-5.4, V4.1, MiniMax M3.1, Kimi K3.1), not a
launch configuration key; pass it through `wip-cards --arm-env`. Eager decode drains
the selecting stream after each selector and appends every decode row's selection to
`DIR/layer-NNN.bin` (`SSEL0001`, one record per row and step, repeated positions kept)
at the family's native unit, as ascending logical ids: GLM 5.3 and Kimi tokens (GLM
records only full-indexer layers), GLM Flash 4-token pools, V4.1 compressed rows (2
tokens at layers 2/8/14, 1 from 20), MiniMax 128-token blocks per KV head (`block * 4 +
head`). `CUTEAFD_DIAG_SELECTION_DUMP_FROM=N` drops rows before engine position `N`.
It refuses attached CUDA graphs and context attention placement (use `heads` or
whole). GLM 5.3 and GLM Flash skip startup graph prewarm and Kimi serves without
startup graphs while it is set; V4.1 needs `GPU_GRAPH_RESERVE=0` to keep its index
selection eager (GLM Flash refuses that key, #2586). `scripts/bench/sparse_selection_study.py` reads the files (#2576).
Unset: no drain, no copy, no behavior change.

GLM-5.4 differs in these points:

- It also records prefill, so a prompt's own rows are there. `CUTEAFD_DIAG_SELECTION_DUMP_FROM=2048` leaves out the
  rows that have nothing to choose. A row takes about 8 KB in each of 49 files, so a prompt of 3,177 tokens takes
  about 470 MB from there on, and 1.3 GB without it.
- `layer-NNN.bin` goes by logical layer: 0 to 25, then 26 to 53 for the first pass over these layers, 54 to 81 for the
  second pass over the same ones, and 82 to 105 for the physical layers 54 to 77. Recorded are the 21 layers with an
  indexer and all 28 layers of the second pass; `source` in the header is the logical layer that has selected the list.
- A list of the second pass has up to 2,176 entries and `heads` 2: `2 * token` for a token of the first pass's list,
  `2 * token + 1` for one of the last 128 rows with the second pass's own keys and values. A token can be there twice.
- It works on one and on two cards, with `context` attention, the only placement there. In decode each card reads its own
  pages, and the list of a row is what both read together. In the second pass a card leaves the window rows on the other
  card's pages empty. Exactly those may be empty, and both cards together have to name the whole window, or the step fails. In prefill both read all of it, and if their lists differ, the
  step fails with the position.
- `DECODE_GRAPHS=on` is refused before anything is loaded: a graph can't be read in the middle.
- Drafts stay on. Rows of rejected drafts are recorded as well and once more when they are run again, so the last record
  of a position is the one that counts. The one-row step at the start of a server is recorded at position 0.
- A packed prefill unit is recorded with every prompt's own pages. As for decode steps of several requests, the
  records don't say whose row it is: to compare lists, send one request at a time, and make a mark before each.
- `DIR` has to be empty and writable for the server: it never writes over a file, and an error while writing stops it.

`scripts/bench/glm54_selection_compare.py` compares the files with the reference's selection
([how](models/glm54.md#which-tokens-the-index-selects)).

`CUTEAFD_DIAG_PEER_WAIT=1` is a private coordinator-only diagnostic for every
family with a two-GPU head split, not a launch configuration key. Pass it through
`wip-cards --arm-env ARM:CUTEAFD_DIAG_PEER_WAIT=1`; the launcher forwards every
`CUTEAFD_DIAG_*` variable to the coordinator unchanged. Each peer exchange then
keeps one 48-byte progress record per flag on each GPU (`max(256, 48 × (slots + 1))`
bytes per exchange per GPU). Every push and wait logs its host issue, and a wait
that times out dumps both ranks' per-flag frontiers before ending the engine.
GLM 5.3, Step-5 and Qwen4 admission charge those records as transport bytes.
GLM Flash admission does not: its records, a few KiB per GPU over the target,
route, context and draft exchanges, come out of the release memory padding
(`MEMORY_PADDING`, 100 MiB by default). The per-issue host logging slows decode,
so leave it off for measurements.

`CUTEAFD_DIAG_STACK_ON_TIMEOUT=1` is a private coordinator-only diagnostic for any
family, not a launch configuration key; pass it through
`wip-cards --arm-env ARM:CUTEAFD_DIAG_STACK_ON_TIMEOUT=1`. A watcher thread dumps every
thread's stack to the coordinator log (`stall stack` lines) in two cases: when a
submission has issued no peer push or wait for 20 s while it is in flight, which
catches a blocked host thread while the stall is still live, and the first time a
peer wait times out on the device. Each line gives the thread's name, scheduler state
and kernel wait channel, plus its return addresses as `module+offset`. Resolve them
offline with `addr2line -f -C -e <module> <offset>` against the sealed slot binaries.
Collection uses a `SIGUSR1` handler that writes into pre-allocated slots; no ptrace
is involved. Unset or any value other than `1`: no thread, no handler, no counters.

## Family support: option values

Attention placement (`ATTENTION_PLACEMENT`; `auto` resolves through the
family's planner and runtime policy):

| Value | V4.1 | V4 | GLM 5.3 / ML4 | GLM Flash | MiMo | Qwen4 | Qwen dense | Kimi K3 | Step-5 | Muse | Inkling | Inkling Mini | Hy4-flash | Hy4 | MiniMax | ERNIE | Ergo | LFM3 | Ling-3.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `auto` (default) | ✓ layers¹ | ✓ context | ✓ context | ✓ context | ✓ heads | ✓ layers | ✓ layers² | ✓ context⁴ | ✓ layers | ✓ heads | ✓ heads | ✓ heads | ✓ context⁵ | ✓ context⁶ | ✓ heads | ✓ layers | ✓ heads | ✓ heads | ✓ layers⁷ |
| `heads` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓⁴ | ✓ | ✓ | ✓ | ✓ | ✓⁵ | ✓⁶ | ✓ | ✗ | ✓ | ✓ | ✓ (one RTX)⁷ |
| `context` | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓⁴ | ✗ | ✗ | ✗ | ✗ | ✓⁵ | ✓⁶ | ✗ | ✓ (two RTX) | ✗ | ✗ | ✗ |
| `layers` | ✗ | ✗ | ✓ (explicit; auto stays context)³ | ✓ (explicit; auto stays context) | ✗ | ✓ | ✓ (two RTX) | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ (two RTX) | ✓ | ✗ | ✗ | ✓ (two RTX)⁷ |

`✓` means the launch path accepts the value; `✗` means it stops with the
family's attention-placement error.

¹ V4.1 `auto` uses `layers` on two GPUs and `heads` on one. Explicit `heads`
uses all 64 heads locally on one GPU or 32 per GPU with replicated KV on two peer GPUs. ² Dense Qwen `auto` retains one whole owner on one RTX;
on two RTX it selects solver-admitted contiguous whole-layer ranges, as does
explicit `layers`. Per-rank native arenas, GDN/KV, prefix marks and lazy decode
graphs remain local; the shared residual-hop mechanism joins the ranges. This
primarily adds memory capacity, not parallel layer compute. Explicit `heads`
and `context` name the missing native sharded exports (#2133), without fallback.
Single-rank graph traces/pins are never borrowed by the two-rank layout. ⁴ Kimi K3 accepts explicit `heads`,
`context` and `layers` for MLA layers on two GPUs; `auto` selects `context`
on two GPUs and retains whole-owned layers on one. KDA stays head-split on
two GPUs, independent of the MLA placement. ⁵ Hy4-flash `auto` selects
`context` (ContextSplit, parity-owned KV/index) for MLA/DSA layers and
head-split for SWA-512 layers on two GPUs, and retains whole-owned layers on
one; explicit `heads` opts into replicated-KV head-split across all layers
(BF16/FP8 KV only on two GPUs).
⁶ Hy4 `auto` selects `context` (ContextSplit, parity-owned DSA KV/index) across
all 78 layers on two GPUs and retains whole-owned layers on one; explicit
`heads` opts into replicated-KV head-split (except BMS on two GPUs);
`layers` refuses.
⁷ Ling-3.3: `auto` retains whole-owned layers (`heads`) on one RTX and selects KDA
head-split with alternating whole MLA layers (`layers`) on two RTX; explicit
`heads` is accepted on one RTX and refused on two RTX, explicit `layers` is
accepted on two RTX and refused on one RTX, and `context` is refused.

Qwen4 MoE accepts explicit `heads` on two RTX GPUs with local or Spark
experts when the coordinator image includes the `qwen4moe2` half-width
programs. The v10.0.0 release image omits them, so its planner rejects
`heads`. Use the original BF16 core, `GQA_KV_CACHE=fp8` or `bf16` and
`DECODE_ROWS` up to 64. Native FITQ 2.0 and compact cores require whole layers.

For Kimi K3, pass the same `--token-select device` (default) or `--token-select host` to `cuteafd plan --layout` and `cuteafd serve-kimi`. Both modes retain a device output and pinned landing at Ready. Device selection also reserves GPU and pinned sampler storage in Growth for the first sampled or masked request.

Token embedding placement (`EMBEDDING`; `cuteafd plan --embedding-placement`):

`cuteafd plan --config` reads `EMBEDDING` unless you pass `--embedding-placement`.

| Value | V4.1 | V4 | GLM 5.3 / ML4 | GLM Flash | MiMo | Qwen4 | Qwen dense | Kimi K3 | Step-5 | Muse | Inkling | Inkling Mini | Hy4-flash | Hy4 | MiniMax | ERNIE | Ergo | LFM3 | Ling-3.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gpu` (default) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `host` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |

Host placement additionally requires an untied embedding/head. Kimi and Muse
keep their admitted GPU embedding: host offload would save 2.19 GiB and
3.08 GiB respectively, but add mapped-PCIe gathers to every token and prefill;
no runtime benefit is qualified for their current fitting layouts. Both plan
and serve refuse it rather than silently planning a GPU table. Step-5 likewise
requires its embedding on the GPU entry owner. The launch-key table records
whether a key is accepted at all, not whether all its values are supported.

`EXPERT_USAGE` has a live adapter only for V4.1, V4, GLM 5.3 / ML4, GLM-5.4, MiMo,
Kimi, Hy4-flash, Hy4, MiniMax and Ling-3.3. Other families reject an explicit key instead of accepting a no-op;
the `/experts` placeholder remains available without telemetry.

### Online swaps and drafting

`EXPERT_SWAP_BOUNDARY=on` (`--expert-swap-boundary on`) keeps the normal automatic
and explicit drafting defaults across GLM-5.3-Flash, GLM-5.4, Hy4-flash, NemoChonk,
Ling-3.3-flash, Qwen4 MoE, and DeepSeek-V4.1-Flash (including default MTP in `serve-nemochonk` and
`DFlash2` / `DFly2` / `dSpark` / `MTP` in `cuteafd plan`). Each draft + verify +
rollback round pins the active resident-expert map snapshot `R_t` so multi-token
verify stays bit-identical to serial single-token decode on that same snapshot `R_t`
(per-step lossless Invariant I), while `#1518` RDMA staging and async GPU repacks
keep running continuously in parallel into unreferenced slots and publish atomically
at the verified step boundary with reader-fenced slot retirement. The `off`, `static`,
and `on` modes share the same drafting defaults. Because independent `on` runs can
observe different wall-clock swap schedules and residency maps, `EXPERT_SWAP_BOUNDARY=on`
with active drafting retains `[UNQUALIFIED_WORK]` on every family but NemoChonk-Flash on 1 RTX + 2 or 4 Sparks (2 only for packages with compact layers), Ling-3.3-flash on 1 RTX + 2 Sparks and DeepSeek-V4.1-Flash on 1 RTX + 3 Sparks until the
`#1520` Step 4 live GPU qualification gate compares real `on`-mode verify against
serial decode on the same frozen snapshot `R_t` (including rejection/rollback and
next-step state).

For DeepSeek V4.1 FITQ 2.0, add `--golden DIR --map-lossless --dspark
--expert-swap-boundary on` to the `v41-golden` native launch options. Use one or
two RTX, one decode lane, Spark peers, at least 12 request slots
(`--concurrency`) and at least 640 prompt tokens in `DIR/tokens.bin`. The check
compares every kept logit row and the committed target state against serial
decode on the same map. Single and four-request runs must each accept and reject
drafts, commit swaps and show a logit change on a different map. Two more
four-request runs change which cached experts the card computes in decode: first
as the check asks, then by the rule that V4.1's server uses on one RTX, as do
those of NemoChonk, Ling-3.3-flash and GLM-5.4. They fail too if that part never
changed alone or never changed a bit. In this check the rule counts the active
requests in the verify step and ignores one-row timings to exclude serial
replays. With two RTX the check also fails if no swap was committed in a layer
of one of the cards. `--map-rows` sets the decode rows per prompt (default 64,
minimum 2). `--output DIR` writes `DIR/result.json`.

With vision enabled, add `--map-image assets/brand/cuteafd-logo.png` (or another
local image) to include the image in the first prompt. At least one grouped
verification round must keep an image draft after shaping and submit both
anchor and draft Engram hints for text requests only. The check counts hint
submissions, without measuring I/O completion or cache hits.

Speculator (`SPECULATOR`):

| Value | V4.1 | V4 | GLM 5.3 / ML4 | GLM Flash | MiMo | Qwen4 | Qwen dense | Kimi K3 | Step-5 | Muse | Inkling | Inkling Mini | Hy4-flash | Hy4 | MiniMax | ERNIE | Ergo | LFM3 | Ling-3.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `off` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (default unless hidden is 5120) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (default on 2 RTX and BMS KV) | ✓ |
| `dflash2` | ✗ | ✗ | ✓ (GLM 5.3 only; default) | ✓ (default) | ✓ (launcher default with a bundled drafter) | ✗ (MoE variant only) | ✗ | ✓ (K3 non-K3.1 targets: default, `lightseekorg/kimi-k3-dflash2`) | ✗ | ✓ (default) | ✗ | ✓ (default) | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ (1 RTX without BMS KV; default) | ✗ |
| `dspark` | ✓ (default) | ✓ (default) | ✓ (Mistral Large 4 only; default) | ✓ | ✗ | ✗ | ✓ (default when hidden is 5120) | ✓ (K3.1 only; default) | ✗ | ✗ | ✓ (default) | ✓ | ✗ | ✗ | ✓ (default) | ✓ (default) | ✓ (default) | ✗ | ✓ (default) |
| `mtp` | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ (default) | ✓ | ✗ | ✓ (default) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `dfly2` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ (default) | ✓ (default) | ✗ | ✗ | ✗ | ✗ | ✗ |

Launcher defaults that use the checkpoint's own drafter become `off` when it has none:
V4, MiMo, Qwen4, Hy4 and Hy4-flash (DFly2 needs `dfly_num_hidden_layers` set to 5).
For an external MiMo drafter, set `SPECULATOR=dflash2` and `SPECULATOR_MODEL_ID`.
With no speculator chosen, direct `cuteafd plan` also defaults MiMo to DFlash2 with
`--drafter-snapshot` or `SPECULATOR_MODEL_ID` in its config. If an external
default drafter is missing, the launch is refused instead: GLM 5.3, GLM Flash,
dense Qwen with hidden size 5120, Kimi K3.1, Muse, Inkling Mini, Ergo, Ling-3.3 and LFM3 on one
RTX. LFM3 on two RTX or with BMS KV pages, where its drafter does not run, and dense Qwen 9B,
which has no supported drafter, stay `off`:
`cuteafd bench` records `spec_lossless` as `skipped` (`no speculator`) and
`spec_lossless_set` as `unsupported` (`no speculator: nothing to check`), and
cards report `speculator none`.

Drafter tensor parallelism (`TP2_DFLASH`) on active two-RTX DFlash2 / DFly2 / bundled ERNIE dSpark layouts:

| Layout | GLM 5.3 / ML4 | GLM Flash | MiMo | Kimi K3 | Muse | Hy4-flash | Hy4 | ERNIE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Two RTX with DFlash2 / DFly2 / dSpark | `on` | `on` | `on` | checkpoint geometry | `on` | `on` | `on` | `on` |
| One RTX or no compatible drafter | `off` | `off` | `off` | `off` | `off` | `off` | `off` | `off` |

Qwen4 unset/`auto` selects native MTP whenever the checkpoint declares its MTP
layer, independent of expert quantization, core view, repository revision or
admitted Spark expert world. The one native layer recursively drafts three
tokens by default; `SPECULATOR_DEPTH` overrides that depth and explicit
`SPECULATOR=off` disables drafting. Multiple checkpoint MTP layers require an
unimplemented executor and refuse precisely; unsupported tensors or native
exports still refuse through the ordinary structural contract. Media-only
Spark layouts still require an available worker and complete encoder admission.
Qwen4 keeps the exact pre-allocation-admitted expert set resident, with no runtime paging.
`RTX_EXPERT_LAYERS=auto` is pool-first on one or two RTX devices, including
Spark-backed layouts: whole routed layers on one RTX, TP2 halves on two, and
the remaining layers on the Sparks. `all` and `N` are exact fit-or-refuse pins;
`--rtx-expert-layers` does not require `--split-device`. Zero onboarded layers
and all-local layouts use the same per-layer executor. By default, two-RTX attention owns
whole layer ranges (`ATTENTION_PLACEMENT=layers`), independent of expert homes.

KV cache keys (values a launch may name today, default first; `✗`: the family
stores no cache of that kind and the key is a launch error naming the keys it
has):

| Key | V4.1 | V4 | GLM 5.3 / ML4 | GLM Flash | MiMo | Qwen4 | Qwen dense | Kimi K3 | Step-5 | Muse | Inkling | Inkling Mini | Hy4-flash | Hy4 | MiniMax | ERNIE | Ergo | LFM3 | Ling-3.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MLA_KV_CACHE` | ✗ | ✗ | `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8` (opt-in), `i4m`, `i4m:i8` (opt-in BMS pages) | `fp8` (default), `bf16`, `i8`, `i4` (NoPE; opt-in), `i4m` (opt-in BMS pages) | ✗ | ✗ | ✗ | `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8` (integer: opt-in) | ✗ | ✗ | ✗ | ✗ | `i8` (default), `bf16`, `fp8`, `i8:i8`, `i4`, `i4:i8` (with `SWA_KV_CACHE`), `i4m`, `i4m:i8` (opt-in BMS pages; two RTX: ContextSplit only) | `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8` (integer: opt-in), `i4m`, `i4m:i8` (opt-in BMS pages; two RTX: ContextSplit only) | ✗ | `i8` (default), `bf16`, `fp8`, `i8:i8`, `i4`, `i4:i8` (opt-in), `i4m`, `i4m:i8` (opt-in BMS pages) | ✗ | ✗ | `fp8` (default), `bf16`, `i8`, `i8:i8`, `i4`, `i4:i8` (opt-in), `i4m`, `i4m:i8` (opt-in BMS pages) |
| `GQA_KV_CACHE` | ✗ | ✗ | ✗ | ✗ | `i8` (default), `bf16`, `fp8`, `i8:i4`, `i4` (opt-in), `i4m`, `i8:i4m` (opt-in BMS pages), `i8:i4mr` (opt-in V-only rotated BMS) | `fp8` (default), `bf16`, `i8`, `i8:i4`, `i4`, `i4m`, `i8:i4m` (opt-in BMS pages); Qwen4 MoE: `fp8` (default), `bf16`, `i8`, `i8:i4`, `i4`, `i4m`, `i8:i4m`, `i4mr` (opt-in rotated BMS; 1–2× RTX, 0–8 Sparks) | `i8` (default), `bf16`, `fp8`, `i8:i4`, `i4`, `i4m`, `i8:i4m` (opt-in BMS pages), `i4mr` (opt-in rotated BMS; 1× RTX Qwen3.8-27B and Qwen3.5-9B only) | ✗ | `fp8` (default), `bf16`, `i8`, `i8:i4`, `i4` (opt-in), `i4m`, `i8:i4m` (opt-in BMS pages) | `i8` (default), `bf16`, `fp8` (opt-in), `i8:i4`, `i4` (opt-in), `i4m`, `i8:i4m` (opt-in BMS pages) | `i8` (default), `bf16`, `fp8`, `i8:i4`, `i4` | `i8` (default), `bf16`, `fp8`, `i8:i4`, `i4`, `i4m`, `i8:i4m` (opt-in BMS pages) | ✗ | ✗ | `fp8` (default), `bf16`, `i8`, `i8:i4`, `i4`, `i4m`, `i8:i4m` (opt-in BMS pages), `i4mr` (opt-in rotated BMS) | ✗ | `i8` (default), `bf16`, `fp8` | `fp8` (default), `bf16`, `i8`, `i8:i4`, `i4`, `i4m`, `i8:i4m` (opt-in BMS pages) | ✗ |
| `SWA_KV_CACHE` | ✗ | ✗ | ✗ | ✗ | `i8` (default), `bf16`, `fp8` | ✗ | ✗ | ✗ | `fp8` (default), `bf16`, `i8` (distinct GQA/SWA opt-in) | `i8` (default), `bf16`, `fp8` (distinct GQA/SWA opt-in) | `i8` (default), `bf16`, `fp8` | `i8` (default), `bf16`, `fp8` | `i8` (default), `bf16`, `fp8` (MLA SWA-512 record; RoPE follows `MLA_KV_CACHE`) | ✗ | ✗ | ✗ | `i8` (default), `bf16`, `fp8` | `fp8` (default), `bf16`, `i8` | ✗ |
| `DRAFT_KV_CACHE` | ✗ | ✗ | `fp8` (default), `bf16`; ML4: `fp8` (default), `bf16`, `i8` (opt-in) | `fp8` (default), `bf16` | `i8` (default), `bf16`, `fp8` | ✗; Qwen4 MoE: `fp8` (default), `bf16`, `i8` | `i8` (default for external dSpark), `bf16` (MTP default), `fp8` | `fp8` (default), `bf16`, `i8` (MLA DFlash2 only; opt-in) | ✗ | `fp8` (default), `bf16`, `i8` (opt-in) | `fp8` (default), `bf16`, `i8` (opt-in) | `fp8` (default), `bf16`, `i8` (opt-in) | ✗ | ✗ | `bf16` (default), `fp8` | `fp8` (fixed) | `fp8` (default), `bf16`, `i8` | `fp8` (default), `bf16`, `i8` (DFlash2 drafter) | `fp8` (default), `bf16`, `i8` |

Unset keys take the family default (there is no `auto`); a fixed cache accepts
its own value spelled out and refuses any other. A value is exactly one of the listed
tokens. `KV_CACHE` is an unknown key: the launcher and `cuteafd plan --config`
refuse it. GQA `i8`, `i8:i4` and `i4` are served for the families the table
lists (MiMo's `i8` is its older symmetric record, FP32 scale per 32 dims; the rest
are K1 v1 per-64 records). A GQA K:V split other than `i8:i4`, `i4` in any windowed
ring (`SWA_KV_CACHE`, windowed `DRAFT_KV_CACHE`) and a non-`bf16` RoPE component of
`bf16`/`fp8` MLA content are refused. GLM Flash serves its
`bf16`, `i8` and `i4` records, Kimi K3 / K3.1 serves opt-in `i8`, `i8:i8`, `i4`,
`i4:i8` and MLA DFlash2 `i8` on qualified setups (refusing `DECODE_ROWS > 64`, 2-RTX
`ATTENTION_PLACEMENT=heads`/`layers`, 1-RTX K3 dense, and K3 `original` BF16 core),
Hy4-flash defaults to `i8`/`i8` and serves four integer pairs (`i8`, `i8:i8`,
`i4`, `i4:i8` with `SWA_KV_CACHE=i8`, where the SWA-512 ring stores `i8` or
`i8:i8` matching `MLA_KV_CACHE`'s RoPE precision) under
`HY4_FLASH_K2_MLA_KV_SERVING`, plus matched `fp8`/`fp8` and `bf16`/`bf16`,
while refusing untested mixed float (`fp8`/`bf16`), mixed integer/non-integer
pairs, 2-GPU `ATTENTION_PLACEMENT=heads` with BMS pages, and 2-GPU DFly2 with `TP2_DFLASH=off`
for integer KV, and Hy4 serves `fp8` (default), `bf16`,
`i8`, `i8:i8`, `i4`, and `i4:i8` (`HY4_K2_MLA_KV_SERVING`, with integer records
limited to 1× RTX whole and 2× RTX ContextSplit or head-split with `TP2_DFLASH=on` or
`SPECULATOR=off`). These Hy4 and Hy4-flash setup limits reflect what has been
tested, not quality scores. GLM 5.3 and ML4 serve `fp8` (default), `bf16`,
`i8`, `i8:i8`, `i4` and `i4:i8` (`cuteafd_core::K2_MLA_KV_SERVING`), and ML4's
`mtp_dspark` ring serves `fp8` (default), `bf16` and `i8`. The integer records' prefix-cache identity is K1's format string
(`i8:bf16`, `i8:i8`, `i4:bf16`, `i4:i8`) with the record's latent and RoPE dims; a
NoPE layer's record is named by its launch's string with RoPE dims 0
(`mla-i8:bf16-v1[512+0]`), not K1's bare NoPE `i8`.

To inspect Ling-3.3 graph usage, run
`scripts/dev/graph-prewarm-from-trace.py --family ling33 --ranks 1 --trace
trace.json --output census.json` on a settled `GRAPH_TRACE` snapshot; it
inventories replays and capture bytes by row bucket (its engine warms every
bucket and has no prewarm list).

`MLA_KV_CACHE=i4m`/`i4m:i8` and `GQA_KV_CACHE=i4m`/`i8:i4m` name the Design B
block-mean (BMS) page formats: K1 `i4` token records plus one `sealkv_i4` mean header
per 16 tokens on every `i4` component (MLA latent; GQA K and V for `i4m`, V for
`i8:i4m`; symmetric INT4 codes with one FP16 scale per head, +0.25 b/v of codes),
so a 64-token page is `64 R + 4 H` bytes: MLA `i4m` 433 B/token (`i4m:i8` 369,
NoPE 305), GQA 8×128 `i4m` 1170 B/token and `i8:i4m` 1665. `GQA_KV_CACHE=i4mr`/`i8:i4mr`
are the same pages for keys and values rotated by the 128-point RHT first (means taken in
the rotated domain): the bytes per token are unchanged, the prefix identity is their own
(`gqa_rows-i4mr-v1`), and rotated and plain halves never mix. MLA has no rotated value. They
parse, and the defaults are unchanged. Every family refuses them until its BMS rollout, except
Muse, Inkling Mini, Step-5 and LFM3 (`GQA_KV_CACHE=i4m`, `i8:i4m`; see family constraints), MiMo (`GQA_KV_CACHE=i4m`, `i8:i4m`, plus V-only rotated `i8:i4mr`; `i4mr` stays refused for 192-dim keys), MiniMax (`GQA_KV_CACHE=i4m`, `i8:i4m`, plus rotated `i4mr`; `i8:i4mr` stays refused), Qwen4 / Qwen4-MoE (`GQA_KV_CACHE=i4m`, `i8:i4m`, plus rotated `i4mr` on 1–2× RTX, 0–8 Sparks Qwen4-MoE; below) and dense Qwen
(`GQA_KV_CACHE=i4m`, `i8:i4m`, plus rotated `i4mr` on 1× RTX Qwen3.8-27B and Qwen3.5-9B only; below), GLM 5.3 / ML4 (`MLA_KV_CACHE=i4m`, `i4m:i8`), GLM-5.4 (the same two, on one RTX; see [GLM-5.4 Serving](#glm-54-serving)), Ling-3.3-flash (the same two, on one RTX or two; see [Ling-3.3-flash Serving](#ling-33-flash-serving)) and GLM Flash (`i4m`; its NoPE records have no
RoPE key), whose launches resolve them and which the key table above lists once the BMS kernels
are exported: until the image's
`PROGRAMS.json` has the record's `_kvi4m`/`_kvi4m_i8` writers, readers and gathers and, per
latent page geometry, SparkInfer's open-page writer, staging seal and launch-row seal
(`glm_mla_bms_open_write_kvi4m_i8`, `glm_mla_bms_seal_kvi4m_i8` and
`glm_mla_bms_seal_from_kvi4m_i8`; ML4 adds `_nope_kvi4m` ones; GLM Flash
`glmf_mla_bms_{open_write,seal,seal_from}_kvi4m`) at SparkInfer's operands, scalars and page geometry, the launch
is refused before any allocation, naming every absent or mismatched program. The GLM 5.3 / ML4
launcher accepts `MLA_KV_CACHE=i4m` and `i4m:i8`, and the GLM Flash launcher `i4m`. On a SparkInfer pin
with the MLA BMS kernels (`mla_bms.py`) the exporter adds, per value, every record writer, reader,
`*_live` twin, partial and gather at the record's tag (ML4's NoPE owners and GLM Flash at `_kvi4m`)
and the three page programs above; GLM Flash's 128-row wide decode gets none. An older pin exports
none of them, so the launch refuses. GLM pages are BMS pages whole (64 records, then 4 headers), Flash's 256-row units hold
four of them, and `ATTENTION_PLACEMENT=context` is refused with BMS pages. GLM 5.3 / ML4 and GLM Flash
prefix marks carry the open page's staged rows (GLM 5.3 / ML4: one request slot's staging, 64 x 512
BF16 per latent owner, 5.0 MiB per GLM 5.3 snapshot), so a hit resumes at its exact frontier. ERNIE (`MLA_KV_CACHE=i4m` or `i4m:i8` on its six MLA-DSA layers), Hy4 (all
DSA layers) and Hy4-flash (its DSA layers only: the SWA-512 ring keeps its `SWA_KV_CACHE` record,
so `i4m` pairs with `SWA_KV_CACHE=i8` and stores `i8` rings, `i4m:i8` stores `i8:i8` rings) accept
these values on their launchers and serve them once the image's `PROGRAMS.json` exports their BMS
kernels (SparkInfer Wave E): until then `cuteafd plan`, the launcher and serve refuse them with
"`<family>` MLA_KV_CACHE=`<value>` needs BMS kernels this build does not export", listing the
absent programs. Their writers are the family's BF16 latent
pre-pass then the shared MLA open-page writer (`<prefix>_mla_bms_open_write_<tag>`), which stages
one open page per request slot and layer; a page seals from that staging
(`<prefix>_mla_bms_seal_<tag>`) or, when a prefill unit holds it whole, from the launch's own latent
rows (`<prefix>_mla_bms_seal_from_<tag>`), and the seal list (`kv bms seal list`, 16 B an entry as
for the GQA families) is charged beside the staging. Every MLA family binds these three programs
through one shared check of their operands, scalars and page geometry. Their readers decode the
pages: ERNIE's sparse MLA-DSA reader `ernie55_mla_attention_<tag>` attends the same DSA index
top-k selection as its record readers; Hy4's paged DSA reader is `<prefix>_mla_dsa_decode_<tag>`,
and its DFly2 recall gather `<prefix>_draft_gather_<tag>` copies open pages' records and re-encodes
sealed pages' rows as self-contained K1 `i4` records for the drafter's own flat pack and attention
(`<prefix>_mla_rank_norm_pack_<tag>`, `<prefix>_draft_attention_<tag>`). On a pin with these
kernels the exporter adds exactly the programs a launch loads (ERNIE's pre-pass per KV-A stride,
`ernie55_mla_bms_latent[_s640]`; Hy4 and Hy4-flash `hy4_`/`hy4f_` and two-RTX `hy42_`/`hy4f2_` ones, the
latter adding ContextSplit's partial readers `<prefix>_mla_dsa_partial_<tag>_h*` and page gather
`<prefix>_paged_staging_gather_kv_<tag>`), with no
`*_live` twins, so `DECODE_GRAPH_BUCKETS=auto` keeps a BMS launch exact-row; an older pin exports
none, so the launch refuses. Prefix marks carry each slot's staged open page (rows past the mark
zeroed), so restores and host offload are exact. ERNIE BMS also runs with
`ATTENTION_PLACEMENT=context` on two RTX: a layer's owner writes, stages and seals its pages in
both parity banks (the peer's by P2P), its prefill gathers whole pages with their headers
(`ernie55_context_gather_<tag>`) and each rank's decode partial reads its own pages
(`ernie55_context_partial_<tag>`). Hy4 and Hy4-flash BMS on two RTX run ContextSplit (the default
`ATTENTION_PLACEMENT`; `heads` and `layers` are refused): each GPU holds and seals
its parity pages, a gathered prefill writes and seals a logical copy of the pages in each GPU's
staging and commits the pages it opened whole, and a call resuming inside a page first copies that
page's staged rows to the other GPU, whose gather of the page the owner waits for before it writes
the page; a mark keeps the open page's rows on its owner only. BMS launches never pack prefill
calls, and a call resuming mid-page runs that page's rows as its own first unit. GLM 5.3 / ML4 and
GLM Flash serve their BMS pages (unqualified until the #419 hardware gates pass) in one setup: one
GPU holding every attention layer, decode without CUDA graphs (`DECODE_GRAPHS` is turned off;
`DECODE_GRAPH_BUCKETS=on` is refused), `PREFILL_WAVES=1`, no drafter (`SPECULATOR=off`: prefill
taps are not yet aggregated per BMS unit), `MAX_SEQUENCES` at most 64 (one open-page staging slot
per request) and `DECODE_ROWS` at most 64; every other setup is refused at engine startup naming
it, after any absent or mismatched program. Their fused record writers stage each request's open
page and the two seals run around each latent layer's attention (ML4 seals a shared latent's final
page after its last reader) and after every decode commit. MiMo, Muse and MiniMax (`GQA_KV_CACHE`)
size, admit and seal them (table below) and serve them once their build exports the BMS kernels:
until then a launch naming one fails closed before any allocation, naming the programs
`PROGRAMS.json` lacks. The MiMo launcher accepts `GQA_KV_CACHE=i4m`, `i8:i4m`, and opt-in V-only rotated `i8:i4mr`
(full layers only, `DECODE_ROWS <= 64`, default `i8` unchanged; `SWA_KV_CACHE` and the drafter keep their own values;
full K+V `i4mr` stays refused because 192-dim keys do not divide 128), and the MiniMax launcher accepts
`GQA_KV_CACHE=i4m`, `i8:i4m`, and opt-in rotated `i4mr` (every layer, `DECODE_ROWS <= 64`, default `fp8` unchanged;
`i8:i4mr` stays refused). On a SparkInfer pin with their BMS kernels the exporter
adds, per value, MiMo's full-layer writer `{family}_full_qkv_post_kv_i4m` / `_kv_i8_i4m` / `_kv_i8_i4mr`, both
readers `{family}_full_attention_kv_{i4m,i8_i4m,i8_i4mr}_{decode,prefill}_m{rows}` and both seals
`{family}_bms_seal_kv_i4m` and `{family}_bms_seal_from_kv_i4m` (`_kv_i8_i4m` likewise; `i8:i4mr` reuses the base
`_kv_i8_i4m` sealers and charges `rht128-sign-tables`, 2,304 B on Flash 9 full layers / 2,560 B on Pro 10 full layers)
for every MiMo program family (`mimop` on one RTX, `mimop2` per GPU of a head split; also the Flash geometries),
and MiniMax's plane writer `minimax_kv_pack[_h2]_kv_{i4m,i8_i4m,i4mr}`, its decode and extend readers
`minimax_attention_{decode,extend}[_h32]_kv_{i4m,i8_i4m,i4mr}` (no `_m128` reader) and both seals
`minimax[_h2]_bms_seal[_from]_kv_i4m` (`_kv_i8_i4m` likewise; `i4mr` reuses the base `_kv_i4m` sealers and charges
`rht128-sign-tables`, 30,720 B across 60 layers / 15,360 B per 30-layer Layers rank). Both `i4mr` and `i8:i4mr`
append their `/rht128=` digest to `PrefixIdentity` so rotated and unrotated snapshots never cross-restore. An older pin exports none of
them, so the launch refuses. MiMo BMS writers and readers have no `*_live` twins, so
`DECODE_GRAPH_BUCKETS=auto` keeps a BMS launch exact-row (`DECODE_GRAPH_BUCKETS=on` is refused). Muse's launcher accepts `GQA_KV_CACHE=i4m` and `i8:i4m` (full layers
only; `SWA_KV_CACHE` keeps its own value), and its exporter adds, on a SparkInfer pin with the
Muse BMS kernels, per value and coordinator prefix (`muse_` on one RTX, `muse2_` per GPU of a
head-split pair) the full layers' writer `qk_norm_nope_full_kv_i4m` / `_kv_i8_i4m`, both
readers `attention_full_{prefill,decode}_kv_i4m` / `_kv_i8_i4m` (single-split decode, like the
other unqualified integer formats) and both seals `bms_seal_kv_i4m` and `bms_seal_from_kv_i4m`
(`_kv_i8_i4m`). An older pin exports none of them, so the launch refuses. Kimi K3/K3.1 also refuse both BMS values until the upstream
readers, fused rank-norm writers, ContextSplit page commits and exact staging/prefix
lifecycle are integrated and qualified. `SWA_KV_CACHE` and `DRAFT_KV_CACHE` refuse
`i4m` and `i4mr` as unknown values. A BMS launch verifies at most `63 - p mod 64` drafts at
position `p` (no verify window crosses a page end), seals each page once when it
fills, charges its open-page staging as `kv bms open pages`, and its prefix identity
is its own (`i4m:bf16`, `gqa_rows-i4m-v1`), so BMS and K1 snapshots never cross-restore.

LFM3 `GQA_KV_CACHE=i4m` and `i8:i4m` (opt-in; default `fp8` unchanged; rotated `i4mr`/`i8:i4mr`
remain refused) page its six full-attention GQA layers as 64-token BMS pages: `38,016` B/page
(`i4m`, 64 × 560 B records + 4 × 544 B `sealkv_i4` headers) and `53,312` B/page (`i8:i4m`,
64 × 816 B + 4 × 272 B) on 1× RTX TP1 (4 KV heads × 128), or `19,584` B/page (`i4m`) and
`27,200` B/page (`i8:i4m`) per rank on 2× RTX TP2 (2 KV heads × 128 per GPU). Each rank charges
its named Option (a) owners (`kv bms open pages`, `kv bms launch rows`, `kv bms seal list`), binds
`lfm3_tp{1,2}_{qkvg_post_full,full_gated}_{i4m,i8_i4m}` plus the r5 dual sealers
`lfm3_tp{1,2}_bms_seal{,_from}_kv_{i4m,i8_i4m}`, keeps exact-row CUDA decode graphs (no `*_live`
BMS twins; `DECODE_GRAPH_BUCKETS=on` is refused and `auto` stays exact-row), disables packed
prefill, and tags snapshots with `lfm3_gqa_shortconv_bms_v1` so BMS and K1/FP8 prefix marks never
cross-restore. Sliding-window rings keep `SWA_KV_CACHE` (`fp8` default; `i4`/`i4m`/`i4mr` refused),
and `DECODE_ROWS > 64` remains refused.

`GQA_KV_CACHE` BMS values by family, served once the family's BMS kernels are exported
(RHT-128 needs every rotated dim to be a multiple of 128):

| Value | MiMo | Muse | MiniMax | Step-5 | LFM3 |
| --- | --- | --- | --- | --- | --- |
| `i4m` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `i8:i4m` | ✓ | ✓ | ✓ | ✓ | ✓ |
| `i4mr` | ✗ (K dim 192) | ✗ (head dim 64) | ✓ | ✗ (head dim 192) | ✗ (unrolled) |
| `i8:i4mr` | ✓ (V dim 128) | ✗ (head dim 64) | ✓ | ✗ (head dim 192) | ✗ (unrolled) |

P3-C integer and split full/SWA formats are unlocked for MiMo, Step-5 and Muse (defaults: MiMo legacy signed per-32 `i8` full/SWA and `i8` draft; Step-5 `fp8`/`fp8`; Muse `i8`/`i8` and `fp8` draft). The asymmetric K1/K3 per-64 integer layouts remain distinct from MiMo's shipping signed per-32 `i8` target record. Step-5 and Muse select full-attention GQA (`bf16`, `fp8`, `i8`, `i8:i4`, `i4`) and sliding SWA (`bf16`, `fp8`, `i8`) independently; MiMo DFlash2 defaults to `DRAFT_KV_CACHE=i8` (`fp8` and `bf16` remain selectable) and Muse DFlash2 accepts opt-in `DRAFT_KV_CACHE=i8`. Windowed sliding-window rings (`SWA_KV_CACHE=i4`) and MiMo/Muse windowed drafter rings (`DRAFT_KV_CACHE=i4`) remain strictly refused. Step-5 native MTP still follows its existing cache rather than an independent drafter key. Selecting a K3 integer format requires its exported `--p3c-k3-kv` programs and fails closed if absent without affecting other formats.

Step-5 `GQA_KV_CACHE=i4m` and `i8:i4m` page its CSA layers' K and V planes as BMS pages:
each BMS plane page holds 64 unchanged K1 `i4` records, then four 400-B `sealkv_i4`
headers (4 KV heads × 192), so a BMS plane costs 25 B per token more than its K1 `i4`
plane (`i8:i4m` keeps a plain `i8` K plane). Each CSA rank also charges its open-page staging
(`kv bms open pages`: 64 rows × 1,536 BF16 channels = 192 KiB per sequence and CSA layer for
`i4m`, 96 KiB for `i8:i4m`; 69 MiB for 16 sequences over all 23 CSA layers of `i4m`), the
`kv bms seal list` and the `kv bms launch rows` (one prefill unit), and every prefix mark
carries the open-page segment of its rank's CSA layers. SWA and native-MTP rings keep
their own records and refuse BMS values, and `i4mr`/`i8:i4mr` are refused because 192-dim
heads are not whole 128-point RHT blocks. A BMS launch prefills every request alone (no
packed prefill). Step-5 serves these values once its build exports
`step5_csa_attention_kv_i4m` / `step5_csa_attention_kv_i8_i4m` and both seals of its value,
`step5_bms_seal_kv_i4m` and `step5_bms_seal_from_kv_i4m` / `step5_bms_seal_kv_i8_i4m` and
`step5_bms_seal_from_kv_i8_i4m`; until then a launch naming one fails closed before any
allocation, naming the programs `PROGRAMS.json` lacks. The Step-5 launcher accepts
`GQA_KV_CACHE=i4m` and `i8:i4m` (`SWA_KV_CACHE` keeps its own value). On a SparkInfer pin with
the Step-5 BMS kernels the exporter adds exactly those programs to the 64-head `step5` family
(CSA never head-splits, so `step52` has none) plus the readers' `*_live` twins; the plane
writers are the K1 `step5_pack_int_kv_plane_{i8,i4}`. An older pin exports none of them, so
the launch refuses. Ergo stores no 4-bit KV at all
(full and SWA layers take `bf16`, `fp8`, `i8`), so it refuses every BMS value.

Qwen4 sparse GQA (`fp8` default), dense Qwen full GQA (`i8` default), Inkling Small and Mini global GQA (`i8` default), and MiniMax page-plane attention (`fp8` default) support `GQA_KV_CACHE=bf16|fp8|i8|i8:i4|i4`. The Qwen4 (`qwen4`/`qwen4_moe`) and dense Qwen (`qwen3_5`/`qwen3_8`) launchers also accept opt-in unrotated BMS `GQA_KV_CACHE=i4m` and `i8:i4m`, the `qwen4_moe` launcher additionally accepts opt-in rotated BMS `GQA_KV_CACHE=i4mr` across `1..=2` RTX and `0..=8` Sparks (`DECODE_ROWS <= 64`, `SPECULATOR=auto` resolving `dflash2` on 0-Spark layouts and `off` with Sparks, or explicit `dflash2`/`off`, `DECODE_GRAPH_BUCKETS != on`), and the dense Qwen launcher additionally accepts opt-in rotated BMS `GQA_KV_CACHE=i4mr` for `1× RTX` Qwen3.8-27B and Qwen3.5-9B (`DECODE_ROWS <= 64`, `SPECULATOR=off|dspark`; defaults unchanged: Qwen4 `fp8`, dense Qwen `i8`; `2× RTX` dense Qwen, other dense widths, `qwen4` FlashNext `i4mr`, and `i8:i4mr` everywhere remain refused): each 64-token page holds 64 K1 records followed by four `sealkv_i4` block-mean headers (38,016 B for `i4m`/`i4mr` and 53,312 B for `i8:i4m` on Qwen4's 2 KV heads × 256; 74,880 B for `i4m`/`i4mr` and 106,560 B for `i8:i4m` on dense Qwen's 4 KV heads × 256), each full-attention rank charges its named Option (a) owners (`kv bms open pages`, `kv bms launch rows`, `kv bms seal list`, `kv bms staging slots`, plus `rht128-sign-tables` = 5,120 B total across Qwen4-MoE's 10 full layers split by global HF `layer_idx` across 1 or 2 RTX ranks, 4,096 B on `1× RTX` Qwen3.5-9B `i4mr`, and 8,192 B on `1× RTX` Qwen3.8-27B `i4mr`), prefix marks include the open-page segment (and `i4mr` appends its `/rht128=` digest to `PrefixIdentity` so rotated and unrotated snapshots or differing 1×/2× RTX splits never cross-restore), packed prefill is disabled, and `DECODE_ROWS > 64`, `i8:i4mr`, `DECODE_GRAPH_BUCKETS=on` with BMS, and native MTP with BMS (RFC #402 C2) are refused. On a SparkInfer pin with their BMS kernels, the exporter adds per value (`tag` = `i4m` or `i8_i4m`) the exact five programs each runtime binds: `{qwen4,qwen4moe}_attn_post_kv_{tag}`, `{qwen4,qwen4moe}_sparse_gqa_kv_{tag}_m{64,4096}` (no `_m128`), and `{qwen4,qwen4moe}_bms_seal[_from]_kv_{tag}` for Qwen4 / Qwen4-MoE (extending the Qwen4-MoE union ProgramKit coordinator core inventory from 46/74 to 56/84 programs, plus 3 `i4mr` programs `qwen4moe_attn_post_kv_i4mr` and `qwen4moe_sparse_gqa_kv_i4mr_m{64,4096}` reusing the base `qwen4moe_bms_seal[_from]_kv_i4m` sealers), and `{qwen35,qwen38}_attn_post_kv_{tag}`, `{qwen35,qwen38}_full_gqa_kv_{tag}_m{64,4096}` (single-split, no `_m128`), and `{qwen35,qwen38}_bms_seal[_from]_kv_{tag}` for dense Qwen; `1× RTX` Qwen3.8-27B and Qwen3.5-9B `i4mr` bind `{qwen38,qwen35}_attn_post_kv_i4mr` and `{qwen38,qwen35}_full_gqa_kv_i4mr_m{64,4096}` while reusing the base `{qwen38,qwen35}_bms_seal[_from]_kv_i4m` sealers. An older pin exports none of them, so launches fail closed before weight loading with `BmsKernelsNotExported` naming every absent export. Qwen4 / Qwen4-MoE BMS entries have no `*_live` twins, so `DECODE_GRAPH_BUCKETS=auto` keeps a BMS launch exact-row. Inkling's sliding-window banks independently support `SWA_KV_CACHE=i8|bf16` (`i8` default for both Small and Mini). Programs for these layouts are included when building each family. The selected native reader and writer must match the cache's physical record and route. Qwen4's native MTP follows its target. Dense Qwen external dSpark defaults to `DRAFT_KV_CACHE=i8` (`bf16` and `fp8` remain selectable), and Inkling Small and Mini accept opt-in `DRAFT_KV_CACHE=i8`. Each K or V plane stores unsigned 8-bit codes followed by one FP16 scale and one unsigned zero point per 64 elements per head. Each token’s plane is padded to 16 bytes. For eight 128-dimensional KV heads this uses 1,072 bytes per plane and 2,144 bytes per token per layer. Dense Qwen MTP defaults to `bf16` (accepting `bf16` or `fp8`, refusing `i8`) and MiniMax dSpark uses BF16 (default) or FP8 draft KV. Explicit non-default choices use the settings-only preflight before restart.

Equivalent spellings are one choice: launch argv, logs, report settings and cards
record the canonical form (`fp8:bf16` is `fp8`; for GQA and MiMo `i8:i8` is `i8`,
while for MLA `i8:i8` is its own record with an `i8` RoPE key and `i8:bf16` is
`i8`), and prefix-cache identity follows the physical layout, so today's formats
keep their identities.
V4.1 and V4 fix their cache formats and take none of these keys.
Muse `GQA_KV_CACHE=fp8` (with `SWA_KV_CACHE=fp8`) stores native E4M3 payloads
with per-token/per-head FP32 K/V scales on both full and sliding layers.
Muse FP8 passes absolute fidelity but fails paired quality and C1 default bars;
it remains opt-in (measurements in the performance-levers table). GLM families, Muse, Kimi block dSpark and Inkling expose independent `DRAFT_KV_CACHE`
with an FP8 default. MiMo DFlash2 and dense Qwen external dSpark default to `i8`;
dense Qwen native MTP and MiniMax default to BF16. See the per-family
format table above for the supported drafter modes.

Inkling (Small and Mini) defaults to `GQA_KV_CACHE=i8` and `SWA_KV_CACHE=i8`. Both accept `bf16` and `fp8` independently. Global layers also accept `i8:i4` and `i4`. Mini’s optional `i4m` and `i8:i4m` global pages require `SWA_KV_CACHE=i8`. FP8 records hold 2,048 E4M3 payload bytes
and 16 per-head FP32 K/V scales. A row occupies 2,112 bytes across all heads, versus 4,096 bytes in BF16 and 2,144 bytes in `i8`. Convolution
marks stay FP32. Tail copies include the scales byte-exactly.

Media:

For Kimi K3 / K3.1, Step-5, Inkling, MiniMax, and NemoChonk, `VISION=auto` admits
the checkpoint's bundled still tower when present and supported by joint placement
without reducing the KV pool below `KV_MIN_TOKENS` (Spark-first with RTX
fallback). If the tower is absent or cannot be admitted, auto leaves it unloaded;
explicit `VISION=off` always selects text-only operation.

| Key | V4.1 | V4 | GLM 5.3 / ML4 | GLM Flash | MiMo | Qwen4 | Qwen dense | Kimi K3 | Step-5 | Muse | Inkling | Inkling Mini | Hy4-flash | Hy4 | MiniMax | ERNIE | Ergo | LFM3 | Ling-3.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `VISION` | ✓ (`rtx`/`spark`; pin `rtx:0` or, with two RTX, `rtx:1`) | ✓ | ✓ | ✓ (`auto` needs a template that can mark images) | ✓ | ✓ | ✓ (`auto`/`off`; auto starts none) | ✓ (`auto`: bundled tower if admitted) | ✓ (`auto`: bundled tower if admitted) | ✓ | ✓ (`auto`: bundled tower if admitted) | ✓ (`auto`/`rtx`/`off`; bundled PE-Lang) | ✓ | ✓ | ✓ (`auto`: bundled tower if admitted) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (text only so far) |
| `AUDIO` | `off` (default; no tower) | `auto`/`off` | `auto`/`off` | `auto`/`off` | `auto`/`off` | `auto`/`off` | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) | `auto`/`off` (auto starts none) |

## Family support: launch keys

Every key the launcher knows, checked against each launch path's real
accept/refuse behaviour. `✓` means the family's config validation accepts it;
`✗` means the launch stops with `unused configuration key: KEY` (exit 2).
`SPARK_<rank>_*` covers ranks 0–7. In the combined GLM 5.3 / ML4 column,
`CORE_VIEW` is accepted for both families. ML4 original keeps its native E4M3
weights and F32 block-128 scales; only `original` is accepted because its
original core is already FP8, not an MC publication. In the
`DECODE_GRAPH_BUCKETS` row, a plain `✓` marks a family qualified for zero-waste
decode-graph buckets (`auto` turns them on in its qualified scope); `✓ (wired)`
marks a family whose `on` captures buckets while `auto` stays exact-row outside
its measured profile; `✓ (exact rows)` marks a family that keeps exact-row
graphs: it accepts `auto` and `off`, and the launcher and serve both refuse `on`;
`✓ (buckets only)` marks a family whose graphs are recorded per row bucket and
nothing else: it accepts `auto` and `on`, and `off` is refused with `DECODE_GRAPHS=on`.

| Key | V4.1 | V4 | GLM 5.3 / ML4 | GLM Flash | MiMo | Qwen4 | Qwen dense | Kimi K3 | Step-5 | Muse | Inkling | Inkling Mini | Hy4-flash | Hy4 | MiniMax | ERNIE | Ergo | LFM3 | Ling-3.3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Identity** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `MODEL_ID` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `MODEL_REVISION` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `FAMILY` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SERVED_MODEL_ID` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `INSTANCE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `WIP_INSTANCE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `WIP_ROOT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `WIP_BUILD_SEED` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **Placement** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `RTX_GPUS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `COORDINATOR_GPUS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `COORDINATOR_SPLIT` | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_COUNT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_HOSTS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_<rank>_HOST` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_<rank>_LANE_A` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_<rank>_LANE_B` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `EXPERT_BACKEND` | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `RTX_EXPERT_LAYERS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `RTX_EXPERT_PEER` | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `EXPERT_SWAP_BOUNDARY` | ✓ (FITQ 2.0 packages) | ✗ | ✗ | ✓ (FITQ 2.0 packages) | ✗ | ✗ (MoE variant only) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ (FITQ 2.0 packages) | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| `EXPERT_PREFILL_ON_CARD` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| `EMBEDDING` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `EXPERT_PORT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `HOST_ISA` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `RDMA_BOND_BALANCE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `MAPPED_SCALE_PRELOAD_GIB` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `ENGRAM_WARM` | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `ENGRAM_PLACEMENT` | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `ENGRAM_MODEL_ID` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `ENGRAM_MODEL_REVISION` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `CUDA_MODULE_LOADING` | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `SPARK_INTAKE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `MIMO_WEIGHT_POLICY` | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Memory and pools** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `KV_TARGET_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `KV_MIN_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `KV_MAX_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GPU_MEMORY_CAP` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_MEMORY_CAP` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GPU_RESERVE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `MEMORY_PADDING` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GRAPH_NODE_PADDING` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_RESERVE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_CARVEOUT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GRAPH_DISABLE_LOW_MEM` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GRAPH_PREWARM` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GRAPH_DONOR_ALWAYS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GRAPH_DONOR_COLD_LAG` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GPU_GRAPH_RESERVE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GPU_GRAPH_RESERVE_EXTRA` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |
| `GPU_GRAPH_RESERVE_EXTRA_CAP` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |
| `SPARK_GRAPH_RESERVE` | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GRAPH_TRACE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `FAMILY_RESERVE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `KV_POOL_SIZE` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `POOL_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `HOST_CACHE_BYTES` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `HOST_CACHE_PLACEMENT` | ✓ | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) | ✓ (`auto`/`local`) |
| `KV_TIER` | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (spark, spark-ddr5, host-ddr5) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (spark, spark-ddr5, host-ddr5) | ✓ (spark, spark-ddr5, host-ddr5) | ✓ (spark, spark-ddr5, host-ddr5) | ✓ (off only) | ✓ (off only) | ✓ (host-ddr5) | ✓ (spark, spark-ddr5, host-ddr5) |
| **Attention and KV** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `CORE_VIEW` | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `ATTENTION_PLACEMENT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `ATTENTION_PLAN_ROWS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `ATTENTION_PRECISION` | ✓ (`fp8` resolves to `bf16`) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `MAX_CONTEXT_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `MAX_OUTPUT_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `MLA_KV_CACHE` | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ |
| `GQA_KV_CACHE` | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ | ✓ | ✗ |
| `SWA_KV_CACHE` | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ |
| `DRAFT_KV_CACHE` | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ (MoE variant only) | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PREFIX_CACHE_ENTRIES` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PREFIX_CACHE_MARK_MIB` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PREFIX_DRAFT` | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ (MoE variant only) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ |
| `PREFIX_PARTIAL` | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ |
| `PREFIX_POINT_BOUNDARIES` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GLM5_FLASH_PREFIX_MARKS` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_KDA_STATE` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_INDEX_CACHE` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `DECODE_ROWS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `DECODE_LANES` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `DECODE_SHARE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `DECODE_GRAPHS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `DECODE_GRAPH_BUCKETS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (exact rows) | ✓ | ✓ | ✓ | ✓ | ✓ (wired) | ✓ (wired) | ✓ | ✓ | ✓ | ✓ | ✓ (wired) | ✓ (buckets only) |
| `KV_DECODE_RESERVE_CHUNK` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `KV_RESERVE_DRAIN_BUFFER` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **Speculation** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `SPECULATOR` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPECULATOR_MODEL_ID` | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ (MoE variant only) | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ |
| `SPECULATOR_MODEL_REVISION` | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ (MoE variant only) | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ |
| `SPECULATOR_DEPTH` | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `DRAFT_LENGTH` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `DRAFT_CONTEXT_WINDOW` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `SPECULATOR_FP8` | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ |
| `DRAFT_POLICY` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `DRAFT_CONTEXT_SLOTS` | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `DRAFT_SEQUENCES` | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `SPECULATION_TRACE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GLM5_FLASH_DRAFT_LINEAR` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Prefill** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `PREFILL_PACKING` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PREFILL_BATCH_TOKENS` | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `PREFILL_ROWS` | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PREFILL_WAVES` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PREFILL_SPAN_ROWS` | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ |
| `TARGET_HEAD` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `FP8_PREFILL` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `EXPERT_INPUT` | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `EXPERT_PARTIAL_BF16_MAX_ROWS` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_EXL3_SCHEDULE` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_EXL3_WORKER_PATH` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_EXL3_ROUTE_DUMP` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_REPLAY_RECORDS` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Media** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `VISION` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `AUDIO` | ✓ (`off` only) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `VISION_REPLICAS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ |
| `VIDEO_BURST` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `MEDIA_CACHE_BYTES` | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ |
| `MEDIA_FEATURES_DIR` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `AUDIO_FEATURES_DIR` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `CHAT_TEMPLATE_FROM` | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Precision** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `EXL3_DECODE` | ✓ (MUL1 routed opt-in, FITQ 2.0 planning only) | ✗ | ✗ | ✓ (FITQ 2.0 packages) | ✗ | ✗ (MoE variant only) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ (FITQ 2.0 packages) | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| `EXL3_PREFILL` | ✓ (EXL3 experts, FITQ 2.0 planning only) | ✗ | ✗ | ✓ | ✗ | ✗ (MoE variant only) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ (FITQ 2.0 packages) | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| `FITQ2_NATIVE_NON128` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| `ERGO_EXPERT_ACTIVATIONS` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| `ERGO_EXPERT_INPUT` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| `ERGO_SPARK_EXL3` | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| `V41_FP8_HEAD` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `FP8_SCALES` | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `L2_PREFETCH` | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `QWEN_FP8_DECODE` | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `QWEN_FP8_HEAD` | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `MIMO_FP8_HEAD` | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `MIMO_FP8_O_PROJ` | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_FP8_HEAD` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_KDA_FP8` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_KDA_SPLIT` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `GLM5_FLASH_TARGET_HEAD` | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `TP2_ATTENTION` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `TP2_QUERY_PROJECTION` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `TP2_OUTPUT_PROJECTION` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `TP2_DSPARK_EXPERTS` | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `TP2_DFLASH` | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ |
| **Concurrency and serving** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `ADDR` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `CONCURRENCY` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `HTTP_QUEUE_DEPTH` | ✓ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `HTTP_QUEUE_WAIT_MS` | ✓ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `API_KEY_FILE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `ENABLE_BENCH` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `GATEWAY` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_DEVICE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_LFM3` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (off only) | ✓ |
| `SIDECAR_LFM3_REVISION` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (off only) | ✓ |
| `SIDECAR_LFM3_SPECULATOR` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (off only) | ✓ |
| `SIDECAR_LFM3_POOL_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (off only) | ✓ |
| `SIDECAR_LFM3_MAX_CONCURRENT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (off only) | ✓ |
| `SIDECAR_LFM3_PREFILL_CHUNK` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (off only) | ✓ |
| `SIDECAR_LFM3_GPU` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (off only) | ✓ |
| `SIDECAR_LFM3_ALIAS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (off only) | ✓ |
| `SIDECAR_ASR` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_ASR_REVISION` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_ASR_POOL_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_ASR_MAX_NEW_TOKENS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_ASR_GPU` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_ASR_ALIAS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_TTS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_TTS_REVISION` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_TTS_GPU` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_TTS_DEFAULT_VOICE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SIDECAR_TTS_ALIAS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `ELASTIC_VMM` | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) |
| `ELASTIC_VMM_SLAB_MIB` | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) |
| `SIDECAR_PREFIX_FLOOR` | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) |
| `SIDECAR_STAGE_TIMEOUT_MS` | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) |
| `ELASTIC_VMM_MIN_DWELL_MS` | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) |
| `ELASTIC_VMM_IDLE_EVICT_MS` | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) | ✓ (off only) |
| `USAGE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `EXPERT_USAGE` | ✓ | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ |
| `CONSOLE_ASSETS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `CONSOLE_TEXT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `HOST_WAIT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `IDLE_PARK_SECONDS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `THERMAL` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `LOOP_ABORT_RUN` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `LOOP_ABORT_COPIES` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `LOOP_FAST_SPAN` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `LOOP_FAST_COPIES` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROBE_DUMP_ROOT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `COORDINATOR_DOCKER_INFERENCE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `COORDINATOR_DOCKER_DEV` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `SPARK_EXPERT_DOCKER_INFERENCE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `SPARK_EXPERT_DOCKER_DEV` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `SPARK_PREFILL_REPLY_FORMAT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `SPARK_DECODE_REPLY_FORMAT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `SPARK_REPLY_TRANSFORM` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| **Profiling** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| `PROFILE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_DIR` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_NCU_KERNEL` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_NCU_COUNT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_NCU_SET` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_NCU_SKIP` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_NSYS_GPU_METRICS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_NSYS_CPU` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_NSYS_GRAPH_TRACE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_NSYS_ROOT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `PROFILE_EXPERT_INPUT_SAMPLE` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `PROFILE_EXPERT_ROUTE_WEIGHTS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `PROFILE_SPARK` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `PROFILE_SPARK_RANKS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `PROFILE_SPARK_NCU_KERNEL` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `PROFILE_SPARK_NCU_COUNT` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `PROFILE_SPARK_NCU_SET` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `PROFILE_SPARK_NCU_SKIP` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `PROFILE_SPARK_NSYS_GPU_METRICS` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |

MiniMax one-RTX accepted keys and retained qualification gates are listed in
[MiniMax Serving](#minimax-serving); its family column is listed separately until
two-RTX serving qualification completes (#1856).

`cuteafd plan --config FILE` and the launcher share deterministic GLM Flash index,
replay and draft-linear defaults. Plan reports `resolved_settings` with explicit,
config or auto-rule provenance, plus `planning_inputs` identifying simulated or
explicit device capacity and estimated runtime owners. Direct serving and
`cuteafd plan` default `--coordinator-weight-budget-gib` to the coordinator
capacity (`--gpu-memory-cap` or the RTX PRO 6000 total of 94.97 GiB without a
card sample). The launcher passes Qwen occupancy as an explicit adjusted
capacity. Explicit weight ceilings override that derivation. For ERNIE this
per-RTX limit covers packed target, dSpark and locally resident expert weights.
The shared planner reserves the KV pool before selecting optional expert layers.
An explicit layer count that exceeds the weight limit refuses placement.

Kimi DFlash2 planning resolves the configured external drafter snapshot and
defaults its weights to FP8, as the launcher does. MiMo defaults to DFlash2 when
the checkpoint bundles a `dflash/` drafter (or, in direct planning only, one is configured), including MC
views and renamed snapshots; otherwise it defaults off. Drafter packing validates
actual FP8 matrix alignment, not the target family name. Explicit MTP defaults
to one stage. These settings
are resolved in Rust for both config planning and launching. MiMo plan uses
`--gqa-kv-cache i8|bf16|fp8|i8:i4|i4` for its full-attention records and
`--swa-kv-cache i8|bf16|fp8` for its sliding and native-MTP rings, matching the launcher's `GQA_KV_CACHE` and
`SWA_KV_CACHE`. Every family's plan takes the KV cache key flags its serve command
takes (`--mla-kv-cache`, `--gqa-kv-cache`, `--swa-kv-cache`, `--draft-kv-cache`)
and refuses one for a kind of cache the family does not store.

### Qwen4 MoE admission

Qwen4 MoE FITQ 2.0 uses one prefill wave of up to 4,096 rows when all
expert layers run on RTX, including launches with a Spark dedicated to a
sidecar. With remote expert layers the default is three waves of 2,752 rows.
For a bundled FITQ 2.0 vision tower, `VISION=auto` tries Spark expert workers
first, then RTX, then text only. `VISION=spark` requires the requested
`VISION_REPLICAS` to fit on distinct expert workers. `VISION=spark:N` also
pins the first copy to worker N. A sidecar-only Spark cannot host the tower.

Qwen4 MoE admits every supported shape through the shared planner, like the
other families: each RTX's live pre-weight sample is charged once as a named
owner, each rank's selected loaded code and stream slabs are forecast, and the
solver chooses the attention cut, onboarded prefix and pool. Spark ranks keep
their live samples in their budgets. Decode graphs admit across all four
calibrated SM120 topologies (1×/2× RTX with 0 or 1..=8 Sparks) via the cut-aware
working-set table (#324). Bundled vision runs on an RTX or on Sparks that also
hold experts; a vision-only Spark is refused. Image input is not yet measured
on this family and starts with a warning.
There are no physical-receipt or pre-weight observation options.

For the MoE variant (`qwen4_moe`, not the Qwen4 Flash Next column above),
`DRAFT_KV_CACHE=fp8|bf16|i8` selects external DFlash2's GQA ring storage
(default `fp8`, independent of target KV, on 1× or 2× RTX); it is ignored when
the external drafter is not loaded. `PREFIX_CACHE_MARK_MIB` is the same whole-mark device
budget that the planner and runtime use ([default](#prefix-marks-and-the-kv-pool)).

Its prefix marks hold the drafter's rings with `PREFIX_DRAFT` (default `auto`)
on 1x and 2x RTX, with every target KV format and target package.
