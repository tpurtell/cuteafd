# WIP hardware cards

Every launch conditions the shared draft policy before timing with the server's
cached warm-prelude receipt: two fixed code/prose/JSON triples at the sweep
output length, identical nonces across arms. Both report and sweep retain the
receipt; an older server without this endpoint is refused. Per-point warm waves
remain, and Nsight windows exclude the prelude. This normalizes preceding
benchmark traffic rather than claiming widths have converged.

Use `scripts/bench/wip-cards.py` instead of copying an RC kit driver. It reads
`cfg/*.config` and `matrix-*.json` from the kit (default: release-v2-rc2), writes
private one-card matrices and a 0600 API key, and runs `cuteafd bench smoke`
under `setsid` with numeric exit files. Smoke alone owns serving locks.
Stopping a run (`systemctl --user stop UNIT`, Ctrl-C, SIGTERM/SIGHUP) makes
smoke tear down its coordinator and Spark workers before it exits; wip-cards
and `hwlock.py` wait for it, so the locks are released on clean hardware (see
the module help for the systemd-run flags). Use a
current CLI containing the opt-in observer/precheck hooks for probes.

## Serving-turn budget

Builds and CPU preflight are outside the serving turn. The driver takes one
fair lease for the entire arm/repeat sequence, including every potentially
needed adaptive pair, and holds it through teardown. A lease's `--max-run` is a
hard elapsed-time limit after grant, not a promise that the run will finish or
a renewable estimate. Expiry stops the run, drains active smokes and reports
failure (124); the individual startup, hook, panel and sweep deadlines are
unchanged.

For ordinary closed-batch decode sweeps with smoke panels or `--panels none`,
the driver prefers a committed current card report matching the checkpoint,
revision, RTX/Spark counts and core view. Without a match it budgets 180 s for
startup and estimates aggregate throughput at 20 × √width tok/s. Both paths
include the prelude, one untimed wave per level and pass, timed attempts,
dirty retries, and launcher and collection overhead. Smoke adds the matched
baseline and shared-prefix durations once per launch, allowing 320 s and 280 s
respectively for missing timings. Disabling the baseline removes its allowance.
Cold launches or slower arms may need more time.

Each launch receives 1.5× its estimate plus teardown allowance, with a 180 s
minimum and the old worst case as its ceiling. Unmodelled workloads such as
prefill and profiling contribute their full worst case. The sum across pending
launches is **capped at 14,400 s (4 hours)** by default. Dry-run and live
startup warn when that cap shortens the plan, including `--expected-job`
estimates. Set
`--max-run` to the suggested full budget or split the work. After a timeout
(exit 124), use `--resume` to keep completed jobs.

For private cards or complex workloads, supply an evidence-informed
`--expected-job CARD=SECONDS` (repeat for multiple cards). This is expected
elapsed time **per launch**, including driver checks, startup, all planned
passes/window repeats, retry allowance, hooks and teardown; size it for the
slower arm. The same headroom and cap apply. For a known 30-minute whole turn,
`--max-run 2400` sets the literal lease limit instead. It does not alter
`--run-timeout CARD=SECONDS`. If an enclosing resource hold already owns the
locks, set the limit there instead; the inner driver cannot change that lease.

Dry-run prints the selected turn limit (writing only to an ephemeral temporary
directory so `--state` is never modified), and live runs record the source,
estimate and old bound per launch, plus the resulting total and any override in
`plan.json`. A live `--resume` reserves only jobs that are not kept. No running
lease's release-by timestamp is edited.

Fabric attribution reads each serving host's SparkNest 0.4.1 schema-1 stream.
The launcher mounts only its dedicated `/srv/sparknest/run` directory read-only,
when that directory already exists, and connects to `run/rdma-counters.sock`
inside it. The stable directory mount lets the observer reconnect after the
storage daemon replaces its socket on restart (ADR-052); it does not expose
the parent state directory or create missing directories. Missing, restarting
or stale sources remain unknown until fresh samples establish a new interval.

```sh
python3 scripts/bench/wip-cards.py --interleave --repeats 3 \
  --cards v41-flash-min --arm baseline=my-base:slot --arm candidate=my-new:slot \
  --task v41-ab --probe v41-flash-min:image,memory,console \
  --expect-pool v41-flash-min=2097152 --dry-run
python3 scripts/bench/wip-cards.py --matrix --parallel 2 \
  --cards v41-flash-sim5090 glm53f-exl3-sim5090 \
  --arm left=my-left:slot --arm right=my-right:slot \
  --card-arm v41-flash-sim5090=left --card-arm glm53f-exl3-sim5090=right --dry-run
```

Remove `--dry-run` to execute. A dry run still runs the launcher's CPU
deployment preflight (`run.sh --dry-run --total-capacity`, the same check a
real run makes before queuing) once per arm and card, and fails with the
launcher's refusal, e.g. a sizing-only layout. An arm whose launcher a dry run
does not create (a `--build` source or a slot's launcher checkout) is skipped
with a `# deployment preflight skipped` note. `--set CARD:KEY=VALUE` overrides serving keys.
Parallel mode accepts only simulated or explicitly correctness-only cards
(`kind`: `sim-5090`, `fidelity`, `cache`, `image`, `no-fit`, `packed-check`),
refuses shared GPUs/Sparks/ports/instances and published/compared cards, and
withholds incidental performance numbers. Shared-arm parallel cards use one
smoke scheduler; separately bound arms use independent smoke processes with
disjoint lock sets. Simulated timings never enter
medians or paired deltas. Results include JSON, a markdown table, hook logs,
raw/corrected CUDA 50ms peaks (NVML sampler-context subtraction). The memory probe holds about 550 MiB of CUDA context on each sampled GPU for the whole run, and the server's admission sees it: a card with `--probe memory` admits a smaller pool than a real launch (V4 Flash max 1.18M where the same plan gives more without the probe). Leave the memory probe off for pool and admission comparisons, and never compare pools across arms that differ in probing, worker ring
ledger peaks and authenticated console stage events. Spark memory is sampled
from host `/proc/meminfo` at the same 50 ms cadence, without a CUDA context:
`memory-spark-rankN.jsonl` retains byte-valued fields and sampled phase labels
(refreshed once per second; console snapshots can be up to two seconds old,
so these are not exact wave boundaries). Additional host samples at readiness
and after each sweep go to `memory-spark-rankN-ready.jsonl` and
`memory-spark-rankN-post-sweep.jsonl`, retaining their boundary provenance.
Each result's `spark_memory` reports per-rank and per-phase minimum MemAvailable
and field peaks; the text summary also lists minima. Streams end with the card,
on observer EOF, or after a lost heartbeat. Optional `--spark-memory-guard`
stops only this card's mount-verified WIP worker below 512 MiB MemAvailable;
it never stops a foreign container. Explicit probes fail
rather than silently claim missing evidence. Pool admission and red-square
image checks run after readiness, before the benchmark. Explicit `panels:`
selections are validated before launch and checked against the finished report.
Serving instance names use a short hash suffix to stay within run.sh's 41-byte
limit; WIP arm identities remain unchanged. `--interleave --matched-prompts`
replays the same `CUTEAFD_BENCH_NONCE_SEED` sequence across fresh arm servers,
with a new recorded seed per pair. Each baseline check and panel has its
own seeded sequence. Skipping a check leaves the other prompts unchanged.
For older builds with a shared counter, running the baseline with a drafter
consumed one extra tag in `spec_lossless`. Treat subsequent drafts-on/off
`decode_content`, `concurrency` and `draft_mix` speed comparisons as unpaired
unless their timed prompt hashes match. Fixed `baseline.card` decode prompts,
external sweeps and runs that skipped the baseline avoid this particular shift.

Basic/decode-content requests remain greedy
with their fixed token limits. Authenticated console rounds report per-request
emitted tok/s (first-token-to-retirement decode time), tokens/step and ms/step
(round service time); round-service tok/s is reported separately. Missing or different first-request token hashes fail the pair. This
requires arm images with opt-in prompt-hash telemetry; release cards without
the flag keep their existing prompts. For cross-version pairs, use a current
shared `--binary` and `--panels decode_content,concurrency,spec_lossless_set`
(or either speed panel alone, without the basic card). The host runs the same
six untimed conditioning requests through the server endpoint when present,
or replays them as chat on a legacy server. It records `server-v1` or
`client-v1` per arm and compares admitted prompt token hashes per timed wave;
prechecks, conditioning, the closed-batch warm waves and arm-local lossless
probes are recorded but not compared. An unsupported panel combination uses
the ordinary whole-run hash contract and still needs the server endpoint.

For a matched decode-level **qualification**, add `--adaptive-bar 0.98
--adaptive-margin 0.03 --levels 1,5,8,16,40 --matched-prompts` to a two-arm
`--interleave` run (omit `--repeats`; adaptive mode plans up to 3 pairs, whereas
plain `--interleave` defaults to `--repeats 1`). The first arm is the baseline unless
`--adaptive-baseline ARM` names it. A single pair passes only if every card
and requested level has complete clean evidence, no retries, captures or
evictions, identical input/output hashes, clean thermal/power limits and
CPU PSI, and candidate/baseline ≥ bar + margin. Each window counted toward
either decision needs a positive wall duration and increasing thermal timestamps.
Otherwise all cards and
levels run two more alternating pairs; each level must have three counted
ratios and a paired median ≥ bar. Dirty/asymmetrically retried or differently
power-capped windows are excluded symmetrically; missing, failed, mismatched
or eviction-tainted pair evidence cannot pass. The maximum turn is reserved
up front, but the successful one-pair path exits before any later launch.
`qualification.json` records the decision, per-level `n`, ratios and evidence;
adaptive medians and comparison tables appear only after a clean early pass
or three counted pairs for every card and level. Incomplete rounds retain raw
rows and exclusion reasons. A complete below-bar result still reports medians.
Explicit fixed `--repeats` runs are unchanged. Adaptive mode refuses `--resume`
and fixed `--nonce-seed` to avoid stale or reused pairs.

For fixed multi-repeat interleaved A/Bs (`--interleave --repeats N` with `N >= 2`),
each completed intermediate repeat mails the owner (`--notify-peer`, default
`PEERSWARM_PEER`; `--notify-item`, default `PEERSWARM_ITEM_ID`; disable with
`--no-notify`) with per-repeat and running median deltas, optional A/A spread,
trace/kernel timer medians, elapsed/ETA, and immediate `TEXT-DIFF` / `CONFOUNDED`
flags. Add opt-in `--early-stop` (with optional repeatable `--primary-metric`) to
stop remaining repeats after repeat `r >= 2` (`DECIDED-EARLY` in `summary.json`,
`summary.md`, and `early-stop.json`) only when repeats `1..r` are completely
unconfounded, every primary metric agrees in strict sign on every repeat with
`min(|delta|) > max(3 * noise_floor, 2.0%)` (`noise_floor = max(aa_spread,
pairwise_spread, 0.5%)`), and no secondary tok/s metric regresses worse than
`-1.0%` (never stops on repeat 1; requires `--interleave --repeats >= 2`, and
fails closed on cards with `published`/`profile_published` metadata or
release-only `--arm-release` runs).

A chain that runs a separate matched `--repeats 1` per pair can use the same
CPU-only verdict with `python3 -I scripts/lib/card_qualification.py --bar 0.98
--baseline off --candidate on --cards CARD --levels 1,5,8,16,40 --candidate-first
--summary PATH/pair1/summary.json`. Its exit 0 means pass, 3 requests the
next alternating pair, 1 is final failure and 2 invalid evidence. Supply
all existing summaries in launch order using repeated `--summary` options;
retain the kit's pinned slot/commit and family-specific correctness gates.

Optional `--build baseline=REV --build candidate=REV` freezes separate commit-scoped
source worktrees (`source-<arm>-<sha12>`, reusing a clean legacy `source-<arm>`
only when it already matches `REV`, verifying submodules on both legacy and
commit-scoped reuse, and never creating a mutable `source-<arm>` symlink), uses
identical family scopes, stages sealed slots to the union of selected Spark
hosts, and checks every card's local/remote seals and
`.cuteafd-source-revision == build_revision` after build completion and in
preflight on coordinator and every Spark. For non-built WIP arms (`--arm` or
`--arm-wip`) that also pass `--arm-repo`, preflight likewise checks the
launcher checkout's revision against the slot's sealed `.cuteafd-source-revision`
strictly on coordinator (`raptor`) and on every non-cloned Spark host (accepting
a different Spark commit with a note when the Spark role's `META.json` carries
`cloned_from`, as in `--role coordinator --from-slot`), refuses on mismatch
unless `--allow-arm-repo-mismatch` is passed, and records each host's
`sealed_source_revision` in the job artifacts. Sealed slots are immutable per clean
commit and build options: rebuilding the exact same commit under the same
`--task` reuses the root/slot idempotently (and unsealed roots from failed
compiles can be reused directly by the same task/owner), whereas building a
different commit against an existing sealed root/slot (same task or prior task
of the same `(PEERSWARM_PEER, PEERSWARM_ITEM_ID)`) fails closed by default and
prints the deterministic `<name>-<sha8>` suggestion. Dirty working trees
(`<sha> dirty`) remain mutable across edit loops (`wip.sh` prints
`# note: dirty working tree — slot <slot> is mutable across edit loops`).
Pass `--auto-name` to opt in to deriving immutable `<name>-<sha8>` without
touching the earlier slot; when `--auto-name` is set and `--state` is omitted,
the default state directory is `builds/<task>/<sha8>` (or a deterministic
multi-arm revision hash when `--build` arms differ), so re-running the same
`--task` on a new commit or continuing with `--resume` works without state
folder collisions. Resolved `{slot, instance, source_dir, revision,
requested_slot, requested_instance, auto_named, sealed}` metadata is printed and
recorded in `<state>/build-<arm>.json` so downstream scripts read the exact
checkout path and slot instead of assuming `source-<arm>` or a fixed slot name.
Foreign owners, different items, and pre-change legacy roots without owner
metadata (`.wip-card-meta.json` or `owner` in `wip-slots`) always fail closed in
`--build` even with `--auto-name` until rebuilt under the new format. Superseded
same-lineage registrations are annotated with `superseded_by` while preserving
their original mtime, 24-hour grace window, and active-item protection in
`cache-gc` so queued or chained jobs never lose their slot. Live runs hold a
non-blocking exclusive `flock` on `<state>/.wip-cards.lock` for the lifetime of
the run (never during `--dry-run`) and refuse concurrent live runs or
conflicting `plan.json` (with serving jobs; a build-only `plan.json` with no
jobs may be replaced cleanly), `build-*.json`, `job.json`, or `matrix.json`
targets for both `--build` and `--arm-wip` runs; `--dry-run` never mutates
`--state` (remote Spark WIP roots are not probed over SSH during `--dry-run`).
Each commit adds a separate
`source-<arm>-<sha12>` checkout (~700 MB), retained for inspection and reclaimed
by `scripts/dev/cache-gc` once unreferenced and past grace. Builds use
`build.lock`, nice 19 and 16 CPU jobs. Sources with opt-in export
locking take the specifically mounted raptor GPU lock only during native/AOT
work. Legacy frozen sources hold that lock for the full build instead; the
mode is logged and recorded per arm. No scripts are overlaid into frozen arms.
A busy Spark seed is
refused using a raptor-side lock check (not an atomic reservation; operators
must still keep the seed idle throughout export). `--cleanup` verifies and
removes only task-owned build roots/containers, overlays and registrations on
raptor and all six Sparks; existing arms without this task's ownership marker
are deliberately refused, never adopted. Keep the same `--task`, `--state`
and arms for cleanup. Source worktrees are retained for inspection.

## Subsets, traces, profiles, preflight and resume

- `--kit gate` is the in-repo kit (`scripts/bench/kits/gate`): e.g. mimo26-flash-max,
  qwen38-exl3-min, glmf-mc-original-max (2 RTX, 0 Sparks, EXL3 K4-MC MUL1) and
  v41-flash-max on `examples/configs`, with ports of their own. Every card loads a
  checkpoint that is a live `benchmarks/current-matrix.json` cell
  (`test_gate_kit_cards_load_live_matrix_checkpoints`).
- `--panels LIST` replaces every card's profile (`baseline` alone for the basic
  card and quick quality, `none` for no server profile). `--levels 1,16` adds a
  client-side code-decode sweep after it (one warm and one measured wave per
  level); `--post-load-c1` measures C1 again after the widest level. The sweep
  runs in the smoke binary, so arms with different server builds measure the
  same workload; pass `--binary` built from a checkout that has it (wip-cards
  checks). Add `--panel-config 'concurrency={"sustained":true,"multiplier":4}'`
  for separate continuous-refill rows at those levels (or in the server's
  `concurrency` panel). The steady window excludes initial warm-up and final
  drain; output-only tok/s includes the time spent on refill prefills. See
  [benchmark panel configuration](options.md#benchmark-panel-configuration)
  for window metadata and the explicit uniform-emission overlap estimate.
- `--panels none --verify-shapes '4x8;5,4x7;8x8;4x8@64'` replaces the decode
  sweep with warmed verify-only exact-shape timing (#2460): each `;`-separated
  shape lists per-request verify rows (`ROWS` or `ROWSxCOUNT`, so `5,4x7` is C8
  at R=33), optionally `@B` to pad to a forced bucket B. B must be a bucket
  serving itself pads to (a fixed point of the family's bucket map: the padded
  ladder, or every row count under exact-row graphs) and at least R's natural
  bucket, so same-R/different-B isolates padding cost without new graph
  geometry. The server runs the shapes through its production verify step
  (captured graphs, real padding) on cold scratch sequences of
  `--verify-context` (default 1024) prefilled tokens each, one untimed pass,
  then `--verify-repeats` (default 20) timed steps per shape in one load. Only
  an idle server takes the probe, whose scratch pages must fit without
  evicting retained prefixes. Sequences are reset after every step and
  nothing is committed. A greedy reference decode before the probes,
  restored from the prefix cache after them, must reproduce every token and
  row hash, or the card fails `measurement`. `sweep.json` `verify` and the
  summary's `verify_shapes` give per shape R, B, natural B, contexts,
  synchronized verify and selection medians, and graph captures/misses/eager
  runs during the timed steps (`graphed` is true only with none). With
  `--set CARD:PROFILE=nsys` the window frames the timed pass, which carries NVTX
  ranges per sample (`verify SHAPE R= B=`), per layer segment (`L<i>
  attention`, `L<i> attention+dense`, `head`), MoE (`L<i> moe R/B`, `router`,
  `experts`, `exchange wait`; GLM 5.3 `L<i> experts exchange R/B`) and `select`.
  They are host ranges around graph launches: with node tracing, a captured
  segment's kernels fall in its range, so attention/dense versus MoE/exchange
  split per layer, and kernel names split inside a segment. Under a head
  split, the second GPU's segments fall only in the sample range: split them
  by device. Families: GLM
  Flash and GLM 5.3; another family adopts it by implementing
  `shared::probe::verify_timing::VerifyTarget` over its serving verify step.
- `--panels baseline,spec_lossless_set` adds the lossless merge gate: every
  case of `scripts/bench/fixtures/spec-lossless-set-v1.json` (or
  `--lossless-set FILE`, `[{id, prompt, nonce}]` with the full nonce string)
  runs cold with drafts on and off for 128 greedy tokens and must match in
  token ids and every row hash, with no tie tolerance. The row fails as
  `quality` naming the failing cases; each case's probe pair (prompt ids,
  generated ids, row hashes, top two) stays in `report.json` under the pass's
  `evidence`. The baseline's single `spec_lossless` check is unchanged.
  `--lossless-concurrency N` (default 1) runs the drafts-on cases N at a time,
  then the drafts-off cases N at a time (never together), so the shared draft
  row budget is exercised; the pass records `concurrency` (N, per-wave max
  in-flight). Prompts that arrive together share a prefill step, whose size may
  change the last bits of a prefill. If a case's two answers already differ in
  the prefill's own row and the engine reports prefill steps of other sizes for
  them, the pair is not comparable: its wave runs again, at most twice, and the
  pass lists what it replaced under `set_aside`. A case that never becomes
  comparable makes the gate `incomplete`, which fails the row like a mismatch.
  Every other difference fails at once.
- `--panels none --client 'ARGV'` runs a client workload (for example
  `bench-agentic-session.py record`) against the live server once the card is
  ready, inside the card's turn and before teardown. It is smoke's precheck
  hook: it runs in `JOB/client/` with `CUTEAFD_SMOKE_URL`, `CUTEAFD_API_KEY_FILE`
  and `CUTEAFD_CLIENT_OUT` exported, and a failing client fails the card.
  `--client-timeout` (default 3600 s, at most 7200 s with any precheck) bounds
  it. It excludes `--exact-state` and `--cold-window`, and `--dry-run` prints the hook.
  Greedy byte-exactness: `--client 'scripts/bench/greedy-exactness.py client scripts/bench/fixtures/spec-lossless-set-v1.json'`
  (levels 1,4,10; `--levels` overrides) writes `greedy.json`; `greedy-exactness.py compare A.json B.json`
  diffs two arms per level and prompt, reports cross-level matches, and exits nonzero on any mismatch.
- `--sweep-passes N` (default 1) repeats the measurement N times against one
  server launch, for graph-cache convergence: pass 1 captures shapes for the
  first time, later passes should show no new captures. The client sweep
  (`--levels`, `--prefill-lengths`, `--verify-shapes`) runs N full passes,
  warm-ups included, and `context_load` runs N server-side passes. `--repeats`
  instead relaunches the server per repeat. `sweep.json` keeps every pass under
  `passes` (each with its points, prefill, phase thermals and graph bands, the
  #2649 deltas with #2670 sites and thermals); its top level is the final pass.
  `summary.json` lists every pass in `passes` (and per row in `rows[].passes`),
  the Graph Captures table gains a Pass column, and headline speed is the
  final pass, labelled so in `summary.md`. A measurement window (nsys, cold
  purge, exact state) opens before pass 1 and closes after the last pass.
  `run_timeout_s` bounds each pass. A runner that records fewer passes than
  asked fails the row as `measurement`. This is a bench option, not a serving
  key.
- Per-window contamination detection, bounded retries and per-level repeats
  (`--window-cpu-psi-max`, `--window-captures-max`, `--dirty-window-retries`,
  `--level-repeats`): every timed decode and prefill sweep window records exact
  coordinator-host CPU PSI (`/proc/pressure/cpu` `some total=` microsecond delta
  over wall duration, plus boundary `avg10` context) and graph-capture count
  deltas (`graph_captures_delta`). A window is classified `dirty` with explicit
  structured `dirty_reasons` when its CPU PSI exceeds `--window-cpu-psi-max`
  (default `5.0`%, `none`/`off` disables) or its graph-capture delta exceeds
  `--window-captures-max` (default `20`, `0` requires zero captures, `none`/`off`
  disables). A decode window counts only captures in decode/verify cycles
  (`decode_captures_delta`, from each device's per-cycle counters; the whole delta
  when a server has none): an exact-row arm capturing prefill graphs at each new
  prompt length does so before the first token, which decode tok/s excludes.
  Prefill and sustained windows count every capture. Dirty windows automatically re-measure immediately (never sleeping
  or waiting for quiet host windows) up to `--dirty-window-retries` additional
  times (default `2` for `--levels`/`--prefill-lengths`; `0` disables retries
  and leaves older smoke binaries usable when thresholds and repeats are default),
  stopping early on the first clean attempt. Every retry re-sends the exact same
  deterministic prompts on the same `/v1/chat/completions` streaming client path
  with `x-cuteafd-bench-cold: 1` (bypassing prefix-cache lookup and retention at
  every concurrency so retries stay cold and like-for-like, failing closed if a
  server reports `cached_tokens > 0` on a retry, while preserving `prompt_sha256`,
  `output_sha256`, and matched A/B `CUTEAFD_BENCH_NONCE_SEED` prompt-token hash
  verification across arms even when only one arm retried). Because
  `x-cuteafd-bench-cold: 1` is only honoured on authorised requests, sweeps with
  `dirty_retries > 0` or `post_load_repeat` with `level_repeats > 1` fail fast
  up front when no API key is configured (`wip-cards.py` and `cuteafd bench smoke`
  automatically provision an `API_KEY_FILE` unless explicitly cleared). If all `1 + N`
  attempts remain dirty, the
  least-contaminated attempt is retained and marked `contaminated: true` with
  every raw attempt preserved in `sweep.json` and `summary.json`.
  In `rows[].sweep_windows`, each recorded attempt identifies its selection,
  timed wall duration, CPU pressure delta, request throttle, surrounding
  thermal bounds and per-port fabric sample times when available. Discarded
  attempts retain wire diagnostics separately from the selected evidence.
  Optional
  `--level-repeats K` (default `1`, `1..=11`, requires `--levels`; applies to
  concurrency-level sweeps only and is rejected with `sweep_c1`) measures `K`
  deterministic timed windows per concurrency level per pass and aggregates by
  statistical median across clean windows (or all windows flagged `contaminated`
  if all `K` remained dirty), reporting clean/dirty counts, retries, and any
  matched-arm output-text differences in `summary.md`. The report lists these
  differences even for throttled repeats (`output_differs_repeats`). If an
  otherwise eligible repeat has different output on the compared windows,
  it retains its per-arm readings but drops out of `Ratio` and `Paired %`
  (`output_excluded_repeats`).
  Because `K` windows send `K` distinct prompt sets with different decode speeds,
  asymmetric clean-window filtering (when `K > 1`) leaves the arms on different prompt
  subsets. For `K > 1`, pairing (`matched_window_pair` / `matched_attempt_pair`)
  therefore restricts both arms to the intersection of windows that are clean in
  both arms with matching `prompt_sha256` (checking per-window `output_sha256`
  on that intersection); single-window (`K = 1` and `prefill`) levels keep
  flag-only `contaminated_repeats` behavior since both arms measure the same
  sole prompt. Within the clean intersection (and on `K = 1`), pairing checks
  retry attempt indices
  (`attempt 0` with `0`, `k` with `k`, because a retry decodes into a warm
  mapped-table cache). When every window is clean, prompt-matched, and
  attempt-matched with no known output difference, `Ratio` and `Paired %`
  keep the row headline values. When clean subsets or retry attempts differ,
  both `Ratio` (`matched_ratio`) and
  `Paired %` use the exact same clean, prompt-matched, attempt-matched window
  subset (recorded under `paired_deltas[].clean_window_subsets` and
  `paired_deltas[].retry_attempt_windows`). A repeat with 0 common clean windows
  fails closed as contaminated/inconclusive (`empty_clean_window_repeats` and
  `contaminated_repeats`, `Ratio` `n/a`), a repeat whose clean intersection has
  no matched attempt indices is excluded as `asymmetric_retry_repeats`, and a
  repeat whose two arms recorded different window counts fails closed under
  `window_count_mismatch_repeats` without marking it contaminated. Per-arm
  medians remain unchanged; legacy `sweep.json` without per-window records on
  either arm keeps its existing behavior (a single legacy arm paired against a
  windowed arm synthesizes a cold `attempt=0` single window so warm retries
  never pair with cold attempts). Kit analyzers pairing
  windows themselves should use the same helper. These are bench options, not
  serving keys.
- `--prefill-idle-seconds N` waits after each ordinary prefill warm-up before
  the timed request (default 0). Each prefill point records `idle_seconds` in
  `sweep.json`; the wait is outside TTFT and the timed thermal window.
- `--trace` gives every job `SPECULATION_TRACE=<job>/speculation-trace.jsonl`.
  The observer notes it after warm-up; a speculating arm that wrote nothing
  fails its row. `--set CARD:PROFILE=census,transport-timing,expert-timing`
  turns profiling on in the coordinator and every Spark worker
  (`CUTEAFD_PROFILE_HOST` names the physical host); the per-job `profile/`
  directory collects every host's files. `PROFILE=expert-routes` logs every
  serving Spark wave's top-k expert ids (`expert-routes-HOST.jsonl`, plus GLM
  5.3 MoE input samples capped by `PROFILE_EXPERT_INPUT_SAMPLE`); a row whose
  log is missing or empty fails. Score it with
  `scripts/bench/expert-route-balance.py LOG --tp 4,6`.
- `--set CARD:PROFILE_SPARK=nsys|ncu` wraps Spark expert workers in a profiler
  in real serving, on the ranks in `PROFILE_SPARK_RANKS` (default `0`),
  independently of the coordinator's `PROFILE` (the keys are documented at the
  PROFILE comment in `scripts/launch/run-family.sh`). With nsys, the sweep
  window opens and closes every wrapped worker's session together with the
  coordinator's (pass `--levels`). With ncu, set `PROFILE_SPARK_NCU_KERNEL` and
  usually `PROFILE_SPARK_NCU_SKIP` to get past readiness launches;
  `PROFILE_NCU_SKIP` does the same for the coordinator. Reports come back as
  `profile/<tool>-HOST-rankR.<nsys-rep|ncu-rep>`, and a selected rank without
  one fails the row. Needs a smoke `--binary` that stops profiled workers
  gracefully (wip-cards checks).
- Preflight runs before any queue ticket and again at grant (smoke's prelaunch
  hook): the arm is sealed on every host, the slot holds the expert packages and
  audio entry the card needs (the same derivation `--build` uses), and
  trace/profile directories are writable. Container absence is checked only at
  grant, so a job may queue behind a running task that still holds a container
  of the same name. `--preflight-only` runs the ticket-free checks alone, e.g.
  as `hwlock.py --preflight`.
- `--binary` defaults to `cuteafd` on PATH, else the arm's own sealed slot
  binary (`<WIP_ROOT>/slots/<slot>/coordinator/workspace/.cuteafd-wip/cuteafd`),
  resolved per arm, so a PATH without cuteafd needs no manual flag; a missing
  slot binary names the path to build.
- A state directory holds one run. `--resume` keeps passed jobs and reruns the
  failed or missing ones, moving the earlier attempt to `attempt-N/`; passing
  `--resume` with fewer arms than the existing `plan.json` is refused. Without
  `--state`/`--task`, each run gets a fresh time-stamped state.
- `summary.md`: before -> after per card and metric with ratios and paired
  medians, then each job's spec/cache/trace/profile status and its first real
  error (the launcher's own line first). Failures are classified as preflight,
  launch, quality or measurement. When the launcher refuses the host's shared
  benchmark or fidelity store, no later job starts: the turn ends and releases
  its locks, and `--resume` reruns them once the store is fixed.
- `--build` writes a staging config: the first card's model with its
  `--set`/`--arm-set` overrides, no serving topology (export TP and families
  come from every card's scopes), and dev images tagged with the revision's
  toolchain identity.

Prefill sizing uses the served tokenizer, including the chat template, to
reach the exact requested total prompt-token count. Warm-ups have the same
length; a timed usage mismatch fails the run, never silently clamps it.
`--prefill-lengths 8192` also records **8K w/tail** (`3 * served unit rows + 40`,
8,296 at 2,752 rows/unit) in `sweep.json` and the development summary. The basic
profile records both in `report.json`, but only exactly 8,192 appears on card
images and README tables. Points record their execution-unit shape beside
actual prompt tokens. Earlier approximate-8K results are not directly comparable.
