# CuteAFD v11 Unified Paging & Memory Architecture

**Status:** Approved architecture contract for CuteAFD v11  
**Related:** `docs/architecture/shared-engine.md`, `docs/architecture/kv-int-record-layout.md`

---

## 1. Core Architectural Shift

Eliminate "paging on vs. off" modes and forced whole-layer onboarding (`RTX_EXPERT_LAYERS`) across CuteAFD `v11`. **One expert pool** and **one KV pool** become the sole serving and planning abstractions for every active family; legacy non-paged and forced-layer paths are deleted once each family cuts over.

- **Sizes replace mode switches:** Degenerate configurations (`100% RTX / 0% Spark`, `0% RTX / 100% Spark`, `0` vault bytes) execute through the exact same planner and engine contracts while allocating **0 bytes** of unused staging, repack, or transfer buffers and spawning **0** unused background threads.
- **Complete layers emerge naturally as a planner output:** Whenever a layer receives `100%` of its routed experts in the RTX expert pool, the planner sets `skip_spark_wave = true` -- skipping Spark exchange on decode and prefill without any manual `RTX_EXPERT_LAYERS` knob.
- **Anti-sprawl cutover discipline:** Do not preserve legacy on/off switches. Judge each family cutover against its locked `v10.0.0` release card at matched `2M` target KV.

---

## 2. Unified Planner Inputs & Memory Partitioning

### 2.1 Public Planner Options (Shared Across Families)

| Option | Accepted Values | Default | Meaning |
| --- | --- | --- | --- |
| `RTX_KV_MIN_TOKENS` | tokens | `min(256K, context, target)` | Hard active working-set floor on RTX (full-attn chunks + SWA windows + active decode rows). |
| `RTX_KV_TARGET_TOKENS` | tokens | `2M` | Target hot RTX KV pool reserved before RTX expert cache fills. |
| `RTX_EXPERT_POOL` | `auto \| <N>GB/<N>MB/<N>GiB/<N>MiB \| <P>%` | `auto` | RTX expert cache budget (`%` = share of **model routed expert bytes**, summed across all RTX cards so `100%` = all experts fit; on 2x RTX TP2 each card holds its TP half under the shared residency map, and any `heads` weight/KV duplication comes from fixed owners or KV, never from this percentage). |
| `SPARK_EXPERT_POOL` | `auto \| <N>GB/<N>MB/<N>GiB/<N>MiB \| <P>%` | `auto` | Spark expert pool budget (`%` = share of **model routed expert bytes**). |
| `KV_POOL` | `auto \| <N> tokens \| <N>GB/<N>GiB` | `auto` | Total exclusive KV capacity across RTX + Sparks + Host (no `%`, avoiding dual bases). |
| `SPARK_MEMORY_CAP` | existing | existing | Total per-Spark memory ceiling (leaves headroom if the operator wants spare Spark RAM). |
| `HOST_KV_MEMORY_CAP` | `auto \| <N>GB/<N>GiB` | `auto` | Host RAM cap applied only when the host KV tier participates. |

*Retires:* `RTX_EXPERT_LAYERS`, `EXPERT_SWAP_BOUNDARY=off|static|on`, `KV_TIER=off|host|spark`, standalone `HOST_CACHE` switches, and placeholder `100M` global KV caps.

### 2.2 Allocation Order & Hard Invariants

1. **Fixed owners & fixed-size staging first (no circular dry-pass):** Reserve core weights, attention/graph arenas, KV/repack/RDMA staging (fixed size on both RTX and Sparks), and `other_bytes == 0` exact admission reconciliation.
2. **RTX Fill Order:**
   1. Reserve `RTX_KV_TARGET_TOKENS` (degrading cleanly down to `RTX_KV_MIN_TOKENS` only if VRAM cannot hold target).
   2. Fill **RTX Expert Pool** up to `100%` of model routed experts (or user `RTX_EXPERT_POOL` GB/% cap).
   3. Only after `100%` of experts fit on RTX (or cap is reached), expand RTX hot KV with remaining VRAM up to physical RTX VRAM / native index limit.
3. **Spark + Host Partitioning & 3-Step `auto` Rule:**
   - **Hard Coverage Invariant (fail closed with exact missing GB):** For every layer and every ragged width/size class,
     `RTX share + Spark share >= 100% + in-flight margin`
     (because slots of one width class cannot hold another).
   - **3-Step Spark `auto` Rule** (isolated inside one planner policy function):
     1. Reserve **`4M` default pooled KV target** (`RTX` + `Spark` + `Host` combined, or explicit `KV_POOL` override).
     2. Fill **Spark experts up to `100%`** (canonical unidirectional fast path with O(1) RTX discard and optimal low-concurrency Spark routing). If Sparks cannot hold `100%` experts + `4M` KV (or the user overrides `KV_POOL` / `SPARK_EXPERT_POOL`), fall back cleanly to a **`25%` overlap target** (`min(100%, 100% - RTX% + 25%)`) and activate bidirectional migration automatically.
     3. Expand the KV vault with any remaining Spark RAM up to `min(SPARK_MEMORY_CAP, 2 * C * max_context)` (leaving unneeded Spark RAM free beyond that ceiling).

---

## 3. Unified Runtime Contracts

### 3.1 Expert Paging Core, Unidirectional vs. Bidirectional, & Control API

- **Shared driver hook:** Hoist `land_transfers()`, `tick()`, and `drain_repack_shutdown()` into one shared driver interface before wiring the HTTP control API so semantics never drift across families. **Strict landing invariant:** `land_transfers()` commits finished moves **and nothing else** -- it must never feed or decide the decode-share rule (preventing back-to-back prefills or idle commit wake-ups from washing out learned decode share).
- **Automatic Unidirectional <-> Bidirectional Selection:**
  - Decided strictly from actual aligned per-rank, per-format slots after KV and staging.
  - Endpoints (`100%/0%`, `0%/100%`): skip migration machinery completely.
  - `Spark == 100%`: authoritative Spark backing; clean RTX copies discard in O(1). Never switch to discard-only until complete Spark coverage is verified.
  - `Spark < 100%`: require joint coverage + spare destination credit + inverse-repack scratch per movable width class; prefer dropping duplicates; reserve before moving the last copy; preserve native tiles/scales; verify remote GPU visibility; publish all TP shards in one epoch; release old slots only after readers drain; quarantine outstanding DMA on cancellation.
- **Runtime Admin Control API (`/console/expert-paging`, admin-only, ephemeral across restarts, fixed pool sizes):**
  - `GET`: map epoch, RTX/Spark pool bytes & `%`, residents per layer, goal & remaining moves, swaps/s, GB/s, hit rate, decode card share, pause owner/mode.
  - `POST mode`: `run` | `hold` (stop *new* swaps while continuing `land_transfers()` so in-flight RDMA/repacks finish and return credits) | `locked` (freezes **both** residency map **and** decode card-share rule -- mandatory for A/B benchmarks, fidelity, and golden runs; replaces trace mode files).
  - `POST assign`: `static_estimate` | `saved_use` | `explicit_map` | `current` (optionally with `locked`).
  - `POST migrate`: drive active residency to goal at full speed or specified pace; returns settled epoch. *(Under live traffic `run` never goes quiet, so only `hold`, `locked`, and goal-reached `migrate` report a settled epoch.)*
  - **Step-boundary safety:** All mode/map transitions apply strictly at step boundaries -- never inside a speculative draft+verify round (`spec == decode` bitwise invariance preserved).
- **Idle Full-Speed Paging & `PortBudget` Fairness:**
  - When `active_requests == 0` and the queue is empty: drive pending migrations toward the last goal at full speed, then go quiet (no new stats = no new goal). Requires an idle commit wake-up per finished move in the shared scheduler.
  - **Wait-free snap-back on request arrival:** Stop issuing new idle chunks immediately; never cancel mid-RDMA.
  - **Keep `chunk_bytes <= 512 KiB`** (~43 us/chunk tail latency) and **never bypass `SharedPortMonitor`** (`Limits::under(pressure)`) for foreign NIC traffic. Raise `read_bytes`/pipeline depth before raising `ranks > 3`. KV restores/saves always take strict port priority over expert migration.
  - **Multi-card fairness:** Keep `device_turn` active while idle (`4-16 MiB` turn window) so card 0 cannot starve card 1; track `idle_ns` per active card and drop sticky `self.card` immediately on per-card drain/pause (or after `2 * TURN_AFTER` refusals).

### 3.2 Unified KV Paging Core

- **One logical page directory & single prefix index:** Host RAM and Sparks store **page bytes only** -- never a second prefix cache. A snapshot stores versioned page refs plus exact recurrent/scale/position/window state. Shared prefixes are counted once.
- **Universal pageability (full-attention + SWA + sparse/DSA):**
  - Pin active full-attention chunks, SWA windows, and in-flight readers inside `RTX_KV_MIN_TOKENS`.
  - Park **inactive** request/turn/prefix snapshots of *all* layer types after the last-use fence; readmit only once the next working set fits on every rank.
  - Evict reconstructible prefixes first; never discard a live request (apply admission backpressure if it cannot park).
  - Deepest valid restore wins by fewest re-prefilled tokens (only DeepSeek V4.1 bounded SWA replay is labeled approximate).
- **Zero-vault degenerate fast path:** `vault_bytes == 0` resolves to direct resident lookup with zero transfer queues, staging arenas, or MR registration.

### 3.3 Fastest 2x RTX Attention Mode

With unified paging unlocking memory walls, default each active family to its **fastest 2x RTX attention placement** (accepting reasonable duplicated KV / projections when delivered throughput wins at matched `2M` target KV, charging replicated KV, projections, both stream slabs, and startup peaks with `other_bytes == 0`). Each family flips on measured `2M`-target parity against `v10.0.0`, rather than a blind global override.

---

## 4. Universal Format Coverage, Prerequisites & Cutover Sequence

### 4.1 Hard Prerequisites Before Deleting Legacy Paths
1. **Partial-cache prefill share AND local prefill for cache-completed layers** across families before removing `RTX_EXPERT_LAYERS`.
2. **Universal Per-Expert Paging Across ALL Formats:** **Every active weight format** -- `FITQ 2.0`, native `MXFP4`, native `FP8`, native `NVFP4`, and `EXL3` -- must fully support true per-expert indexed paging, repack/layout conversion, and Spark<->RTX exchange (no whole-layer-only fallback for native formats).
3. **Map-lossless drafter verification** and multi-card `PortBudget` pull-fairness verification before deleting legacy paths.

### 4.2 Execution Phases
1. **Phase 1 -- Unified Planner & Shared Driver/Controller API:**
   - **1a.** Shared driver hook (`land_transfers` = commit only, deduplicating per-family wrappers) and controller state (`run | hold | locked`, goal, settled epoch).
   - **1b.** `/console/expert-paging` HTTP control API.
   - **1c.** Shared-scheduler idle commit wake-up + full-speed idle paging on `PortBudget`.
   - **1d.** Automatic partial-cache prefill share and local prefill for cache-completed layers.
   - **1e.** New unified planner inputs (`GB/MB/%`, complete layers as output, fixed staging, 3-step `auto` rule reproducing existing layouts first).
2. **Phase 2 -- Unified KV Core, Automatic Bidirectional Handoff, & Universal Format Indexed Paging:** Subsume host prefix cache and `KV_TIER=off`, add inactive full-attention parking and `0`-vault fast path, wire automatic unidirectional/bidirectional Spark thresholds, and land native per-expert indexed paging kernels and repackers for `MXFP4`, `FP8`, `NVFP4`, and `EXL3`.
3. **Phase 3 -- Active Family Cutovers:** Cut over active families cleanly (deleting legacy non-paged/forced-layer paths once verified against `v10.0.0` at `2M` target KV); retired/superseded checkpoints stay in `legacy`.
4. **Phase 4 -- 2x RTX Fastest-Attention Promotion:** Promote winning 2x RTX `heads` (or `context`) defaults family-by-family against `v10.0.0` release cards.
