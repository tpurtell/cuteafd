# New model family checklist

The shared feature set every model family must support before it ships, the
default for each item, and how to check it. Use it when you bring up a new
family. Also use it when you audit an existing one: a row the family does not
meet is a gap, so file it as an item. The engine structure (descriptor, lanes,
prefill units, exchange, admission) is in
[the shared engine](architecture/shared-engine.md). Every key and default is in
[options](options.md).

"Supported" means that plan, serve and golden all accept the setting through
the same parser, and that it runs the family's own native programs. "Default"
means what an unset launch key resolves to.

## Requirements

| # | Requirement | Standard (default) | How to verify |
|---|---|---|---|
| 1 | Descriptor | One `Family` in `loader/plan/families/`, registered in `REGISTRY`. `detect`/`open` read the checkpoint's own `config.json`, `quantization_config` and safetensors headers, with no side files. `RuntimeStatus::Planned` until the gates below pass. | `cuteafd plan MODEL` names nothing missing; `cuteafd plan --require-ready` |
| 2 | Decode rows | Native capability: `DecodeRowSupport` covers **128** rows on 1 and 2 RTX (V4.1: 256). Every coordinator, onboarded-expert and Spark decode owner has an `m128` export on the decode recipe, with no fall-through to `m256`/`m4096` prefill kernels. **Default `DECODE_ROWS=auto` = 64** (`DEFAULT_DECODE_ROWS`). The legal public setting is narrower than the capability: the resolver caps it at `max(64, CONCURRENCY x (max draft + 1))` (`loader/plan/decode_rows.rs` `resolve`). A family without a drafter (`native_draft_block` 0, such as LFM3) therefore cannot run above 64 rows at C <= 64; a row budget above the member count would go unused there. `DECODE_ROWS` is a capacity: `DRAFT_POLICY=history` picks the rows actually verified each step. | `every_family_resolves_auto_and_refuses_above_program_capacity` (`loader/plan/decode_rows.rs`); bitwise width receipt 1..=128 with m64 == m128 on 1..=64 (see the #437/#439 receipts); `spec_lossless_set` at `DECODE_ROWS=128` for families with a drafter (no-drafter families take the shared exemption, row 12) |
| 3 | Batch invariance | Every decode/verify kernel and graph route depends only on per-row context length and `cudaDevAttr`, never on the batch row count, across 1..=`DECODE_ROWS`. Packed prefill is exempt. FP8, MXFP4, MXFP8 and NVFP4 expert kernels state what decides their bits in `decode_recipe` (SparkInfer `_decode_recipe.py`); the packager and the engine refuse a package whose decode capacities differ. | Golden width invariance (1/4/16/64, plus 128 where the resolver admits it); eager vs graph byte parity; `spec_lossless_set` 10/10 (or, for no-drafter families, decode width and graph-vs-eager bitwise invariance per [shared engine §6](architecture/shared-engine.md#6-gates-for-a-new-family)) |
| 4 | Concurrency | Accept `CONCURRENCY` 1..=**64** (`MAX_CONCURRENCY`). **Default 16** (8 on cards of 32 GiB or less). State slots, prefix entries and queue depth come from C (`cuteafd_core::concurrency`). No per-family cap below 64. | Family entry in `concurrency::validate` (`core/concurrency.rs`); `cuteafd plan` at `CONCURRENCY=64`; one C64 level in a bench sweep (#467 refuses levels above admitted C) |
| 5 | Decode lanes | `decode_lanes()` returns `One { reason }` citing its issue, until a two-lane A/B wins. | `one_lane_families_record_their_reason` (`loader/plan/decode_lanes.rs`) |
| 6 | KV modes | Every record the attention admits. MLA: `bf16 fp8 i8 i8:i8 i4 i4:i8`. GQA: `bf16 fp8 i8 i8:i4 i4`. Windowed/SWA rings: `bf16 fp8 i8` (no `i4`). Drafter rings: `bf16 fp8 i8`. Opt-in BMS pages `i4m`/`i8:i4m`/`i4m:i8` follow the BMS rollout. Records are uniform per token, with no sink special cases. A refusal must name its reason; opt-in formats are never blocked on a quality bar. **Exemption:** a cache whose format the architecture specifies (DeepSeek V4/V4.1's native compressed KV, TJ op-claude #15326, and similar architecture-defined caches such as ERNIE's HCA records) has no KV key and is exempt from this row and row 7. Its model doc names the exemption. | KV table in [options](options.md#family-support-option-values); `scripts/tests/test_options_doc.py`; plan/serve/golden refuse the same values; prefix restore byte-exact per format |
| 7 | KV default | **Decided by a fast paired i8 vs fp8 compare**: same build, config and prompts; quick-fidelity generated-row KL/top-1, pool size, and a C1/C4/C8/C16/8K smoke (the #3018 format). BMS is never in the default compare: it is opt-in and measured separately. A default more than 5% slower at C1, C16, prefill or long context needs TJ's sign-off. Record the result and decision. Families exempt under row 6 skip this row. | Two `scripts/bench/wip-cards.py` arms or two `cuteafd bench fidelity run` quick runs; decision via `peerswarm ask`; result in the model doc and [Optional performance levers](options.md#optional-performance-levers) |
| 8 | Memory and pool | 2M-token KV target on every card, pool first, unbounded max. RTX expert onboarding on by default (TP2 included). One arena per device per weight set. Every allocation is a named owner, charged once (no `other`). | `cuteafd plan` ledger; startup ledger with zero `other_bytes`; `/memory` page (`/console/memory`) owners; measured graph reserve, not a provisional envelope |
| 9 | Prefix cache and host tier | Exact restores (byte-identical state) at prompt end and turn end, including recurrent, ring, indexer and drafter state. Host tier `HOST_CACHE_BYTES=auto`, `HOST_CACHE_PLACEMENT=auto`. `PREFIX_PARTIAL=off`. Name the chat template's user header (`Backend::user_header`) once a mid-prompt capture is proven byte-exact, drafter included: conversations then share the snapshot in front of the first user message (#1298; Hy4-flash and dense Qwen so far). The one exception is V4.1's bounded encoder-SWA replay (128 tokens, extended before overlapping images; `PREFIX_PARTIAL` in options), which is labeled approximate in metrics and traces; fewest re-prefilled tokens always wins. The prefix `FamilyLayout` declares `open_page` (`OpenPageRows`, required, no default): with BMS pages, `CarriedByMark` only when the snapshot mark copies the open page's staging; otherwise `NotCarried`. The cache holds every markless (partial or image-rounded) resume to a sealed page, and under `NotCarried` exact ancestors too (#419); the family's `restore` refuses an open-page resume without the mark that carries it. | Bench `cache_exact` (`cuteafd-bench/src/baseline.rs`); `scripts/qualify/qualify-prefix-cache.py` (multi-turn, torture, leak accounting); the family's row in `families/open_page_tests.rs` |
| 10 | CUDA graphs | `DECODE_GRAPHS=on`, `GRAPH_PREWARM=on` (ERNIE's launcher defaults it to `off` on purpose, leaving rank-local sites lazy; spanning sites always prewarm), zero steady-state captures per request. Decode-graph buckets on the shared ladder `[1,4,8,16,32,48,64]` (+`[96,128]` at 128 rows) with `*d_live_rows` programs, qualified under #300. | [Graph-cache checklist](architecture/shared-engine.md#8-graph-cache); graph vs eager bitwise; bucket parity 10/10 and matched ABBA |
| 11 | Prefill | `run_prefill_units`; `prefill_limits()` carries a measured `source`. Multi-wave where the executor allows it. `PREFILL_PACKING=exact` is supported. | Golden unit N=1 vs N byte-identical (`scripts/bench/golden-run.py`); families whose Spark exports use FP32 atomics gate on KL instead. The family's absolute prefill reference ([PLAN "Prefill contract"](https://github.com/tpurtell/cuteafd/blob/v7.0.0/PLAN.md#prefill-contract-tj-2026-10-23)) is met |
| 12 | Speculator | The launcher default is the family's chosen drafter: DFlash2 or dSpark (best delivered tok/s per quant), or the checkpoint's native MTP/DFly2. `DRAFT_POLICY=history` with no per-family policy. With `DRAFT_LENGTH` unset, the drafter's full native block is the width capacity, not the width every step uses: `history` picks how many positions each step verifies. `off` is the default only when no drafter exists; record that exemption in the model doc. Lossless. No-drafter families take the shared exemption: `spec_lossless` is recorded as `skipped` and `spec_lossless_set` as `unsupported`, and they must cover decode batch-width and graph-vs-eager bitwise invariance instead ([shared engine §6](architecture/shared-engine.md#6-gates-for-a-new-family)). | `spec_lossless_set` 10/10 (`cuteafd-bench/src/panels/lossless.rs`); speculator table in options; default branch in `scripts/launch/run-family.sh` |
| 13 | API | A `ModelEncoding` from the checkpoint's own chat template. Reasoning split, with thinking off where the template supports it. The checkpoint's tool-call protocol. Structured outputs (JSON object, JSON schema, strict tools). Gateway routes (`/v1/messages`, `/v1/responses`, `/v1/realtime`). OpenAI `/v1/chat/completions` compatibility. | Template goldens under `cuteafd-api/src/openai/chat/<family>/fixtures/`; bench `tools` and `reasoning` panels; `/v1/models` capabilities |
| 14 | Vision and audio | Serve every modality the checkpoint bundles (official towers only, never bolted on). `VISION=auto` places a bundled vision tower Spark-first (`rtx[:gpu]`/`spark[:rank]` pin it). `AUDIO` takes only `auto`/`off` (it enables or disables a bundled audio tower; no placement values). Encode before the request takes a prefill slot. | Media table in options; encoder admission in `cuteafd plan`; one image (or audio) request smoke |
| 15 | Cards and layouts | 1 and 2 RTX from one SM120 build (PRO 6000 and 5090), Sparks SM121. Natural-min config (1 RTX + fewest Sparks) and max config (2 RTX + 4 or 6 Sparks, or 0 when GPUs hold the model). Attention placement per attention type, with no costly KV replication. | Min/max `examples/configs/*.config`; `scripts/tests/test_example_configs.py`; one wip-cards pair, one launch per arm (panels `baseline` and `spec_lossless_set`, C1/C8/C16, 8K and 64K prefill), with speed ratios of 0.95 or better and the family's absolute prefill reference met. An exchange or prefill-scheduling change also runs the two landing-mode cards: `v41-flash-sim5090` (pinned) and the TP3 5090 shape (dma-buf) |
| 16 | New kernels | Kernel code lands on `sparkinfer-glmrt` master first, then a pin bump. No baked-in SM count or L2 size. | `scripts/build/compare-sm-exports.py --sms 188,170`; row-curve check across the 2048/2752/4096 band; oracle correctness ([shared engine §6](architecture/shared-engine.md#6-gates-for-a-new-family), items 6-7) |
| 17 | Fidelity and golden | A golden subcommand with `--nll`; references published on the HF fidelity dataset and pinned. Quick (card), standard and full tiers. Scored against the family's highest-quality official sibling, on generated rows only. | `cuteafd bench fidelity run`; `fidelity.rs` `verdict()` |
| 18 | Quant packaging | Native checkpoint formats (EXL3, NVFP4 W4A4, MXFP4, FP8 block). MC checkpoints (those with `cuteafd-mc.json`) support the views `original`/`k8-compact`/`k6-compact`/`fp8-compact`. FP8-origin plain mixed packages are not MC and have no compact views ([MC checkpoints](mc-checkpoints.md)). At most one file per layer for experts and for core, 2-5 GB multi-layer files, and stacks never mixed. | Export validator; `cuteafd plan --require-ready` on the published repo |
| 19 | Docs and options rows | A `docs/models/<family>.md`, plus a column in every "Family support" table in options and every new key/default in the same PR. | `scripts/tests/test_options_doc.py`; `scripts/tests/test_example_configs.py` |
| 20 | cpu-gate and deployment sweep | Min/max configs in `examples/configs/` that the installed deployment sweep plans. The family is in the lane and readiness source gates. | `scripts/dev/cpu-gate --task NAME` while iterating; `--full` (runs `installed_example_deployments_publish_executable_prefill_shapes`, `cuteafd-daemon/tests/budget_cli.rs`) before dev |
| 21 | Reviews | A design RFC with a Shared-Infra Adoption & Deferred Shortcuts section (every shortcut gets a follow-up item). A post-basic-serving gap review before cards. | [Shared engine §6](architecture/shared-engine.md#6-gates-for-a-new-family) |

## Defaults at a glance

| Setting | Default | Supported |
|---|---|---|
| `DECODE_ROWS` | `auto` = 64 (V4.1 one lane on 1 RTX: 128, capped at `max(64, C x (max draft + 1))`) | capability 128 (V4.1: 256); legal setting up to `max(64, C x (max draft + 1))` |
| `CONCURRENCY` | 16 (8 on cards of 32 GiB or less) | 1..=64 |
| KV format | winner of the paired i8 vs fp8 compare (architecture-fixed caches exempt) | every mode the attention admits; BMS opt-in |
| KV pool | 2M target, pool first, unbounded max | explicit `KV_*_TOKENS` |
| `DECODE_GRAPHS` / `GRAPH_PREWARM` | `on` / `on` (ERNIE: `off`) | `off` / `on`, `off` |
| `SPECULATOR` / `DRAFT_POLICY` | chosen drafter / `history` | `off` |
| `HOST_CACHE_BYTES` | `auto` | `0` disables |
| `VISION` | `auto` (bundled tower, Spark first) | `off`, `rtx[:gpu]`, `spark[:rank]` |
| `AUDIO` | `auto` (bundled tower; V4.1 has no tower and takes `off` only) | `off` |
| `ATTENTION_PRECISION` | `bf16` tier | `fp8` where a qualified tier exists |

## Notes

- **Width and concurrency go together.** `DECODE_ROWS=128` is legal only when
  `CONCURRENCY x (max draft + 1)` reaches 128 at boot, so it needs a drafter
  at C <= 64. Test 128 rows at a high concurrency with the speculator on, not
  only at C1.
- **Integer KV at 128 rows.** An integer KV record needs its own `m128`
  programs. A refusal such as "untested at `DECODE_ROWS > 64`" is a gap: file
  it as an item.
- **The KV compare is quick.** Run one config per arm and one quick-fidelity
  window set, and report the layouts as they fall (a pool or onboarding shift is
  not a confound to correct). Report the numbers and record the decision.
  Do not add pass/fail bars for opt-in formats.
- **Fixed records.** A cache with no KV key is acceptable only when the
  architecture specifies its format (row 6 exemption). Any other fixed
  record is a gap.
- **Audits.** The per-family audit of these rows (2026-12-09) is in
  `peerswarm.state/work/data/2026/12/09/family-feature-audit/AUDIT.md`. Its
  gaps are filed as v9 items #518-#526, titled `[Family gap]`.
