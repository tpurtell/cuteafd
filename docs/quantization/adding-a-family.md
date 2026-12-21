# Adding a family to MCQ

A family is one file: `quantization/mcq/adapters/<family>.py`, copied from [`adapters/_template.py`](../../quantization/mcq/adapters/_template.py). The adapter is the only family-specific code in MCQ. It never touches files, Hessians, codebooks or recovery. `adapters/glm5_flash.py` is the worked example (MC package, KDA and MLA attention, mHC streams, a bundled MTP drafter); `adapters/ling3.py` is the plain-package example (FP8 source, grouped router); `quantization/tests/mcq_synthetic.py` is the smallest runnable one.

MCQ is the encoder tool to build on: a new family is an adapter, never its own pipeline ([module map](../../quantization/README.md#module-map)). The adapter lands on `dev` as its own reviewed change (numerics review tier) before the quant run that uses it. The brief for the run then starts from [`brief-template.md`](brief-template.md).

## What the adapter answers

| Question | Methods |
|---|---|
| What the checkpoint holds | `units`, `complete`, `tokens`, `modules`, `role`, `audit`, `working_set`, `read_plan` |
| How one unit is computed, in causal order | `build`, `stages`, `expert_groups`, `routes`, `expert_math`, `finish` |
| How the vendor computes it | `kind`, `probes`, `reference_tokens`, `reference`, `load_experts`, `exact` |
| What the package metadata needs | `view_config`, `expert_patterns` |
| What decides the numbers | `pins`, `numeric_files`, `chat` |

Each method's contract is its docstring in `_template.py`. The calibration types (`Capture`, `ExpertSpec`, `ExpertMath`, `UnitContext`) are in `calibrate.py`.

## Rules every adapter keeps

1. **Geometry from the source.** Read `config.json` and the safetensors headers. No side files and no hard-coded tensor lists, so a small snapshot with the real config shape runs the same code in the CPU suite.
2. **One role per tensor:** `core` (quantized at each core width, native in `original`), `expert` (routed, stored once at the expert width) or `native` (kept byte for byte). `audit` fails on a tensor without a role and compares each layer's native leaves with the vendor module's own state. A name pattern alone is not a check.
3. **Vendor arithmetic.** Use the pinned fork's or the pinned vendor implementation's own block math. Do not re-derive attention or activation math in the adapter. List every source file whose arithmetic runs in `numeric_files`, and the third-party pins in `pins()`; both go into the numeric identity.
4. **Captures from the source.** `stages` yields one `Capture` per shared input, with rows from the source module: calibration runs on the original model's activations, so no capture depends on another's encode, and one forward may record every capture of a layer. Keep the row tensors, their order and their dtype stable: they are the numeric contract. A native table too large for the core lease goes in `native=True` read units that `gather` sees once; `stored` and `extras` store a native tensor converted (with its scale) when the engine's format asks for it.
5. **Sealing order is the file order.** `modules(unit)` lists core modules in capture order, then experts ascending with their parts in `ExpertSpec.stages` order. The writer plans offsets from it and refuses any other order.
6. **Leases are borrowed.** A lease's tensors are views of a buffer that is refilled after release. Copy what you keep.
7. **Scratch is layer-local.** Per-unit intermediates go to `context.scratch(name)` and are deleted when their last reader is done. Only the routed layer's input bank stays in memory across captures.
8. **Routing.** `routes` yields the native top-k and, from `calibrate.candidate_routes` with the family's own ranking score (bias and correction terms as the reference applies them), the next k candidates. A group-limited router uses `grouped.grouped_candidate_routes` and names its contract. Dense FFNs and shared experts are core modules and take no recovery.

## Checklist before the first pilot

- [ ] Every tensor has a role, and the audit's byte totals match the download.
- [ ] `assets` lists the source license file (`LICENSE`, or its own name such as `LICENSE.md`) and the tokenizer and template files the package must carry.
- [ ] MLA: `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa` and `o_proj` are core; only the absorbed `kv_b_proj` is native. An indexer's own `wq_b` is a different tensor and stays native with the indexer.
- [ ] Top-k, the routing function (softmax or sigmoid, biases, scaling) and the ranking score are taken from the reference, not from another family.
- [ ] Thinking mode and template date are in `chat`, as values the checkpoint's template accepts.
- [ ] Drafter units (MTP and similar) are in `units()` after the head and are calibrated from the target's hidden states (the head passes them on). Quantize the MTP layer by default: every eligible MTP core projection (block attention, shared experts, and eligible envelope projections such as `eh_proj` or `fc_embedding`/`fc_hidden`) takes the `core` role at `core_widths` / `core_code` (kept BF16 in MC `original`; original BF16 MTP weights can always be spliced in later while re-encoding is expensive), while non-linear or non-128-divisible leaves (norms, routers, hyper-connections) stay `native`. MTP routed experts are `Module(..., expert=True, drafter=True)` with the `drafter` role and follow the expert allocation (uniform `expert_bits` or mixed-bit allocation, in the `mtp` shard stack for FITQ 2.0 and compact views for MC, with MC `original` keeping the BF16 copy byte for byte, ask #250).
- [ ] Whole documents: the adapter computes attention over whole records in query blocks with the vendor's own selection (indexer/top-k, sliding windows), and sets `whole_documents = True`. No tensor may grow with the square of the record's length, the selection scores and the mask included: split the queries into blocks, and where a block's size cannot change the arithmetic take it from a byte budget (`qwen4_moe.py`: 1 GiB per call). A BF16 product may round differently with another number of rows, so the number of queries stays fixed and heads or batches are split instead; where a selection can tie, keep the block fixed and say why (`glm5_flash.py`). Until then a recipe in the default `long_context = "full"` mode is refused. The pilot reaches the first long-attention layer.
- [ ] `split_inputs` names the matrices whose input a tensor-parallel layout would split across GPUs, as patterns (`()` for none), also where the engine offers no such layout yet. A recipe with `rotation = "wide"` is refused without it.
- [ ] `probes` returns real held-out tails that reach every code path, including one longer than the attention selection's cutoff.
- [ ] `kind` tells apart every unit that computes something different: attention kind, dense or routed, an activation limit that acts, an extra table, the head, the drafter. The probe and the held-out check run the first unit of each and nothing else.
- [ ] `reference_tokens` is past the attention selection's cutoff and longer than one query block: the vendor takes that record in one call, our path in blocks. `reference` must run the vendor's own functions, not our blocked ones.
- [ ] A limit that ordinary input rarely reaches (a SwiGLU clamp) has an `act_limits` that makes it act in the probe.
- [ ] `exact(unit)` is True wherever the calibration path can equal the vendor forward bit for bit; the routed sum is the usual exception and is held to `reference_bar`.
- [ ] `working_set` names every device and disk owner at the peak, from geometry. The activation edge is two boundaries: tokens × streams × width × dtype bytes each. The expert encodes' share comes from `encode.group_bytes`; the sum stays above the peak the probe measures.
- [ ] Where a call is split to bound memory, the split follows from the record's length and a constant, never from the card or its free memory: on CUDA it can reach the encoded bytes.
- [ ] A tiny snapshot builder and a CPU test (`quantization/tests/mcq_<family>_tiny.py`, `test_mcq_<family>.py`): audit, the probe (and that it fails when our path is changed), a full run, kill and resume with identical bytes, and `verify`.

## Order of work on real weights

1. `corpus`, then `audit`. Fix roles until the audit passes and its totals are right.
2. `probe`: one layer of every kind against the vendor's forward, and the GPU memory of the largest work. A mismatch here is a wiring error in `stages`, `routes`, `expert_math` or `finish`; it is found before a day of encodes.
3. A pilot of the new code (`run --layers N`, `verify --layers N`) on a GB10 host or maxq, reported on the item with the determinism checks a new adapter owes: 1 worker against the profile's worker count, and a kill in the routed layer's expert phase followed by a resume, both byte-identical (`run --witness` records the raw Hessian, route and boundary digests to compare).
4. The engine side, if the family is new to the engine, is separate work: the loader and planner must accept the package (`verify --planner` runs `cuteafd plan --require-ready` on every view). That check is mandatory before serving. Publishing needs the complete package verification and not the loader check (TJ ask #204); see the operator page's Publishing section.
