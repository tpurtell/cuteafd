# Quantization brief template: MCQ

**Every quant brief starts from this file.** Copy it, fill in §0 and the recipe, and append a **Model addendum** (§5) with only what is specific to the checkpoint. The addendum never restates or weakens a rule here; a real exception names the rule and gives the reason.

Quants are made by **MCQ** (`quantization/mcq/`), one streaming pipeline for every family and codebook. A brief no longer describes dataflow, recovery, numerics or file layout: the base owns them (§2). Nothing is copied from an older family directory.

**MCQ is the encoder tool to build on.** New quantization work extends MCQ (an adapter, a codebook, or a step in the module that owns it; [module map](../../quantization/README.md#module-map)). A brief never asks for a per-family pipeline or a second encoder. Past quants reproduce from their pinned commits ([`docs/quant-reproduction-pins.md`](../quant-reproduction-pins.md)).

- Operator page (commands, run root, resume, environment): [`quantization/README.md`](../../quantization/README.md).
- A family MCQ does not know yet: [`adding-a-family.md`](adding-a-family.md) first, as its own reviewed change.
- A new EXL3 codebook: [`adding-a-codebook.md`](adding-a-codebook.md) first.
- Package format: [`docs/mc-checkpoints.md`](../mc-checkpoints.md). Read all of it.

## 0. Operating context (fill in per run)

- **Host and job.** A quant runs as a `peerswarm job run` on kakapo or cassowary (GB10, `host_class = "gb10"`, `--locks <host> --exclusive`, expert dev image) or on maxq (`host_class = "rtx"`, `--locks maxq`), from a task worktree at the latest `origin/dev` with submodules at their pins. The host class is part of the numeric identity: a run resumes only on the class it started on.
- **Source.** The complete download, read through the SparkNest mount (`/mnt/sparknest/hf-home/hub/...`) or a full local copy. No replica is needed: MCQ streams each layer and prefetches the next to local disk. Re-verify every architecture fact in the brief against the complete download; briefs written mid-download have been wrong.
- **Quantizer.** The GPTQModel fork is the submodule `third_party/gptqmodel`. A quantizer change lands on fork main first, then the pin and `third_party/gptqmodel.lock.json` move in the engine branch. The pin is inside the numeric identity.
- **Source lock (required before every pilot and full run).** MCQ's identity records the lock file's revision and tree hash, but it only reads the JSON (`mcq/fork.py:28-31`) and imports whatever `MCQ_GPTQMODEL_ROOT` or the submodule directory holds (`mcq/fork.py:13`). The job therefore proves the imported fork itself first, with the check in [`quantization/README.md`](../../quantization/README.md#source-lock-check): override unset, fork clean, fork HEAD equal to the gitlink and the lock revision, tree hash equal to the lock, and the revision on the pinned origin's main. The report quotes its output.
- **FITQ 2.0 calibration & sensitivity publication.** New FITQ 2.0 encodes use our pinned calibration panel `wrldsuksgo2mars/agentic-quant-panel-fitq-v1` (once published) with stock `Morrowmake/fitq` (`v2.0.3+`, padding-reduced batching, `--also-out` single-pass multi-output, bundled MTP quantized). Immediately after the Fisher sensitivity + `H_out` phase completes — before deleting `hout/` — pack with `fitq stats export` (lossless `0.50×` upper-triangle FP32 safetensors `H_out` + sanitized `sensitivity.json` + `meta/`), run `fitq stats verify --include-hout` and a public scrub audit, and upload cleanly over HTTP LFS (`python -m quantization.mcq.hub_lfs --repo-type dataset ...`; `HF_HUB_DISABLE_XET=1`, `constants.HF_HUB_DISABLE_XET = True`, 16 workers, never Xet) to a public HF dataset `main` branch named `wrldsuksgo2mars/<MODEL>-sensitivity-FITQ-<ver>-<panel>` (always `-sensitivity`, e.g. `-FITQ-2.0.3-agentic-v1`; `-FITQ-2.0.1-auto` for stock default). On `maxq`, stage large `H_out` exports on `/mnt/c/temp` rather than `/data`.
- **Approvals.** The brief states who approved the run and the upload. Uploads are public (TJ ask #204) and happen only after the complete local package is verified. Publishing needs a complete package verification (held-out bars, format and source-byte checks, golden decode, and the recorded inventory). The loader check (`verify --planner`) is optional for publishing and mandatory only before the package is served (TJ ask #204).
- **Decisions go to TJ**, through the coordinator: anything that changes numerics, bars or the published name is reported before it is acted on.
- **The run root and the output**, the recipe file and the panel snapshot path. A pilot is needed only for new adapter or encoder code, or a new recipe; it never shares a run root or an output directory with the full run (the journal refuses a root whose unit list or file plan changed), and the brief then names both.
- **The commands**, each a detached job (`python -m quantization.mcq <command> --recipe R --root ROOT`). Full root: `corpus`, `audit`, `run` (it starts with the layer probe), `release` (card, baseline, `verify --baseline`, `publish`, the SparkNest import and the removal of the run's scratch, in one resumable command; `--dry-run` first; a job holding the GPU lock stops after verify, a job without locks does the rest). A pilot root, where one is needed: `corpus`, `audit --layers N`, `run --layers N`, `verify --layers N`. Exact arguments are on the operator page.

## 1. Recipe file

One TOML file decides the output. It has exactly these keys, plus the optional `refit_scales`, `long_context`, `rotation`, `expert_widths` and `expert_target` (`quantization/README.md`, `mcq/cli.py`); anything else is refused
(`cli.py` `Recipe`).

| Key | Meaning |
|---|---|
| `adapter` | The family adapter, a file in `quantization/mcq/adapters/` |
| `source` | Absolute path of the source snapshot directory |
| `codebooks` | Registered EXL3 codebooks (`mcg`, `mul1`): one package each, all from one pass. An entry `{codebook = "mul1", expert_bits = 3}` adds a package whose routed experts take another width; packages of one codebook share every core encode. |
| `expert_bits` | Width of the routed experts (K4 unless the addendum says otherwise) |
| `expert_widths` | Optional, for a recipe with one codebook and no `refit_scales`: two widths of the codebook, the lower one first, such as `[3, 4]`. In every decoder layer, the routed-expert matrices with the larger predicted error take the upper width; gate and up share one. `expert_bits` then is only the width of a drafter's experts |
| `expert_target` | Optional, with `expert_widths`: the mean width of every decoder layer, such as 4.125; default half of the matrices at each width. It must give every layer a whole number of matrices, and the package is named by both widths and the mean (`-K4-5M4P125-MC`) |
| `core_widths` | `[8, 6]` for an MC package; `[]` for a plain package (below) |
| `panel_revision` | The calibration panel revision; new quants use agentic-quant-panel-v3 `e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99` |
| `output` | The directory that holds the packages, one per codebook, each named by `mcq/naming.py`: `<Model>-<CODEBOOK>-K<bits>-MC` (MC) or `<Model>-<CODEBOOK>-K<bits>` (plain), the same name as its Hub repository |
| `refit_scales` | Optional, default 0 (off). Rounds of the fork's refit of the stored scales once the codes are fixed, for `mcg` and `mul1` (FITQ 2.0 always refits and is written once). When set, each of their packages is written twice from the same encodes: without the refit (the package an off run writes, byte for byte outside its provenance) and with it, named `...-K<bits>-REFIT-MC`. Only the scale tensors differ |
| `long_context` | Optional, default `"full"`: long-context records whole. Refused for an adapter that does not declare `whole_documents`. `"windowed"` (2,048-token windows) only reproduces an older quant from its pinned recipe |
| `core_code` | FITQ 2.0 uses `codebooks = ["fitq2"]`, `core_widths = []` and `core_code = "fq6"` (default) or `"plain8"`. Every rotation is 128 × 128. |
| `[numerics]` | `covariance` and `host_class` are required. `covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"`; `host_class` is `gb10` or `rtx` |

The MC contract the recipe selects:

- **MC package** (`core_widths = [8, 6]`): schema `cuteafd-mc-v1`. Routed experts are encoded once and shared by every view. Each core module is encoded at K8 and K6, in every codebook, **from one Hessian**. Every capture, expert stage and boundary is the source model's own forward (`calibrate.ACTIVATIONS = "original"`): no encode feeds back, so one pass writes every codebook's package. `original` keeps the source core byte for byte. Every MC family serves `original`, `k8-compact`, `k6-compact` and the load-derived `fp8-compact`.
- **Plain package** (`core_widths = []`): routed experts in EXL3, every other tensor the source's own bytes, no MC views. This is the form for an FP8-origin source, which never gets a quantized core. Start from a BF16 original whenever one exists.
- **Kept native in every view:** what the adapter's audit assigns the `native` role: embeddings, routers, norms, sinks, indexers, the absorbed MLA `kv_b_proj`, recurrent pieces, towers, lookup tables. **MLA `q_b_proj` is a core module and is quantized.**
- **Bundled drafter** (MTP and similar): calibrated in the same pass from the target's own hidden states (its last decoder output, paired with the next token as the vendor drafting step does). **Policy: always quantize the bundled MTP layer**—original BF16 MTP weights can always be spliced in from upstream later, while re-encoding is expensive. Every eligible MTP core projection (block attention, shared experts, and eligible envelope linears) follows the core bitrate (`core_code` in FITQ 2.0; `core_widths` in MC compact views, kept BF16 in `original`), and MTP routed experts follow the expert allocation (uniform `expert_bits` or mixed-bit allocation, stored in the `mtp` stack for FITQ 2.0 and as one packed copy across MC compact views while `original` keeps their BF16 source tensors byte for byte, TJ ask #250). A plain FP8-origin package keeps its native FP8 drafter.
- **Thinking mode and template date** are the adapter's `chat` arguments. State them in the addendum as values the checkpoint's template accepts, and calibrate in the mode the engine serves by default.

## 2. What the base guarantees

A brief does not restate these. Each is enforced by code and by the MCQ test suite (`quantization/tests/test_mcq_*.py`); the footnote names the run that paid for the rule.

| Area | Guarantee | Where |
|---|---|---|
| Streaming | Weights are read once as byte extents; the next layer is prefetched to local disk under a disk cap and a RAM cap; no source file is mapped; experts come into memory a group at a time | `source.py` |
| Calibration order | One causal pass over the original model's activations: every capture's rows, expert stage and next boundary come from the source weights; no K8 or encoded forward feeds back. Each Hessian is accumulated once and encoded once per codebook [1] | `calibrate.py`, `encode.py` |
| Corpus | The pinned panel, all three components, rendered with the checkpoint's own tokenizer and template; long-context records whole, not in 2,048-token windows, through an adapter that declares it (`whole_documents`); held-out never enters calibration | `panel_corpus.py`, `cli.py corpus` |
| Expert prior | Every routed expert blends its native linear `g`-weighted `H_nat = sum_t g_t x_t x_t^T` (`sqrt(gamma)` row scaling across all routed stages) smoothly with a global covariance prior of strength `alpha = 2 * width` rows (`min_expert_rows` overrideable, zero cutoff cliff, `count = n + alpha`): stage 0 shares one exact layer-level `H_all = X_all^T X_all` read-only across all experts, and stage 1 accumulates a deterministically strided corpus-uniform `A_down` over `min(N, 32_768)` rows (`expert_prior_samples`), scale-matched to `mean(gamma_nat)` (`w_nat = sum_t g_t`) with isotropic identity rows only if the corpus has fewer than `alpha` rows total. Per-expert provenance is recorded [2] | `calibrate.py` `ExpertBank`, `encode.py` |
| Numerics | The covariance contract, row order, sum order and math flags are pinned recipe fields inside the numeric identity; TF32 off and refused if the environment overrides it [3]; non-finite values and a K6 training error above 1e-3 stop the run | `calibrate.py` `NumericContract`, `encode.py` |
| Routed outputs | Summed on the device in ascending expert order (FP32); unsummed per-expert outputs are never stored [4] | `calibrate.py` `_Reducer` |
| Memory | Admission before layer 0 against named owners: one pool by `MemAvailable` on GB10, device and pinned host on RTX with WSL2 headroom | `profiles.py`, `cli.py _admit` |
| Recovery | Sealed-layer granularity: a crash loses at most the open layer; restart truncates each file to its committed length and replays from the rolling two-boundary activation edge. A changed identity refuses the resume [5] | `journal.py` |
| Hashing | XXH3 only (edge boundaries, sealed segments). No SHA-256 over weights locally; the MC format's digests cover names and small metadata files | `journal.py`, `writer.py` |
| File layout | Every file planned before the first byte and appended in place: at most one file per layer per stack, 2 to 5 GB files of whole layers, stacks never mixed [6] | `writer.py`, `file_layout.py` |
| Progress | `progress.json`, `events.jsonl`, a stall alert and a clean stop without progress (5 to 15 minutes, by phase); a batch over four times the usual time per matrix of its kind (codebook, refit rounds, width, shapes; at least 60 s) ends the process with status 76; the first batch of a kind has no usual time yet, so a hang there waits for the stall stop | `journal.py` `Watchdog`, `encode.py` `overdue` |
| Verification | Held-out bars from packed bytes, format and index checks, native bytes against the source, golden decode against the engine's reference, the real loader on every view | `verify.py` |
| Publishing | One resumable `release`: verified, public HTTP LFS with a receipt; refuses an unverified package or one that changed after its verification; then the hard-link stage, the no-copy SparkNest import with its keep ref, and the removal of exact paths the run owns once SparkNest's copy is hashed again. Loader readiness gates serving, not publishing (§0) | `release.py`, `publish.py`, `hub_lfs.py`, `postpublish_inputs.py`, `mc_postpublish.py` |

[1] TJ #18963 (2026-12-11): calibrate every layer on the BF16 model's real inputs, with no error propagation and no K8 rerun, which also lets MCG, MUL1 and FITQ share one pass. [2] Hy4 stopped at layer 26 on an expert with no natural rows. [3] Muse's FP32 outer sum gave an indefinite Hessian; NGC images set TF32 overrides. [4] Hy4's unsummed spool wrote and re-read 100.5 GiB per routed layer and hung maxq. [5] Inkling resumed twice after SparkNest EIO; a scatter-written memmap cost 107 s per expert. [6] Ergo K4-MC shipped 2,299 files and overflowed a SparkNest manifest.

## 3. Probe, first layers and bars

- **Audit** over the complete download: every tensor has one role, the planned files and the working set are reported. Read it before anything else runs.
- **Layer probe:** `run` starts with it (`probe` does it alone): one layer of every kind against the vendor forward, and the GPU memory of the largest work. Report its peaks.
- **First layers:** the run checks the packed bytes of the first layer of each kind on held-out text and stops on a miss; the numbers are in `journal/events.jsonl` (`heldout`). Report them when the first routed layer is sealed, with the recovery distribution, wall time per layer by stage, the disk and memory peaks from the admission event, and anything odd.
- **Pilot**, for new adapter or encoder code or a new recipe only: in its own run root and output (§0), `run --layers N` with N chosen to reach the first routed layer (and each attention kind when that is cheap), then `verify --layers N`. Report before the full run.
- **Bars** (held-out NMSE from packed bytes): K8 ≤ 1e-4, K6 ≤ 1e-3, experts ≤ 1e-2 at K4, 4e-2 at K3 and 8e-2 at K2, all finite. They catch broken encodes; quality is the engine's fidelity verdict.
- These are not quality gates. Quant quality is the engine's generated-row verdict on the published package.

## 4. Report

On the item (and the GitHub issue when there is one): repo and revision; cuteafd commit, fork pin with the source-lock check's output, panel revision and the run identity; per-layer wall time and the total; view sizes and file counts per stack; the per-module error table (`per-module-errors.csv`); the recovery distribution; the verification status, and the loader result on each view or `loader-pending` with the engine item that will close it; the publish and post-publication receipts; what was deleted (under which authorization) and what was kept.

**Model card.** The package's `README.md` is written before the final `verify --baseline`, so the verified inventory includes it. Start from the GLM 5.3 MC card (`wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC`). Front matter: `library_name: cuteafd`, `base_model`, the source's real license, tags `exl3` and `mixture-of-experts`. The source license file (`LICENSE`, or its own name such as `LICENSE.md`) ships in the package: it must be in the adapter's `assets`. Body: what the views are and their sizes, how it was made, a recipe table (codebook, widths, covariance contract, calibration panel revision and token count, the low-row recovery counts from this run), how to run it, license. Every number comes from this run's receipts; provenance (source repo and revision, fork pin, panel, run identity) is already in each view's `quantize_config*.json` and is not retyped by hand. No repair narratives and no quality claims.

Code never lives only on the quant host: an adapter, a codebook or a base fix is a reviewed branch on `dev` (or fork main) before the run that uses it.

---

## 5. Model addendum

*(Append: source repo and pinned revision; reference code in authority order and the pinned Transformers version; architecture and the unit list; size estimate from the audit; top-k and the router's ranking score; thinking mode; the core module list (for MLA, state that `q_b_proj` is quantized); the keep-native list; special tensors and their formats; the adapter and codebook used, or the items that add them; pilot layers; extra bars; the published name; the engine follow-ups this checkpoint needs.)*
