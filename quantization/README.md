# Quantization

New quants are made by **MCQ** (`quantization/mcq/`): one streaming pipeline for every family and codebook. This page is its operator page.

**MCQ is the encoder tool to build on.** New quantization work extends MCQ: a family is an adapter in `mcq/adapters/`, a codebook is a fork plugin plus its MCQ wiring, and a new step goes into the module that owns it. Do not add a per-family pipeline, a second encoder, or encoder code outside `quantization/mcq/`.

- Writing a brief: [`docs/quantization/brief-template.md`](../docs/quantization/brief-template.md).
- A new family: [`docs/quantization/adding-a-family.md`](../docs/quantization/adding-a-family.md). A new codebook: [`docs/quantization/adding-a-codebook.md`](../docs/quantization/adding-a-codebook.md).
- Package format: [`docs/mc-checkpoints.md`](../docs/mc-checkpoints.md).
- The legacy per-family pipelines, the V4.1 K3.25 tools and the DS4 EXL3 quantizer that made the earlier published quants were deleted (#451, #985). Each published quant's producing commit, fork pin, panel and receipts are in [`docs/quant-reproduction-pins.md`](../docs/quant-reproduction-pins.md); reproduce one from its pinned commit. Ergo's reply-reference source pass runs on the MCQ adapter `mcq/adapters/ergo.py` (#588), which encodes nothing.

## Module map

Everything is in `quantization/mcq/`; tests are `quantization/tests/test_mcq_*.py` (the cpu-gate's `--mcq` suite).

| Module | Owns |
|---|---|
| `cli.py`, `__main__.py` | The recipe and every command (`python -m quantization.mcq <command>`) |
| `adapters/` | Family adapters, the only family-specific code (`_template.py`, `glm5_flash.py` the worked example) |
| `source.py`, `fork.py` | Streaming snapshot reads; the pinned GPTQModel fork import |
| `panel_corpus.py`, `tekken.py` | The pinned calibration panels: render, prepare, load |
| `panel_v5.py` | Panel v5 for one checkpoint: render every record whole, with the family's "off" effort in the header where no answer has reasoning; conversations with some reasoning keep the effort |
| `calibrate.py`, `grouped.py`, `kda.py`, `ling3_ops.py` | The causal calibration pass, Hessians, smooth global expert priors, grouped routing eligibility, family block arithmetic |
| `encode.py`, `predict.py`, `allocate.py` | Codebook encodes, mixed expert widths |
| `probe.py`, `heldout.py`, `profiles.py` | The layer probe, held-out bars, memory admission |
| `journal.py`, `supervise.py` | Identity, sealed-layer resume, restarts |
| `writer.py`, `file_layout.py`, `mc_package.py`, `plain.py`, `naming.py` | Package files and layout, MC format records, plain packages, names |
| `reply_ref.py` | The reply-reference sidecar (encode-side sums and the stand-alone pass) |
| `engram_fp8.py` | FP8 Engram tables for a Hy4-flash FITQ 2.0 package ([format](../docs/mc-checkpoints.md#fp8-engram-tables-in-a-fitq-20-package)) |
| `verify.py`, `fitq_reference.py` | Verification from the packed bytes |
| `fitq2.py`, `fitq2_verify.py`, `width_map.py` | FITQ 2.0 packages (`codebook = "fitq2"`): the safetensors container plus `cuteafd.json`, written from the encoder's 2.0 records; `verify-fitq2`; external `qf-widthmap/1` per-module allocation (`width_map` / `--width-map`), `int8row` embeddings, and weight-only quantized vision linears. Named `<Model>-FITQ2-<bpw>bpw` for a mix of codes (`3bpw`, `2.75bpw`, `1.5bpw`) or `<Model>-FITQ2-K<width>` for one code (`K4`, `K1.25`, `K0.5`); never `-MC` or `-REFIT` |
| `publish.py`, `hub_lfs.py`, `hub_requirements.py`, `postpublish_inputs.py`, `mc_postpublish.py`, `release.py` | HTTP LFS publication (models and datasets via `python -m quantization.mcq.hub_lfs`), SparkNest stage and import, the one-command release |

## The recipe

One TOML file names everything that decides the output; nothing else is configurable. The keys are listed in the brief template (§1). Calibration runs on the original model's activations (every capture, expert stage and boundary is the source forward; nothing encoded feeds back), so one pass writes one package per listed codebook into `output/<name>`, named by `mcq/naming.py` (`<Model>-<CODEBOOK>-K<bits>-MC`, which is also the Hub repository name). Example (the Qwen4-35B-A3B MC run):

```toml
adapter = "qwen4_moe"
source = "/mnt/sparknest/hf-home/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c06f0c19d9411aba77f8d5948f69ae825c7161cb"
codebooks = ["mcg", "mul1"]
expert_bits = 4
core_widths = [8, 6]
panel_revision = "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99"
output = "/home/tj/Developer/cuteafd/peerswarm.state/work/scratch/<run>/full/output"
long_context = "full"   # the default; whole long documents

[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "rtx"   # maxq; "gb10" on kakapo and cassowary
```

`long_context = "full"` (the default) renders the panel's long-context records whole, and the run computes attention over
whole records as the engine does. An adapter that does not declare `whole_documents` is refused in this mode, with a
message saying what to update; adapters are brought up to it when their family is next quantized.
`long_context = "windowed"` (2,048-token windows) only reproduces an older quant from its pinned recipe.

With `panel_revision` set to Panel v5's commit (`naming.PANEL_V5_REVISION`), `corpus --panel DIR` renders `DIR/calibration.jsonl`
with `panel_v5.py` and prints the manifest's SHA-256. Put it into the recipe as `panel_manifest_sha256`: every other command
refuses a corpus with another manifest. v5 needs `long_context = "full"`. It has no held-out split: the probe
and the bars beside the run use the tails of its first records, which the calibration has seen too.

MC recipes select compact views with `core_widths = [8, 6]` or a subset.
For EXL3, `core_widths = []` keeps the source core byte for byte and writes no MC views.
For FITQ 2.0, use `codebooks = ["fitq2"]` and `core_widths = []`. The encoder writes a single quantized core.
`core_code` defaults to `"fq6"` and also accepts `"fq4p5"`, `"fq5"`, `"fq5p5"` and `"plain8"`.
For any core other than `fq6`, append its code to the package and Hub repository name, for example
`Model-FITQ2-K4-fq5p5` or `Model-FITQ2-3bpw-fq5`. Verification and publication check the name against the stored core.
Keep separate output directories for separate runs.

`refit_scales = N` (optional, off by default) refits the stored scales of `mcg` and `mul1` to the finished codes and
writes each of their packages twice from the same encodes: as an off run writes it, and as
`<Model>-<CODEBOOK>-K<bits>-REFIT-MC` with the refitted scales. The codes are the same bytes in both. FITQ 2.0 always
refits its FP32 row scales and writes one package. Every rotation is 128 × 128.
The golden decode holds the fork's decode to `fitq_reference` (the 2.0 format text) and to the engine oracle's code
values, bit for bit; `verify-fitq2` also decodes whole matrices through the fork's 2.0 decoder.

`expert_widths = [3, 4]` (optional; one codebook, no `refit_scales`) writes one package whose routed experts take two
widths of the codebook. In every decoder layer, the matrices with the larger predicted error take the upper one; gate
and up share a width, down has its own. Every layer's experts are read twice: first each Hessian gives the error its
matrix would leave (`mcq/predict.py`), then the layer's widths are chosen (`mcq/allocate.py`) and every matrix is
encoded once. The bytes of each matrix are those of a package with one width. `expert_target = 4.125` sets the mean of
every layer, by default half of the matrices at each width. A target that does not give every layer a whole number of
matrices is refused, with the nearest valid ones. The package is named by both widths and the mean
(`-MUL1-K3-4M3P5-MC`), and `expert_bits` is then the width of a drafter's experts.

A `fitq2` recipe writes several packages from one pass: each `expert_widths` entry is one to three FITQ 2.0 widths and
makes one package, and `expert_target` is one number or one per entry. Run 1 for Qwen4 is
`expert_widths = [[2.5, 3.5], [3.5, 4.5], [3.5]]` with `expert_target = [3, 4, 3.5]`: `-FITQ2-3bpw`, `-FITQ2-4bpw` and
`-FITQ2-K3.5`, each with the fq6 core. Run 2 is `expert_widths = [[1.25, 1.75, 2], [1.25], [0.5, 1], [0.5]]` with
`expert_target = [1.5, 1.25, 0.75, 0.5]`: `-FITQ2-1.5bpw`, `-FITQ2-K1.25`, `-FITQ2-0.75bpw` and `-FITQ2-K0.5`, on the codes
below 2 bits (fq0p5 .. fq1p75, #1051). Each mix meets its target exactly in every layer (`allocate.Ladder`): the choice
of least predicted error, each matrix's prediction times its code's distortion constant, freely over the whole layer.
The constants (`mcq/fitq2_distortion.json`) are measured once from the fork's encoder on rotated-basis Gaussian tiles
at the run's beam (`python3 -m mcq.distortion`, from `quantization/`); with two widths they cancel, with three their
ratios decide. A plain entry rides along at its one width. Every (matrix, code) and every core matrix is encoded once and written into
every package that takes it, and the run ends with `verify-fitq2` on each package (receipt
`RUN_ROOT/packages/<name>/verify-fitq2.json`); `mcq verify` does not take fitq2 recipes.

For external per-module / per-expert FITQ 2.0 allocations, pass a `qf-widthmap/1` JSON file via
`width_map = "/path/to/map.json"` in the recipe TOML or `--width-map` on `audit`, `probe` and `run` (strictly mutually
exclusive with `expert_bits`, `expert_widths`, `expert_target` and `core_code`; optional `package_name` overrides the
default `<Model>-FITQ2-<bpw>bpw` name). A width map resolves every module's exact code across dense, attention, shared,
head, MTP (`fq0p5`..`fq6`, `plain8`, `exact`), heterogeneous per-layer / per-expert routed experts (`fq0p5`..`fq6`),
`embedding` (`exact` or `int8row`), and 128-aligned 2D `vision` linears (`exact`, `plain8`, or `fq0p5`..`fq6`,
weight-only `H = I`). Resolution fails closed on unknown top-level keys, `:EFFORT` suffixes (MCQ uses pinned
`FITQ_BEAM=1024`), and any omitted module or checkpoint section unless explicitly covered by `groups`, `role_codes`,
top-level section keys, or an explicit `default` inside the width map JSON; `mcq audit --width-map` lists every module
that received a map-declared default vs an explicit override. Single-pass calibration, cold-expert recovery, and
`Journal` resume safety (content-addressed canonical digest in numeric identity) remain unchanged.

A pilot has its own recipe file, identical except `output = ".../<run>/pilot/output"`. `output` and `source` are locations and are not part of the numeric identity (`Recipe.identity` in `mcq/cli.py`).

## Commands

Every command is `python -m quantization.mcq <command> --recipe RECIPE --root RUN_ROOT`, run from the checkout root inside the dev container, as a `peerswarm job run` (below).

```bash
M='python3 -m quantization.mcq'
S=/home/tj/Developer/cuteafd/peerswarm.state/work/scratch/<run>
PANEL=/mnt/sparknest/hf-home/hub/datasets--wrldsuksgo2mars--agentic-quant-panel-v3/snapshots/e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99

$M corpus    --recipe $S/full/recipe.toml --root $S/full --panel $PANEL
$M audit     --recipe $S/full/recipe.toml --root $S/full
$M run       --recipe $S/full/recipe.toml --root $S/full
(cd $S/full/output/NAME && find . -type f -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum) > $S/full/NAME.sha256
# Per package: NAME from run.json (or the audit); one baseline each.
$M verify    --recipe $S/full/recipe.toml --root $S/full --codebook mcg --baseline $S/full/NAME.sha256 \
    [--planner <cuteafd binary> --plan-args '--layout --rtx 2 --spark-ranks 6 --workspace-manifest <PROGRAMS.json>']
```

**No separate pilot when only the model is new.** `run` begins with the layer probe (one layer of every kind, alone), and its first layers are the pilot: after the first layer of each kind is encoded it measures the packed bytes on held-out text and stops if a bar is missed. Layers are sealed as they finish, so nothing is encoded twice. New code or a new recipe is compared on a few layers with `run --layers N` and `verify --layers N`, in a run root and an output of its own: a run's identity includes its unit list, and the journal refuses a root that holds another one.

What each command does:

| Command | What it does | Needs |
|---|---|---|
| `corpus --panel PANEL_SNAPSHOT` | Renders the pinned panel with the checkpoint's tokenizer into `RUN_ROOT/corpus` | CPU |
| `audit [--layers N]` | A role for every source tensor, the planned files per stack, the working set. Reads headers only | CPU |
| `probe [--workers N]` | The layer probe alone: our forward against the vendor's and the GPU memory of the largest work, one layer of every kind. Writes `probe.json`. `run` does it by itself when the run root has no receipt for the same recipe, code, corpus, worker count and card | GPU |
| `run --layers N` | Pilot: the embedding and the first N layers. Writes no package metadata | GPU |
| `run` | The probe, then the full causal pass; ends with the package metadata. Goes on from its journal after a crash; repeat the same command to resume | GPU |
| `verify [--layers N] [--codebook C]` | One package (`--codebook` when the recipe lists several): held-out bars from the packed bytes; for a complete package also the format, source bytes and the golden decode. Writes `packages/NAME/verification.json` | GPU |
| `verify --baseline SHA256FILE` | A complete package verification (status `loader-pending`) with the package inventory that `publish` checks | GPU |
| `verify --baseline SHA256FILE --planner CUTEAFD --plan-args '...'` | The same plus the real loader on every view (status `passed`). Required before serving, optional for publishing (see Publishing) | GPU |
| `publish OUTPUT/NAME --repo ORG/NAME --baseline SHA256FILE --root RUN_ROOT/packages/NAME [--dry-run]` | Verified, resumable HTTP LFS upload with a receipt | network, no GPU |
| `postpublish-inputs --root RUN_ROOT/packages/NAME` | The packet and the token-free Hub audit that `mc_postpublish stage` takes | network, no GPU |
| `release --package NAME --repo ORG/NAME --card CARD [--discard OTHER] [--dry-run]` | Everything from the card to the SparkNest import and the removal of what the run owns, resumable (see Publishing). Runs `verify`, `publish` and `postpublish-inputs` itself | network, the host's GPU for the verify step (none for FITQ 2.0) |
| `fitq2-card --package NAME --card OUT.md [--fidelity RECEIPT]` | A FITQ 2.0 package's model card for `release`, from the package, `run.json` and the source README (see Publishing) | no GPU, no network |

`probe`, `run` and `verify` take `--gpu-share S` (default 0.80; see GPU memory). Other `run` options: `--workers N` (expert slot workers; the default is the host class's: 1 on `gb10`, 4 on `rtx`; it does not change the output), `--witness` (records raw Hessian, route and boundary digests per layer, for determinism comparisons). `verify --exhaustive` compares every native byte with the source.

## GPU memory

The tool sets its own limits, for every family and host. Nothing needs to be set in a job script.

| Rule | Why |
|---|---|
| **A cap.** `probe`, `run` and `verify` may allocate 0.80 of the card (`--gpu-share`). On a GB10 the share is of the unified memory | Under WSL the allocator gets no error at the card's limit: it grows into shared system memory, where the work crawls or fails with "device not ready" (#836). A GB10 container's memory limit does not count CUDA allocations, so an uncapped process takes the host down |
| **Allocator settings**, set at start: cached blocks go back to the driver above 70% of the cap, and blocks over 256 MiB are never split | The pieces of split large blocks stayed reserved and unusable: one run ended out of memory with 13 GiB reserved and free (#836) |
| **No tensor grows with the square of a document.** Attention over a long record runs in query blocks | A 32,000-token document made blocks of about 4 GiB each, which is what fragments the cache. Qwen4 sizes each attention call from a fixed 1 GiB through the number of heads per call, which follows from the record's length alone and is the same on every host. It keeps 2,048 queries per block, because a BF16 product may round differently with another number of rows. This changed Qwen4's bytes, see below. GLM Flash keeps its fixed 2,048-query blocks: its indexer ranks pools whose scores can tie, and which of them is selected can depend on the block |
| **A calculation, then the probe.** The run's working set is admitted from geometry against the cap and what is free on the card at that moment, other processes included; then the probe runs the largest work for real | A run that cannot fit stops in minutes and not after hours |
| **One pass per card.** A control or comparison pass runs after the main one, or on another host | Two passes at shares of 0.50 and 0.46 ended in a driver error (#836) |
| **Restart.** A crashed run goes on from its journal as long as it keeps sealing layers | See Restart below |

`run` prints the cap and the settings and records them in each package's provenance (`gpu_memory`); they are not part of the numeric identity.

**The layer probe** (`mcq/probe.py`) runs the first layer of every kind (attention kind, dense or routed, activation limits, the head, the drafter) without the layers before it, so its cost follows the size of one layer and not the number of layers. Weights are real; the input is made up: token ids drawn from the corpus with a fixed seed, through the checkpoint's own embedding, scaled to the size the stream has at that depth.

- **Arithmetic:** our forward against the vendor's own, in one call. What the layer adds to the stream is compared as well as its output, because a late layer's stream is large enough to hide an error in it.
- **Memory:** the two longest records at once with their Hessians, three times, then the two largest core matrices encoded side by side. Once, the expert input bank at the corpus's full size with two rounds of expert groups on every worker. The probe refuses an allocation past the cap, and reserved memory that still grows in the last round.

Measured on an RTX PRO 6000 (95 GiB, cap 76 GiB, 4 workers), peaks as allocated / reserved GiB:

| Family | Whole probe | Longest kind | Records and core encodes, highest kind | Expert bank and groups |
|---|---|---|---|---|
| Qwen4-35B-A3B | 171 s | 82 s (linear attention with PLE) | 9.3 / 53.5 | 27.2 / 32.2, 1.90 million tokens |
| GLM-5.3-Flash | 520 s | 337 s (sparse attention, routed; includes the bank) | 19.0 / 55.6 | 69.7 / 70.1, 1.84 million tokens |

The calculated working sets, which refuse a run before anything is allocated, are 28.8 GiB (Qwen4) and 71.8 GiB (GLM Flash).

Ling-3.2-flash on a GB10 (cap 95.8 GiB, 1.95 million tokens), expert bank and groups, the larger of MUL1 and FITQ: 69.3 GiB
with 1 worker (the `gb10` default), 75.9 with 2, 84.9 with 4; calculated 71.8, 78.7 and 92.6 GiB (#873).

It does not replace real text: made-up input has flat Hessians and no real routing. For that the run carries a few held-out records beside the calibration ones, in forwards, expert banks and expert chunks of their own, so no calibration byte changes. At the first layer of each kind it saves what every quantized matrix sees of them (`heldout/<unit>`), checks the packed bytes against the bars before the layer is sealed, and stops on a miss. `verify` measures against the same rows without another forward. Routed held-out error (`gate`/`up`/`w1` and `down`/`w2`) is linear `g`-weighted (`sqrt(g)` row scaling -> `sum g_t ||x_t dW^T||^2`) to match calibration and is not directly comparable to pre-`#1171` `g^2`-weighted or pre-`#1162` unweighted stage-0 held-out numbers.

A probe of single layers cannot promise that no later layer runs out of memory. The restart covers that.

**Qwen4 packages change with #853.** From this change on, Qwen4's attention layers (`indexed_attention`), and every layer whose input passed through one, encode to slightly different bytes than before. The attention call is split differently (fewer heads per call, the indexer in query blocks). That gives the same bits on the CPU but not on CUDA; which of the two parts does it was not separated. Layers 0 to 3 of Qwen4-35B-A3B, FITQp K4, against the previous tool on the same card:

| | Before | Now |
|---|---|---|
| Live tensors of one attention call, 41,483 tokens (calculated) | 18.0 GiB | 4.1 GiB |
| embed and layers 0 to 2 (linear attention, 774 matrices each) | | identical |
| Layer 3, `q_proj`, `k_proj`, `v_proj`, `index_qk_proj` | | identical |
| Layer 3, `o_proj` and the three shared-expert matrices | | different |
| Layer 3, expert matrices | | 763 of 768 different |
| Layer 3, encoding error, now / before, over every matrix and width | | median 0.99999, 0.975 to 1.008 |
| Layer 3, routed rows that changed expert (net) | | 257 of 15,190,400 |
| Layer 3, NMSE against the vendor's one call (different inputs, so not a direct comparison) | 1.3e-6 | 1.1e-6 at 8,192 tokens |

At the probe's 8,192 tokens all heads still fit one call, so its last row covers the indexer's blocks and not the split of the heads. The adapter file is part of the numeric identity: a run started with the old form is refused, not resumed.

## The run root

`RUN_ROOT` is orchestration: this run's journal, scratch and receipts. The package is written once, into the recipe's `output`.

| Path | Content |
|---|---|
| `corpus/` | The rendered panel and its manifest |
| `probe.json` | The layer probe's receipt: arithmetic, peaks and seconds per layer kind |
| `heldout/<unit>/`, `heldout/edge/` | What the matrices of the first layer of each kind see of the held-out records (inputs and source weights), which the run and `verify` measure against, and those records' rolling boundary |
| `attempts.jsonl` | One line per crashed attempt, and the memory numbers of every out-of-memory stop |
| `journal/identity.json`, `frontier.json`, `layers/` | The numeric identity, the sealed units with each file's committed length, one manifest per sealed layer |
| `journal/edge/` | The rolling activation edge: at most two layer boundaries |
| `journal/scratch/` | The open layer's intermediates; removed on restart |
| `journal/events.jsonl`, `progress.json` | Timings, admission by named owner, prefetch waits; phase, unit and groups done |
| `prefetch/` | The next layer's source bytes, staged on local disk |
| `reply-ref/` | The reply reference of an MC run: each sealed routed layer's sums and, once the run is complete, the sidecar and its receipt |
| `run.json` | The run result with its provenance (tool commit, codebook, recipe, `activations = "original"`) per package |
| `packages/NAME/` | One package's receipts: `verification.json`, `NAME.sha256`, `publish/`, `publish-receipt.json`, `postpublish/` (the `--root` of `publish` and `postpublish-inputs`), and `stage/` during a release |
| `.release/` | The release's verify container: home, the fork's build directory and its loader libraries |

**Disk.** Admission before the probe and layer 0 checks the output plus the edge, the largest scratch and the prefetch window against free space. For GLM-5.3-Flash the edge alone is 112 GiB (two 56 GiB BF16 boundaries) and the full run peaks near 390 GiB with the 177 GiB package on the same disk.

**Restart.** `run` does its work in a child process. When that process dies, it starts another, which goes on from the journal. Two attempts in a row that end on the same layer stop the run, out of memory or not, and the memory numbers of each are printed. What another attempt cannot change stops at once: a wrong recipe, a working set or a package that does not fit, a refused probe, a held-out miss, a run root of another identity, damaged journal bytes.

**Resume.** Repeat the same `run` command. A crash loses at most the open layer: every output file is truncated to its committed length, the last sealed segment is checked with XXH3, and the open layer is recomputed from the edge. A run root whose identity (source, corpus, recipe, contract, fork pin, numeric files) no longer matches refuses to resume; that needs a new run root, not an override.

**Stalls.** The watchdog looks every 10 s. In the expert phases (`predict`, `experts`) it ends the attempt after four times the run's longest group of that phase without progress, at least 5 and at most 15 minutes, and writes a `stall` event at half of that; the first group of a phase, core encodes, replay and seal are held to 15 minutes (a `stall` event after 10 in a core phase). A unit's boundary write (the next unit's input) counts each record it writes as progress, except beside the expert groups, which keep their own pace. A batched encode that takes four times the usual time per matrix of its kind (codebook, refit rounds, width and matrix shapes: the median of the process's last 64 such batches, at least 60 s) ends the process at once with status 76: a hung kernel cannot be stopped from within. The first batch of a kind has no usual time yet; a hang there waits for the stall stop. The run then goes on as after a crash. Diagnose from `events.jsonl`.

## Source lock check

MCQ puts the fork pin into the numeric identity by reading `third_party/gptqmodel.lock.json` (`mcq/fork.py:28-31`). It does not check the fork it imports, and `MCQ_GPTQMODEL_ROOT` redirects that import (`mcq/fork.py:13`). Every pilot and full-run job runs this first, from the checkout root, and stops on any failure; the output goes in the report.

```bash
set -euo pipefail
test -z "${MCQ_GPTQMODEL_ROOT+x}"                                   # override truly unset (an empty value still redirects)
F=third_party/gptqmodel
test -z "$(git -C $F status --porcelain --untracked-files=all)"     # clean fork
REV=$(git -C $F rev-parse HEAD)
test "$REV" = "$(git rev-parse HEAD:$F)"                            # fork HEAD = gitlink
python3 - "$REV" <<'PY'                                             # = lock revision, origin and tree hash
import json, runpy, sys
from pathlib import Path
lock = json.loads(Path("third_party/gptqmodel.lock.json").read_text())
assert lock["revision"] == sys.argv[1], "lock revision differs from the fork HEAD"
assert lock["repository"] == "https://github.com/tpurtell/GPTQModel.git", "unexpected fork origin"
tree = runpy.run_path("scripts/build/verify-sparkinfer-source.py")["source_tree_sha256"]
assert tree(Path("third_party/gptqmodel")) == lock["source_tree_sha256"], "fork tree differs from the lock"
print("gptqmodel source lock ok", lock["revision"], lock["source_tree_sha256"])
PY
```

Once per brief, on a host with network: the revision is on the pinned origin's main. Fetch from the pinned URL itself, never from whatever `origin` points at: `git -C third_party/gptqmodel fetch https://github.com/tpurtell/GPTQModel.git main && git -C third_party/gptqmodel merge-base --is-ancestor $REV FETCH_HEAD`. The adapter's own vendor pins are checked by the adapter (`pins()`).

## Comparing two calibration passes

Do not judge two passes by the difference of their activations. BF16 rounding grows through the layers, and routed experts and the sparse attention turn small differences into large ones for some tokens. In Qwen4-35B-A3B, flipping the last bit of 1% of the values after layer 0 (3e-7 of the energy) gives 4% and 10% of the energy after layer 39, on two records of 700 and 780 tokens. The vendor model in BF16 is as far from itself in FP32, and so is every correct pass. Most of the growth lies between layers 10 and 23.

Compare the next-token loss at the last boundary instead, and the activations only against this noise floor, measured on the same records.

- **Score the model's own turns.** Inside a user or tool turn the model predicts badly (a loss of 4 to 11 here) while it reads the same text well without the template (0.6 to 2.2). That is neither a wrong text nor a wrong forward.
- **Long documents:** take the loss of the assistant turns in blocks of 2,048 tokens. It must not rise with the position.
- **Reference:** the vendor's layers on the same record, from the embedding on. On tokens 16,416 to 16,952 of a 17,569-token document two passes gave 0.688 and 0.691, the vendor 0.694.
- A change of the record set alone also changes the bytes from layer 1 on: it moves the end of each expert's last chunk of rows.

## Environment

- **Jobs.** `peerswarm job run --name <slug> --peer <peer> --item <N> --host kakapo --locks kakapo --exclusive --max-run <s> -- scripts/build/cuteafd-dev.sh expert -- <command>` on a GB10 host; `--host maxq --sync --locks maxq` with the `dev` role on maxq. Wait with `peerswarm job wait`. A job queued behind another GPU run needs a lock wait longer than the default 7,200 s.
- **Container.** Mount SparkNest (`HF_HOME=/mnt/sparknest/hf-home`), set `CUTEAFD_DEV_CONTAINER_HOME` to a directory under the run's scratch, and put `third_party/transformers/src` on `PYTHONPATH`. Set `NVIDIA_TF32_OVERRIDE=0` and `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`; the run refuses the latter set to 1.
- **Fork extension.** The pinned fork builds its CUDA extension on first use; give it a build directory with `GPTQMODEL_EXLLAMAV3_BUILD_ROOT`. On maxq set `TORCH_CUDA_ARCH_LIST=12.0`.
- **`pypcre` and `logbar`.** Installed in the dev images (`pypcre==0.6.6`, `logbar==0.4.16`) for the fork's extension loader; on older images that lack them, install the pinned pair once into a directory under the run's scratch and add it to `PYTHONPATH`:
  `python3 -m pip install --no-deps --target <scratch>/pylib 'pypcre==0.6.6' 'logbar==0.4.16'`
- **Scratch.** Run roots and outputs go under `peerswarm.state/work/scratch/<run>/` on the quant host, never under a checkout.

## Publishing

All HuggingFace Hub uploads — models, datasets, FITQ sensitivity/`H_out` exports, calibration panels, and ad-hoc scripts — must use parallel HTTP LFS (`HF_HUB_DISABLE_XET=1`, `constants.HF_HUB_DISABLE_XET = True`, 16 workers, pinned `huggingface-hub==1.33.0`, never Xet) via `quantization.mcq.hub_lfs`. For datasets or standalone directory uploads outside a full MCQ package release:

```bash
peerswarm.state/caches/gate-venv/bin/python -m quantization.mcq.hub_lfs \
    --repo wrldsuksgo2mars/<REPO> --repo-type dataset --folder <DIR> \
    [--state <STATE_DIR>] [--workers 16] [--batch-files 48] [--commit-message "..."] [--private]
```

One command takes a finished package to a public, verified, imported and pinned release and removes what the run owns.
It needs the approved model card (brief template §4) and the coordinator's authorization for the repository and the
removal; nothing else is done by hand.

```bash
peerswarm job run --name <slug>-release --peer <peer> --host maxq --sync [--locks maxq] -- \
    peerswarm.state/caches/gate-venv/bin/python -m quantization.mcq release --recipe $S/full/recipe.toml \
    --root $S/full --package NAME --repo wrldsuksgo2mars/REPO --card CARD.md [--discard OTHER ...] [--dry-run]
```

Run `--dry-run` first: it prints each step's state, the GPU lock the verify step needs, the upload plan and every
path it would remove with its entries and bytes, and changes nothing. The verify step needs the job to hold the
host's GPU lock (`--locks maxq`; `--locks kakapo,kakapo-gpu --exclusive` on a GB10 build host), and a job that holds
it stops once verify is done (status `verified`): run the same command again as a job without locks for the rest, so
the GPU is not held through the upload. An encode job, which holds the lock already, can run `release` right after
`run`. Run it on the host that holds the package and is a SparkNest node, with the gate venv
(`huggingface-hub==1.33.0`), `HF_HUB_OFFLINE` unset and the token at `~/.cache/huggingface/token`. The recipe, the
run root, the package and the baseline must be under `peerswarm.state/work`, which the verify container mounts. Each
step checks its receipt and runs only when that fails, so the same command resumes after a crash at any point
(`mcq/release.py`):

| Step | What it does | Done when |
|---|---|---|
| `card` | Writes the card as the package's `README.md`; checks its front matter and the source license file (`LICENSE` or `LICENSE.<ext>`) | `README.md` is the card; another one is refused |
| `baseline` | `sha256sum` of every package file, niced, one at a time, into `packages/NAME/NAME.sha256` (`--baseline` names another file). These are the LFS ids; nothing rereads the weights for hashing afterwards | The baseline names exactly the package's files |
| `verify` | `verify --baseline` in the dev container, under the host's GPU lock the job holds | A verification of exactly this package with every package check passed |
| `publish` | Public HTTP LFS, Xet off, 16 workers, 48 files per verified commit; resumes without resending a committed file. A private repository is refused | A passed public receipt for this repository and baseline |
| `inputs` | `postpublish-inputs`: the token-free Hub audit, packet and attributes | The packet names this receipt and repository, without copies |
| `stage` | Hard links into an HF cache under `packages/NAME/stage`, with `refs/main` and `refs/keep/cuteafd-<sha8>`; an interrupted stage is completed | A stage receipt for this packet and package |
| `import` | `nest hf import --offline --no-copy`; a rerun waits on the job it started | An import receipt with no copied bytes |
| `hub` | Every snapshot file's size and sha256 through the mount, every blob in the hub, sealed on a host and written by none, the keep ref on the published commit | The SparkNest verification of this import |
| cleanup | The removals below | The record says `released` |

**FITQ 2.0 packages** (`cuteafd.json` schema `cuteafd-fitq-v1`, #1065). The `verify` step takes the run's passed
`packages/NAME/verify-fitq2.json` instead of a `verification.json`, starts nothing and needs no GPU lock. It fails
closed unless the report names this package (name and path), the index and the manifest's `meta.shards` name the same
weight files at the sizes the manifest records and their count and bytes are the report's, `weights_sha256` agrees
between the report, the manifest, `cuteafd.json` and `run.json` (whose row names these receipts and says
`verify_fitq2: passed`), the report's verify-time `inventory` (every file but the card with its size and sha256; a
weight file's sha256 is the one the writer recorded in the manifest, never reread) names exactly the package's files
at their sizes, and the baseline, the release's one hash pass, gives every file the inventory's sha256. A report from
before #1065 has no inventory: rerun `python -m quantization.mcq verify-fitq2 PACKAGE --name NAME --receipts
RUN_ROOT/packages/NAME` (the MCQ run records it from now on). The card comes from
`python -m quantization.mcq fitq2-card --recipe RECIPE --root RUN_ROOT --package NAME --card CARD.md`: `base_model` from
`cuteafd.json`, the license and pipeline tag from the README of the recipe's source snapshot, which must be the HF
cache snapshot of exactly that repository and revision, the FITQ 2.0 format, the expert codes with the exact mean bpw, the one core code, the file layout, the
FITQ 2.0 loader it needs, and "Engine fidelity is not measured yet" unless `--fidelity` gives a receipt of exactly this
package (`package`, `weights_sha256`, a one-line `summary`); it is the card of the #1040 Qwen4 publish. The card step
refuses a FITQ 2.0 card without the `fitq2` tag, the loader or the fidelity statement, or with `FITQp` or `-MC` in it.
For pinned Qwen4 Panel v5 runs (either a clean native MCQ run pinned to
`wrldsuksgo2mars/agentic-quant-panel-v5@daf732cd9b1e0181b2326a75f49f334f82c7ec2f` with `tool.dirty == false` and the
Qwen4 prepared manifest `96e1d8310bfdd108…`, or the legacy Dec 22 curve `c3b001922ca68309…`), use
`--repo ORG/NAME-cal-v5` for the card and publication. Keep `NAME` unchanged for the directory, verification and
fidelity receipts. A native host-path run verifies directly against its `run.json` (provenance agreement plus fork
decode proof). A relocated or container-mounted Panel v5 run uses `publish --curve-receipts ORIGINAL` with a separate
stage and its own fresh `verify-fitq2` report under `STAGE/packages/NAME`; the publisher checks the Panel v5 pin,
original completion (`run.json` for native MCQ or `complete.json` for the legacy curve) and
`packages/NAME/verify-fitq2.json`, staged report, card and every staged file hash. This explicit path skips release
cleanup. Scoring and a passing generated-row engine verdict remain separate prerequisites.

A FITQ 2.0 run under `peerswarm.state/work/data/<YYYY>/<MM>/<DD>/<run>/` (`out/` and the run root beside it, or
`out/` inside a run root directly in that directory) is
cleaned there: its packages in `out/`, `out/` once empty and this package's stage go, and the run root, with its
receipts, sha256 lists and logs, stays.

The loader check is not a step: publishing does not wait for it (TJ ask #204). `verify --planner` is still required
before the package is served; a `passed` verification of the same inventory also satisfies the `verify` step.

**Removal.** Only after every step's check holds and the SparkNest snapshot is hashed again in the same run (on a
resume too), and only exact paths the run owns inside `peerswarm.state/work/scratch` (or a FITQ 2.0 run's `out/` and
stage under `work/data`, above): the package, the stage, the
outputs of packages named with `--discard`, the run root once every other package of the run is discarded or
released from this same run root with its output gone, then the output directory if it is empty (`rmdir`). Every
path's checks pass before the first one goes (its inventory, one device and no mount point, no unexpected symlink or
empty directory, no active job and no visible process referencing it), and again right before its own removal,
under the package directory's fence for a package. Each is logged in the record, renamed to
`.<name>.release-removing` beside itself and removed, so a crash finishes only that path; a record whose removals
are not the ones this release plans is refused. The package's `per-module-errors.csv` and `README.md`, the
baseline, the card, and the run's receipts and logs (`run.json`, `probe.json`, `attempts.jsonl`, the journal's
identity, frontier, progress and events, everything under `packages/` but the stages) are copied first, once each,
into the record, `peerswarm.state/work/data/mcq-releases/NAME/`, which also holds `release.json`. A run whose other
packages are neither released nor discarded keeps its run root, and the record says why.

The release holds the exclusive advisory lock on the package's parent directory while it renames a package; MCQ run,
verify, publish and stage share this lock and refuse to start meanwhile. Stop older tools and external writers that
do not take it before a release removes anything.

## Output file layout (every quant)

Published weights follow TJ's file rule (item 392). Routed experts use at most one file
per layer, and so does core. Files hold whole layers and aim for 2–5 GB. Shared experts,
shared native core, original core, each K8/K6 core and PLE/Engram tables each keep
separate files. `mcq/file_layout.py` plans the files, the MC writer uses it, and the
verifier and publisher refuse any other layout. The V4.1 PLE weight and scale tables
keep their own files.

The reply-reference sidecar (`mcq/reply_ref.py`, see `docs/mc-checkpoints.md`) is a
separate `reply-ref` stack. It is one file, listed in no view index. An MCQ encode of an MC
package computes it as it calibrates. `python -m quantization.mcq.reply_ref run` computes the same means without an
encode, and `reply_ref attach` adds a sidecar to a local MC package.
