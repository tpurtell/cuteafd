# Quantization

New quants are made by **MCQ** (`quantization/mcq/`): one streaming pipeline for every family and codebook. This page is its operator page.

- Writing a brief: [`docs/quantization/brief-template.md`](../docs/quantization/brief-template.md).
- A new family: [`docs/quantization/adding-a-family.md`](../docs/quantization/adding-a-family.md). A new codebook: [`docs/quantization/adding-a-codebook.md`](../docs/quantization/adding-a-codebook.md).
- Package format: [`docs/mc-checkpoints.md`](../docs/mc-checkpoints.md).
- The legacy per-family pipelines and the V4.1 K3.25 tools that made the earlier published quants were deleted in #451. Each published quant's producing commit, fork pin, panel and receipts are in [`docs/quant-reproduction-pins.md`](../docs/quant-reproduction-pins.md); reproduce one from its pinned commit. Ergo's reply-reference source pass now runs on the MCQ adapter `mcq/adapters/ergo.py` (#588), which encodes nothing.

## The recipe

One TOML file names everything that decides the output; nothing else is configurable. The keys are listed in the brief template (§1). Calibration runs on the original model's activations (every capture, expert stage and boundary is the source forward; nothing encoded feeds back), so one pass writes one package per listed codebook into `output/<name>`, named by `mcq/naming.py` (`<Model>-<CODEBOOK>-K<bits>-MC`, which is also the Hub repository name). Example (the Qwen4-35B-A3B triple MC run):

```toml
adapter = "qwen4_moe"
source = "/mnt/sparknest/hf-home/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c06f0c19d9411aba77f8d5948f69ae825c7161cb"
codebooks = ["mcg", "mul1", "fitq"]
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

`core_widths = []` makes plain packages (routed experts in EXL3, the source's core byte for byte, no MC views).

`refit_scales = N` (optional, off by default) refits the stored scales of `mcg` and `mul1` to the finished codes and
writes each of their packages twice from the same encodes: as an off run writes it, and as
`<Model>-<CODEBOOK>-K<bits>-REFIT-MC` with the refitted scales. The codes are the same bytes in both. `fitq` always
refits its row scales and is written once.

With `fitq` in the recipe, `run` also replays the panel's held-out records after the calibration records. They enter no
Hessian and no expert's selection. Each core matrix is encoded with input signs alone and with its own input-channel
scales in `suh`, and up to about 32,000 held-out input rows score both encodes, with exact inputs and with the engine's
int8 prefill step. The scales stay only if they lower the exact error and do not raise the int8 one.
`per-module-errors.csv` records both encodes' errors (`input_scale_gate`) and the choice (`fitq_input_scales`).
Routed experts always store signs alone.

`input_scales = "signs"` (`fitq` only; the default is `"gated"`, as above) stores the input signs alone in the core too: one
encode per core matrix and no held-out records in `run`.

`rotation = "wide"` (`fitq` only; the default is `"128"`) rotates each matrix's input over the largest power of two that
divides its width, instead of in blocks of 128. Inputs that a tensor-parallel layout would split across GPUs stay at
128, and so does every output. The adapter names the split inputs (`split_inputs`); one that does not is refused. The
engine must run the widths a package has: the model's page in `docs/models/` lists them.

Every FITQ package is format 2: `"fitq_format": 2` in each quantization declaration, the widths of every matrix in its
storage entry (`"rotation": {"input": R, "output": R}`) and in the shape of its sign records, also at `"128"`.
`mcq verify` refuses a package where one of them is missing or disagrees, and the pinned fork decodes format 2 only. It
does not read FITQ 1.0 packages. At 6 bits the codebook writes `fitq_q4k6` (marker 1046); `fitq_t6` was the code of 1.0.

The pilot has its own recipe file, identical except `output = ".../<run>/pilot/output"`. `output` and `source` are locations and are not part of the numeric identity (`mcq/cli.py:71-74`).

## Commands

Every command is `python -m quantization.mcq <command> --recipe RECIPE --root RUN_ROOT`, run from the checkout root inside the dev container, as a `peerswarm job run` (below).

**The pilot and the full run use different run roots and different outputs.** A run's identity includes its unit list (`mcq/cli.py:263`) and the journal refuses a root that holds another identity or file plan (`mcq/journal.py:535`); a root holds exactly one preflight receipt (`mcq/preflight.py:89`) and one corpus (`panel_corpus.py:638-639` needs a fresh directory); a receipt made with `--layers N` admits that pilot only (`mcq/cli.py:142-146`). So the full run starts again from `corpus` in its own root:

```bash
M='python3 -m quantization.mcq'
S=/home/tj/Developer/cuteafd/peerswarm.state/work/scratch/<run>
PANEL=/mnt/sparknest/hf-home/hub/datasets--wrldsuksgo2mars--agentic-quant-panel-v3/snapshots/e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99

# Pilot: root $S/pilot, recipe output $S/pilot/output
$M corpus    --recipe $S/pilot/recipe.toml --root $S/pilot --panel $PANEL
$M audit     --recipe $S/pilot/recipe.toml --root $S/pilot --layers 4
$M preflight --recipe $S/pilot/recipe.toml --root $S/pilot --layers 4
$M run       --recipe $S/pilot/recipe.toml --root $S/pilot --layers 4 --witness
$M verify    --recipe $S/pilot/recipe.toml --root $S/pilot --layers 4

# Full run: root $S/full, recipe output $S/full/output. Its own corpus and an unscoped preflight.
$M corpus    --recipe $S/full/recipe.toml --root $S/full --panel $PANEL
$M audit     --recipe $S/full/recipe.toml --root $S/full
$M preflight --recipe $S/full/recipe.toml --root $S/full
$M run       --recipe $S/full/recipe.toml --root $S/full
(cd $S/full/output/NAME && find . -type f -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum) > $S/full/NAME.sha256
# Per package: NAME from run.json (or the audit); one baseline each.
$M verify    --recipe $S/full/recipe.toml --root $S/full --codebook mcg --baseline $S/full/NAME.sha256 \
    [--planner <cuteafd binary> --plan-args '--layout --rtx 2 --spark-ranks 6 --workspace-manifest <PROGRAMS.json>']
```

`--layers 4` is GLM-5.3-Flash's value (layer 3 is its first routed layer). The pilot root and output stay until the pilot is reported and are removed under the run's cleanup authorization (Publishing, step 7). What each command does:

| Command | What it does | Needs |
|---|---|---|
| `corpus --panel PANEL_SNAPSHOT` | Renders the pinned panel with the checkpoint's tokenizer into `RUN_ROOT/corpus` | CPU |
| `audit [--layers N]` | A role for every source tensor, the planned files per stack, the working set. Reads headers only | CPU |
| `preflight [--layers N]` | The calibration path against the vendor forward on held-out tails; writes `preflight.json` and the held-out boundaries. Never resumed: a run root holds one | GPU |
| `run --layers N` | Pilot: the embedding and the first N layers. Writes no package metadata | GPU |
| `run` | The full causal pass; ends with the package metadata. Repeat the same command to resume | GPU |
| `verify [--layers N] [--codebook C]` | One package (`--codebook` when the recipe lists several): held-out bars from the packed bytes; for a complete package also the format, source bytes and the golden decode. Writes `packages/NAME/verification.json` | GPU |
| `verify --baseline SHA256FILE` | A complete package verification (status `loader-pending`) with the package inventory that `publish` checks | GPU |
| `verify --baseline SHA256FILE --planner CUTEAFD --plan-args '...'` | The same plus the real loader on every view (status `passed`). Required before serving, optional for publishing (see Publishing) | GPU |
| `publish OUTPUT/NAME --repo ORG/NAME --baseline SHA256FILE --root RUN_ROOT/packages/NAME [--dry-run]` | Verified, resumable HTTP LFS upload with a receipt | network, no GPU |
| `postpublish-inputs --root RUN_ROOT/packages/NAME` | The packet and the token-free Hub audit that `mc_postpublish.py stage` takes | network, no GPU |

Other `run` options: `--workers N` (expert slot workers; the default is the host class's: 1 on `gb10`, 4 on `rtx`; it does not change the output), `--witness` (records raw Hessian, route and boundary digests per layer, for determinism comparisons). `verify --exhaustive` compares every native byte with the source.

A run refuses to start without a passed preflight bound to the same source, recipe, numerics contract, pins and corpus. A pilot's preflight (`preflight --layers N`) admits that pilot only.

## The run root

`RUN_ROOT` is orchestration: this run's journal, scratch and receipts. The package is written once, into the recipe's `output`.

| Path | Content |
|---|---|
| `corpus/` | The rendered panel and its manifest |
| `preflight.json`, `heldout/<unit>/` | The preflight receipt and the held-out boundaries `verify` measures against |
| `journal/identity.json`, `frontier.json`, `layers/` | The numeric identity, the sealed units with each file's committed length, one manifest per sealed layer |
| `journal/edge/` | The rolling activation edge: at most two layer boundaries |
| `journal/scratch/` | The open layer's intermediates; removed on restart |
| `journal/events.jsonl`, `progress.json` | Timings, admission by named owner, prefetch waits; phase, unit and groups done |
| `prefetch/` | The next layer's source bytes, staged on local disk |
| `reply-ref/` | The reply reference of an MC run: each sealed routed layer's sums and, once the run is complete, the sidecar and its receipt |
| `run.json` | The run result with its provenance (tool commit, codebook, recipe, `activations = "original"`) per package |
| `packages/NAME/` | One package's receipts: `verification.json`, `publish/`, `publish-receipt.json`, `postpublish/` (the `--root` of `publish` and `postpublish-inputs`) |

**Disk.** Admission before layer 0 checks the output plus the edge, the largest scratch and the prefetch window against free space. For GLM-5.3-Flash the edge alone is 112 GiB (two 56 GiB BF16 boundaries) and the full run peaks near 390 GiB with the 177 GiB package on the same disk.

**Resume.** Repeat the same `run` command. A crash loses at most the open layer: every output file is truncated to its committed length, the last sealed segment is checked with XXH3, and the open layer is recomputed from the edge. A run root whose identity (source, corpus, recipe, contract, fork pin, numeric files) no longer matches refuses to resume; that needs a new run root, not an override.

**Stalls.** The watchdog writes a `stall` event after 10 minutes without progress in the expert phase (20 in a core phase) and stops the run cleanly after 30. Diagnose from `events.jsonl`, then resume.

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
- **GPU memory on maxq.** Cap each GPU process with `torch.cuda.set_per_process_memory_fraction`, for example from a
  driver that sets it before running `quantization.mcq`. Under WSL the CUDA caching allocator gets no out-of-memory
  error at the card's limit and grows into shared system memory, where the work slows to a crawl or fails with
  "device not ready" (#836).
- **Fork extension.** The pinned fork builds its CUDA extension on first use; give it a build directory with `GPTQMODEL_EXLLAMAV3_BUILD_ROOT`. On maxq set `TORCH_CUDA_ARCH_LIST=12.0`.
- **`pypcre` and `logbar`.** The fork's extension loader imports them and the dev images do not carry them. Until they do, install the pinned pair once into a directory under the run's scratch and add it to `PYTHONPATH`:
  `python3 -m pip install --no-deps --target <scratch>/pylib 'pypcre==0.6.6' 'logbar==0.4.16'`
- **Scratch.** Run roots and outputs go under `peerswarm.state/work/scratch/<run>/` on the quant host, never under a checkout.

## Publishing

Publishing needs a complete package verification (held-out bars, format and source-byte checks, golden decode, and the recorded inventory). The loader check (`verify --planner`) is optional for publishing and mandatory only before the package is served (TJ ask #204). That rule arrives with merges #332 (`mcq publish`) and #333 (`mc_postpublish`); until both land, `publish` still refuses any status but `passed` (`mcq/publish.py:129`) and `mc_postpublish.py verify` still requires planner readiness (`mc_postpublish.py:270-286`).

1. Write the model card as `README.md` in the package (brief template §4) and check that the source `LICENSE` is there. Do this before the baseline: the verification binds the inventory, and `publish` refuses any added, missing or changed file.
2. `sha256sum` every file of the finished package once, into a baseline file outside the package (sorted relative names, as in the command block above). These are the LFS object ids; nothing rereads the weights for hashing afterwards.
3. `verify --baseline FILE`, with `--planner` when the engine can load the package.
4. Publish from the host with the gate venv (`huggingface-hub==1.33.0`), `HF_HUB_OFFLINE` unset, Xet off, the token at `~/.cache/huggingface/token`; details are in `mcq/publish.py`. First with `--dry-run`, then without; repeat the command to resume. Uploads are public: never pass `--private`.

   ```bash
   peerswarm.state/caches/gate-venv/bin/python -m quantization.mcq publish $S/full/output \
       --repo wrldsuksgo2mars/NAME --baseline $S/full/NAME.sha256 --root $S/full/packages/NAME \
       --upload-workers 16 --upload-batch-files 48 --dry-run
   ```
5. `postpublish-inputs --root RUN_ROOT`, then `mc_postpublish.py stage` (hard links only), `import` (`nest hf import --offline --no-copy`) and `verify` against the SparkNest hub.
6. Place with a `nest plan`.
7. Clean up only with authorization that covers these paths (the brief's, or the coordinator's for this run) and only with the complete proof: the stage, import and verify receipts, the packet and the audit, and a fresh `mc_postpublish.py check-dependencies` receipt for the roots. `cleanup --dry-run` first; `cleanup --apply` is the explicit authorization mode and refuses without those inputs. Nothing is deleted by hand, and nothing before the SparkNest verify has passed. Keep receipts, logs and `per-module-errors.csv`.

Scratch cleanup takes an exclusive advisory lock on the package's parent directory through the final receipt. MCQ run, verify, publish and stage share this lock and refuse concurrent cleanup. Before cleanup, stop older tools and external writers that do not participate in this protocol. Keep the package and its parent at stable paths visible to every participant on the same filesystem.

## Output file layout (every quant)

Published weights follow TJ's file rule (item 392). Routed experts use at most one file
per layer, and so does core. Files hold whole layers and aim for 2–5 GB. Shared experts,
shared native core, original core, each K8/K6 core and PLE/Engram tables each keep
separate files. `file_layout.py` plans the files, the MC writer uses it, and the
verifier and publisher refuse any other layout.
`repack_layout.py` rewrites an existing snapshot into this layout without changing its
tensor bytes (`--plan` for a dry run, `--audit` for a report). The V4.1 PLE weight and
scale tables keep their own files.

The reply-reference sidecar (`reply_ref.py`, see `docs/mc-checkpoints.md`) is a
separate `reply-ref` stack. It is one file, listed in no view index. An MCQ encode of an MC
package computes it as it calibrates. `reply_ref.py run` computes the same means without an
encode, and `reply_ref.py attach` adds a sidecar to a local MC package.
