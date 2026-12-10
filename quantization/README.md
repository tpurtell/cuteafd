# Quantization

New quants are made by **MCQ** (`quantization/mcq/`): one streaming pipeline for every family and codebook. This page is its operator page.

- Writing a brief: [`docs/quantization/brief-template.md`](../docs/quantization/brief-template.md).
- A new family: [`docs/quantization/adding-a-family.md`](../docs/quantization/adding-a-family.md). A new codebook: [`docs/quantization/adding-a-codebook.md`](../docs/quantization/adding-a-codebook.md).
- Package format: [`docs/mc-checkpoints.md`](../docs/mc-checkpoints.md).
- The family directories beside `mcq/` (`glm5`, `glm5_flash`, `hy4`, `inkling2`, `kimi_k3`, `ergo`, ...) and the V4.1 K3.25 tools ([`V41_K325.md`](V41_K325.md), [`FP4PLE_PLAN.md`](FP4PLE_PLAN.md)) are the pipelines that made the published quants. They are kept for reproduction and are not a base for new work.

## The recipe

One TOML file names everything that decides the output; nothing else is configurable. The keys are listed in the brief template (§1). Example (the GLM-5.3-Flash MC-FITQ run):

```toml
adapter = "glm5_flash"
source = "/mnt/sparknest/hf-home/hub/models--zai-org--GLM-5.3-Flash-BF16/snapshots/a5b45eb41df6402735dedc900be14a42e8d5e538"
codebook = "fitq"
expert_bits = 4
core_widths = [8, 6]
panel_revision = "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99"
output = "/home/tj/Developer/cuteafd/peerswarm.state/work/scratch/<run>/output"

[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "rtx"   # maxq; "gb10" on kakapo and cassowary
```

`core_widths = []` makes a plain package (routed experts in EXL3, the source's core byte for byte, no MC views).

## Commands

Every command is `python -m quantization.mcq <command> --recipe RECIPE --root RUN_ROOT`, run from the checkout root inside the dev container, as a `peerswarm job run` (below). In order:

| Command | What it does | Needs |
|---|---|---|
| `corpus --panel PANEL_SNAPSHOT` | Renders the pinned panel with the checkpoint's tokenizer into `RUN_ROOT/corpus` | CPU |
| `audit [--layers N]` | A role for every source tensor, the planned files per stack, the working set. Reads headers only | CPU |
| `preflight [--layers N]` | The calibration path against the vendor forward on held-out tails; writes `preflight.json` and the held-out boundaries. Never resumed: a run root holds one | GPU |
| `run --layers N` | Pilot: the embedding and the first N layers. Writes no package metadata | GPU |
| `run` | The full causal pass; ends with the package metadata. Repeat the same command to resume | GPU |
| `verify [--layers N]` | Held-out bars from the packed bytes; for a complete package also the format, source bytes and the golden decode | GPU |
| `verify --planner CUTEAFD --plan-args '...' --baseline SHA256FILE` | Adds the real loader on every view (status `passed`) and records the package inventory that `publish` checks | GPU |
| `publish OUTPUT --repo ORG/NAME --baseline SHA256FILE [--dry-run]` | Verified, resumable HTTP LFS upload with a receipt | network, no GPU |
| `postpublish-inputs` | The packet and the token-free Hub audit that `mc_postpublish.py stage` takes | network, no GPU |

Other `run` options: `--workers N` (expert slot workers; the default is the host class's: 1 on `gb10`, 4 on `rtx`; it does not change the output), `--witness` (records raw Hessian, route and boundary digests per layer, for determinism comparisons), `--reply-ref-store DIR` (the family store of reply-reference sidecars). `verify --exhaustive` compares every native byte with the source.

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
| `reply-ref/` | The reply-reference pre-stage of a complete MC run |
| `run.json`, `verification.json` | The run result with its provenance; the verification report |
| `publish/`, `publish-receipt.json`, `postpublish/` | Publication state, receipt and the post-publication inputs |

**Disk.** Admission before layer 0 checks the output plus the edge, the largest scratch and the prefetch window against free space. For GLM-5.3-Flash the edge alone is 112 GiB (two 56 GiB BF16 boundaries) and the full run peaks near 390 GiB with the 177 GiB package on the same disk.

**Resume.** Repeat the same `run` command. A crash loses at most the open layer: every output file is truncated to its committed length, the last sealed segment is checked with XXH3, and the open layer is recomputed from the edge. A run root whose identity (source, corpus, recipe, contract, fork pin, numeric files) no longer matches refuses to resume; that needs a new run root, not an override.

**Stalls.** The watchdog writes a `stall` event after 10 minutes without progress in the expert phase (20 in a core phase) and stops the run cleanly after 30. Diagnose from `events.jsonl`, then resume.

## Environment

- **Jobs.** `peerswarm job run --name <slug> --peer <peer> --item <N> --host kakapo --locks kakapo --exclusive --max-run <s> -- scripts/build/cuteafd-dev.sh expert -- <command>` on a GB10 host; `--host maxq --sync --locks maxq` with the `dev` role on maxq. Wait with `peerswarm job wait`. A job queued behind another GPU run needs a lock wait longer than the default 7,200 s.
- **Container.** Mount SparkNest (`HF_HOME=/mnt/sparknest/hf-home`), set `CUTEAFD_DEV_CONTAINER_HOME` to a directory under the run's scratch, and put `third_party/transformers/src` on `PYTHONPATH`. Set `NVIDIA_TF32_OVERRIDE=0` and `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`; the run refuses the latter set to 1.
- **Fork extension.** The pinned fork builds its CUDA extension on first use; give it a build directory with `GPTQMODEL_EXLLAMAV3_BUILD_ROOT`. On maxq set `TORCH_CUDA_ARCH_LIST=12.0`.
- **`pypcre` and `logbar`.** The fork's extension loader imports them and the dev images do not carry them. Until they do, install the pinned pair once into a directory under the run's scratch and add it to `PYTHONPATH`:
  `python3 -m pip install --no-deps --target <scratch>/pylib 'pypcre==0.6.6' 'logbar==0.4.16'`
- **Scratch.** Run roots and outputs go under `peerswarm.state/work/scratch/<run>/` on the quant host, never under a checkout.

## Publishing

1. `sha256sum` every file of the finished package once, into a baseline file beside the run root (sorted relative names). These are the LFS object ids; nothing rereads the weights for hashing afterwards.
2. `verify --planner ... --baseline FILE` until the status is `passed`.
3. `publish OUTPUT --repo ORG/NAME --baseline FILE --root RUN_ROOT --dry-run`, then without `--dry-run`. It runs on the host from the gate venv (`peerswarm.state/caches/gate-venv/bin/python`, `huggingface-hub==1.33.0`), with `HF_HUB_OFFLINE` unset, Xet off, and the token at `~/.cache/huggingface/token`; details are in `mcq/publish.py`. Repeat the command to resume. Uploads are public.
4. `postpublish-inputs --root RUN_ROOT`, then `mc_postpublish.py stage` (hard links only), `import` (`nest hf import --offline --no-copy`) and `verify` against the SparkNest hub.
5. Place with a `nest plan`, then clean up: `mc_postpublish.py check-dependencies`, `cleanup --dry-run`, then `cleanup --apply`. Keep receipts, logs and `per-module-errors.csv`.

## Output file layout (every quant)

Published weights follow TJ's file rule (item 392). Routed experts use at most one file
per layer, and so does core. Files hold whole layers and aim for 2–5 GB. Shared experts,
shared native core, original core, each K8/K6 core and PLE/Engram tables each keep
separate files. `file_layout.py` plans the files, the MC writer and `export_layout.py`
use it, and the validators and publishers refuse any other layout.
`repack_layout.py` rewrites an existing snapshot into this layout without changing its
tensor bytes (`--plan` for a dry run, `--audit` for a report). The V4.1 PLE weight and
scale tables keep their own files.

The reply-reference sidecar (`reply_ref.py`, see `docs/mc-checkpoints.md`) is a
separate `reply-ref` stack. It is one file, listed in no view index, and is computed
once per family from the source checkpoint. `reply_ref.py attach` adds it to a local
MC package.
