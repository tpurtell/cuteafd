# Multi-core checkpoints

MC schema version 1 replaces attention-only alternate publications. There is no
HQA or compact-attention compatibility path. This document defines a publication
contract; safetensors headers remain authoritative for payload types and shapes.

## Views

One repository contains EXL3 experts, shared non-core tensors and complete,
mutually exclusive dense-core variants. Non-core tensors (including embeddings,
kept-native projections, towers and independent drafters) are stored once.
Bundled MTP core is variant-dependent: repaired original views restore its
source BF16 matrices, while stored compact views retain their existing K4
MTP matrices. MTP routed expert encodes remain in the shared inventory, except
in MCQ packages with a drafter unit (ask #250): there the compact views index one
per-expert EXL3 copy of the drafter's routed experts and `original` keeps their
BF16 source stacks, each listed in its variants' `core_tensors`. An index exposes
exactly one variant; unselected tensors are never inventoried or loaded. A
referenced shard may physically hold unselected core tensors: GLM Flash and
Muse share expert shards with K6 core buffers, allowing server-side shard copies
without uploading the same experts again. Only indexed names belong to a view;
unreferenced bytes in such shared shards are allowed.

| CORE_VIEW | Index | Config | Quantization metadata |
| --- | --- | --- | --- |
| original (default) | model.safetensors.index.json | config.json | quantize_config.json |
| k8-compact | model.k8.safetensors.index.json | config.k8.json | quantize_config.k8.json |
| k6-compact | model.k6.safetensors.index.json | config.k6.json | quantize_config.k6.json |
| fp8-compact | original index | original config | original quantization metadata |

The original core is restored byte for byte from the pinned source checkpoint.
Each compact view contains the complete trellis representation of every
quantized core module, including the head when that family's quantizer includes
it. Per-view config references name that view's own index and metadata. No index
aliases or fallback to another compact width are supported.

`fp8-compact` has no files or stored variant. It reads exactly the `original`
variant's `core_tensors` IDs and its BF16 index, config and quantization metadata;
it never opens a K6/K8 index. Those IDs alone select conversion for owned
operands. GLM and GLM Flash use external drafters: native MTP core and experts
are unused speculator roles, so they are neither loaded nor converted even
when the original inventory declares their BF16 core. Plain checkpoints
have no definition and refuse this selector, including the former plain GLM
Flash conversion path. The shared push loader converts each selected BF16 matrix
into its final arena slot: row-major E4M3, FP32 scales per 128x128 block,
round-to-nearest-even, scale = amax/448 (`FP8_RECIPE`). Admission charges the FP8
payload and scale grid once; conversion scratch is transient and no resident
BF16 copy remains. The view identity includes the metadata and recipe.

Families declare executable roles, not conversion subsets. GLM Flash supports
its MC core, including the vocabulary head, KDA q/k/v/o, MLA and dense/shared
FFNs. Muse executes block FP8 q/k/v/o, selected attention gates, pre/post-expert
projections and its padded vocabulary head. GLM and Step-5 native whole-core
FP8 routes require the v52e coordinator exports; Step includes selected MTP
non-routed core, while GLM native MTP remains unused. Their max-card Standard generated quality and strict speculation losslessness
are qualified; measured speed and quality costs are in docs/options.md and the
family core-view sections. The selector remains opt-in.
Kimi refuses unsupported selected roles. An owned
unsupported tensor always refuses; unused external-drafter MTP is excluded
by ownership, never partially converted. Already-FP8 sources refuse conversion.
KDA/head conversion keys remain engine extras for weights outside the selected
view. Activation-pass keys select W8A8 execution, not target-weight conversion.

An FP8-origin model is not MC and contains no trellis-quantized core tensors,
including unindexed shards. Mistral Large 4 is published as
`wrldsuksgo2mars/Mistral-Large-4-EXL3-K4`, with its original mixed-precision core
and EXL3 routed experts. It has no compact core views.

## Discovery

A repository is MC only when `cuteafd-mc.json` exists. Its size and every selected
JSON file are bounded by the loader's `MAX_JSON_BYTES`. Discovery reads this file
and the selected metadata/index, never all shard headers. Version 1 uses this
shape (hash values here are illustrative placeholders, not publication data):

```json
{
  "schema": "cuteafd-mc-v1",
  "required_features": [],
  "source": {"repo": "organization/original", "revision": "pinned-commit"},
  "original_core_dtype": "BF16",
  "shared_inventory_sha256": "<sha256>",
  "variants": [
    {
      "name": "original",
      "index": "model.safetensors.index.json",
      "config": "config.json",
      "quantize": "quantize_config.json",
      "core_bits": 16,
      "core_tensors": ["model.layers.0.self_attn.q_proj.weight"],
      "metadata_sha256": {
        "model.safetensors.index.json": "<sha256>",
        "config.json": "<sha256>",
        "quantize_config.json": "<sha256>"
      },
      "fingerprint": "<sha256>"
    }
  ]
}
```

Every package has `original` and at least one compact view. Standard compact views are
`k8-compact` and `k6-compact`. MCQ also supports FITQ packages with `k5p5-compact`,
`k5-compact`, `k4p5-compact` and `k4-compact`. These use the same filename pattern
with the corresponding width tag (for example, `config.k4p5.json`). Their `core_bits`
values are JSON numbers 5.5, 5, 4.5 and 4 respectively. Packages with any of these
views require both `exl3-codebook-fitq` and `fitq-compact-core-v1`. All views in
such a package use FITQ 2.0 with `"fitq_format": 3` and positive, finite, normal
FP32 `fitq_srow` values, one per stored output channel. The dense K4.5, K5
and K5.5 codes use markers 10345, 1035 and 10355 and store 72, 80 and 88
int16 values per 16×16 tile, respectively.
`cuteafd_loader_placement::plan::checkpoint::mc::fitq::inspect` reads one
extended view's metadata and checks its dense storage declarations.
`inspect_physical` also checks indexed shard headers, trellis extents, markers,
signs and FP32 row scales for both dense and routed projections. It skips
trellis data because every packed bit pattern is valid. Serving still refuses
the whole package, even when selecting a standard view.

`fp8-compact` is a runtime-derived selector and never a manifest variant.
Readers ignore unknown fields in the manifest, source and variants, logging their
names at debug level. Writers and publication validators accept only defined
fields. Metadata that changes how weights are read must be named in the optional
top-level `required_features` array of strings (omitted means empty); an engine
refuses a checkpoint requiring a feature it does not support. Defined features
(`cuteafd-loader` `plan/checkpoint/`): `exl3-codebook-fitq` (MC-FITQ packages:
FITQ markers hold each module's code id (its width, or 1000 + 10v + K where two codes
share a width, named in the storage map) and every module stores a `fitq_srow` row
scale) and `exlr8-pmul1x-f16-k1p5` (EXLR8 pmul routed-expert codec). Breaking changes to known fields require a schema bump.

Every FITQ package declares `"fitq_format": 2` or `3` in
`quantization_config` and in each view's quantization metadata; the two must agree. Format 3 stores every
`fitq_srow` as F32 `[N]` (FITQ 2.0's FP32 row scale; MCQ writes format 3), format 2 as F16 `[N]`. Both store every
`suh` as `[K / R, R]` and `svh` as `[N / R, R]`, with R a power of two from 128 to 4096 (outputs: 128),
and repeats the widths in the matrix's `tensor_storage` entry as
`"rotation": {"input": R, "output": 128}`. Format 1.0 (no key, flat sign vectors) is retired (#874): an
engine refuses a FITQ package without the key, flat FITQ signs, other values and widths
the model's family does not run (routed experts: `ExpertGeometry::wide_routed_inputs`). Which widths a
model runs is on its model page.

The optional top-level `exl3_codebook` object records the uniform EXL3
codebook used by a direct MC package. Its fields are `name` and `multiplier`.
Hy4-flash uses `mul1` with unsigned multiplier `0x83DCD12D` throughout.
The declaration is advisory. Each indexed projection carries its own scalar
I32 `.mul1` tensor alongside `.trellis`, `.suh` and `.svh`. The writer
verifies the scalar's 32-bit value and binds the codebook to each view's
quantization metadata and the producer identity. Hy4 compact DFly2 target
matrices follow the view's declared drafter width. The original view carries
the source-native drafter.

The optional `engram_fp8` inventory records Hy4-flash alternate embedding shards.
Each 100-byte row has 96 E4M3 codes and a BF16-rounded scale stored as F32.
Decode multiplies in F32 and casts to BF16. The exporter compares every row
bitwise with the pinned stock BF16 lookup expression, including signed zero.
All standard indexes use the original BF16 tables.

### Reply-reference sidecar

The optional top-level `reply_ref` object names one more file of the package,
`reply-ref-00001-of-00001.safetensors`. That file is its own `reply-ref` stack and
is listed in no view index, so adding it changes no index, no
`shared_inventory_sha256` and no view fingerprint. Only `cuteafd-mc.json` changes.

For each routed decoder layer `L` the file holds two tensors:

- `model.layers.L.mlp.experts.reply_ref.down_input_mean`: F32 `[E, I]`, each
  expert's mean down_proj input (the activated intermediate, such as `act(gate)·up`
  or Ergo's `relu²(up)`).
- `model.layers.L.mlp.experts.reply_ref.rows`: I32 `[E]`, the natural row count
  behind each mean.

The file's `__metadata__` is exactly `{"schema": "cuteafd-reply-ref-v1",
"source_repo": <repo>, "source_revision": <revision>}`.
Nothing is stored per Spark rank. The reply-wire transform derives each rank's
direction at load as `W_down[:, slice] · mean`, which holds for any slicing.

The means are the source checkpoint's (`source` below), over the pinned panel's
calibration split, so one file attaches to every quant made from that source. They
count only natural top-k routes, with no recovery candidates, no identity rows, no
held-out records and no route gains. They accumulate in F64 and are stored as F32.
An expert with no rows stores a zero mean and `rows = 0`. MTP layers are not covered.

MCQ calibrates on the source model's activations, so an MC encode accumulates the
means itself, as it replays each layer's source experts. The sums are saved with each
sealed layer, so a resumed run writes the same file. Every package of the run carries
that one file, the writer lists it in the manifest, and `verify` checks it. Pilots and
plain packages get no sidecar.

`python3 -m quantization.mcq.reply_ref run` computes the same means without an encode, for an
existing package or a family that MCQ does not encode. `reply_ref store` keeps one
sidecar per source (`<store>/<org>--<name>@<revision>/`), from its own run root or an
encode's `RUN_ROOT/reply-ref`, and `reply_ref attach` adds a sidecar to an existing
local package.

The two ways do not write the same bytes. An encode feeds each expert from the whole
layer; the stand-alone pass feeds it in windows of 131,072 tokens (`--window-tokens`),
so its chunks hold other rows. That changes rounding, then some nearly tied routes in
later layers. With the whole layer in one window the stand-alone sums equal the
encode's byte for byte. On Qwen4-35B-A3B (256 experts, 15.2M routed rows per layer)
the encode's means differ from the 131,072-token file's by (relative L2 per expert):

| Layer | Rows moved (net) | Median | Largest | Experts over 1% |
|---|---|---|---|---|
| 0 | 0 | 0.00006% | 0.004% | 0 |
| 1 | 2,966 | 0.09% | 4.2% (121 rows) | 2 |
| 2 | 5,744 | 0.16% | 9.4% (122 rows) | 5 |
| 3 | 7,800 | 0.28% | 1.7% (25,890 rows) | 8 |

The largest differences are experts with few rows; layers past 3 are not measured. A
package's sidecar is therefore not reproducible bit for bit with another window. Its
SHA256 identifies the file, not the only valid means of that source.

```json
"reply_ref": {
  "schema": "cuteafd-reply-ref-v1",
  "file": "reply-ref-00001-of-00001.safetensors",
  "sha256": "<sha256 of the file>",
  "source": {"repo": "organization/original", "revision": "pinned-commit"},
  "layers": [1, 2, 3],
  "experts": 256, "intermediate": 4096, "dtype": "F32", "min_rows": 8,
  "calibration": {
    "dataset": {"repo_id": "wrldsuksgo2mars/agentic-quant-panel-v3",
                "revision": "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99",
                "sha256sums_sha256": "<panel SHA256SUMS digest>"},
    "tokens": 1797832,
    "method": "source-natural-down-input-mean-v1",
    "producer": {"commit": "<40-hex cuteafd commit>"}
  }
}
```

Field rules:

- `source` must equal the manifest's own `source`. That binds the means to the
  checkpoint the quant was made from.
- `layers` is the sorted list of covered routed layers.
- `min_rows` is the producer's threshold. An expert with fewer natural rows takes
  the weights-only fallback at load.
- Writers and publication validators accept only these fields. They also check
  that no view index names the file or any `.reply_ref.` tensor.
- `check_reply_ref_file` (`scripts/lib/mc_manifest.py`) binds the file's SHA256,
  schema metadata and per-layer geometry. Writers and `reply_ref attach` call
  it. Discovery never reads the sidecar.
- The entry is not a `required_features` entry, because it does not change how
  weights are read.
- The loader parses it and exposes it as `CheckpointView::reply_ref()`. Ergo reads
  the file for `SPARK_REPLY_TRANSFORM=mean`, the default of its EXL3 prefill
  replies when the entry exists.
- Any schema change becomes `cuteafd-reply-ref-v2`, with no v1 reader kept.

Calibration corpus provenance is not duplicated in `cuteafd-mc.json` (which stays
strictly discovery/view metadata); it lives in each view's `quantize_config*.json`
under `provenance` (`dataset`: `{repo_id, revision, sha256sums_sha256}`,
`components`: per-component `{count, tokens, input_ids_sha256, token_stream_sha256}`
over `agentic`, `exl3_standard`, and `long_context`, with `long_context` also
recording `mode` (`full`, whole documents; `windowed` for older quants, with `window_tokens`), plus
`corpus_manifest_sha256`)
and in the model card's recipe table. Single source of truth for the panel pin is
`quantization/mcq/panel_corpus.py`: new quants calibrate on
`wrldsuksgo2mars/agentic-quant-panel-v3@e3ac6ee612` (all three components);
`wrldsuksgo2mars/agentic-quant-panel-v2@54683731eb` stays pinned for past runs.

Unknown schema versions or variant names, duplicate variants/tensor names,
invalid hashes, unsafe filenames and incomplete views still fail closed. Core bits
are exactly 16, 8 and 6 respectively. FP8-origin declarations fail before any
shard is opened. `original_core_dtype` is `BF16` (with source-native F32
router-style kept parts allowed), or `F32` for a source whose core is F32;
FP8 is never accepted. Every `core_tensors` name is present in its selected index;
the list is nonempty, unique and lexicographically sorted.

A shared inventory consists of selected `weight_map` entries excluding
`core_tensors`. Its SHA256 is computed over entries sorted by tensor name,
feeding each UTF-8 tensor name, a NUL byte, its UTF-8 shard basename and a newline.
Every view must produce the same shared digest at publication validation;
the loader verifies the selected view against it. Shard basenames cannot
contain path separators, NUL or newline. Tensor names cannot contain NUL/newline.

`metadata_sha256` binds the exact bytes of the three selected metadata files.
A view fingerprint is SHA256 of the UTF-8 bytes
`cuteafd-mc-view-v1\0<name>\0<shared_inventory_sha256>\0`, followed by
`<filename>\0<sha256>\n` for the three metadata files sorted by filename.
This avoids depending on JSON whitespace or object iteration order for the
per-variant fingerprint, while binding exact selected metadata bytes. The loader's
full identity additionally hashes the discovery file, selector and FP8 recipe
when applicable. Adding even advisory metadata changes this full identity, as
expected for a new revision. Source revision and inventories are immutable
within a published revision.

## Validation and publication

Validate every view's metadata hashes, fingerprint, complete core module role
set, native source byte equality, trellis widths and authoritative shard headers
before publishing. Validate identical shared inventories across views and that
the original index names no trellis core tensors and the K8 index names no K6
core tensors. Unindexed bytes from other views may remain in shared shards. The loader
checks only the selected view's manifest/index contract during discovery;
normal inventory validates selected shard headers afterward.

Publish only after this format specification has been reviewed.
[`wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC`](https://huggingface.co/wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K4-MC)
is published at `558931fe149f59b49d19b2376a692bd7a12fb8b7`, with BF16
`original` (default), `k8-compact` and `k6-compact`. The runtime-derived
`fp8-compact` view converts the selected original core to block FP8;
the family inventory supports its attention, dense/shared FFN and head roles.
See its [min](../examples/configs/glm53-flash-exl3-k4-mc-min.config) and
[max](../examples/configs/glm53-flash-exl3-k4-mc-max.config) configs.
Max K8/K6/FP8 supplementary comparisons live in
`scripts/bench/release-smoke-v51-mc-core-comparison.json`, separate from
the original-view release row. The original max baseline still uses FP8-QK
MLA attention; rerun it when BF16 attention lands (#2146).
The GLM 5.3 and Step-5 publications are also available:

| Repository (`wrldsuksgo2mars/`) | Pinned revision | Views |
| --- | --- | --- |
| `GLM-5.3-EXL3-K4-MC` | `2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e` | original BF16 (default), k8-compact, k6-compact |
| `Step-5-Preview-EXL3-K4-MC` | `aedda90d25bd02bb6520bcaf88e06e6c9bc932c4` | original BF16 (default), k8-compact, k6-compact |

Both replace their standalone original/K6 release rows while keeping historical
reports. See [GLM 5.3](models/glm5.md#core-views) and
[Step-5](models/step5.md#core-views) for launch overrides and pending Standard
fidelity. Whole-core `fp8-compact` is an explicit opt-in for both with the
v52e coordinator exports and qualified runtime routes; the selected original
core alone determines conversion. Unselected native roles and routed experts
are unchanged; max-card measured effects and quality costs are documented in
the family core-view sections. Original remains the default.
The main smoke entries use `original`; max K8/K6 comparisons live separately in
`scripts/bench/release-smoke-v51-mc-core-comparison.json` and do not add
release-table rows. Card measurements wait for kernel pin #1903.

`wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC` is published at
`cc5dc2537083177e3f02ea0b2d9dfc179d40425c`, with original BF16 (default),
`k8-compact` and `k6-compact`. Its new MC min/max configs and release row replace the
regular standalone Core-K6 cards; standalone configs, serving support and
historical reports remain. See
[Muse core views](models/muse_spark.md#core-views). Main Release smoke entries
select `original`, with separate max K8/K6 comparisons in the same comparison
matrix. Whole-core `fp8-compact` remains unsupported until its selected head
and pre/post-expert roles execute (#1796).

`wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC` is also published; compact-view
metadata correction and K3.1 serving qualification are tracked in #2098/#1777.

The non-MC Mistral publication is pinned at
`9c354cee78cd6feddb057549b8edde6e3b319822`; its
[min](../examples/configs/mistral-large4-exl3-k4-min.config) and
[max](../examples/configs/mistral-large4-exl3-k4-max.config) configs select
only `original`.
