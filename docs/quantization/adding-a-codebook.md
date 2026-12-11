# Adding an EXL3 codebook

MCQ encodes with the codebooks the recipe's `codebooks` key lists (one package each, from one pass), from the GPTQModel fork's registry (`third_party/gptqmodel/gptqmodel/exllamav3/modules/quant/exl3_lib/codebooks/`). `mcg`, `mul1` and `fitq` are registered today. Nothing in `quantization/mcq/` names a particular codebook: the marker, the code name at a width and any extra tensors come from the registry entry (`encode.py` `ForkCodec`, `writer.py` `packed_specs`).

A codebook is three pieces of work, in this order. Each is its own reviewed change; none of them is part of a quant brief.

## 1. The plugin (fork)

One module in `exl3_lib/codebooks/` that subclasses `Codebook` (`base.py`), calls `register`, and is imported in the package `__init__.py`. `quant_args["codebook"]` is required by `quantize_exl3`; there is no default and no alias.

| Member | What it states |
|---|---|
| `name` | Registry key and the recipe value |
| `marker_suffix`, `marker(bits)` | The scalar int32 tensor that marks the codebook in a packed set, and its value at a width. Exactly one registered codebook may have no marker |
| `extra_suffixes`, `extra_tensors(state)` | Packed tensors beyond `trellis` / `suh` / `svh` and the marker |
| `supports(bits)`, `code(bits)` | The widths it encodes, and the code name recorded in tensor storage |
| `encode_tiles`, `scales` | The tile encoder and the scale policy, when the shared EXL3 body is used |
| `quantize` | Override only when the encoder is not a 256-state tile encoder (FITQ does); reuse the shared Hessian helpers |
| `reconstruct` | Decode of a packed set to the runtime weight. This is what the next calibration stage sees |
| `quantize_many` (optional) | A batched encode of same-geometry matrices. It must be byte-identical to one at a time |

Rules:

- **Packed sizes follow from geometry and bits.** MCQ plans every output file before the first encode, so a tensor whose size depends on the data cannot be stored by this writer.
- `base.py` stays import-light: configuration and checkpoint code import it without the CUDA extension.
- **A layout document** in the fork's `docs/` (`exl3-fitq-layout.md` is the model): the exact storage and decode contract, normative for the quantizer and for any engine that reads the output.
- **Golden tiles** under the fork's `tests/data/<name>/` with the script that made them, and tests that the existing codebooks' packed bytes did not change.
- Land on fork main, then move the cuteafd pin and `third_party/gptqmodel.lock.json`. Additive kernels land promptly; a change to a shared kernel that needs re-qualification rides a later pin.

## 2. The format and the engine (cuteafd)

| Where | What to add |
|---|---|
| `quantization/mc_package.py` | The declaration in `gptqmodel_mc_view`; `EXTRA_TENSOR_SPECS` geometry for each extra tensor (the plugin's `extra_specs`, if it has one, must agree); a `CODEBOOK_MULTIPLIERS` entry only for a multiplier-style codebook |
| `quantization/mcq/plain.py` | The new suffixes in `PACKED` |
| `quantization/mcq/verify.py` `engine_reference` | The engine's independent decode oracle (under `third_party/sparkinfer/tests/_reference/`), so `golden_decode` compares real tiles bit for bit against something that imports neither the quantizer nor a kernel |
| `docs/mc-checkpoints.md` | The marker, the extra tensors, and the required feature |
| Loader | `Exl3Codebook` and its marker (`rust/crates/cuteafd-loader/src/formats/exl3_storage.rs`), the companion tensors and storage derivation (`plan/format.rs`), and the required-feature check (`plan/checkpoint/mc.rs`) |
| Engine | The decode for routed experts and for the dense core, on SM120 and SM121, with its oracle tests |

A codebook the base decode does not cover changes how weights are read, so its packages declare `required_features: ["exl3-codebook-<name>"]` (`writer.py` `required_features`) and an engine without the feature refuses them. Serving needs the engine side and a passed loader check. Publishing needs the complete package verification and not the loader check (TJ ask #204), once merges #332 and #333 land; see the operator page's Publishing section.

## 3. The pilot

Run the standard pilot of [`brief-template.md`](brief-template.md) §3 on a family that already has a package in another codebook, with only `codebook` changed in the recipe: same source, corpus, widths, contract and `--layers N`, reaching the first routed layer. Report against the existing codebook's pilot on the same units:

- per-module training and held-out error at each width (`per-module-errors.csv`), medians and worst;
- wall time per layer by stage, with encode time separated;
- `verify --layers N`: held-out bars; and on the first complete package, the format checks and the golden decode, plus the loader on every view once the engine reads the codebook.

One codebook's causal pass propagates that codebook's reconstruction, so a second codebook is always a second run. Codebooks are compared across runs that share everything else, and the quality comparison that counts is the engine's generated-row fidelity on the published packages.
