# Third-party source

All dependency directories are pinned Git submodules. Initialize the
complete source graph after cloning CuteAFD:

```bash
git submodule update --init --recursive
```

`sparkinfer/` is pinned from
<https://github.com/tpurtell/sparkinfer-glmrt>. CuteAFD uses that source for
every Spark and coordinator CuTe AOT export; an independently installed
`b12x` or `sparkinfer` package is not a supported build input.

Initialize it after cloning CuteAFD:

```bash
git submodule update --init --recursive third_party/sparkinfer
python3 scripts/build/verify-sparkinfer-source.py \
  --source third_party/sparkinfer \
  --lock third_party/sparkinfer.lock.json
```

Schema 2 pins the fork commit and separate digests for the full tree and
the runtime bundle. Both digests work without Git metadata.

When changing the pin, update the submodule first. Set `revision` to its
commit and `source_tree_sha256` to the output of this command.

```bash
python3 scripts/build/verify-sparkinfer-source.py --source third_party/sparkinfer --print-tree-sha256
```

After a pin change **or a new `b12x` import in `python/tools` or
`scripts/build`**, regenerate the runtime list and review the diff.

```bash
python3 scripts/build/sparkinfer-runtime.py --print-manifest > third_party/sparkinfer.runtime.txt
git diff -- third_party/sparkinfer.runtime.txt
```

Run `python3 scripts/build/sparkinfer-runtime.py --print-digest` on the
reviewed list. Set `runtime_bundle_sha256` in `third_party/sparkinfer.lock.json`
to the output, then rerun the full verification command above. Commit the
manifest and lock changes together.

```json
{
  "schema": 2,
  "repository": "https://github.com/tpurtell/sparkinfer-glmrt.git",
  "revision": "<lowercase 40-hex commit>",
  "source_tree_sha256": "<lowercase 64-hex digest>",
  "runtime_bundle_sha256": "<lowercase 64-hex digest>"
}
```

Generate both digests from a clean checkout. Full verification also rejects a
wrong Git origin, a different `HEAD`, and tracked or non-ignored untracked
source changes. Never point a build at an unverified cache checkout.

`xgrammar/` is the pinned constrained-decoding implementation. It owns nested
source dependencies, which is why the top-level initialization command uses
`--recursive`.

```bash
python3 scripts/verify-xgrammar-source.py \
  --source third_party/xgrammar \
  --lock third_party/xgrammar.lock.json
```

`gptqmodel/` is the pinned fork whose codebook encoders and CUDA extension the
MCQ quantizer (`quantization/mcq`) imports; `third_party/gptqmodel.lock.json`
records its revision and source digest, which enter every encode's numeric
identity.

`transformers/` is the pinned model-code fork for checkpoints that upstream
Transformers does not yet load; references and MCQ runs put its `src` on
`PYTHONPATH`.
