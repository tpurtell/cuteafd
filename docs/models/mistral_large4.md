# Mistral Large 4

> **Retired 2026-12-26 (#1370):** Both `wrldsuksgo2mars/Mistral-Large-4-EXL3-K4`
> and `mistralai/Mistral-Large-4-1T-A52B` are retired from active configs, release
> cards, and local storage (#1343). Their starting configs are deleted and nothing
> tests them on hardware any more; engine serving support remains, and the v9 cards
> below are historical.

Automatic KV sizing uses the shared 2M-token target on every card, including
32 GB / RTX 5090. Placement and expert onboarding are fixed at that target;
the pool then grows into remaining admitted memory, within native encoding
limits. `KV_MAX_TOKENS` is unset by default and can explicitly cap growth.
See [memory policy](../options.md#memory-and-pools).

[`wrldsuksgo2mars/Mistral-Large-4-EXL3-K4`](https://huggingface.co/wrldsuksgo2mars/Mistral-Large-4-EXL3-K4)
serves `mistralai/Mistral-Large-4-1T-A52B` with EXL3 K4 routed experts and
the original mixed FP8/BF16 vendor core. Revision
`9c354cee78cd6feddb057549b8edde6e3b319822` is a plain checkpoint, not MC;
only `CORE_VIEW=original` is supported. The historical v6–v9 cards ran on
1 RTX + 5 Sparks (min) and 2 RTX + 6 Sparks (max) with bundled dSpark. v5.0.0
and older images cannot run this checkpoint.

Core-K6 was retired on 2026-11-12; its v5 cards remain archived in the changelog.

## Original mixed-precision core

The old `-HQA` checkpoint was withdrawn from Hugging Face. Use the original mixed-precision checkpoint below.

`wrldsuksgo2mars/Mistral-Large-4-EXL3-K4` is a plain checkpoint, not MC.
Its complete original mixed-precision core is restored, including native E4M3
`wq`/`wo` and F32 block-128 `qscale_weight`; routed experts remain EXL3 K4.
Only `CORE_VIEW=original` is accepted. Compact trellis views and load-time FP8
conversion refuse: an FP8-origin core is not requantized.
TP2 output reductions retain F32 partials, add ranks in order and narrow once.

## How it runs

Mistral Large 4 runs on the GLM 5.3 engine as its `ml4` variant, chosen from
the checkpoint's own `config.json` (never a launch key). Operand names come
from the consolidated checkpoint (`layers.N.attention.wq`, `experts.E.w1`,
`output`), and the shard index is the one `config.json:transformers_weights`
names.

- **Attention:** absorbed MLA with no q-LoRA (`wq` straight from the normed
  hidden state). It uses the scalable-softmax query scale
  (`q *= s * log(pos + 1) + b` per head, after RoPE) and interleaved YaRN with
  LeRoPE. Every fourth layer (3, 7, …, 71) is NoPE with 528-byte latent
  records; the others use the 656-byte GLM record. Layers 39, 43, …, 71 read
  layer 35's latent pages and keep no KV of their own.
- **DSA indexer:** only on the 44 `full` layers; `shared` layers reuse the last
  full layer's top-k. The query is `wq_b(LayerNorm(h))` with its own query
  scale. `wq_b` runs as the original FP8 block-128 weight through
  `ml4_index_q` (never
  re-quantized). Ties at the top-k cutoff go to the lower key id, as in the
  reference.
- **Router and head:** a softmax top-4 of 128 experts, renormalized. The head
  is soft-capped with `tanh(x / 30) * 30`.
- **Placement:** on two GPUs, `auto` resolves to `context`. Explicit `layers`
  uses whole-layer owners: a layer stays on the GPU of the layer whose latent
  and top-k it reads. `heads` and `context` run GLM 5.3's head split with Mistral Large 4's
  `ml42_*` share programs: each GPU projects its 32 heads and runs its half of
  `o`, followed by an all-reduce. Under `context`, each 64-row latent page
  lives once. GPUs exchange queries and run 64-head partials over their own
  pages at 128^-0.5, then LSE-combine. Staging and commits use each layer's own
  record (656 B, or 528 B on NoPE layers). A layer reading layer 35's latent
  commits no records. Which mode `auto` picks is settled by measurement.
- **Chat:** the server reads the chat contract from the checkpoint itself,
  from its tokenizer's control tokens and its `chat_template.jinja`, not from
  the engine variant. Prompts match `mistral_common`'s v15 instruct rendering
  exactly. That covers `[AVAILABLE_TOOLS]`, plus `[MODEL_SETTINGS]` with the
  JSON schema and a `reasoning_effort` of low, medium or high (default high).
  Thinking-off selects the lowest valid effort (`low`) and appends an empty
  `[THINK][/THINK]` block after `[/INST]`, with a prefix snapshot boundary in
  front of the empty block so multi-turn and retained-prefix requests reuse the
  prior context. Output parsing handles an optional `[THINK]...[/THINK]` block
  and back-to-back `[TOOL_CALLS]name[ARGS]{json}` calls. Strict tools, required
  or named `tool_choice`, and `response_format` are enforced by constrained
  decoding, because the template has no tool-choice text.
- **Drafter:** `SPECULATOR=dspark` serves the bundled `mtp_dspark` drafter
  through the shared MLA block-draft path. It has three BF16 non-causal MLA
  layers with block-anchored 2048-record windows, taps target layers 1, 18,
  36, 54 and 71, and uses an RNN Markov head. It defaults on at its native
  depth of three draft tokens after the lossless, exact-restore and
  delivered-tok/s gates passed on hardware. `SPECULATOR=off` disables it;
  there is no separate drafter checkpoint; `DRAFT_LENGTH` can fix the draft count for policy experiments.
- **Prefix cache:** snapshots carry each layer's records at their own size,
  and none for latent readers, whose pages belong to their source layer.
- **Vision:** the officially bundled Pixtral tower and projector run resident on an RTX or remotely on a planner-selected Spark, with checkpoint-native image preprocessing and row markers. `VISION=auto` admits the tower when the KV pool still meets `KV_MIN_TOKENS`.

## References

- `python/reference/families/mistral_large4/model.py`: the official
  transformers 5.22.1 classes (hash-pinned) with exact FP8 dequantization.
  The fidelity goldens use it (`golden.py`).
- `ops.py`: op-level references, bit-exact against the official modules.
- `trace.py`: the per-layer engine golden that `cuteafd glm-golden` compares.

## Changelog

| Version | Date | Change | Basic eval |
| --- | --- | --- | --- |
| v5 | 2026-11-10 | Published benchmarks | <a href="../../benchmarks/mistral_large4/2026-11-10-smoke-mistral-large-4-exl3-k4-core-k6-1rtx-5spark-ml4-exl3-min/report.svg"><img src="../../benchmarks/mistral_large4/2026-11-10-smoke-mistral-large-4-exl3-k4-core-k6-1rtx-5spark-ml4-exl3-min/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4-Core-K6 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/mistral_large4/2026-11-10-smoke-mistral-large-4-exl3-k4-core-k6-2rtx-6spark-ml4-exl3-max/report.svg"><img src="../../benchmarks/mistral_large4/2026-11-10-smoke-mistral-large-4-exl3-k4-core-k6-2rtx-6spark-ml4-exl3-max/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4-Core-K6 (exl3-k4) (2× RTX)"></a> |
| v9 | 2026-12-16 | Published benchmarks | <a href="../../benchmarks/mistral_large4/2026-12-16-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/report.svg"><img src="../../benchmarks/mistral_large4/2026-12-16-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/mistral_large4/2026-12-16-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/report.svg"><img src="../../benchmarks/mistral_large4/2026-12-16-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4 (exl3-k4) (2× RTX)"></a> |
| v8 | 2026-12-05 | Published benchmarks | <a href="../../benchmarks/mistral_large4/2026-12-05-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/report.svg"><img src="../../benchmarks/mistral_large4/2026-12-05-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/mistral_large4/2026-12-05-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/report.svg"><img src="../../benchmarks/mistral_large4/2026-12-05-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4 (exl3-k4) (2× RTX)"></a> |
| v7 | 2026-11-28 | Published benchmarks | <a href="../../benchmarks/mistral_large4/2026-11-28-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/report.svg"><img src="../../benchmarks/mistral_large4/2026-11-28-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/mistral_large4/2026-11-28-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/report.svg"><img src="../../benchmarks/mistral_large4/2026-11-28-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4 (exl3-k4) (2× RTX)"></a> |
| v6 | 2026-11-19 | Published benchmarks | <a href="../../benchmarks/mistral_large4/2026-11-19-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/report.svg"><img src="../../benchmarks/mistral_large4/2026-11-19-smoke-mistral-large-4-exl3-k4-1rtx-5spark-ml4-exl3-min/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4 (exl3-k4) (1× RTX)"></a> <a href="../../benchmarks/mistral_large4/2026-11-19-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/report.svg"><img src="../../benchmarks/mistral_large4/2026-11-19-smoke-mistral-large-4-exl3-k4-2rtx-6spark-ml4-exl3-max/card.svg" width="360" alt="Mistral-Large-4-EXL3-K4 (exl3-k4) (2× RTX)"></a> |
