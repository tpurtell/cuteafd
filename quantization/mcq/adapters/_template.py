"""A new family's adapter: copy this file to ``adapters/<family>.py`` and fill it in.

The adapter is the only family-specific code in MCQ. It answers four kinds of
question and never touches files, Hessians, codebooks or recovery itself:

1. what the checkpoint holds (``audit``, ``role``, ``modules``, ``read_plan``);
2. how one unit is computed, in causal order (``build``, ``stages``,
   ``routes``, ``expert_math``, ``finish``);
3. how the vendor would compute it (``reference``, ``load_experts``,
   ``exact``): the layer probe (``probe.py``) compares the two, one layer of
   every kind, before any quantization;
4. what the package metadata needs (``view_config``, ``expert_patterns``).

``glm5_flash.py`` is the worked example; ``quantization/tests/mcq_synthetic.py``
is the smallest runnable one. Rules that every adapter keeps:

- Derive geometry from the source ``config.json`` and the safetensors headers.
  No side files, no hard-coded tensor lists, so a small snapshot with the real
  config shape runs the same code in the CPU suite.
- Every source tensor gets exactly one role: ``core`` (a quantized projection,
  stored at each core width and natively in ``original``), ``expert`` (a routed
  projection, stored once at the expert width for every view), ``drafter`` (a
  bundled drafter's routed experts: packed at the expert width in the compact
  views and kept byte for byte in ``original``) or ``native`` (kept byte for
  byte and shared). ``audit`` fails on a tensor without a role and compares each
  layer's native leaves with the vendor module's own state.
- A bundled drafter (an MTP layer) is a unit after ``head``, calibrated from the
  target's hidden states: ``head`` writes the boundary the drafter reads (the
  target's last decoder output), and the drafter unit pairs it with the next
  token's embedding as the vendor drafting step does. Quantize the MTP layer by
  default: eligible MTP core projections (block attention, shared experts, and
  eligible envelope linears) take the ``core`` role at ``core_widths`` (native in
  MC ``original``), and MTP routed experts are ``Module(..., expert=True,
  drafter=True)`` in ``modules`` and ``expert_groups`` following the expert
  allocation. Keep fused source stacks in the core read unit and read slices
  again as expert groups. For separate source projections, set
  ``keep_original=True`` on their expert groups to write them in one pass. A plain
  recipe has no compact view: there the drafter stays ``native``.
- A plain recipe (``core_widths=()``) has no core modules: every non-expert
  tensor is ``native``, an FP8 core keeping its block scales. A routed expert's
  FP8 block scales are ``expert`` tensors, read with its weight in the expert
  group and never stored.
- A lease's tensors are views of a buffer that is refilled after release: copy
  what you keep (``tensor.to(device, copy=True)``).
- Each capture's rows are computed from the source module: calibration runs on
  the original model's activations (``calibrate.ACTIVATIONS``), and nothing an
  encode produces feeds back. Keep the row tensors, their order and their dtype
  stable: they are the numeric contract.
- A native table too large for the core lease (an n-gram embedding) goes in
  ``native=True`` read units after the core unit; ``gather(module, tensors,
  context)`` sees each one once. ``stored(name)`` (an ``adapters.Stored``) and
  ``extras(unit)`` store a native tensor converted and add package tensors the
  source lacks (its scale), when the package format asks for them.
- Use the pinned fork's or the vendor's own arithmetic for the block. Do not
  re-derive attention or activation math here.
- Per-unit intermediates go to ``context.scratch(name)`` (layer-local, on
  disk); delete a store when its last reader is done. A routed layer's MoE input (``normalized``)
  and attention output (``attention``) go to ``context.routed_inputs()``, which keeps both off the disk. Nothing of calibration
  size stays in memory across captures except the routed layer's input bank.
- Attention over a long record never builds a ``[T, T]`` tensor: split the query rows
  into blocks, bounded in bytes where the arithmetic does not depend on the block size
  (``qwen4_moe.py``), and say in the adapter why where it does.
- Optional: a family whose arithmetic has limits that made-up input rarely reaches (an
  activation clamp) defines ``act_limits(module, context, scale=None)``, which scales the
  probe's input inside the layer until every one acts (``ling3.py``).
"""
from __future__ import annotations

from .. import calibrate, source as sourcing
from . import Module


class Adapter:
    name = "family"                       # the recipe's ``adapter`` value and this file's name
    assets = ("tokenizer.json",)          # small source files copied into the package
    chat = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False)
    """How the panel is rendered: the family's thinking mode and template date go here."""
    original_core_dtype = "BF16"          # the manifest's ``original_core_dtype``
    reference_bar = 1e-4                  # NMSE allowed where ``exact(unit)`` is False
    whole_documents = False
    """True once the adapter calibrates on whole long documents as the engine computes them: attention over whole
    records in query blocks with the vendor's own selection (indexer/top-k, sliding windows), memory bounded; a pilot
    through the first long-attention layer and a ``reference_tokens`` past the selection cutoff have run. A recipe in
    ``long_context = "full"`` mode (the default) is refused until it is set."""
    numeric_files = (__file__,)
    """Hashed into the numeric identity: this file and every vendor source file whose arithmetic
    the adapter executes (the imported model implementation), as paths."""

    def __init__(self, source, prompts, *, core_widths=(8, 6), expert_bits=4, units=None):
        """``source`` is a ``SnapshotSource``; ``prompts`` the calibration token rows in corpus
        order (empty for header-only commands); ``units`` restricts the pass to a causal subset
        that starts at the first unit (a pilot's leading layers)."""
        self.source, self.inventory = source, source.inventory()
        self.layers = 0     # decoder layers of the checkpoint: ``--layers N`` pilots need N < layers
        raise NotImplementedError("read config.json, validate the reviewed contract, assign roles")

    def pins(self) -> dict:
        """Pinned third-party sources the adapter's arithmetic runs on (lock revision and tree
        hash), for the numeric identity. Refuse an import from anywhere but the pinned tree.
        The GPTQModel fork is pinned by the pipeline already."""
        raise NotImplementedError

    # 1. What the checkpoint holds.
    def units(self) -> list[str]:
        """Unit names in causal order: the embedding first, layers, then head and drafter units.
        Decoder layer N is ``layer-N`` (zero-padded or not) and a drafter's number is ``layers`` or
        more, if it has one: the reply reference covers the units numbered below ``layers``.
        Layer tensors must be named so ``file_layout.layer_unit`` finds their layer (a drafter's
        under ``mtp.layers.N.`` or the decoder's own container)."""
        raise NotImplementedError

    @property
    def complete(self) -> bool:
        """True when ``units()`` is the whole checkpoint. Only then is a package written."""
        raise NotImplementedError

    def tokens(self, unit) -> int:
        """Routed rows of ``unit``: what the expert input bank is sized for."""
        raise NotImplementedError

    def modules(self, unit) -> list[Module]:
        """Every quantized projection of ``unit`` in the exact order it is sealed: core modules
        in capture order (``bits=core_widths``; including eligible core projections of a drafter
        unit), then experts ascending, each expert's parts in ``ExpertSpec.stages`` order
        (``bits=(expert_bits,)``, ``expert=True``; a drafter unit's also ``drafter=True``). The
        writer plans file offsets from this order and refuses any other."""
        raise NotImplementedError

    def role(self, name) -> str:
        """``core``, ``expert``, ``drafter`` or ``native`` for one source tensor."""
        raise NotImplementedError

    def audit(self) -> dict:
        """Fail closed on any tensor without a role or any difference from the vendor modules'
        state, natively kept towers (vision, audio) included: a name pattern alone is not a
        check. Return counts and bytes per role for the audit report."""
        raise NotImplementedError

    def working_set(self, workers) -> dict:
        """``dict(device={owner: bytes}, disk={owner: bytes})`` at the peak, from geometry: the
        routed layer's bank, sum, routes, weights, Hessians and workspaces; the two activation
        boundaries and the largest scratch. Admission sums these before layer 0. An adapter that uses
        ``context.routed_inputs()`` adds ``attention``, the bytes of one layer's attention outputs: they stay in host
        memory when it has that much to spare."""
        raise NotImplementedError

    def read_plan(self, unit) -> list[sourcing.ReadUnit]:
        """``[core unit, then any native units, then one unit per expert group, in order]``. The core unit holds every
        non-expert tensor the unit owns except those of its native units (an oversized table, read in
        ``native=True`` units so it never enters the core lease), in (file, offset) order; a tensor another unit already
        owns may be listed again when the arithmetic needs it (it is written once). An expert
        group is ``ExpertSpec.group_size`` whole experts; use ``Extent.rows`` to slice experts
        out of a stacked tensor."""
        raise NotImplementedError

    # 2. How one unit is computed.
    def build(self, unit, tensors, context):
        """The vendor module of ``unit`` with its core parameters copied from ``tensors`` and its
        routed experts left on the meta device."""
        raise NotImplementedError

    def stages(self, module, context):
        """Yield one ``calibrate.Capture`` per shared input, in causal order, with rows from the
        source module."""
        raise NotImplementedError
        yield calibrate.Capture(modules={}, rows=lambda: ())

    def expert_groups(self, unit) -> calibrate.ExpertSpec | None:
        """The routed layer's geometry, or None for a unit without routed experts. ``stages``
        lists the parts fitted from one input each, e.g. ``(("gate", "up"), ("down",))``."""
        raise NotImplementedError

    def routes(self, module, context):
        """Yield ``(hidden, ids, gamma, cutoff)`` per prompt in corpus order: the native top-k
        routes, their native FP32 coefficients, and the per-token FP32 rank-k cutoff score from
        ``calibrate.route_cutoff`` in the family's ranking ``choice`` space."""
        raise NotImplementedError

    def cold_scores(self, module, context):
        """Return a callable ``scorer(inputs, cold) -> Iterable[Tensor]`` yielding FP32
        ``[chunk, len(cold)]`` ranking ``choice`` tensors in corpus order for cold-expert margin
        recovery (``-inf`` where a token's group excludes an expert). Called only when at least one
        expert falls below the layer's minimum row floor. Scorers that stream from ``context``
        rather than ``inputs`` must set ``scorer.context_backed = True``."""
        raise NotImplementedError

    def expert_math(self, module, context) -> calibrate.ExpertMath:
        """One expert's arithmetic, shared by fitting, replay and held-out rows: ``workspace``,
        ``name``, ``weights``, ``capture(stage, ...)`` (every routed-expert stage weights its
        observations by ``gamma`` without mutating ``chunk``), ``down_input``
        (the unweighted down_proj input, ``intermediate`` wide), ``down`` and ``forward``
        (``down(down_input(...))``). The replay computes ``down_input``, whose mean per expert is the
        reply reference, and then ``down``."""
        raise NotImplementedError

    def finish(self, module, context, combined, bank):
        """Yield the next boundary's records in corpus order. ``combined`` is the summed routed
        output (FP32, corpus row order) or None."""
        raise NotImplementedError

    # 3. The layer probe's vendor forward and the held-out records.
    def kind(self, unit) -> str | None:
        """What ``unit`` computes, in words: two units with one answer run the same arithmetic on the same geometry
        (attention kind, dense or routed, a limit that acts, the head, the drafter). None for a unit that computes
        nothing or has no input (the embedding). The probe runs the first unit of each kind, and the held-out check
        measures it."""
        raise NotImplementedError

    reference_tokens = 0
    """The length of the probe's record for the vendor's one-call forward: past a sparse attention's selection
    cutoff and longer than one query block, short enough for the vendor to hold."""

    def probes(self, records) -> list:
        """A few real held-out prompt tails (token id lists) that exercise every code path, for
        example one long enough for a sparse attention selection. A run carries them beside the
        calibration records for the held-out check."""
        raise NotImplementedError

    def reference(self, unit, module, context):
        """The vendor's own forward of ``unit`` for each input record (experts are loaded), in
        the same record layout ``finish`` yields; None for a unit without an input boundary."""
        raise NotImplementedError

    def load_experts(self, module, tensors) -> None:
        """Reference only: copy one expert read unit's native weights into the vendor module."""
        raise NotImplementedError

    def exact(self, unit) -> bool:
        """Whether the calibration path must equal the vendor forward bit for bit. A routed
        layer's ordered FP32 sum usually is not; it is then held to ``reference_bar``."""
        raise NotImplementedError

    # 4. Package metadata.
    def view_config(self, view, config, index) -> dict:
        """Family-specific edits to one view's ``config.json`` (already carrying the shared
        ``quantization_config``); return it. ``view`` is ``"plain"`` for a plain package."""
        return config

    def expert_patterns(self) -> list[str]:
        """Anchored regular expressions that together match every routed expert projection every
        view stores packed: not a drafter's experts, which the writer names in the compact views."""
        raise NotImplementedError
