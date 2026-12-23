"""FITQ 2.0 width maps (``qf-widthmap/1``): per-module, per-expert, vision and embedding allocation.

A width map declares the exact FITQ 2.0 storage choice for every quantized linear projection (``fq0p5``..``fq6``,
``plain8``, or ``exact``), plus end settings for the token embedding (``exact`` or ``int8row``), vision tower
(``exact``, ``plain8``, or ``fq0p5``..``fq6``), output head, and bundled MTP drafter. Format and validation
conventions for ``qf-widthmap/1`` follow the public Apache-2.0 ``Morrowmake/fitq`` repository (revision
``231bc88e``; see ``THIRD_PARTY_NOTICES.md``).

Key matching inside ``groups`` follows specificity order (most specific wins):
  5. Exact module name without ``.weight`` (dense/attention/shared/head/MTP/vision linear, or
     ``<layer><experts>.<e>.<part>`` such as ``...experts.17.gate_proj``).
  4. Single routed expert and kind: ``<layer><experts>.<e>.gate_up`` or ``<layer><experts>.<e>.down``.
  3. Layer routed experts by kind: ``<layer><experts>.gate_up`` or ``<layer><experts>.down``.
  2. All routed experts of one layer: ``<layer><experts>``.

Below ``groups``, resolution checks explicit top-level section entries (``head``, ``mtp``, ``vision``,
``embedding``), ``role_codes``, and an explicit top-level ``default`` declared in the width map JSON. Nothing
falls back silently: unknown top-level keys, ``:EFFORT`` suffixes (MCQ uses pinned ``FITQ_BEAM=1024``), duplicate
JSON keys, unknown widths or codes, unmatched ``groups`` keys, bare single-expert keys without a kind, ``exact``
or ``plain8`` on routed experts, differing codes across a paired ``gate_proj``/``up_proj`` (unless opted in),
and any omitted module or checkpoint section (``embedding``, ``vision``, ``head``, ``mtp``, core, or experts)
without an explicit map-declared default all fail closed.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

from . import allocate, fitq2
from .journal import canonical

FORMAT = "qf-widthmap/1"
PINNED_FITQ_BEAM = 1024

TOP_LEVEL_KEYS = frozenset({
    "format",
    "groups",
    "default",
    "embedding",
    "vision",
    "head",
    "mtp",
    "role_codes",
    "allow_split",
    "target_bpw",
    "predicted_bpw",
})

TRELLIS_CODES = tuple(fitq2.CODES)
WIDTH_TO_CODE = {
    "0.5": "fq0p5",
    "0.75": "fq0p75",
    "1": "fq1",
    "1.25": "fq1p25",
    "1.5": "fq1p5",
    "1.75": "fq1p75",
    "2": "fq2",
    "2.5": "fq2p5",
    "3": "fq3",
    "3.5": "fq3p5",
    "4": "fq4",
    "4.5": "fq4p5",
    "5": "fq5",
    "5.5": "fq5p5",
    "6": "fq6",
    "8": "plain8",
}
CODE_TO_BITS = {
    **{name: row["bits"] for name, row in fitq2.CODES.items()},
    "plain8": 8,
    "exact": None,
}
EMBEDDING_MODES = frozenset({"exact", "int8row"})
VALID_ROLES = frozenset({
    "attn", "linear_attn", "mlp", "shared", "experts",
    "head", "mtp", "mtp_experts", "vision", "core", "embedding",
})
_EMBEDDING_SUFFIXES = ("embed_tokens.weight", "tok_embeddings.weight")


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"width map contains duplicate JSON key {key!r}")
        out[key] = value
    return out


def _refuse_constant(constant):
    raise ValueError(f"width map contains non-JSON constant {constant!r}")


def parse_width_spec(raw, *, context="width") -> str:
    """Parse one FITQ 2.0 width specification into its canonical code string.

    Accepts ``exact``, ``8`` / ``plain8``, and any trellis code (``fq0p5``..``fq6``) or numeric width
    (``0.5``..``6``). Refuses ``:EFFORT`` suffixes because MCQ encodes all FITQ 2.0 matrices with pinned
    ``FITQ_BEAM=1024``.
    """
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{context}: width must be a non-empty string, got {raw!r}")
    if ":" in raw:
        raise ValueError(
            f"{context}: ':EFFORT' suffixes are not supported in MCQ ({raw!r}); "
            f"MCQ encodes all FITQ 2.0 matrices with pinned FITQ_BEAM={PINNED_FITQ_BEAM}"
        )
    if raw == "exact":
        return "exact"
    if raw in ("8", "plain8"):
        return "plain8"
    code = WIDTH_TO_CODE.get(raw, raw)
    if code not in fitq2.CODES:
        raise ValueError(
            f"{context}: unknown FITQ 2.0 width/code {raw!r} "
            f"(expected exact, 8/plain8, or one of {', '.join(TRELLIS_CODES)})"
        )
    return code


def parse_embedding_mode(raw, *, context="embedding") -> str:
    """Parse an embedding storage mode (``exact`` or ``int8row``; ``int8`` aliases ``int8row``)."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{context}: embedding mode must be a non-empty string, got {raw!r}")
    mode = "int8row" if raw == "int8" else raw
    if mode not in EMBEDDING_MODES:
        raise ValueError(f"{context}: unsupported embedding mode {raw!r} (expected exact or int8row)")
    return mode


def parse_vision_mode(raw, *, context="vision") -> str:
    """Parse a vision-tower storage mode (``exact``, ``plain8``/``int8``/``8``, or a trellis code)."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{context}: vision mode must be a non-empty string, got {raw!r}")
    if raw == "int8":
        return "plain8"
    return parse_width_spec(raw, context=context)


def parse_mtp_mode(raw, *, context="mtp") -> str:
    """Parse an MTP drafter mode (``exact``/``asshipped``, ``plain8``/``8``, or a trellis code)."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{context}: mtp mode must be a non-empty string, got {raw!r}")
    if raw == "asshipped":
        return "exact"
    return parse_width_spec(raw, context=context)


def _positive_float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"width map field {name!r} must be a positive finite number, got {value!r}")
    return float(value)


def _infer_role(name, *, unit, expert, drafter_units, layer_kind=None):
    """Best-effort canonical role name for ``role_codes`` lookup."""
    if unit == "head":
        return "head"
    if unit in drafter_units:
        return "mtp_experts" if expert else "mtp"
    if expert:
        return "experts"
    if ".shared_expert" in name:
        return "shared"
    if ".linear_attn." in name:
        return "linear_attn"
    if ".self_attn." in name or ".attention." in name:
        return "linear_attn" if layer_kind == "linear_attention" else "attn"
    if ".mlp." in name or ".feed_forward." in name:
        return "mlp"
    return "core"


def _layer_kind(adapter, unit):
    kind_fn = getattr(adapter, "kind", None)
    if callable(kind_fn):
        text = kind_fn(unit)
        if isinstance(text, str) and "linear_attention" in text:
            return "linear_attention"
    return None


def _discover_embed_and_vision(adapter):
    """Find the embedding tensor and outer vision tensors from the adapter's outer read plan."""
    embedding_name = None
    vision_all = []
    vision_linears = []
    seen = set()
    for unit in adapter.units():
        if unit != "embed":
            continue
        reads = adapter.read_plan(unit)
        for read in reads:
            if read is not reads[0] and not read.native and not read.keep_original:
                continue
            for extent in read.extents:
                if extent.name in seen:
                    continue
                seen.add(extent.name)
                if extent.name.endswith(_EMBEDDING_SUFFIXES) and embedding_name is None:
                    embedding_name = extent.name
                elif fitq2._OUTER_VISION.search(extent.name):
                    vision_all.append(extent.name)
                    if (extent.name.endswith(".weight") and len(extent.shape) == 2
                            and extent.dtype in ("BF16", "F16", "F32")
                            and extent.shape[0] > 0 and extent.shape[1] > 0
                            and extent.shape[0] % 128 == 0 and extent.shape[1] % 128 == 0):
                        vision_linears.append(extent.name)
    if embedding_name is None:
        # Fallback for custom adapters whose embed unit holds one non-vision weight.
        for unit in adapter.units():
            if unit != "embed":
                continue
            for read in adapter.read_plan(unit):
                for extent in read.extents:
                    if not fitq2._OUTER_VISION.search(extent.name) and len(extent.shape) == 2:
                        embedding_name = extent.name
                        break
                if embedding_name is not None:
                    break
    return embedding_name, vision_all, vision_linears


def _dtype_bits(dtype):
    return fitq2.ITEM_BYTES[dtype] * 8


@dataclass(frozen=True)
class WidthMap:
    """Parsed FITQ 2.0 ``qf-widthmap/1`` width map prior to resolution against a checkpoint adapter."""
    groups: dict[str, str]
    sha256: str
    default: str | None = None
    embedding: str | None = None
    vision: str | None = None
    head: str | None = None
    mtp: str | None = None
    role_codes: dict[str, str] = field(default_factory=dict)
    allow_split: bool | None = None
    target_bpw: float | None = None
    predicted_bpw: float | None = None

    def canonical_payload(self):
        return {
            "format": FORMAT,
            "groups": dict(sorted(self.groups.items())),
            "default": self.default,
            "embedding": self.embedding,
            "vision": self.vision,
            "head": self.head,
            "mtp": self.mtp,
            "role_codes": dict(sorted(self.role_codes.items())),
            "allow_split": self.allow_split,
        }

    def canonical_digest(self) -> str:
        """Content digest of the semantic allocation, independent of JSON formatting or file path."""
        return hashlib.sha256(canonical(self.canonical_payload()).encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: Path | str) -> "WidthMap":
        path = Path(path)
        try:
            raw = path.read_bytes()
        except OSError as error:
            raise ValueError(f"cannot read width map {path}: {error}") from error
        try:
            doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_refuse_constant)
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError(f"invalid width map JSON {path}: {error}") from error
        return cls.from_dict(doc, raw_bytes=raw)

    @classmethod
    def from_dict(cls, doc: dict, *, raw_bytes: bytes | None = None) -> "WidthMap":
        if not isinstance(doc, dict):
            raise ValueError("width map root must be a JSON object")
        if doc.get("format") != FORMAT:
            raise ValueError(f"expected {FORMAT!r} JSON object (got format={doc.get('format')!r})")
        unknown = sorted(set(doc) - TOP_LEVEL_KEYS)
        if unknown:
            raise ValueError(
                f"width map contains unknown top-level key(s) {unknown}; allowed: {sorted(TOP_LEVEL_KEYS)}"
            )
        if not isinstance(doc.get("groups"), dict):
            raise ValueError(f"expected {FORMAT!r} JSON object with a 'groups' mapping")

        groups = {}
        for key, value in doc["groups"].items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"width map group key must be a non-empty string, got {key!r}")
            groups[key] = parse_width_spec(value, context=f"groups[{key!r}]")

        default = parse_width_spec(doc["default"], context="default") if "default" in doc else None

        role_codes = {}
        if "role_codes" in doc:
            raw_roles = doc["role_codes"]
            if not isinstance(raw_roles, dict):
                raise ValueError("width map 'role_codes' must be a JSON object")
            for role, value in raw_roles.items():
                if role not in VALID_ROLES:
                    raise ValueError(f"unknown role_codes entry {role!r}; expected one of {sorted(VALID_ROLES)}")
                if role == "embedding":
                    role_codes[role] = parse_embedding_mode(value, context="role_codes['embedding']")
                elif role == "vision":
                    role_codes[role] = parse_vision_mode(value, context="role_codes['vision']")
                elif role == "mtp":
                    role_codes[role] = parse_mtp_mode(value, context="role_codes['mtp']")
                else:
                    role_codes[role] = parse_width_spec(value, context=f"role_codes[{role!r}]")

        embedding = parse_embedding_mode(doc["embedding"]) if "embedding" in doc else None
        vision = parse_vision_mode(doc["vision"]) if "vision" in doc else None
        head = parse_width_spec(doc["head"], context="head") if "head" in doc else None
        mtp = parse_mtp_mode(doc["mtp"]) if "mtp" in doc else None

        for section, top_val in (("embedding", embedding), ("vision", vision), ("head", head), ("mtp", mtp)):
            if top_val is not None and section in role_codes and role_codes[section] != top_val:
                raise ValueError(
                    f"width map declares conflicting {section!r}={top_val!r} and role_codes[{section!r}]={role_codes[section]!r}"
                )

        allow_split = None
        if "allow_split" in doc:
            allow_split = doc["allow_split"]
            if type(allow_split) is not bool:
                raise ValueError(f"width map 'allow_split' must be a boolean, got {allow_split!r}")

        target_bpw = _positive_float(doc["target_bpw"], "target_bpw") if "target_bpw" in doc else None
        predicted_bpw = _positive_float(doc["predicted_bpw"], "predicted_bpw") if "predicted_bpw" in doc else None

        digest_bytes = canonical(doc).encode("utf-8") if raw_bytes is None else raw_bytes
        return cls(
            groups=groups,
            sha256=hashlib.sha256(digest_bytes).hexdigest(),
            default=default,
            embedding=embedding,
            vision=vision,
            head=head,
            mtp=mtp,
            role_codes=role_codes,
            allow_split=allow_split,
            target_bpw=target_bpw,
            predicted_bpw=predicted_bpw,
        )

    def resolve(
        self,
        adapter,
        *,
        allow_split_gate_up: bool = False,
        max_layer_codes: int | None = None,
    ) -> "ResolvedWidthMap":
        """Resolve every module, embedding, and vision linear of ``adapter`` against this width map.

        Fails closed if any module or checkpoint section (``embedding``, ``vision``, ``head``, ``mtp``,
        core, or routed experts) is omitted without an explicit declaration inside the width map JSON.
        ``max_layer_codes`` optionally caps distinct routed-expert codes per layer to an adapter/kernel limit.
        """
        if max_layer_codes is not None and (type(max_layer_codes) is not int or max_layer_codes <= 0):
            raise ValueError(f"max_layer_codes must be a positive integer, got {max_layer_codes!r}")
        if max_layer_codes is None:
            adapter_limit = getattr(adapter, "max_layer_codes", None)
            if adapter_limit is not None:
                if type(adapter_limit) is not int or adapter_limit <= 0:
                    raise ValueError(f"adapter max_layer_codes must be a positive integer, got {adapter_limit!r}")
                max_layer_codes = adapter_limit

        drafter_units = [u for u in adapter.units() if any(m.drafter for m in adapter.modules(u))]
        embedding_name, vision_all, vision_linears = _discover_embed_and_vision(adapter)

        # Build adapter module inventory and specificity lookup tables.
        all_modules = {}          # module_name -> (unit, layer, Module, role)
        expert_meta = {}          # module_name -> (unit, layer, expert_idx, kind, canonical_part, prefix_experts)
        pair_groups = {}          # (unit, expert_idx) -> {part_role: module_name}
        kind_groups = {}          # (unit, kind) -> [module_name]

        exact_targets = set()
        vision_module_to_tensor = {name.removesuffix(".weight"): name for name in vision_linears}
        layer_all_experts: dict[str, list[str]] = {}
        layer_kind_experts: dict[str, list[str]] = {}
        single_kind_experts: dict[str, list[str]] = {}
        bare_single_experts: set[str] = set()

        for unit in adapter.units():
            layer = fitq2.unit_layer(adapter, unit, drafter_units)
            lkind = _layer_kind(adapter, unit)
            spec = adapter.expert_groups(unit)
            part_roles = allocate.roles(spec.stages) if spec is not None else {}
            for module in adapter.modules(unit):
                role = _infer_role(module.name, unit=unit, expert=module.expert,
                                   drafter_units=drafter_units, layer_kind=lkind)
                all_modules[module.name] = (unit, layer, module, role)
                exact_targets.add(module.name)
                if module.expert:
                    pieces = module.name.rsplit(".", 2)
                    if len(pieces) != 3 or not pieces[1].isdigit() or pieces[2] not in part_roles:
                        raise ValueError(f"cannot parse routed expert module name {module.name!r} in {unit}")
                    prefix_experts, exp_str, part = pieces
                    exp_idx = int(exp_str)
                    canonical_part = part_roles[part]
                    kind = "down" if canonical_part == "down_proj" else "gate_up"
                    expert_meta[module.name] = (unit, layer, exp_idx, kind, canonical_part, prefix_experts)
                    pair_groups.setdefault((unit, exp_idx), {})[canonical_part] = module.name
                    kind_groups.setdefault((unit, kind), []).append(module.name)
                    layer_all_experts.setdefault(prefix_experts, []).append(module.name)
                    layer_kind_experts.setdefault(f"{prefix_experts}.{kind}", []).append(module.name)
                    single_kind_experts.setdefault(f"{prefix_experts}.{exp_str}.{kind}", []).append(module.name)
                    bare_single_experts.add(f"{prefix_experts}.{exp_str}")

        exact_targets.update(vision_module_to_tensor)

        # Match every key in ``groups`` strictly (fail closed on zero matches or bad key form).
        matched: dict[str, tuple[int, str, str]] = {}  # target -> (spec, key, code)
        for key, code in self.groups.items():
            if key.endswith(".weight"):
                raise ValueError(f"width map key {key!r} must be a module name without '.weight'")
            if key in bare_single_experts:
                raise ValueError(
                    f"width map key {key!r}: a single expert key requires its kind (.gate_up / .down) "
                    "or exact projection name"
                )
            if key in exact_targets:
                hits, spec_level = [key], 5
            elif key in single_kind_experts:
                hits, spec_level = single_kind_experts[key], 4
            elif key in layer_kind_experts:
                hits, spec_level = layer_kind_experts[key], 3
            elif key in layer_all_experts:
                hits, spec_level = layer_all_experts[key], 2
            else:
                raise ValueError(
                    f"width map key {key!r} matches zero quantizable modules of adapter "
                    f"{getattr(adapter, 'name', type(adapter).__name__)!r}"
                )
            for target in hits:
                prev = matched.get(target)
                if prev is not None and prev[0] == spec_level:
                    raise ValueError(
                        f"width map keys {prev[1]!r} and {key!r} both target {target!r} at specificity {spec_level}"
                    )
                if prev is None or prev[0] < spec_level:
                    matched[target] = (spec_level, key, code)

        explicit_overrides: dict[str, dict[str, str]] = {}
        defaulted_modules: dict[str, dict[str, str]] = {}

        # Refuse top-level section declarations for components the checkpoint does not have.
        has_head = any(unit == "head" for unit, *_ in all_modules.values())
        if not has_head and self.head is not None:
            raise ValueError(f"width map sets head={self.head!r}, but this checkpoint has no head module")
        if not drafter_units and self.mtp is not None:
            raise ValueError(f"width map sets mtp={self.mtp!r}, but this checkpoint has no MTP drafter")

        # Resolve embedding mode (explicit declaration required whenever the checkpoint has an embedding).
        if self.embedding is not None:
            embedding, embedding_src = self.embedding, "embedding"
        elif "embedding" in self.role_codes:
            embedding, embedding_src = self.role_codes["embedding"], "role_codes:embedding"
        else:
            embedding, embedding_src = None, None

        if embedding_name is not None:
            if embedding is None:
                raise ValueError(
                    f"width map omits required 'embedding' mode for {embedding_name!r} "
                    "(specify top-level 'embedding' or role_codes['embedding'] as 'exact' or 'int8row')"
                )
            if embedding == "int8row":
                if embedding_name not in adapter.inventory:
                    raise ValueError("width map requests embedding='int8row', but adapter has no embedding weight")
                emb_ext = adapter.inventory[embedding_name]
                if len(emb_ext.shape) != 2 or emb_ext.shape[0] <= 0 or emb_ext.shape[1] <= 0:
                    raise ValueError(f"embedding {embedding_name!r} must be 2D for int8row, got shape {emb_ext.shape}")
                if emb_ext.dtype not in ("BF16", "F16", "F32"):
                    raise ValueError(f"embedding {embedding_name!r} dtype {emb_ext.dtype!r} cannot be encoded as int8row")
            if embedding_src == "embedding":
                explicit_overrides[embedding_name] = {"code": embedding, "from": embedding_src}
            else:
                defaulted_modules[embedding_name] = {"code": embedding, "from": embedding_src}
        else:
            if embedding == "int8row":
                raise ValueError("width map requests embedding='int8row', but adapter has no embedding weight")
            embedding = "exact"

        # Resolve vision mode and eligible vision linears (explicit declaration required if checkpoint has vision).
        has_vision = bool(vision_all)
        if self.vision is not None:
            vision_default, vision_default_src = self.vision, "vision"
        elif "vision" in self.role_codes:
            vision_default, vision_default_src = self.role_codes["vision"], "role_codes:vision"
        else:
            vision_default, vision_default_src = None, None

        vision_codes = {}
        if not has_vision:
            if vision_default is not None and vision_default != "exact":
                raise ValueError(f"width map sets vision={vision_default!r}, but this checkpoint has no vision tower")
            vision_mode = "none"
        elif vision_linears:
            unresolved_vision = []
            for tensor_name in vision_linears:
                vmod = tensor_name.removesuffix(".weight")
                hit = matched.get(vmod)
                if hit is not None:
                    vcode = hit[2]
                    explicit_overrides[vmod] = {"code": vcode, "from": f"groups:{hit[1]}"}
                elif vision_default is not None:
                    vcode = vision_default
                    if vision_default_src == "vision":
                        explicit_overrides[vmod] = {"code": vcode, "from": vision_default_src}
                    else:
                        defaulted_modules[vmod] = {"code": vcode, "from": vision_default_src}
                else:
                    unresolved_vision.append(vmod)
                    continue
                vision_codes[tensor_name] = vcode
            if unresolved_vision:
                raise ValueError(
                    f"width map omits required 'vision' coverage for {len(unresolved_vision)} vision linear(s), "
                    f"e.g. {unresolved_vision[:4]!r} (specify top-level 'vision', role_codes['vision'], "
                    "or explicit groups keys)"
                )
            if vision_default is not None:
                vision_mode = vision_default
            else:
                distinct_vis = sorted(set(vision_codes.values()))
                vision_mode = distinct_vis[0] if len(distinct_vis) == 1 else "mixed"
        else:
            if vision_default is None:
                raise ValueError(
                    "width map omits required 'vision' mode for checkpoint with a vision tower "
                    "(specify top-level 'vision': 'exact' or role_codes['vision']: 'exact')"
                )
            if vision_default != "exact":
                raise ValueError(
                    f"width map sets vision={vision_default!r}, but this checkpoint has no 128-aligned 2D vision linears"
                )
            vision_mode = "exact"

        # Resolve every adapter module (no silent defaults).
        resolved_modules = {}
        unresolved = []
        for mod_name, (unit, layer, module, role) in all_modules.items():
            hit = matched.get(mod_name)
            if hit is not None:
                code = hit[2]
                explicit_overrides[mod_name] = {"code": code, "from": f"groups:{hit[1]}"}
                resolved_modules[mod_name] = code
                continue

            chosen = None
            chosen_src = None
            if unit == "head":
                if self.head is not None:
                    chosen, chosen_src = self.head, "head"
                elif "head" in self.role_codes:
                    chosen, chosen_src = self.role_codes["head"], "role_codes:head"
                elif self.default is not None:
                    chosen, chosen_src = self.default, "default"
            elif unit in drafter_units:
                if not module.expert:
                    if self.mtp is not None:
                        chosen, chosen_src = self.mtp, "mtp"
                    elif "mtp" in self.role_codes:
                        chosen, chosen_src = self.role_codes["mtp"], "role_codes:mtp"
                    elif self.default is not None:
                        chosen, chosen_src = self.default, "default"
                else:
                    if "mtp_experts" in self.role_codes:
                        chosen, chosen_src = self.role_codes["mtp_experts"], "role_codes:mtp_experts"
                    elif self.mtp is not None:
                        if self.mtp in fitq2.CODES:
                            chosen, chosen_src = self.mtp, "mtp"
                        else:
                            raise ValueError(
                                f"width map sets mtp={self.mtp!r}, which cannot be applied to routed MTP expert "
                                f"{mod_name!r} (routed experts require a FITQ 2.0 trellis code; assign via groups "
                                "or role_codes['mtp_experts'])"
                            )
                    elif "experts" in self.role_codes:
                        chosen, chosen_src = self.role_codes["experts"], "role_codes:experts"
                    elif self.default is not None:
                        chosen, chosen_src = self.default, "default"
            elif module.expert:
                if "experts" in self.role_codes:
                    chosen, chosen_src = self.role_codes["experts"], "role_codes:experts"
                elif self.default is not None:
                    chosen, chosen_src = self.default, "default"
            else:
                if role in self.role_codes:
                    chosen, chosen_src = self.role_codes[role], f"role_codes:{role}"
                elif role == "linear_attn" and "attn" in self.role_codes:
                    chosen, chosen_src = self.role_codes["attn"], "role_codes:attn"
                elif "core" in self.role_codes:
                    chosen, chosen_src = self.role_codes["core"], "role_codes:core"
                elif self.default is not None:
                    chosen, chosen_src = self.default, "default"

            if chosen is None:
                unresolved.append(mod_name)
                continue
            resolved_modules[mod_name] = chosen
            if chosen_src in ("head", "mtp"):
                explicit_overrides[mod_name] = {"code": chosen, "from": chosen_src}
            else:
                defaulted_modules[mod_name] = {"code": chosen, "from": chosen_src}

        if unresolved:
            raise ValueError(
                f"width map leaves {len(unresolved)} module(s) without an assigned width, e.g. {unresolved[:4]!r} "
                "(assign every module explicitly in 'groups', via 'role_codes', top-level section keys, or 'default')"
            )

        # Validate routed-expert constraints.
        layer_expert_sets: dict[int, set[str]] = {}
        for mod_name, (unit, layer, exp_idx, kind, canonical_part, _) in expert_meta.items():
            code = resolved_modules[mod_name]
            if code == "exact":
                raise ValueError(
                    f"width map assigns 'exact' to routed expert {mod_name!r}: routed experts must use a FITQ 2.0 trellis code"
                )
            if code == "plain8":
                raise ValueError(
                    f"width map assigns 'plain8' to routed expert {mod_name!r}: routed experts must use a FITQ 2.0 trellis code"
                )
            if code not in fitq2.CODES:
                raise ValueError(f"width map assigns invalid routed expert code {code!r} to {mod_name!r}")
            layer_expert_sets.setdefault(layer, set()).add(code)

        if not allow_split_gate_up:
            for (unit, exp_idx), parts in sorted(pair_groups.items()):
                if "gate_proj" in parts and "up_proj" in parts:
                    gc = resolved_modules[parts["gate_proj"]]
                    uc = resolved_modules[parts["up_proj"]]
                    if gc != uc:
                        raise ValueError(
                            f"width map assigns different codes to paired gate_proj/up_proj in {unit} expert {exp_idx}: "
                            f"{parts['gate_proj']}={gc!r} vs {parts['up_proj']}={uc!r}"
                        )

        if self.allow_split is False:
            for (unit, kind), names in sorted(kind_groups.items()):
                codes_here = sorted({resolved_modules[n] for n in names})
                if len(codes_here) > 1:
                    raise ValueError(
                        f"width map sets allow_split=false, but {unit} routed {kind} uses multiple codes {codes_here}"
                    )

        layer_expert_codes = {layer: tuple(sorted(codes, key=lambda c: fitq2.CODES[c]["bits"]))
                              for layer, codes in sorted(layer_expert_sets.items())}
        max_codes_observed = max((len(cs) for cs in layer_expert_codes.values()), default=0)
        if max_layer_codes is not None:
            for layer, codes in layer_expert_codes.items():
                if len(codes) > max_layer_codes:
                    raise ValueError(
                        f"width map exceeds max_layer_codes={max_layer_codes} in layer {layer}: {list(codes)}"
                    )

        # Validate 128-alignment of every quantized non-expert linear module.
        for mod_name, (unit, layer, module, role) in all_modules.items():
            code = resolved_modules[mod_name]
            if code != "exact":
                fitq2.check_matrix(mod_name + ".weight", (module.out_features, module.in_features))

        # Parameter-weighted BPW metrics across routed experts and across all mapped linear modules.
        expert_bits_sum = 0.0
        expert_params = 0
        total_bits_sum = 0.0
        total_params = 0
        for mod_name, (unit, layer, module, role) in all_modules.items():
            code = resolved_modules[mod_name]
            n_params = module.out_features * module.in_features
            if code == "exact":
                ext = adapter.inventory[module.source]
                bits = _dtype_bits(ext.dtype)
            else:
                bits = CODE_TO_BITS[code]
            total_bits_sum += n_params * bits
            total_params += n_params
            if module.expert:
                expert_bits_sum += n_params * bits
                expert_params += n_params
        for tensor_name, vcode in vision_codes.items():
            if vcode != "exact":
                ext = adapter.inventory[tensor_name]
                n_params = math.prod(ext.shape)
                total_bits_sum += n_params * CODE_TO_BITS[vcode]
                total_params += n_params

        expert_bpw = (expert_bits_sum / expert_params) if expert_params else None
        blended_bpw = (total_bits_sum / total_params) if total_params else 0.0
        module_bits = {name: CODE_TO_BITS[code] for name, code in resolved_modules.items()}
        vision_bits = {
            tensor_name.removesuffix(".weight"): CODE_TO_BITS[vcode]
            for tensor_name, vcode in vision_codes.items()
            if vcode != "exact"
        }

        resolved_payload = {
            "format": FORMAT,
            "modules": dict(sorted(resolved_modules.items())),
            "embedding": embedding,
            "embedding_name": embedding_name,
            "vision_codes": dict(sorted(vision_codes.items())),
        }
        resolved_canonical = hashlib.sha256(canonical(resolved_payload).encode("utf-8")).hexdigest()
        core_code_set = frozenset(
            resolved_modules[mod_name]
            for mod_name, (_, _, module, _) in all_modules.items()
            if not module.expert and resolved_modules[mod_name] != "exact"
        )

        return ResolvedWidthMap(
            source_sha256=self.sha256,
            canonical_sha256=resolved_canonical,
            modules=resolved_modules,
            embedding=embedding,
            embedding_name=embedding_name,
            has_vision=has_vision,
            vision_mode=vision_mode,
            vision_codes=vision_codes,
            layer_expert_codes=layer_expert_codes,
            max_layer_codes=max_codes_observed,
            expert_bpw=expert_bpw,
            blended_bpw=blended_bpw,
            target_bpw=self.target_bpw,
            predicted_bpw=self.predicted_bpw,
            module_bits=module_bits,
            vision_bits=vision_bits,
            explicit_overrides=dict(sorted(explicit_overrides.items())),
            defaulted_modules=dict(sorted(defaulted_modules.items())),
            _core_codes=core_code_set,
        )


@dataclass(frozen=True)
class ResolvedWidthMap:
    """Adapter-bound FITQ 2.0 width map with validated codes for every module, embedding, and vision linear."""
    source_sha256: str
    canonical_sha256: str
    modules: dict[str, str]
    embedding: str
    embedding_name: str | None
    has_vision: bool
    vision_mode: str
    vision_codes: dict[str, str]
    layer_expert_codes: dict[int, tuple[str, ...]]
    max_layer_codes: int
    expert_bpw: float | None
    blended_bpw: float
    target_bpw: float | None
    predicted_bpw: float | None
    module_bits: dict[str, int | float | None]
    vision_bits: dict[str, int | float]
    explicit_overrides: dict[str, dict[str, str]]
    defaulted_modules: dict[str, dict[str, str]]
    _core_codes: frozenset[str] = field(default_factory=frozenset)

    def code_of(self, module_name: str) -> str:
        return self.modules[module_name]

    @property
    def quantized_vision(self) -> dict[str, str]:
        return {name: code for name, code in self.vision_codes.items() if code != "exact"}

    @property
    def embedding_encoding(self) -> str:
        if self.embedding_name is None:
            return "none"
        return "int8row" if self.embedding == "int8row" else "exact"

    @property
    def vision_encoding(self) -> str:
        if self.quantized_vision:
            return "weight_only_uncalibrated_H_I"
        return "exact" if self.has_vision else "none"

    def core_codes(self, adapter=None) -> set[str]:
        """Distinct quantized codes (excluding 'exact') assigned to non-expert core/head modules."""
        if adapter is None:
            return set(self._core_codes)
        out = set()
        for unit in adapter.units():
            for module in adapter.modules(unit):
                if not module.expert:
                    code = self.modules[module.name]
                    if code != "exact":
                        out.add(code)
        return out

    def naming_bpw(self) -> float:
        """Decimal bpw used for default package naming (target_bpw if declared, else rounded expert/blended bpw)."""
        if self.target_bpw is not None:
            return round(self.target_bpw, 4)
        base = self.expert_bpw if self.expert_bpw is not None else self.blended_bpw
        return round(base, 2)

    def summary(self) -> dict:
        counts = dict(sorted(Counter(self.modules.values()).items()))
        vision_counts = dict(sorted(Counter(self.vision_codes.values()).items())) if self.vision_codes else {}
        default_sources = dict(sorted(Counter(entry["from"] for entry in self.defaulted_modules.values()).items()))
        return {
            "source_sha256": self.source_sha256,
            "canonical_sha256": self.canonical_sha256,
            "embedding": self.embedding,
            "embedding_encoding": self.embedding_encoding,
            "vision_mode": self.vision_mode,
            "vision_encoding": self.vision_encoding,
            "vision_counts": vision_counts,
            "module_counts": counts,
            "layer_expert_codes": {str(layer): list(codes) for layer, codes in self.layer_expert_codes.items()},
            "max_layer_codes": self.max_layer_codes,
            "expert_bpw": round(self.expert_bpw, 6) if self.expert_bpw is not None else None,
            "blended_bpw": round(self.blended_bpw, 6),
            "target_bpw": self.target_bpw,
            "predicted_bpw": self.predicted_bpw,
            "explicit_override_count": len(self.explicit_overrides),
            "defaulted_module_count": len(self.defaulted_modules),
            "default_source_counts": default_sources,
        }

    def audit_summary(self) -> dict:
        """Full audit report listing every module assigned explicitly (via ``groups`` or top-level section
        keys ``embedding``/``vision``/``head``/``mtp``) vs resolved via ``role_codes`` or top-level ``default``."""
        return {
            **self.summary(),
            "explicit_overrides": self.explicit_overrides,
            "defaulted_modules": self.defaulted_modules,
        }
