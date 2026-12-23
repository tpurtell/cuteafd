"""Shared three-component calibration corpus renderer, preparer, and loader.

Single source of truth for the pinned calibration panels that MCQ
encodes and ``reply_ref`` calibrate on:
``wrldsuksgo2mars/agentic-quant-panel-v3`` (all three components, the default
for new runs) and ``wrldsuksgo2mars/agentic-quant-panel-v2`` (``agentic`` +
``exl3_standard`` only, kept for frozen past runs). v3's ``agentic`` and
``exl3_standard`` files are byte-identical to v2's.

Canonical calibration stream order:
1. ``agentic``: single-turn prompts rendered once with the checkpoint's own
   chat template (``add_generation_prompt=True``), one unpadded prompt per batch.
2. ``exl3_standard``: raw text packed to 250 x 2,048 rows via
   ``reproduction/pack_exl3_standard.py`` (contract ``exl3-standard-pack-v1``).
3. ``long_context``: 16K and 32K multi-turn agentic traces (tool calls, tool
   results, optional reasoning) plus long-document QA, rendered once with the
   checkpoint's own chat template (``add_generation_prompt=False``), honoring
   ``calibration`` vs ``heldout`` splits. ``full`` mode keeps each rendered
   record whole, one unpadded record per batch: an MCQ recipe's default
   (``long_context = "full"``) for an adapter that computes whole documents.
   ``windowed`` mode cuts each record into consecutive 2,048-token windows,
   one unpadded window per batch, never packed across records; it reproduces
   quants made before whole-document calibration.
"""
from __future__ import annotations

import argparse
from array import array
from functools import lru_cache
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Literal, Mapping, NamedTuple, Sequence

from .fork import REPOSITORY


COMPONENT_ORDER: tuple[str, ...] = ("agentic", "exl3_standard", "long_context")
BASE_COMPONENTS: tuple[str, ...] = ("agentic", "exl3_standard")


class PanelPin(NamedTuple):
    repo_id: str
    revision: str
    sha256sums_sha256: str
    components: tuple[str, ...]


class HeldoutLengthWitness(NamedTuple):
    """An exact model/panel-specific rendering outside a nominal length class."""
    source_repo: str
    source_revision: str
    panel_revision: str
    record_id: str
    length_class: str
    content_sha256: str
    tokens: int
    input_ids_sha256: str


# Frozen past runs: two components only.
V2_PANEL = PanelPin("wrldsuksgo2mars/agentic-quant-panel-v2", "54683731eb01c7c2fa5b801a0888e029a0e1b1c7",
                    "23f07f7dbe7b8248a09891b6ae2475371f4653e499a9b8f930e267ff3d5c6d57", BASE_COMPONENTS)
# New runs: all three components; a full run must use all three.
V3_PANEL = PanelPin("wrldsuksgo2mars/agentic-quant-panel-v3", "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99",
                    "c504793259a6ea0e323e6e4e95d347ecd585d79dc80f67529b4c4b325ea05a7f", COMPONENT_ORDER)
SPLITS: tuple[str, ...] = ("calibration", "screening", "heldout")
LONG_CONTEXT_SUBSETS: tuple[str, ...] = ("16k", "32k")
LONG_CONTEXT_SPLITS: tuple[str, ...] = ("calibration", "heldout")
LONG_CONTEXT_SCHEMA = "agentic-quant-panel-v3-long-context-v1"
EXL3_STANDARD_PACKER = "reproduction/pack_exl3_standard.py"
EXL3_STANDARD_CONTRACT = "exl3-standard-pack-v1"
PREPARED_SCHEMA = "cuteafd-panel-corpus-v3"
V4_PREPARED_SCHEMA = "private-panel-1103-inventory-v1"
V4_INVENTORY_SHA256 = "2997b536b4409270fae6a5a271014b6fce39ec0ea2fd09cd88c67aba599882f2"
V4_COMPONENT_ORDER = ("exam", "creative", "long_context", "tools", "tail")

V5_PREPARED_SCHEMA = "cuteafd-panel-corpus-v5"
V5_COMPONENTS = frozenset({"code", "tools", "chat", "structured", "exam", "long_context", "multilingual", "raw"})

LongContextMode = Literal["windowed", "full"]
LONG_CONTEXT_MODES: tuple[str, ...] = ("windowed", "full")
# Windowed mode: consecutive fixed windows of the rendered stream. A final
# partial window is kept when it has at least LONG_CONTEXT_MIN_TAIL_TOKENS
# tokens and dropped otherwise (recorded per record as dropped_tail_tokens).
LONG_CONTEXT_WINDOW_TOKENS = 2048
LONG_CONTEXT_MIN_TAIL_TOKENS = 256

# Disjoint rendered-token bounds per length class ([0.70x, 1.35x] of 16,384 / 32,768).
LONG_CONTEXT_LENGTH_BOUNDS: dict[str, tuple[int, int]] = {
    "16k": (11_468, 22_118),
    "32k": (22_937, 44_236),
}

_FORBIDDEN_KEYS = frozenset({"input_ids", "token_ids", "tokens"})
_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
_HEX40 = re.compile(r"^[0-9a-f]{40}$")

# The released v1 agentic panel (wrldsuksgo2mars/agentic-quant-panel-v1): v2 and v3 carry its
# manifest and split files byte for byte, so their agentic component is attested against these.
V1_PAYLOAD_SHA256 = {
    "manifest.json": "e769a9b519f8bf82a4341f1e528fb25d5285d4f9229d46fdd67d5a57bf9615c4",
    "calibration.jsonl": "4e569625d97865777da92167b8fbf6fabb4ab7adf55baa5d676c81ce8dd95244",
    "screening.jsonl": "04afb4bf9e23d5e1788822c78b9363b8bc6459575b35ee70675ddaf7bf6e2ff0",
    "heldout.jsonl": "8491342fa0b0d4c6dc4a15969ab79a214a5c67cf82f0d81156b6a2164ad9e673",
}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sha256_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def ids_sha256(ids):
    return hashlib.sha256(canonical(list(ids))).hexdigest()


def software_identity():
    versions = {}
    for name in ("transformers", "tiktoken", "tokenizers", "torch", "safetensors", "tokenicer"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(packages=versions, python=sys.version)


@lru_cache(maxsize=1)
def checkpoint_io():
    """Load the pinned lightweight file helper without model/GPU imports."""
    path = REPOSITORY / "third_party/gptqmodel/gptqmodel/utils/checkpoint_io.py"
    spec = importlib.util.spec_from_file_location("_cuteafd_checkpoint_io", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value):
    """Durably replace ``path`` with compact, key-sorted ASCII JSON and a trailing newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".json-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as file:
            file.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_agentic_panel(root, payload_sha256):
    """Validate the agentic files' bytes, ordered row provenance and split separation."""
    root = Path(root)
    for name, expected in payload_sha256.items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"dataset hash differs: {name}")
    provenance = json.loads((root / "manifest.json").read_text())
    checksums = dict(line.split(maxsplit=1)[::-1]
                     for line in (root / "SHA256SUMS").read_text().splitlines())
    rows = {}
    for split in SPLITS:
        name = split + ".jsonl"
        if checksums[name] != V1_PAYLOAD_SHA256[name]:
            raise ValueError(f"dataset checksum declaration differs: {split}")
        expected = provenance["splits"][split]
        rows[split] = [json.loads(line) for line in (root / name).read_text().splitlines()]
        _validate_rows(rows[split], expected)
    calibration = provenance["splits"]["calibration"]["records"]
    heldout = provenance["splits"]["heldout"]["records"]
    screening = provenance["splits"]["screening"]["records"]
    if ({r["group"] for r in calibration} & {r["group"] for r in heldout}
            or {r["prompt_sha256"] for r in calibration} & {r["prompt_sha256"] for r in heldout}
            or not {r["source_identity"] for r in screening} <= {r["source_identity"] for r in calibration}):
        raise ValueError("dataset split separation differs")
    return rows, provenance


def _validate_rows(rows, provenance):
    if len(rows) != provenance["summary"]["records"] or len(rows) != len(provenance["records"]):
        raise ValueError("dataset row count differs")
    seen = set()
    for row, original in zip(rows, provenance["records"], strict=True):
        if (not isinstance(row.get("id"), str) or row["id"] in seen
                or not isinstance(row.get("prompt"), str)
                or row["id"] != original["id"]
                or hashlib.sha256(row["prompt"].encode()).hexdigest() != original["prompt_sha256"]):
            raise ValueError("dataset row identity or prompt hash differs")
        seen.add(row["id"])


def _tokenize_agentic_rows(rows, tokenizer, *, chat_kwargs):
    """Render each prompt with the checkpoint's own chat template; attest IDs and text separately."""
    flat, offsets, records = array("q"), [0], []
    stream = hashlib.sha256()
    vocabulary_size = len(tokenizer)
    for row in rows:
        messages = [dict(role="user", content=row["prompt"])]
        ids = tokenizer.apply_chat_template(messages, **chat_kwargs)
        rendered = tokenizer.apply_chat_template(messages, **{**chat_kwargs, "tokenize": False})
        if (not isinstance(ids, list) or not ids
                or any(type(token) is not int or not 0 <= token < vocabulary_size for token in ids)):
            raise ValueError(f"invalid tokenizer output: {row['id']}")
        if not isinstance(rendered, str):
            raise ValueError("tokenizer did not render a string")
        flat.extend(ids)
        offsets.append(len(flat))
        records.append(dict(id=row["id"], tokens=len(ids),
                            prompt_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest(),
                            rendered_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                            input_ids_sha256=ids_sha256(ids)))
        stream.update(canonical(dict(id=row["id"], input_ids=ids)) + b"\n")
    if not records:
        raise ValueError("empty tokenized split")
    return flat, offsets, dict(records=records, count=len(records), tokens=len(flat),
                              shortest=min(r["tokens"] for r in records),
                              longest=max(r["tokens"] for r in records),
                              token_stream_sha256=stream.hexdigest())


def panel_pin(revision: str | None = None) -> PanelPin:
    """Return the pin for ``revision`` (default: v3); unknown revisions fail closed."""
    if revision is None:
        return V3_PANEL
    for pin in (V3_PANEL, V2_PANEL):
        if revision == pin.revision:
            return pin
    raise ValueError(f"unknown panel revision {revision!r}; pinned: {V3_PANEL.revision} (v3), {V2_PANEL.revision} (v2)")


def default_panel_revision() -> str:
    return V3_PANEL.revision


def default_components() -> tuple[str, ...]:
    return V3_PANEL.components


def default_dataset() -> dict[str, Any]:
    return {"repo_id": V3_PANEL.repo_id, "revision": V3_PANEL.revision, "sha256sums_sha256": V3_PANEL.sha256sums_sha256}


def resolve_panel_policy(
    *,
    panel_revision: str | None = None,
    components: Sequence[str] | None = None,
    full: bool = True,
) -> tuple[str, str, tuple[str, ...]]:
    """Resolve ``(repo_id, revision, canonical_components)`` from the panel pins (default v3)."""
    if panel_revision is not None and (not isinstance(panel_revision, str) or not _HEX40.match(panel_revision)):
        raise ValueError(f"panel_revision must be a 40-char lowercase SHA, got {panel_revision!r}")
    pin = panel_pin(panel_revision)
    rev = pin.revision

    if components is None:
        ordered = pin.components
    else:
        seen = []
        for name in components:
            if not isinstance(name, str) or name not in COMPONENT_ORDER:
                raise ValueError(f"unknown panel component {name!r}; allowed: {COMPONENT_ORDER}")
            if name not in seen:
                seen.append(name)
        if not seen:
            raise ValueError("components must be nonempty")
        ordered = tuple(c for c in COMPONENT_ORDER if c in seen)

    if set(ordered) - set(pin.components):
        raise ValueError(f"long_context is not present in two-component panel {pin.repo_id}@{rev}")

    if full and not set(pin.components) <= set(ordered):
        raise ValueError(
            f"full calibration requires all {'three' if pin == V3_PANEL else 'two'} components "
            f"{pin.components} of {pin.repo_id}@{rev}; got components={ordered}"
        )
    return pin.repo_id, rev, ordered


def component_input_ids_sha256(sequences) -> str:
    """SHA256 of little-endian int64 token IDs concatenated in record order."""
    digest = hashlib.sha256()
    for seq in sequences:
        buf = array("q", seq)
        if sys.byteorder != "little":
            buf.byteswap()
        digest.update(buf.tobytes())
    return digest.hexdigest()


def max_context_from_config(source_snapshot: Path | str) -> int | None:
    """The model's context length from its ``config.json``, or from a Mistral-native checkpoint's ``params.json``."""
    for name in ("config.json", "params.json"):
        cfg_path = Path(source_snapshot) / name
        if not cfg_path.is_file():
            continue
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        for scope in (doc.get("text_config") or {}, doc):
            if isinstance(scope, Mapping):
                for key in ("max_position_embeddings", "model_max_length", "max_seq_len"):
                    val = scope.get(key)
                    if type(val) is int and val > 0:
                        return val
        return None
    return None


def _content_hash(messages, tools) -> str:
    return hashlib.sha256(canonical({"messages": messages, "tools": tools})).hexdigest()


def validate_long_context_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a model-neutral ``long_context`` record before template rendering."""
    if not isinstance(record, Mapping):
        raise ValueError("long_context record must be a mapping")
    if _FORBIDDEN_KEYS.intersection(record):
        raise ValueError(f"long_context record must not store token IDs: {sorted(_FORBIDDEN_KEYS & set(record))}")
    rid, split, length_class = record.get("id"), record.get("split"), record.get("length_class")
    if not isinstance(rid, str) or not rid or split not in LONG_CONTEXT_SPLITS or length_class not in LONG_CONTEXT_LENGTH_BOUNDS:
        raise ValueError(f"invalid long_context id/split/length_class: {rid!r}/{split!r}/{length_class!r}")
    return dict(_validate_conversation(record), length_class=length_class)


def _validate_conversation(record):
    rid, split = record["id"], record["split"]
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages or messages[0].get("role") not in ("system", "user"):
        raise ValueError(f"{rid}: conversation requires nonempty messages starting with system or user")

    tools = record.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or any(
            not isinstance(t, Mapping) or not isinstance((t.get("function") or {}).get("name"), str) or not t["function"]["name"]
            for t in tools
        ):
            raise ValueError(f"{rid}: invalid tools schema list")

    actual_hash = _content_hash(messages, tools)
    if record.get("content_sha256") is not None and record["content_sha256"] != actual_hash:
        raise ValueError(f"{rid}: conversation content_sha256 mismatch")

    has_tool_calls = has_tool_results = has_reasoning = False
    pending: set[str] = set()
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping) or msg.get("role") not in _VALID_ROLES:
            raise ValueError(f"{rid}: invalid message[{idx}]")
        role = msg["role"]
        if role == "assistant":
            if pending:
                raise ValueError(f"{rid}: unanswered tool_calls before turn {idx}: {sorted(pending)}")
            rc = msg.get("reasoning_content")
            if rc is not None:
                if not isinstance(rc, str):
                    raise ValueError(f"{rid}: message[{idx}].reasoning_content must be str")
                has_reasoning = has_reasoning or bool(rc.strip())
            for tc in msg.get("tool_calls") or ():
                fn = tc.get("function") if isinstance(tc, Mapping) else None
                if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str) or not fn["name"] or not isinstance(fn.get("arguments"), (dict, str)):
                    raise ValueError(f"{rid}: invalid tool_call in message[{idx}]")
                has_tool_calls = True
                if isinstance(tc.get("id"), str) and tc["id"]:
                    pending.add(tc["id"])
        elif role == "tool":
            if not isinstance(msg.get("content"), str):
                raise ValueError(f"{rid}: tool message[{idx}] requires string content")
            has_tool_results = True
            pending.discard(str(msg.get("tool_call_id") or ""))
        elif not isinstance(msg.get("content"), str):
            raise ValueError(f"{rid}: {role} message[{idx}] requires string content")
    if pending or (has_tool_calls and not has_tool_results):
        raise ValueError(f"{rid}: unmatched tool_calls and tool results")

    return dict(id=rid, split=split, has_tools=bool(tools),
                has_tool_calls=has_tool_calls, has_tool_results=has_tool_results,
                has_reasoning=has_reasoning, content_sha256=actual_hash)


def _snippet(text: str, limit: int = 48) -> str:
    for line in text.splitlines():
        s = line.strip()
        if len(s) >= 8:
            return s[:limit]
    return text.strip()[:limit]


def _check_template_and_decoded(tokenizer, record: Mapping[str, Any], meta: Mapping[str, Any], decoded: str | None = None) -> dict[str, bool | None]:
    rid = meta["id"]
    if decoded is None:
        template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, Mapping):
            template = template.get("default") or next(iter(template.values()), None)
        if isinstance(template, str):
            if meta["has_tools"] and "tools" not in template:
                raise ValueError("checkpoint chat template does not support tools declarations")
            if meta["has_tool_calls"] and "tool_calls" not in template:
                raise ValueError("checkpoint chat template cannot express assistant tool_calls")
            if meta["has_tool_results"] and ("'tool'" not in template and '"tool"' not in template):
                raise ValueError("checkpoint chat template cannot express role='tool' results")
        return {}

    if meta["has_tools"]:
        for tool in record["tools"]:
            if tool["function"]["name"] not in decoded:
                raise ValueError(f"{rid}: rendered tokens dropped declared tool {tool['function']['name']!r}")
    if meta["has_tool_calls"]:
        for idx, msg in enumerate(record["messages"]):
            for tc in msg.get("tool_calls") or ():
                fn = tc["function"]
                if fn["name"] not in decoded:
                    raise ValueError(f"{rid}: rendered tokens dropped tool_call {fn['name']!r} at turn {idx}")
                args = fn.get("arguments")
                if isinstance(args, Mapping) and args and next(iter(args)) not in decoded:
                    raise ValueError(f"{rid}: rendered tokens dropped tool_call argument at turn {idx}")
    if meta["has_tool_results"]:
        for idx, msg in enumerate(record["messages"]):
            if msg["role"] == "tool":
                s = _snippet(msg["content"])
                if s and s not in decoded:
                    raise ValueError(f"{rid}: rendered tokens dropped tool result at turn {idx}")

    rc_snips = [_snippet(m["reasoning_content"]) for m in record["messages"]
                if m.get("role") == "assistant" and isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip()]
    rc_snips = [s for s in rc_snips if s]
    if not rc_snips:
        return {"history_reasoning_preserved": None, "final_reasoning_preserved": None}
    return {
        "history_reasoning_preserved": all(s in decoded for s in rc_snips[:-1]) if len(rc_snips) >= 2 else None,
        "final_reasoning_preserved": rc_snips[-1] in decoded,
    }


def _call_kwargs_for(fn, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    accepted = set(sig.parameters)
    out = {}
    for k, v in kwargs.items():
        if k in accepted:
            out[k] = v
        elif k != "return_dict":
            raise ValueError(f"tokenizer.apply_chat_template does not accept required argument {k!r}")
    return out


def check_long_context_length(meta, tokens, token_hash, max_context, heldout_length_witness):
    """Check the native rendering against the pinned record and its model limit."""
    rid = meta["id"]
    low, high = LONG_CONTEXT_LENGTH_BOUNDS[meta["length_class"]]
    witnessed = (heldout_length_witness is not None and meta["split"] == "heldout"
                 and (rid, meta["length_class"], meta["content_sha256"], tokens, token_hash)
                 == heldout_length_witness[3:])
    if not low <= tokens <= high and not witnessed:
        raise ValueError(f"{rid}: rendered length {tokens} outside declared {meta['length_class']!r} bounds [{low}, {high}]")
    if max_context is not None and (type(max_context) is not int or max_context <= 0 or tokens > max_context):
        raise ValueError(f"{rid}: rendered length {tokens} exceeds model max_context {max_context}")


def render_long_context_record(
    record: Mapping[str, Any],
    tokenizer: Any,
    *,
    chat_kwargs: Mapping[str, Any] | None = None,
    max_context: int | None = None,
    heldout_length_witness: HeldoutLengthWitness | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Render one multi-turn ``long_context`` record in one pass; fail closed."""
    meta = validate_long_context_record(record)
    raw, entry = _render_conversation(record, tokenizer, meta, chat_kwargs)
    check_long_context_length(meta, len(raw), entry["input_ids_sha256"], max_context, heldout_length_witness)
    return raw, dict(entry, component="long_context", length_class=meta["length_class"])


def _render_conversation(record, tokenizer, meta, chat_kwargs):
    rid = meta["id"]
    _check_template_and_decoded(tokenizer, record, meta)

    call_kwargs = dict(chat_kwargs or {})
    call_kwargs.update(tokenize=True, add_generation_prompt=False, padding=False, truncation=False, return_dict=False)
    if meta["has_tools"]:
        call_kwargs["tools"] = record["tools"]

    try:
        raw = tokenizer.apply_chat_template(record["messages"], **_call_kwargs_for(tokenizer.apply_chat_template, call_kwargs))
    except Exception as exc:
        raise ValueError(f"{rid}: checkpoint chat template failed on multi-turn record: {exc}") from exc

    if isinstance(raw, Mapping):
        raw = raw.get("input_ids")
    elif hasattr(raw, "input_ids"):
        raw = raw.input_ids
    if isinstance(raw, list) and raw and isinstance(raw[0], list) and len(raw) == 1:
        raw = raw[0]
    vocab = len(tokenizer)
    if not isinstance(raw, list) or not raw or any(type(t) is not int or not 0 <= t < vocab for t in raw):
        raise ValueError(f"{rid}: invalid token IDs from checkpoint template")

    if hasattr(tokenizer, "decode"):
        decoded = tokenizer.decode(raw, skip_special_tokens=False)
        if not isinstance(decoded, str):
            raise ValueError(f"{rid}: tokenizer.decode did not return a string")
        reasoning_stats = _check_template_and_decoded(tokenizer, record, meta, decoded)
    elif meta["has_tools"] or meta["has_tool_calls"] or meta["has_tool_results"]:
        raise ValueError(f"{rid}: tokenizer lacks decode(); cannot verify tool rendering")
    else:
        reasoning_stats = {"history_reasoning_preserved": None, "final_reasoning_preserved": None}

    token_hash = ids_sha256(raw)

    entry = dict(
        id=rid, split=meta["split"],
        tokens=len(raw), content_sha256=meta["content_sha256"], input_ids_sha256=token_hash,
        has_tools=meta["has_tools"], has_tool_calls=meta["has_tool_calls"],
        has_reasoning=meta["has_reasoning"], **reasoning_stats,
    )
    return raw, entry


def _check_long_context_mode(mode: str) -> str:
    if mode not in LONG_CONTEXT_MODES:
        raise ValueError(f"unknown long_context mode {mode!r}; allowed: {LONG_CONTEXT_MODES}")
    return mode


def window_long_context_ids(ids: Sequence[int]) -> tuple[list[list[int]], int]:
    """Cut a rendered stream into consecutive windows; return ``(windows, dropped_tail_tokens)``."""
    size = LONG_CONTEXT_WINDOW_TOKENS
    windows = [list(ids[i:i + size]) for i in range(0, len(ids), size)]
    dropped = 0
    if windows and len(windows[-1]) < LONG_CONTEXT_MIN_TAIL_TOKENS:
        dropped = len(windows.pop())
    return windows, dropped


def tokenize_long_context_rows(
    rows: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    chat_kwargs: Mapping[str, Any] | None = None,
    max_context: int | None = None,
    mode: LongContextMode = "windowed",
    heldout_length_witness: HeldoutLengthWitness | None = None,
) -> tuple[array, list[int], dict[str, Any]]:
    """Render each record once; emit full records or their 2,048-token windows."""
    _check_long_context_mode(mode)
    flat, offsets, records, seqs, sources, seen = array("q"), [0], [], [], [], set()
    stream, by_class = hashlib.sha256(), {}
    for row in rows:
        ids, entry = render_long_context_record(row, tokenizer, chat_kwargs=chat_kwargs, max_context=max_context,
                                               heldout_length_witness=heldout_length_witness)
        if entry["id"] in seen:
            raise ValueError(f"duplicate long_context record id: {entry['id']}")
        seen.add(entry["id"])
        if mode == "full":
            pieces = [(entry, ids)]
        else:
            windows, dropped = window_long_context_ids(ids)
            sources.append(dict(id=entry["id"], tokens=entry["tokens"], input_ids_sha256=entry["input_ids_sha256"],
                                content_sha256=entry["content_sha256"], windows=len(windows),
                                dropped_tail_tokens=dropped))
            pieces = [(dict(id=f"{entry['id']}/w{i:02d}", component="long_context", split=entry["split"],
                            length_class=entry["length_class"], record_id=entry["id"], window=i,
                            start=i * LONG_CONTEXT_WINDOW_TOKENS, tokens=len(w),
                            input_ids_sha256=ids_sha256(w)), w)
                      for i, w in enumerate(windows)]
        b = by_class.setdefault(entry["length_class"], {"count": 0, "tokens": 0})
        for piece, piece_ids in pieces:
            flat.extend(piece_ids)
            offsets.append(len(flat))
            seqs.append(piece_ids)
            stream.update(canonical({"id": piece["id"], "input_ids": piece_ids}) + b"\n")
            records.append(piece)
            b["count"] += 1
            b["tokens"] += piece["tokens"]
    if not records:
        raise ValueError("empty tokenized long_context split")
    report = dict(
        records=records, count=len(records), tokens=len(flat),
        shortest=min(r["tokens"] for r in records), longest=max(r["tokens"] for r in records),
        input_ids_sha256=component_input_ids_sha256(seqs),
        token_stream_sha256=stream.hexdigest(), length_classes=by_class, mode=mode,
    )
    if mode == "windowed":
        report.update(window_tokens=LONG_CONTEXT_WINDOW_TOKENS, min_tail_tokens=LONG_CONTEXT_MIN_TAIL_TOKENS,
                      sources=sources)
    return flat, offsets, report


def _read_sha256sums(root: Path) -> dict[str, str]:
    path = root / "SHA256SUMS"
    if not path.is_file():
        raise ValueError(f"missing panel SHA256SUMS: {path}")
    return {name: digest for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
            for digest, name in (line.split(maxsplit=1),)}


def read_long_context_component(root: Path, *, hashes: Mapping[str, str], agentic_provenance=None):
    for rel in ("long_context/manifest.json", *(f"long_context/{s}.jsonl" for s in LONG_CONTEXT_SUBSETS)):
        target = root / rel
        if rel not in hashes or not target.is_file() or sha256_file(target) != hashes[rel]:
            raise ValueError(f"long_context file missing or hash differs: {rel}")

    lc_manifest = json.loads((root / "long_context/manifest.json").read_text(encoding="utf-8"))
    if lc_manifest.get("schema") != LONG_CONTEXT_SCHEMA or lc_manifest.get("component") != "long_context":
        raise ValueError("long_context manifest schema or component differs")

    by_split: dict[str, list[dict[str, Any]]] = {"calibration": [], "heldout": []}
    all_rows, seen = [], set()
    for subset in LONG_CONTEXT_SUBSETS:
        rel = f"long_context/{subset}.jsonl"
        decl = lc_manifest.get("subsets", {}).get(subset)
        if not isinstance(decl, Mapping) or decl.get("file") != rel or decl.get("sha256") != hashes[rel]:
            raise ValueError(f"long_context subset manifest mismatch for {subset}")
        lines = (root / rel).read_text(encoding="utf-8").splitlines()
        if len(lines) != decl.get("records"):
            raise ValueError(f"long_context subset {subset} record count differs")
        for line in lines:
            row = json.loads(line)
            meta = validate_long_context_record(row)
            if meta["length_class"] != subset or meta["id"] in seen:
                raise ValueError(f"{meta['id']}: bad subset class or duplicate id")
            seen.add(meta["id"])
            by_split[meta["split"]].append(row)
            all_rows.append(row)

    manifest_rows = {r["id"]: r for r in lc_manifest.get("records", [])}
    if set(manifest_rows) != seen or any(
        manifest_rows[r["id"]].get(f) != r.get(f)
        for r in all_rows for f in ("split", "length_class", "group", "content_sha256", "source_identity")
    ):
        raise ValueError("long_context manifest record inventory differs from payloads")

    cal, hold = by_split["calibration"], by_split["heldout"]
    if not cal or not hold:
        raise ValueError("long_context requires nonempty calibration and heldout splits")
    for key in ("group", "content_sha256", "source_identity"):
        if {r[key] for r in cal} & {r[key] for r in hold}:
            raise ValueError("long_context calibration and heldout splits overlap")
    if agentic_provenance is not None:
        ag_cal = {r["group"] for r in agentic_provenance["splits"]["calibration"]["records"]}
        ag_hold = {r["group"] for r in agentic_provenance["splits"]["heldout"]["records"]}
        if ({r["group"] for r in cal} & ag_hold) or ({r["group"] for r in hold} & ag_cal):
            raise ValueError("long_context splits overlap agentic splits")
    return by_split, lc_manifest


def read_panel(
    root: Path | str,
    *,
    panel_revision: str | None = None,
    panel_sha256sums: str | None = None,
    components: Sequence[str] | None = None,
    full: bool = True,
) -> dict[str, Any]:
    """Attest and load a pinned panel snapshot (v3 by default, v2 for frozen past runs)."""
    root = Path(root)
    repo_id, rev, resolved = resolve_panel_policy(panel_revision=panel_revision, components=components, full=full)
    if root.name != rev:
        raise ValueError(f"require the pinned {repo_id} snapshot {rev}, got {root.name!r}")

    sums_sha = sha256_file(root / "SHA256SUMS")
    expected_sums = panel_pin(rev).sha256sums_sha256 if panel_sha256sums is None else panel_sha256sums
    if sums_sha != expected_sums:
        raise ValueError(f"panel SHA256SUMS digest mismatch for {repo_id}@{rev}")

    hashes = _read_sha256sums(root)
    base_names = (
        "panel.json", "manifest.json", *(s + ".jsonl" for s in SPLITS),
        *("data/" + s + ".parquet" for s in (*SPLITS, "exl3_standard")),
        "exl3_standard/manifest.json", "exl3_standard/segments.jsonl",
        "exl3_standard/upstream/tokenizer.py", EXL3_STANDARD_PACKER,
    )
    if any(name not in hashes for name in base_names):
        raise ValueError("panel SHA256SUMS missing expected base files")
    if any(hashes[name] != V1_PAYLOAD_SHA256[name] for name in ("manifest.json", *(s + ".jsonl" for s in SPLITS))):
        raise ValueError("panel agentic provenance differs from the released v1 panel")

    agentic_rows, agentic_prov = _read_agentic_panel(root, {n: hashes[n] for n in base_names})
    lc_rows = lc_manifest = None
    if "long_context" in resolved:
        lc_rows, lc_manifest = read_long_context_component(root, hashes=hashes, agentic_provenance=agentic_prov)

    return dict(
        dataset={"repo_id": repo_id, "revision": rev, "sha256sums_sha256": sums_sha},
        components=resolved, agentic_rows=agentic_rows, agentic_provenance=agentic_prov,
        long_context_rows=lc_rows, long_context_manifest=lc_manifest,
    )


def _standard_tokenizer(source: Path, stage: Path, identity: Mapping[str, str], directory: str | None):
    """The directory and tokenizer.json hash that pack the raw-text rows: the snapshot itself, or
    its ``config.json`` beside the named directory's files, copied and checked against ``identity``."""
    if directory is None:
        return source, identity["tokenizer.json"]
    key = f"{directory}/tokenizer.json"
    if key not in identity or "config.json" not in identity:
        raise ValueError(f"the raw-text tokenizer {key} and config.json must be pinned corpus assets")
    target = stage / "standard-tokenizer"
    target.mkdir()
    for path in sorted((source / directory).iterdir()):
        if path.is_file():
            shutil.copyfile(path, target / path.name)
    shutil.copyfile(source / "config.json", target / "config.json")
    if (sha256_file(target / "tokenizer.json") != identity[key]
            or sha256_file(target / "config.json") != identity["config.json"]):
        raise ValueError("the raw-text tokenizer changed while preparing the corpus")
    return target, identity[key]


def _pack_with_encoder(corpus_root: Path, encoder: Any, packed: Path) -> None:
    """The panel's own exl3_standard packer (its ``pack``: sources, rows, BOS/EOS alternation, random rows) over
    ``encoder``, a tokenizer with the ExLlamaV3 call shape, for a checkpoint without a fast ``tokenizer.json``;
    written as the packer's ``main`` writes it."""
    import torch
    from safetensors.torch import save_file

    spec = importlib.util.spec_from_file_location("panel_exl3_standard_packer", corpus_root / EXL3_STANDARD_PACKER)
    packer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packer)
    if packer.CONTRACT != EXL3_STANDARD_CONTRACT:
        raise ValueError("the panel's exl3_standard packer implements another contract")
    manifest = json.loads((corpus_root / "exl3_standard/manifest.json").read_text())
    defaults = manifest["defaults"]
    rows, meta, _ = packer.pack(corpus_root, encoder, defaults["cal_rows"], defaults["cal_cols"])
    ids = torch.tensor(rows, dtype=torch.long)
    save_file({"input_ids": ids}, str(packed))
    for entry, row in zip(meta, rows, strict=True):
        entry["token_ids_sha256"] = hashlib.sha256(json.dumps(row, separators=(",", ":")).encode()).hexdigest()
    receipt = dict(contract=packer.CONTRACT, cal_rows=len(rows), cal_cols=ids.shape[1],
                   tokenizer_sha256=encoder.tokenizer_sha256, tokenizer_file=encoder.file, bos=encoder.bos_token_id,
                   eos=encoder.eos_token_id, actual_vocab_size=encoder.actual_vocab_size,
                   segments_sha256=manifest["segments"]["sha256"],
                   input_ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(), rows=meta)
    packed.with_suffix(".json").write_text(json.dumps(receipt, indent=1) + "\n")


def pack_exl3_standard(corpus_root: Path, source_snapshot: Path, stage: Path, tokenizer_sha256: str, encoder=None):
    """The raw-text rows: the panel's packer with the ExLlamaV3 tokenizer of ``source_snapshot``'s
    ``tokenizer.json``, or with ``encoder`` (``_pack_with_encoder``)."""
    import torch
    from safetensors.torch import load_file

    packed = stage / "exl3_standard.safetensors"
    if encoder is None:
        subprocess.run([sys.executable, str(corpus_root / EXL3_STANDARD_PACKER), str(corpus_root),
                        str(source_snapshot), str(packed)], check=True)
    else:
        _pack_with_encoder(corpus_root, encoder, packed)
    receipt = json.loads(packed.with_suffix(".json").read_text(encoding="utf-8"))
    values = load_file(str(packed))["input_ids"]
    digest = hashlib.sha256(values.numpy().tobytes()).hexdigest()
    if (values.shape != (250, 2048) or values.dtype != torch.int64
            or receipt.get("contract") != EXL3_STANDARD_CONTRACT
            or receipt.get("tokenizer_sha256") != tokenizer_sha256
            or receipt.get("input_ids_sha256") != digest):
        raise ValueError("ExLlamaV3 calibration pack contract or checksum differs")

    rows_out, stream = [], hashlib.sha256()
    for idx, (row, prov) in enumerate(zip(values, receipt["rows"], strict=True)):
        tokens = row.tolist()
        row_id = f"exl3_standard/{idx:03d}"
        if ids_sha256(tokens) != prov["token_ids_sha256"]:
            raise ValueError(f"standard panel row digest differs: {row_id}")
        stream.update(canonical({"id": row_id, "input_ids": tokens}) + b"\n")
        rows_out.append(dict(id=row_id, component="exl3_standard", input_ids=tokens, tokens=len(tokens),
                             input_ids_sha256=prov["token_ids_sha256"], source=prov["source"], kind=prov["kind"]))
    packed.unlink()
    return rows_out, dict(contract=receipt["contract"], count=values.shape[0], tokens=values.numel(),
                          input_ids_sha256=digest, token_stream_sha256=stream.hexdigest(), receipt="exl3_standard.json")


def _append_to_split(ids: array, offsets: list[int], report: dict[str, Any], extra_meta, extra_seqs) -> None:
    stream = hashlib.sha256()
    for i, row in enumerate(report["records"]):
        stream.update(canonical({"id": row["id"], "input_ids": ids[offsets[i]:offsets[i + 1]].tolist()}) + b"\n")
    for meta, seq in zip(extra_meta, extra_seqs, strict=True):
        toks = list(seq)
        ids.extend(toks)
        offsets.append(len(ids))
        entry = {k: v for k, v in meta.items() if k != "input_ids"}
        report["records"].append(entry)
        stream.update(canonical({"id": entry["id"], "input_ids": toks}) + b"\n")
    lengths = [r["tokens"] for r in report["records"]]
    report.update(tokens=len(ids), count=len(offsets) - 1, shortest=min(lengths),
                  longest=max(lengths), token_stream_sha256=stream.hexdigest())


def prepare_panel_corpus(
    source: Path | str,
    corpus: Path | str,
    output: Path | str,
    *,
    source_repo: str,
    source_revision: str,
    chat_kwargs: Mapping[str, Any],
    schema: str = PREPARED_SCHEMA,
    contract: Mapping[str, Any] | None = None,
    assets: Sequence[str] = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"),
    components: Sequence[str] | None = None,
    full: bool = True,
    panel_revision: str | None = None,
    panel_sha256sums: str | None = None,
    tokenizer: Any = None,
    long_context_mode: LongContextMode = "windowed",
    heldout_length_witness: HeldoutLengthWitness | None = None,
    standard_tokenizer: str | None = None,
    standard_encoder: Any = None,
) -> dict[str, Any]:
    """Prepare and attest a 2- or 3-component calibration corpus on disk.

    ``standard_tokenizer`` names a snapshot directory whose ``tokenizer.json`` packs the raw-text
    exl3_standard rows, for a checkpoint whose own tokenizer is not a fast ``tokenizer.json`` (its
    hash must be one of ``assets``); by default the snapshot's top-level ``tokenizer.json``. A checkpoint without
    any ``tokenizer.json`` passes ``standard_encoder`` instead (``pack_exl3_standard``), whose ``file`` is one of
    ``assets``.

    ``long_context_mode="full"`` stores whole rendered records; ``"windowed"`` stores
    2,048-token windows, as quants before whole-document calibration did.
    """
    import torch
    from transformers import PreTrainedTokenizerFast

    _check_long_context_mode(long_context_mode)
    source, corpus, output = Path(source).absolute(), Path(corpus).absolute(), Path(output).absolute()
    if source.name != source_revision or output.exists():
        raise ValueError("require the pinned source and a fresh corpus directory")
    identity = {name: sha256_file(source / name) for name in assets}
    if tokenizer is None:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True)
        if (not tokenizer.is_fast or ("chat_template.jinja" in identity and (
                not isinstance(tokenizer.chat_template, str)
                or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != identity["chat_template.jinja"]))):
            raise ValueError("native tokenizer did not load the pinned chat template")

    max_context = max_context_from_config(source)
    panel = read_panel(corpus, panel_revision=panel_revision, panel_sha256sums=panel_sha256sums,
                       components=components, full=full)
    active = panel["components"]
    if heldout_length_witness is not None and (
            heldout_length_witness[:3] != (source_repo, source_revision, panel["dataset"]["revision"])
            or "long_context" not in active or long_context_mode != "windowed"):
        raise ValueError("held-out length witness disagrees with the source, panel, or windowed mode")
    contract_dict = dict(contract) if contract is not None else dict(
        renderer="native-chat-template", raw_calibration=EXL3_STANDARD_CONTRACT,
        batch_size=1, packing=False, order="dataset", **dict(chat_kwargs),
        **({"long_context": LONG_CONTEXT_SCHEMA, "long_context_mode": long_context_mode,
            **({"long_context_window_tokens": LONG_CONTEXT_WINDOW_TOKENS} if long_context_mode == "windowed" else {})}
           if "long_context" in active else {}),
    )
    if heldout_length_witness is not None:
        contract_dict["heldout_length_witness"] = heldout_length_witness._asdict()
    manifest: dict[str, Any] = dict(
        schema=schema, status="passed", contract=contract_dict, dataset=panel["dataset"],
        component_order=list(active), calibration_mode="full" if full else "subset", components={},
        historical_selection=panel["agentic_provenance"]["selection"],
        source=dict(repo_id=source_repo, revision=source_revision, files=identity),
        software=software_identity(), tokenizer=dict(vocab_size=len(tokenizer), max_context=max_context), splits={},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    try:
        for split in SPLITS:
            ids, offsets, report = array("q"), [0], dict(records=[], count=0, tokens=0, shortest=0, longest=0, token_stream_sha256="")
            if "agentic" in active:
                ids, offsets, report = _tokenize_agentic_rows(panel["agentic_rows"][split], tokenizer, chat_kwargs=dict(chat_kwargs))
                for r in report["records"]:
                    r["component"] = "agentic"
                if split == "calibration":
                    ag_seqs = [ids[offsets[i]:offsets[i + 1]].tolist() for i in range(len(report["records"]))]
                    manifest["components"]["agentic"] = dict(
                        count=report["count"], tokens=report["tokens"],
                        input_ids_sha256=component_input_ids_sha256(ag_seqs),
                        token_stream_sha256=report["token_stream_sha256"],
                    )
            if split == "calibration" and "exl3_standard" in active:
                if standard_encoder is None:
                    std_source, std_hash = _standard_tokenizer(source, stage, identity, standard_tokenizer)
                    std_rows, std_meta = pack_exl3_standard(corpus, std_source, stage, std_hash)
                    if std_source != source:
                        shutil.rmtree(std_source)
                else:
                    if (standard_tokenizer is not None
                            or identity.get(standard_encoder.file) != standard_encoder.tokenizer_sha256):
                        raise ValueError("the raw-text encoder must read one pinned corpus asset, alone")
                    std_rows, std_meta = pack_exl3_standard(corpus, source, stage, standard_encoder.tokenizer_sha256,
                                                            encoder=standard_encoder)
                _append_to_split(ids, offsets, report, std_rows, [r["input_ids"] for r in std_rows])
                manifest["components"]["exl3_standard"] = std_meta
            if "long_context" in active and split in LONG_CONTEXT_SPLITS:
                lc_ids, lc_off, lc_rep = tokenize_long_context_rows(
                    panel["long_context_rows"][split], tokenizer, chat_kwargs=chat_kwargs, max_context=max_context,
                    mode=long_context_mode, heldout_length_witness=heldout_length_witness)
                lc_seqs = [lc_ids[lc_off[i]:lc_off[i + 1]].tolist() for i in range(len(lc_rep["records"]))]
                _append_to_split(ids, offsets, report, lc_rep["records"], lc_seqs)
                summary = {k: lc_rep[k] for k in (
                    "count", "tokens", "input_ids_sha256", "token_stream_sha256", "length_classes",
                    "mode", "window_tokens", "min_tail_tokens", "sources") if k in lc_rep}
                if split == "calibration":
                    manifest["components"]["long_context"] = dict(schema=LONG_CONTEXT_SCHEMA, **summary)
                else:
                    manifest["components"]["long_context"]["heldout"] = summary
            if not report["records"]:
                continue
            path = stage / (split + ".safetensors")
            receipt = checkpoint_io().write_safetensors(
                path, dict(input_ids=torch.frombuffer(ids, dtype=torch.int64).clone(),
                           offsets=torch.tensor(offsets, dtype=torch.int64)),
                metadata=dict(schema=schema, split=split), hash_algorithm="sha256")
            manifest["splits"][split] = dict(report, file=path.name, sha256=receipt["sha256"])

        if identity != {name: sha256_file(source / name) for name in assets}:
            raise ValueError("source tokenizer changed during preparation")
        atomic_json(stage / "manifest.json", manifest)
        for split in manifest["splits"]:
            load_token_records(stage, split, schema=schema, contract=contract_dict, dataset=panel["dataset"], full=full,
                               long_context_mode=long_context_mode)
        stage.rename(output)
        fsync_directory(output.parent)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return manifest


def _record_component(row: Mapping[str, Any], index: int, manifest: Mapping[str, Any], split: str) -> str:
    if isinstance(row.get("component"), str):
        return row["component"]
    if str(row.get("id", "")).startswith("exl3_standard/"):
        return "exl3_standard"
    if split == "calibration":
        cursor = 0
        for name in COMPONENT_ORDER:
            if name in manifest.get("components", {}):
                count = int(manifest["components"][name]["count"])
                if cursor <= index < cursor + count:
                    return name
                cursor += count
    return "agentic"


def _verify_long_context(records: list[dict[str, Any]], info: Mapping[str, Any], split: str, mode: str) -> None:
    if info.get("mode") != mode:
        raise ValueError(f"prepared long_context mode {info.get('mode')!r} differs from requested {mode!r}")
    lc = [r for r in records if r["component"] == "long_context"]
    if any(r.get("split", split) != split for r in lc):
        raise ValueError(f"long_context record from another split found in {split!r}")
    if mode != "windowed":
        return
    if info.get("window_tokens") != LONG_CONTEXT_WINDOW_TOKENS or info.get("min_tail_tokens") != LONG_CONTEXT_MIN_TAIL_TOKENS:
        raise ValueError("prepared long_context window contract differs")
    for i, r in enumerate(lc):
        n = len(r["input_ids"])
        last = i + 1 == len(lc) or lc[i + 1].get("record_id") != r.get("record_id")
        if r.get("record_id") is None or not (n == LONG_CONTEXT_WINDOW_TOKENS or (
                last and LONG_CONTEXT_MIN_TAIL_TOKENS <= n < LONG_CONTEXT_WINDOW_TOKENS)):
            raise ValueError(f"{r['id']}: long_context window has {n} tokens outside the window contract")


def _verify_components(records: list[dict[str, Any]], manifest: Mapping[str, Any], split: str, *, require_components, full,
                       long_context_mode: str = "windowed") -> None:
    comps = manifest.get("components")
    if not isinstance(comps, Mapping) or not comps:
        if require_components is not None:
            raise ValueError("prepared manifest is missing components provenance")
        return
    if set(comps) - set(COMPONENT_ORDER):
        raise ValueError(f"unknown components in prepared manifest: {sorted(set(comps) - set(COMPONENT_ORDER))}")
    present = [c for c in COMPONENT_ORDER if c in comps]
    if manifest.get("component_order") is not None and list(manifest["component_order"]) != present:
        raise ValueError(f"component_order {manifest['component_order']} disagrees with {present}")

    enforce_full = (manifest.get("calibration_mode") == "full") if full is None else full
    frozen_v2 = manifest.get("dataset", {}).get("revision") == V2_PANEL.revision
    if split == "calibration" and enforce_full and not frozen_v2 and tuple(present) != COMPONENT_ORDER:
        raise ValueError(
            f"full calibration requires all three components {COMPONENT_ORDER} of "
            f"{V3_PANEL.repo_id}@{V3_PANEL.revision}; prepared corpus has {tuple(present)}"
        )
    if require_components is not None:
        if set(require_components) - set(COMPONENT_ORDER):
            raise ValueError(f"unknown required component in {require_components!r}")
        missing = [c for c in COMPONENT_ORDER if c in require_components and c not in comps]
        if missing:
            raise ValueError(f"prepared corpus missing required components: {missing}")

    if "long_context" in comps and split in LONG_CONTEXT_SPLITS:
        _verify_long_context(records, comps["long_context"], split, _check_long_context_mode(long_context_mode))

    if split == "calibration":
        cursor = 0
        for name in present:
            info = comps[name]
            chunk = records[cursor:cursor + int(info["count"])]
            if len(chunk) != int(info["count"]) or any(r["component"] != name for r in chunk):
                raise ValueError(f"calibration stream component order or count mismatch in {name!r}")
            if sum(len(r["input_ids"]) for r in chunk) != int(info["tokens"]):
                raise ValueError(f"component {name!r} token count differs from manifest")
            if info.get("input_ids_sha256") is not None and component_input_ids_sha256(r["input_ids"] for r in chunk) != info["input_ids_sha256"]:
                raise ValueError(f"component {name!r} input_ids_sha256 differs from manifest")
            cursor += int(info["count"])
        if cursor != len(records):
            raise ValueError("calibration stream contains trailing records outside declared components")
    elif split == "heldout":
        seen_lc, lc_chunk = False, []
        for r in records:
            if r["component"] == "exl3_standard":
                raise ValueError("exl3_standard must never appear in heldout split")
            if r["component"] == "long_context":
                seen_lc = True
                lc_chunk.append(r)
            elif seen_lc:
                raise ValueError("heldout stream out of order: agentic record after long_context")
        lc_hold = comps.get("long_context", {}).get("heldout") if "long_context" in comps else None
        if lc_hold is not None:
            if (len(lc_chunk) != int(lc_hold["count"])
                    or sum(len(r["input_ids"]) for r in lc_chunk) != int(lc_hold["tokens"])
                    or component_input_ids_sha256(r["input_ids"] for r in lc_chunk) != lc_hold["input_ids_sha256"]):
                raise ValueError("long_context heldout provenance differs from manifest")


def _v4_prefixes(root, manifest, raw_manifest, require_components):
    """Bind the tier to its inventory and check tranche-local component order."""
    raw = (root.parent / "inventory.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != V4_INVENTORY_SHA256:
        raise ValueError("v4 inventory hash differs")
    tiers = json.loads(raw)["tiers"]
    through = manifest.get("through")
    if (through != root.name or through not in tiers
            or hashlib.sha256(raw_manifest).hexdigest() != tiers[through]["manifest_sha256"]):
        raise ValueError("v4 tier manifest differs")
    if require_components is not None and set(require_components) - set(manifest["components"]):
        raise ValueError("v4 tier missing required components")

    rows = manifest["splits"]["calibration"]["records"]
    prefixes = {}
    cursor = offset = 0
    for tranche in "ABC":
        tier = tiers[tranche]
        for component in V4_COMPONENT_ORDER:
            info = tier["increment"].get(component)
            if info is None:
                continue
            start = offset
            for row in rows[cursor:cursor + info["count"]]:
                if (row["tranche"] != tranche or row["component"] != component
                        or row["offset"] != offset or row.get("split", "calibration") != "calibration"):
                    raise ValueError("v4 tranche order or offset differs")
                offset += row["tokens"]
                cursor += 1
            if offset - start != info["tokens"]:
                raise ValueError("v4 component size differs")
        if cursor != tier["count"] or offset != tier["tokens"]:
            raise ValueError("v4 tranche boundary differs")
        prefixes[cursor] = tier["token_stream_sha256"]
        if tranche == through:
            break
    if cursor != len(rows):
        raise ValueError("unexpected records after v4 tier")
    return prefixes


def load_token_records(
    root: Path | str,
    split: str = "calibration",
    *,
    schema: str | None = PREPARED_SCHEMA,
    contract: Mapping[str, Any] | None = None,
    dataset: Mapping[str, Any] | None = None,
    require_components: Sequence[str] | None = None,
    full: bool | None = None,
    long_context_mode: LongContextMode = "windowed",
) -> list[dict[str, Any]]:
    """Verify a prepared split and return ordered records with component tags.

    ``long_context_mode`` must match the prepared corpus: ``"windowed"`` (default,
    weight quants) or ``"full"`` (QMLA long-context evaluation).

    For a pinned v4 tier pass its A, B or C directory, schema=V4_PREPARED_SCHEMA
    and long_context_mode="full". Partial loads (full=False) are unsupported.
    Records retain their tranche and source metadata.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    root = Path(root)
    raw_manifest = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    if (manifest.get("status") != "passed"
            or (schema is not None and manifest.get("schema") != schema)
            or (contract is not None and manifest.get("contract") != dict(contract))
            or (dataset is not None and manifest.get("dataset") != dict(dataset))):
        raise ValueError("prepared corpus contract differs")

    prefixes = {}
    if manifest.get("schema") == V4_PREPARED_SCHEMA:
        if schema != V4_PREPARED_SCHEMA or split != "calibration" or long_context_mode != "full":
            raise ValueError("v4 requires explicit schema and whole calibration records")
        if full is False:
            raise ValueError("v4 does not support full=False")
        prefixes = _v4_prefixes(root, manifest, raw_manifest, require_components)

    if manifest.get("schema") == V5_PREPARED_SCHEMA:
        raise ValueError("v5 calibration requires load_v5_token_records")
    if manifest.get("schema") == _LOCAL_SCHEMA:
        raise ValueError("local calibration requires load_local_token_records")
    result = _load_split_records(root, manifest, split, prefixes=prefixes)
    if not prefixes:
        _verify_components(result, manifest, split, require_components=require_components, full=full,
                           long_context_mode=long_context_mode)
    return result


def _verified_rows(root, split, report, vocab):
    import torch
    from safetensors.torch import load_file

    path = root / report["file"]
    if report.get("file") != split + ".safetensors" or sha256_file(path) != report["sha256"]:
        raise ValueError("prepared split file or hash differs")
    tensors = load_file(str(path), device="cpu")
    if set(tensors) != {"input_ids", "offsets"} or any(t.dtype != torch.int64 or t.ndim != 1 for t in tensors.values()):
        raise ValueError("invalid token tensor layout")

    flat, offsets, records = tensors["input_ids"], tensors["offsets"].tolist(), report["records"]
    if (not records or len(offsets) != len(records) + 1 or offsets[0] != 0 or offsets[-1] != flat.numel()
            or any(a >= b for a, b in zip(offsets, offsets[1:])) or len({r["id"] for r in records}) != len(records)):
        raise ValueError("invalid token offsets or record identities")

    if report["tokens"] != flat.numel():
        raise ValueError("prepared split token summary differs")
    for row, start, stop in zip(records, offsets[:-1], offsets[1:], strict=True):
        ids = flat[start:stop].tolist()
        if len(ids) != row["tokens"] or ids_sha256(ids) != row["input_ids_sha256"] or any(not 0 <= t < vocab for t in ids):
            raise ValueError("prepared record token identity differs")
        yield row, start, ids


def load_v5_token_records(
    root: Path | str, *, checkpoint: str, revision: str, manifest_sha256: str,
) -> list[dict[str, Any]]:
    """Load a complete v5 prepared directory in file order, one whole document per row.

    Pin manifest.json independently of the prepared files and supply the source
    checkpoint repo ID and commit from the calibration recipe.
    """
    root = Path(root)
    manifest = _pinned_json(root / "manifest.json", manifest_sha256)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("tokenizer"), dict):
        raise ValueError("v5 calibration contract differs")
    vocab = manifest["tokenizer"].get("vocab_size")
    records = manifest.get("records")
    if (manifest.get("schema") != V5_PREPARED_SCHEMA or manifest.get("status") != "passed"
            or not isinstance(checkpoint, str) or not checkpoint or manifest.get("checkpoint") != checkpoint
            or not isinstance(revision, str) or not _HEX40.fullmatch(revision) or manifest.get("revision") != revision
            or type(vocab) is not int or vocab <= 0 or manifest.get("private", False) is not False
            or type(manifest.get("tokens")) is not int or not isinstance(manifest.get("sha256"), str)
            or not isinstance(records, list) or not records):
        raise ValueError("v5 calibration contract differs")

    # Check identities before the shared verifier indexes and hashes them.
    for row in records:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]
                or not isinstance(row.get("component"), str) or not isinstance(row.get("input_ids_sha256"), str)
                or type(row.get("offset")) is not int or type(row.get("tokens")) is not int
                or row.get("local", False) is not False or row.get("split", "calibration") != "calibration"):
            raise ValueError("v5 calibration record differs")
    if {r["component"] for r in records} != V5_COMPONENTS:
        raise ValueError("v5 calibration components differ")

    report = dict(manifest, file="calibration.safetensors")
    result = []
    for row, start, ids in _verified_rows(root, "calibration", report, vocab):
        if row["offset"] != start:
            raise ValueError("v5 calibration offset differs")
        result.append(dict(row, input_ids=ids))
    return result


def _load_split_records(root, manifest, split, *, prefixes):
    report = manifest["splits"][split]
    records = report["records"]
    stream, result = hashlib.sha256(), []
    for idx, (row, _, ids) in enumerate(_verified_rows(root, split, report, manifest["tokenizer"]["vocab_size"])):
        stream.update(canonical({"id": row["id"], "input_ids": ids}) + b"\n")
        if prefixes:
            if idx + 1 in prefixes and stream.hexdigest() != prefixes[idx + 1]:
                raise ValueError("v4 cumulative token prefix differs")
            result.append(dict(row, input_ids=ids))
            continue
        entry = dict(id=row["id"], component=_record_component(row, idx, manifest, split), input_ids=ids)
        for key in ("length_class", "split", "record_id", "window"):
            if key in row:
                entry[key] = row[key]
        result.append(entry)

    if (report["count"] != len(records)
            or report["shortest"] != min(r["tokens"] for r in records)
            or report["longest"] != max(r["tokens"] for r in records)
            or report["token_stream_sha256"] != stream.hexdigest()):
        raise ValueError("prepared split token summary differs")

    return result


_LOCAL_SCHEMA = "private-panel-1103-local-v1"
_LOCAL_BUDGETS = (("D", 500_000), ("E", 300_000))


def _pinned_json(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("calibration input hash differs")
    return json.loads(raw)


def load_local_token_records(
    root: Path | str, *, inventory_sha256: str, public_root: Path | str,
) -> list[dict[str, Any]]:
    """Verify private D and E additions using a separately trusted inventory digest.

    Each tranche has its own offsets. Returned rows have local=True. Append the returned records after C only
    for local calibration. The public corpus loader never discovers these files.
    """
    root, public_root = Path(root), Path(public_root)
    inventory = _pinned_json(root / "inventory.json", inventory_sha256)
    if inventory.get("private") is not True or set(inventory.get("tiers", {})) != {"D", "E"}:
        raise ValueError("expected local D/E calibration inventory")
    inputs = _pinned_json(root / "inputs.json", inventory["inputs_sha256"])
    if inputs.get("inventory") != V4_INVENTORY_SHA256:
        raise ValueError("local additions target another calibration panel")
    panel = _pinned_json(public_root / "inventory.json", V4_INVENTORY_SHA256)
    base = _pinned_json(public_root / "C" / "manifest.json", panel["tiers"]["C"]["manifest_sha256"])
    previous = base["splits"]["calibration"]["records"]
    seen_ids = {r["id"] for r in previous}
    seen_tokens = {r["input_ids_sha256"] for r in previous}
    result = []
    for name, budget in _LOCAL_BUDGETS:
        tier = inventory["tiers"][name]
        folder = root / name
        manifest = _pinned_json(folder / "manifest.json", tier["manifest_sha256"])
        if (manifest.get("private") is not True or manifest.get("schema") != _LOCAL_SCHEMA
                or manifest.get("status") != "passed" or manifest.get("through") != name
                or manifest.get("flags") != {"add_special_tokens": False}
                or manifest.get("inputs_sha256") != inventory["inputs_sha256"]
                or manifest.get("checkpoint") != base["checkpoint"]
                or manifest.get("tokenizer") != base["tokenizer"]
                or set(manifest.get("splits", {})) != {"calibration"}):
            raise ValueError("local calibration contract differs")
        report = manifest["splits"]["calibration"]
        components = manifest["components"]
        if (report["tokens"] != budget or set(components) != {"local_code", "local_convo"}
                or components != tier["components"]
                or any(report[key] != tier[key] for key in (
                    "count", "tokens", "shortest", "longest", "file", "sha256", "token_stream_sha256"))):
            raise ValueError("local calibration summary differs")
        cursor = offset = 0
        for component in ("local_code", "local_convo"):
            summary = components[component]
            start = offset
            for row in report["records"][cursor:cursor + summary["count"]]:
                if (row["tranche"] != name or row["component"] != component or row["offset"] != offset
                        or row["id"] in seen_ids or row["input_ids_sha256"] in seen_tokens):
                    raise ValueError("duplicate or misplaced local calibration record")
                seen_ids.add(row["id"])
                seen_tokens.add(row["input_ids_sha256"])
                cursor += 1
                offset += row["tokens"]
            if offset - start != summary["tokens"]:
                raise ValueError("local component size differs")
        if offset != budget or cursor != report["count"]:
            raise ValueError("local tranche boundary differs")
        rows = _load_split_records(folder, manifest, "calibration", prefixes={cursor: tier["token_stream_sha256"]})
        result.extend(dict(row, local=True) for row in rows)
    return result


def load_token_batches(
    root: Path | str,
    split: str = "calibration",
    *,
    schema: str | None = PREPARED_SCHEMA,
    contract: Mapping[str, Any] | None = None,
    dataset: Mapping[str, Any] | None = None,
    require_components: Sequence[str] | None = None,
    full: bool | None = None,
    long_context_mode: LongContextMode = "windowed",
):
    """Yield unpadded CPU batches (one record or window per batch) in canonical order."""
    import torch

    for row in load_token_records(
        root, split, schema=schema, contract=contract, dataset=dataset,
        require_components=require_components, full=full, long_context_mode=long_context_mode,
    ):
        ids = torch.tensor([row["input_ids"]], dtype=torch.int64)
        if schema == V4_PREPARED_SCHEMA:
            yield dict(row, input_ids=ids, attention_mask=torch.ones_like(ids))
        else:
            yield dict(id=row["id"], component=row["component"], input_ids=ids, attention_mask=torch.ones_like(ids))


def load_component_records(
    root: Path | str,
    split: str = "calibration",
    *,
    components: Sequence[str] | None = None,
    schema: str | None = None,
    contract: Mapping[str, Any] | None = None,
    dataset: Mapping[str, Any] | None = None,
    full: bool | None = None,
    long_context_mode: LongContextMode = "windowed",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load selected components and frozen provenance (importable by MC and QMLA)."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") == V4_PREPARED_SCHEMA:
        # v4 tiers interleave components and lack v3 dataset and contract provenance.
        raise ValueError("v4 component provenance is unsupported; use load_token_records")
    all_records = load_token_records(
        root, split, schema=schema, contract=contract, dataset=dataset,
        require_components=components, full=full, long_context_mode=long_context_mode,
    )
    wanted = set(components) if components is not None else {r["component"] for r in all_records}
    filtered = [r for r in all_records if r["component"] in wanted]
    comp_prov: dict[str, dict[str, Any]] = {}
    for comp in COMPONENT_ORDER:
        rows = [r for r in filtered if r["component"] == comp]
        if rows:
            comp_prov[comp] = dict(
                count=len(rows), sequences=len(rows),
                tokens=sum(len(r["input_ids"]) for r in rows),
                input_ids_sha256=component_input_ids_sha256(r["input_ids"] for r in rows),
            )
            if comp == "long_context":
                info = manifest["components"]["long_context"]
                comp_prov[comp].update({k: info[k] for k in ("mode", "window_tokens") if k in info})
    combined_sha = hashlib.sha256(
        "\n".join(f"{k}:{comp_prov[k]['input_ids_sha256']}" for k in COMPONENT_ORDER if k in comp_prov).encode()
    ).hexdigest()
    return filtered, dict(
        dataset_repo=manifest["dataset"]["repo_id"],
        dataset_revision=manifest["dataset"]["revision"],
        component_order=[k for k in COMPONENT_ORDER if k in comp_prov],
        components=comp_prov,
        input_ids_sha256=combined_sha,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-repo", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel-revision", default=None)
    parser.add_argument("--components", default=None)
    parser.add_argument("--subset", action="store_true")
    parser.add_argument("--long-context-mode", choices=LONG_CONTEXT_MODES, default="windowed")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--date-string", default=None)
    args = parser.parse_args()

    chat = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False)
    if args.reasoning_effort is not None:
        chat["reasoning_effort"] = args.reasoning_effort
    if args.date_string is not None:
        chat["date_string"] = args.date_string
    comps = [c.strip() for c in args.components.split(",") if c.strip()] if args.components else None
    manifest = prepare_panel_corpus(
        args.source, args.corpus, args.output, source_repo=args.source_repo,
        source_revision=args.source.resolve().name, chat_kwargs=chat,
        components=comps, full=not args.subset, panel_revision=args.panel_revision,
        long_context_mode=args.long_context_mode,
    )
    print(json.dumps(dict(
        dataset=manifest["dataset"], component_order=manifest["component_order"],
        splits={k: {f: v[f] for f in ("count", "tokens", "longest")} for k, v in manifest["splits"].items()},
    ), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
