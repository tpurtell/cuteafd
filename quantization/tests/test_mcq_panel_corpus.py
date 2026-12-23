"""Tests for the shared three-component calibration corpus renderer and loader.

All multi-turn samples and tokenizers are read directly from disk (never inline
fixture transcripts):
- Raw traces: ``~/Developer/cuteafd/peerswarm.state/caches/builds/long-context-bank/raw_traces/*.json``
- Real checkpoints: local HF hub cache (Hy4, GLM 5.3, Kimi K3.1)
- Panels: local HF hub cache (``wrldsuksgo2mars/agentic-quant-panel-v3`` and
  ``wrldsuksgo2mars/agentic-quant-panel-v2``)
"""
from __future__ import annotations

from array import array
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import panel_corpus as pc

RAW_TRACES_DIR = Path.home() / "Developer/cuteafd/peerswarm.state/caches/builds/long-context-bank/raw_traces"


def _hf_hub_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache/huggingface/hub"


def _require_snapshot(repo_dir: str, revision: str) -> Path:
    snap = _hf_hub_dir() / repo_dir / "snapshots" / revision
    if not snap.is_dir():
        pytest.skip(f"cached snapshot not available locally: {snap}")
    return snap


def _load_raw_trace(filename: str) -> dict:
    path = RAW_TRACES_DIR / filename
    if not path.is_file():
        pytest.skip(f"long-context sample trace not available on disk: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_real_tokenizer(repo_dir: str, revision: str, trust_remote_code: bool):
    snap = _require_snapshot(repo_dir, revision)
    from transformers import AutoTokenizer

    return snap, AutoTokenizer.from_pretrained(snap, local_files_only=True, trust_remote_code=trust_remote_code)


V2 = pc.V2_PANEL
V3 = pc.V3_PANEL
V2_DIR = "datasets--wrldsuksgo2mars--agentic-quant-panel-v2"
V3_DIR = "datasets--wrldsuksgo2mars--agentic-quant-panel-v3"


def test_default_policy_v3_three_components_and_frozen_v2():
    assert V3 == ("wrldsuksgo2mars/agentic-quant-panel-v3", "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99",
                  "c504793259a6ea0e323e6e4e95d347ecd585d79dc80f67529b4c4b325ea05a7f", pc.COMPONENT_ORDER)
    assert V2 == ("wrldsuksgo2mars/agentic-quant-panel-v2", "54683731eb01c7c2fa5b801a0888e029a0e1b1c7",
                  "23f07f7dbe7b8248a09891b6ae2475371f4653e499a9b8f930e267ff3d5c6d57", pc.BASE_COMPONENTS)
    assert pc.resolve_panel_policy() == (V3.repo_id, V3.revision, pc.COMPONENT_ORDER)
    assert pc.default_panel_revision() == V3.revision
    assert pc.default_components() == pc.COMPONENT_ORDER
    assert pc.default_dataset() == dict(repo_id=V3.repo_id, revision=V3.revision, sha256sums_sha256=V3.sha256sums_sha256)

    # Frozen v2 runs still resolve exactly as before: v2 repo, two components.
    assert pc.resolve_panel_policy(panel_revision=V2.revision) == (V2.repo_id, V2.revision, pc.BASE_COMPONENTS)
    with pytest.raises(ValueError, match="not present in two-component"):
        pc.resolve_panel_policy(panel_revision=V2.revision, components=pc.COMPONENT_ORDER)

    # A full v3 run with only two components fails closed.
    with pytest.raises(ValueError, match="full calibration requires all three"):
        pc.resolve_panel_policy(components=("agentic", "exl3_standard"), full=True)
    with pytest.raises(ValueError, match="unknown panel revision"):
        pc.resolve_panel_policy(panel_revision="a" * 40)

    # Pilot subset still allowed and canonicalizes component order.
    assert pc.resolve_panel_policy(components=("long_context", "agentic"), full=False) == (
        V3.repo_id, V3.revision, ("agentic", "long_context")
    )
    with pytest.raises(ValueError, match="unknown panel component"):
        pc.resolve_panel_policy(components=("agentic", "unknown"), full=False)


def test_read_published_v3_and_v2_panels():
    v3 = _require_snapshot(V3_DIR, V3.revision)
    v2 = _require_snapshot(V2_DIR, V2.revision)
    loaded3 = pc.read_panel(v3)
    assert loaded3["dataset"] == pc.default_dataset()
    assert loaded3["components"] == pc.COMPONENT_ORDER
    assert loaded3["long_context_manifest"]["schema"] == pc.LONG_CONTEXT_SCHEMA == "agentic-quant-panel-v3-long-context-v1"
    rows = loaded3["long_context_rows"]
    assert [(len(rows[s]), sorted({r["length_class"] for r in rows[s]})) for s in ("calibration", "heldout")] == [
        (12, ["16k", "32k"]), (4, ["16k", "32k"])]

    loaded2 = pc.read_panel(v2, panel_revision=V2.revision)
    assert loaded2["dataset"] == dict(repo_id=V2.repo_id, revision=V2.revision, sha256sums_sha256=V2.sha256sums_sha256)
    assert loaded2["components"] == pc.BASE_COMPONENTS and loaded2["long_context_rows"] is None
    # v3's agentic component is byte-identical to v2's.
    assert loaded3["agentic_rows"] == loaded2["agentic_rows"]
    assert loaded3["agentic_provenance"] == loaded2["agentic_provenance"]
    # A snapshot never attests under the other panel's pin.
    with pytest.raises(ValueError, match="require the pinned"):
        pc.read_panel(v2)


FAMILY_TOKENIZERS = [
    pytest.param("hy4", "models--tencent--Hy4", "c10c0de5b6f850703fb0a90e65d1c32b558b9167",
                 dict(reasoning_effort="high", date_string="2026-11-22"), False, id="hy4"),
    pytest.param("glm5", "models--zai-org--GLM-5.3", "aca966e4e02791568aa6a4ced368624b3d897f42",
                 dict(reasoning_effort="max"), False, id="glm5"),
    pytest.param("kimi_k31", "models--moonshotai--Kimi-K3.1-Pro", "6d0a0202956796543364d666ab19c6ad1a494ee1",
                 dict(thinking=True, thinking_effort="max"), True, id="kimi_k31"),
]


@pytest.mark.parametrize("family,repo_dir,revision,chat_kwargs,trust", FAMILY_TOKENIZERS)
def test_renderer_on_real_templates_tools_and_reasoning(family, repo_dir, revision, chat_kwargs, trust):
    snap, tok = _load_real_tokenizer(repo_dir, revision, trust)
    max_ctx = pc.max_context_from_config(snap)
    assert max_ctx is not None and max_ctx >= 131_072

    t_tools = _load_raw_trace("lc-16k-cal-01.json")
    ids1, e1 = pc.render_long_context_record(t_tools, tok, chat_kwargs=chat_kwargs, max_context=max_ctx)
    assert e1["tokens"] == len(ids1) and e1["has_tools"] and e1["has_tool_calls"] and e1["has_reasoning"]
    assert pc.LONG_CONTEXT_LENGTH_BOUNDS["16k"][0] <= len(ids1) <= pc.LONG_CONTEXT_LENGTH_BOUNDS["16k"][1]

    t_qa = _load_raw_trace("lc-16k-cal-06.json")
    ids2, e2 = pc.render_long_context_record(t_qa, tok, chat_kwargs=chat_kwargs, max_context=max_ctx)
    assert not e2["has_tools"] and e2["has_reasoning"] and e2["final_reasoning_preserved"] is True
    if family == "hy4":
        assert e2["history_reasoning_preserved"] is False

    t_32k = _load_raw_trace("lc-32k-cal-03.json")
    ids3, e3 = pc.render_long_context_record(t_32k, tok, chat_kwargs=chat_kwargs, max_context=max_ctx)
    assert e3["length_class"] == "32k" and e3["has_tool_calls"] and not e3["has_reasoning"]
    assert pc.LONG_CONTEXT_LENGTH_BOUNDS["32k"][0] <= len(ids3) <= pc.LONG_CONTEXT_LENGTH_BOUNDS["32k"][1]


def test_renderer_one_pass_and_fail_closed():
    snap, tok = _load_real_tokenizer("models--tencent--Hy4", "c10c0de5b6f850703fb0a90e65d1c32b558b9167", False)
    chat = dict(reasoning_effort="high", date_string="2026-11-22")
    t16, t32 = _load_raw_trace("lc-16k-cal-01.json"), _load_raw_trace("lc-32k-cal-01.json")

    class OnePassSpy:
        def __init__(self, inner):
            self._inner, self.chat_template, self.calls = inner, inner.chat_template, 0
        def __len__(self): return len(self._inner)
        def encode(self, *a, **kw): raise AssertionError("must never re-encode rendered text")
        def apply_chat_template(self, messages, **kw):
            self.calls += 1
            assert kw["tokenize"] is True and kw["add_generation_prompt"] is False
            return self._inner.apply_chat_template(messages, **kw)
        def decode(self, ids, **kw): return self._inner.decode(ids, **kw)

    spy = OnePassSpy(tok)
    ids, entry = pc.render_long_context_record(t16, spy, chat_kwargs=chat, max_context=pc.max_context_from_config(snap))
    assert spy.calls == 1 and len(ids) == entry["tokens"]

    # Missing tool support fails closed (never flattens).
    no_tools = deepcopy(tok)
    no_tools.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
    with pytest.raises(ValueError, match="does not support tools|cannot express"):
        pc.render_long_context_record(t16, no_tools, chat_kwargs=chat)

    # Silent tool-result drop fails closed.
    silent_drop = deepcopy(tok)
    silent_drop.chat_template = "{# tools tool_calls 'tool' #}{% for m in messages %}{% if m['role'] != 'tool' %}{{ m['content'] or '' }}{% endif %}{% endfor %}"
    with pytest.raises(ValueError, match="dropped"):
        pc.render_long_context_record(t16, silent_drop, chat_kwargs=chat)

    # Length-class mismatch, max_context, forbidden token IDs, and content hash mismatch fail closed.
    with pytest.raises(ValueError, match="outside declared '32k'"):
        pc.render_long_context_record(dict(t16, length_class="32k"), tok, chat_kwargs=chat)
    with pytest.raises(ValueError, match="outside declared '16k'"):
        pc.render_long_context_record(dict(t32, length_class="16k"), tok, chat_kwargs=chat)
    with pytest.raises(ValueError, match="exceeds model max_context"):
        pc.render_long_context_record(t16, tok, chat_kwargs=chat, max_context=8192)
    with pytest.raises(ValueError, match="must not store token IDs"):
        pc.render_long_context_record(dict(t16, input_ids=[1, 2]), tok, chat_kwargs=chat)
    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        pc.render_long_context_record(dict(t16, content_sha256="0" * 64), tok, chat_kwargs=chat)


def _stage_three_component_panel(tmp_path: Path, revision: str, traces: dict[str, list[dict]] | None = None) -> Path:
    base_v2 = _require_snapshot(V2_DIR, V2.revision)
    if traces is None:
        t16_cal = _load_raw_trace("lc-16k-cal-01.json")
        t16_hold = dict(_load_raw_trace("lc-16k-cal-06.json"), id="lc-16k-hold-test", split="heldout", group="wiki:heldout-test")
        t32_cal = _load_raw_trace("lc-32k-cal-01.json")
        t32_hold = dict(_load_raw_trace("lc-32k-cal-03.json"), id="lc-32k-hold-test", split="heldout", group="agentic:heldout-test")
        traces = {"16k": [t16_cal, t16_hold], "32k": [t32_cal, t32_hold]}

    stage = tmp_path / revision
    stage.mkdir(parents=True)
    for item in base_v2.iterdir():
        if item.name not in ("SHA256SUMS", "panel.json"):
            (stage / item.name).symlink_to(item)

    lc_dir = stage / "long_context"
    lc_dir.mkdir()
    subsets_meta, all_rows = {}, []
    for cls, rows in traces.items():
        jl = lc_dir / f"{cls}.jsonl"
        jl.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        subsets_meta[cls] = {"file": f"long_context/{cls}.jsonl", "sha256": pc.sha256_file(jl), "records": len(rows)}
        all_rows.extend(rows)

    lc_manifest = dict(
        schema=pc.LONG_CONTEXT_SCHEMA, component="long_context", splits=["calibration", "heldout"],
        subsets=subsets_meta,
        records=[{k: r[k] for k in ("id", "split", "length_class", "group", "content_sha256", "source_identity")} for r in all_rows],
    )
    (lc_dir / "manifest.json").write_text(json.dumps(lc_manifest, sort_keys=True), encoding="utf-8")
    panel_doc = json.loads((base_v2 / "panel.json").read_text(encoding="utf-8"))
    panel_doc["components"].append({"name": "long_context", "manifest": "long_context/manifest.json", "splits": ["calibration", "heldout"]})
    (stage / "panel.json").write_text(json.dumps(panel_doc, sort_keys=True), encoding="utf-8")

    sums = pc._read_sha256sums(base_v2)
    for rel in ("panel.json", "long_context/manifest.json", "long_context/16k.jsonl", "long_context/32k.jsonl"):
        sums[rel] = pc.sha256_file(stage / rel)
    (stage / "SHA256SUMS").write_text("".join(f"{d}  {n}\n" for n, d in sorted(sums.items())), encoding="utf-8")
    return stage


def test_read_panel_three_components_and_split_disjointness(tmp_path):
    # Staged under v3's revision with selected traces; its SHA256SUMS digest is passed explicitly.
    stage = _stage_three_component_panel(tmp_path, V3.revision)
    sums_sha = pc.sha256_file(stage / "SHA256SUMS")
    with pytest.raises(ValueError, match="SHA256SUMS digest mismatch"):
        pc.read_panel(stage)

    loaded = pc.read_panel(stage, panel_sha256sums=sums_sha)
    assert loaded["components"] == pc.COMPONENT_ORDER
    assert [r["id"] for r in loaded["long_context_rows"]["calibration"]] == ["lc-16k-cal-01", "lc-32k-cal-01"]
    assert [r["id"] for r in loaded["long_context_rows"]["heldout"]] == ["lc-16k-hold-test", "lc-32k-hold-test"]

    # Overlapping group between calibration and heldout fails closed.
    jl16 = stage / "long_context/16k.jsonl"
    rows16 = [json.loads(line) for line in jl16.read_text(encoding="utf-8").splitlines()]
    rows16[1]["group"] = rows16[0]["group"]
    jl16.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows16), encoding="utf-8")
    lcm = json.loads((stage / "long_context/manifest.json").read_text(encoding="utf-8"))
    lcm["subsets"]["16k"]["sha256"] = pc.sha256_file(jl16)
    for rec in lcm["records"]:
        if rec["id"] == rows16[1]["id"]:
            rec["group"] = rows16[0]["group"]
    (stage / "long_context/manifest.json").write_text(json.dumps(lcm, sort_keys=True), encoding="utf-8")
    sums = pc._read_sha256sums(stage)
    sums["long_context/16k.jsonl"] = pc.sha256_file(jl16)
    sums["long_context/manifest.json"] = pc.sha256_file(stage / "long_context/manifest.json")
    (stage / "SHA256SUMS").write_text("".join(f"{d}  {n}\n" for n, d in sorted(sums.items())), encoding="utf-8")
    with pytest.raises(ValueError, match="splits overlap"):
        pc.read_panel(stage, panel_sha256sums=pc.sha256_file(stage / "SHA256SUMS"))


def _build_split(out_dir, name, items):
    flat, offsets, recs, stream = array("q"), [0], [], hashlib.sha256()
    for rid, comp, ids in items:
        flat.extend(ids)
        offsets.append(len(flat))
        recs.append(dict(id=rid, component=comp, tokens=len(ids), input_ids_sha256=pc.ids_sha256(ids)))
        stream.update(pc.canonical({"id": rid, "input_ids": ids}) + b"\n")
    path = out_dir / f"{name}.safetensors"
    save_file(dict(input_ids=torch.tensor(list(flat), dtype=torch.int64),
                   offsets=torch.tensor(offsets, dtype=torch.int64)), str(path))
    return dict(file=path.name, sha256=pc.sha256_file(path), records=recs, count=len(recs),
                tokens=len(flat), shortest=min(r["tokens"] for r in recs),
                longest=max(r["tokens"] for r in recs), token_stream_sha256=stream.hexdigest())


def _write_prepared(out_dir: Path, *, dataset, contract, vocab_size, cal_parts, hold_parts):
    out_dir.mkdir(parents=True, exist_ok=True)
    components = {}

    cal_items = []
    for comp, rows in cal_parts:
        cal_items.extend((rid, comp, ids) for rid, ids in rows)
        components[comp] = dict(count=len(rows), tokens=sum(len(i) for _, i in rows),
                                input_ids_sha256=pc.component_input_ids_sha256(i for _, i in rows))
        if comp == "long_context":
            components[comp]["mode"] = "full"
    hold_items = []
    for comp, rows in hold_parts:
        hold_items.extend((rid, comp, ids) for rid, ids in rows)
        if comp == "long_context":
            components["long_context"]["heldout"] = dict(
                count=len(rows), tokens=sum(len(i) for _, i in rows),
                input_ids_sha256=pc.component_input_ids_sha256(i for _, i in rows),
            )
    manifest = dict(
        schema=pc.PREPARED_SCHEMA, status="passed", contract=contract, dataset=dataset,
        component_order=[c for c, _ in cal_parts], calibration_mode="full", components=components,
        tokenizer=dict(vocab_size=vocab_size),
        splits=dict(calibration=_build_split(out_dir, "calibration", cal_items), heldout=_build_split(out_dir, "heldout", hold_items)),
    )
    (out_dir / "manifest.json").write_bytes(pc.canonical(manifest))


def test_prepared_loader_order_splits_hashes_and_full_check(tmp_path):
    snap, tok = _load_real_tokenizer("models--tencent--Hy4", "c10c0de5b6f850703fb0a90e65d1c32b558b9167", False)
    chat = dict(reasoning_effort="high", date_string="2026-11-22")
    max_ctx = pc.max_context_from_config(snap)

    t16_cal = _load_raw_trace("lc-16k-cal-01.json")
    t16_hold = dict(_load_raw_trace("lc-16k-cal-06.json"), id="lc-16k-hold-01", split="heldout")
    lc_cal_ids, _ = pc.render_long_context_record(t16_cal, tok, chat_kwargs=chat, max_context=max_ctx)
    lc_hold_ids, _ = pc.render_long_context_record(t16_hold, tok, chat_kwargs=chat, max_context=max_ctx)

    v2 = _require_snapshot(V2_DIR, V2.revision)
    ag_cal = json.loads((v2 / "calibration.jsonl").read_text(encoding="utf-8").splitlines()[0])
    ag_hold = json.loads((v2 / "heldout.jsonl").read_text(encoding="utf-8").splitlines()[0])
    ag_cal_ids = tok.apply_chat_template([dict(role="user", content=ag_cal["prompt"])], tokenize=True, add_generation_prompt=True, return_dict=False, **chat)
    ag_hold_ids = tok.apply_chat_template([dict(role="user", content=ag_hold["prompt"])], tokenize=True, add_generation_prompt=True, return_dict=False, **chat)
    std_ids = tok.encode(json.loads((v2 / "exl3_standard/segments.jsonl").read_text(encoding="utf-8").splitlines()[0])["text"], add_special_tokens=False)[:2048]

    ds3, contract3 = {"repo_id": V3.repo_id, "revision": V3.revision}, {"renderer": "native-chat-template", "packing": False}
    dir3 = tmp_path / "prepared-3"
    _write_prepared(dir3, dataset=ds3, contract=contract3, vocab_size=len(tok),
                    cal_parts=[("agentic", [(ag_cal["id"], ag_cal_ids)]),
                               ("exl3_standard", [("exl3_standard/000", std_ids)]),
                               ("long_context", [(t16_cal["id"], lc_cal_ids)])],
                    hold_parts=[("agentic", [(ag_hold["id"], ag_hold_ids)]),
                                ("long_context", [(t16_hold["id"], lc_hold_ids)])])

    cal_recs = pc.load_token_records(dir3, "calibration", contract=contract3, dataset=ds3, long_context_mode="full", full=True)
    assert [r["component"] for r in cal_recs] == ["agentic", "exl3_standard", "long_context"]
    assert t16_hold["id"] not in {r["id"] for r in cal_recs}
    assert [r["id"] for r in pc.load_token_records(dir3, "heldout", contract=contract3, dataset=ds3, long_context_mode="full")] == [ag_hold["id"], t16_hold["id"]]

    batches = list(pc.load_token_batches(dir3, "calibration", contract=contract3, dataset=ds3, long_context_mode="full", full=True))
    # A full-record corpus never loads as windowed calibration.
    with pytest.raises(ValueError, match="mode 'full' differs from requested 'windowed'"):
        pc.load_token_records(dir3, "calibration", contract=contract3, dataset=ds3, full=True)
    assert [tuple(b["input_ids"].shape) for b in batches] == [(1, len(r["input_ids"])) for r in cal_recs]
    _, prov = pc.load_component_records(dir3, "calibration", contract=contract3, dataset=ds3, long_context_mode="full", full=True)
    assert prov["component_order"] == ["agentic", "exl3_standard", "long_context"]
    assert prov["components"]["long_context"]["input_ids_sha256"] == pc.component_input_ids_sha256([lc_cal_ids])

    # Tampered component hash fails closed.
    bad = json.loads((dir3 / "manifest.json").read_text(encoding="utf-8"))
    bad["components"]["long_context"]["input_ids_sha256"] = "0" * 64
    (dir3 / "manifest.json").write_bytes(pc.canonical(bad))
    with pytest.raises(ValueError, match="input_ids_sha256 differs"):
        pc.load_token_records(dir3, "calibration", contract=contract3, dataset=ds3, long_context_mode="full")

    # A two-component v3 corpus fails closed on a full run; a frozen v2 corpus still loads as full.
    two = dict(cal_parts=[("agentic", [(ag_cal["id"], ag_cal_ids)]), ("exl3_standard", [("exl3_standard/000", std_ids)])],
               hold_parts=[("agentic", [(ag_hold["id"], ag_hold_ids)])])
    dir3_two = tmp_path / "prepared-3-two"
    _write_prepared(dir3_two, dataset=ds3, contract=contract3, vocab_size=len(tok), **two)
    with pytest.raises(ValueError, match="full calibration requires all three"):
        pc.load_token_records(dir3_two, "calibration", contract=contract3, dataset=ds3, full=True)
    assert len(pc.load_token_records(dir3_two, "calibration", contract=contract3, dataset=ds3, full=False)) == 2
    ds2 = {"repo_id": V2.repo_id, "revision": V2.revision}
    dir2 = tmp_path / "prepared-2"
    _write_prepared(dir2, dataset=ds2, contract=contract3, vocab_size=len(tok), **two)
    assert len(pc.load_token_records(dir2, "calibration", contract=contract3, dataset=ds2, full=True)) == 2


def test_panel_corpus_two_component_read_of_the_frozen_v2_panel():
    base_v2 = _require_snapshot(V2_DIR, V2.revision)
    loaded = pc.read_panel(base_v2, panel_revision=V2.revision)
    # The dataset pin the frozen Hy4-flash v2 loader recorded (deleted with the legacy pipelines, #451).
    assert loaded["dataset"] == dict(repo_id="wrldsuksgo2mars/agentic-quant-panel-v2",
                                     revision="54683731eb01c7c2fa5b801a0888e029a0e1b1c7",
                                     sha256sums_sha256="23f07f7dbe7b8248a09891b6ae2475371f4653e499a9b8f930e267ff3d5c6d57")
    assert loaded["components"] == ("agentic", "exl3_standard")
    assert {split: len(rows) for split, rows in loaded["agentic_rows"].items()} == {
        split: loaded["agentic_provenance"]["splits"][split]["summary"]["records"] for split in pc.SPLITS}


# Real traces whose Hy4 tails cover both sides of the tail rule:
# lc-16k-cal-01 (15,088 tokens, 752-token tail kept), lc-16k-cal-07 (16,587, 203 dropped),
# lc-16k-hold-02 (14,416, 80 dropped).
WINDOW_TRACES = {
    "16k": ["lc-16k-cal-01.json", "lc-16k-cal-07.json", "lc-16k-hold-02.json"],
    "32k": ["lc-32k-cal-01.json", "lc-32k-hold-01.json"],
}
HY4 = ("models--tencent--Hy4", "c10c0de5b6f850703fb0a90e65d1c32b558b9167")
HY4_CHAT = dict(reasoning_effort="high", date_string="2026-11-22")


def _window_traces() -> dict[str, list[dict]]:
    return {cls: [_load_raw_trace(name) for name in names] for cls, names in WINDOW_TRACES.items()}


def _assert_window_contract(windows: list[list[int]], rendered: list[int]) -> None:
    W, tail = pc.LONG_CONTEXT_WINDOW_TOKENS, pc.LONG_CONTEXT_MIN_TAIL_TOKENS
    assert W == 2048 and tail == 256
    assert all(len(w) == W for w in windows[:-1])
    assert len(windows[-1]) == W or tail <= len(windows[-1]) < W
    joined = [t for w in windows for t in w]
    dropped = len(rendered) - len(joined)
    assert joined == rendered[:len(joined)]
    assert dropped == (len(rendered) % W if len(rendered) % W < tail else 0)


@pytest.mark.parametrize("family,repo_dir,revision,chat_kwargs,trust", FAMILY_TOKENIZERS)
def test_windowed_rows_reproduce_rendered_stream(family, repo_dir, revision, chat_kwargs, trust):
    _, tok = _load_real_tokenizer(repo_dir, revision, trust)
    rows = [r for rs in _window_traces().values() for r in rs]
    rendered = {r["id"]: pc.render_long_context_record(r, tok, chat_kwargs=chat_kwargs)[0] for r in rows}

    flat, offsets, rep = pc.tokenize_long_context_rows(rows, tok, chat_kwargs=chat_kwargs)
    assert rep["mode"] == "windowed" and rep["window_tokens"] == 2048 and rep["min_tail_tokens"] == 256
    seqs = [flat[a:b].tolist() for a, b in zip(offsets, offsets[1:])]
    for src in rep["sources"]:
        mine = [s for s, r in zip(seqs, rep["records"]) if r["record_id"] == src["id"]]
        recs = [r for r in rep["records"] if r["record_id"] == src["id"]]
        assert [r["window"] for r in recs] == list(range(len(mine))) == list(range(src["windows"]))
        assert [r["start"] for r in recs] == [i * 2048 for i in range(len(mine))]
        assert src["tokens"] == len(rendered[src["id"]])
        assert src["dropped_tail_tokens"] == len(rendered[src["id"]]) - sum(map(len, mine))
        _assert_window_contract(mine, rendered[src["id"]])
    assert rep["input_ids_sha256"] == pc.component_input_ids_sha256(seqs)

    # Full mode keeps whole rendered records for QMLA long-context evaluation.
    f_flat, f_off, f_rep = pc.tokenize_long_context_rows(rows, tok, chat_kwargs=chat_kwargs, mode="full")
    assert f_rep["mode"] == "full" and "sources" not in f_rep
    assert [f_flat[a:b].tolist() for a, b in zip(f_off, f_off[1:])] == [rendered[r["id"]] for r in rows]
    with pytest.raises(ValueError, match="unknown long_context mode"):
        pc.tokenize_long_context_rows(rows, tok, chat_kwargs=chat_kwargs, mode="packed")


def _prepare(stage: Path, out: Path, **kw) -> dict:
    snap = _require_snapshot(*HY4)
    chat = dict(tokenize=True, add_generation_prompt=True, return_dict=False, padding=False, truncation=False, **HY4_CHAT)
    return pc.prepare_panel_corpus(snap, stage, out, source_repo="tencent/Hy4", source_revision=snap.name,
                                   chat_kwargs=chat, **kw)


def test_prepare_windowed_default_splits_identity_and_full_mode(tmp_path):
    _, tok = _load_real_tokenizer(*HY4, False)
    traces = _window_traces()
    rows = [r for rs in traces.values() for r in rs]
    rendered = {r["id"]: pc.render_long_context_record(r, tok, chat_kwargs=HY4_CHAT)[0] for r in rows}
    hold_ids = {r["id"] for r in rows if r["split"] == "heldout"}

    stage = _stage_three_component_panel(tmp_path / "panel", V3.revision, traces)
    sums = dict(panel_sha256sums=pc.sha256_file(stage / "SHA256SUMS"))

    m1 = _prepare(stage, tmp_path / "w1", **sums)
    lc = m1["components"]["long_context"]
    assert m1["contract"]["long_context_mode"] == "windowed" and m1["contract"]["long_context_window_tokens"] == 2048
    assert lc["mode"] == "windowed" and lc["window_tokens"] == 2048 and lc["min_tail_tokens"] == 256
    assert lc["heldout"]["mode"] == "windowed"
    assert [s["id"] for s in lc["sources"]] == ["lc-16k-cal-01", "lc-16k-cal-07", "lc-32k-cal-01"]
    assert [s["id"] for s in lc["heldout"]["sources"]] == ["lc-16k-hold-02", "lc-32k-hold-01"]
    by_src = {s["id"]: s for s in lc["sources"] + lc["heldout"]["sources"]}
    assert by_src["lc-16k-cal-01"]["dropped_tail_tokens"] == 0
    assert by_src["lc-16k-cal-07"]["dropped_tail_tokens"] == len(rendered["lc-16k-cal-07"]) % 2048 > 0
    assert by_src["lc-16k-hold-02"]["dropped_tail_tokens"] == len(rendered["lc-16k-hold-02"]) % 2048 > 0

    for split in ("calibration", "heldout"):
        recs = [r for r in pc.load_token_records(tmp_path / "w1", split, full=True) if r["component"] == "long_context"]
        for rid in {r["record_id"] for r in recs}:
            _assert_window_contract([r["input_ids"] for r in recs if r["record_id"] == rid], rendered[rid])
        assert {r["split"] for r in recs} == {split}
        if split == "calibration":
            cal_recs = recs
            assert pc.component_input_ids_sha256(r["input_ids"] for r in recs) == lc["input_ids_sha256"]
        else:
            assert pc.component_input_ids_sha256(r["input_ids"] for r in recs) == lc["heldout"]["input_ids_sha256"]

    # No heldout window enters calibration, by record identity or by token content.
    assert not {r["record_id"] for r in cal_recs} & hold_ids
    cal_windows = {tuple(r["input_ids"]) for r in cal_recs}
    for rid in hold_ids:
        ids = rendered[rid]
        assert not any(tuple(ids[i:i + 2048]) in cal_windows for i in range(0, len(ids), 2048))
    batches = [b for b in pc.load_token_batches(tmp_path / "w1", "calibration", full=True) if b["component"] == "long_context"]
    assert [tuple(b["input_ids"].shape) for b in batches] == [(1, len(r["input_ids"])) for r in cal_recs]
    _, prov = pc.load_component_records(tmp_path / "w1", "calibration", full=True)
    assert prov["components"]["long_context"]["mode"] == "windowed"
    assert prov["components"]["long_context"]["window_tokens"] == 2048
    assert prov["components"]["long_context"]["input_ids_sha256"] == lc["input_ids_sha256"]

    # Identity is stable across preparations.
    m2 = _prepare(stage, tmp_path / "w2", long_context_mode="windowed", **sums)
    assert m2["components"] == m1["components"] and m2["contract"] == m1["contract"]
    assert {k: m2["splits"][k]["token_stream_sha256"] for k in m2["splits"]} == {
        k: m1["splits"][k]["token_stream_sha256"] for k in m1["splits"]}

    # Full mode keeps whole records for QMLA evaluation; modes never cross-load.
    mf = _prepare(stage, tmp_path / "full", long_context_mode="full", **sums)
    assert mf["contract"]["long_context_mode"] == "full" and "long_context_window_tokens" not in mf["contract"]
    hold_full = [r for r in pc.load_token_records(tmp_path / "full", "heldout", long_context_mode="full")
                 if r["component"] == "long_context"]
    assert [r["input_ids"] for r in hold_full] == [rendered["lc-16k-hold-02"], rendered["lc-32k-hold-01"]]
    with pytest.raises(ValueError, match="mode 'full' differs from requested 'windowed'"):
        pc.load_token_records(tmp_path / "full", "heldout")
    with pytest.raises(ValueError, match="mode 'windowed' differs from requested 'full'"):
        pc.load_token_records(tmp_path / "w1", "calibration", long_context_mode="full")

    # A tampered window length fails closed.
    bad = json.loads((tmp_path / "w1/manifest.json").read_text(encoding="utf-8"))
    bad["components"]["long_context"]["window_tokens"] = 4096
    (tmp_path / "w1/manifest.json").write_bytes(pc.canonical(bad))
    with pytest.raises(ValueError, match="window contract differs"):
        pc.load_token_records(tmp_path / "w1", "calibration")


def _pack_tool_tiers(root, monkeypatch, tamper=None):
    # Use the repository's generated calibration samples as byte tokens. This
    # tests the storage contract independently of a checkpoint or chat template.
    sample = Path(__file__).parent / "data/panel_v4_tool_sample.jsonl"
    records = [json.loads(line) for line in sample.read_bytes().splitlines()]
    items = [(r["id"], "tools", list(pc.canonical(r))) for r in records if r["split"] == "calibration"]
    tiers = {}
    tranches = "AABC"
    for name in "ABC":
        path = root / name
        path.mkdir()
        count = tranches.rindex(name) + 1
        report = _build_split(path, "calibration", items[:count])
        offset = 0
        for row, tranche in zip(report["records"], tranches):
            row.update(tranche=tranche, offset=offset)
            offset += row["tokens"]
        added = report["records"][tranches.index(name):]
        increment = dict(count=len(added), tokens=sum(r["tokens"] for r in added))
        tiers[name] = dict(count=count, tokens=offset, increment=dict(tools=increment),
                           token_stream_sha256=report["token_stream_sha256"])
        if name == "C" and tamper:
            tamper(report["records"], tiers)
        manifest = dict(schema=pc.V4_PREPARED_SCHEMA, through=name, status="passed", checkpoint="tool-sample",
                        tokenizer=dict(vocab_size=256), components=dict(tools={}),
                        splits=dict(calibration=report))
        raw = pc.canonical(manifest)
        (path / "manifest.json").write_bytes(raw)
        tiers[name]["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    # Recompute the outer pins even on malformed tiers to reach the inner checks.
    inventory = pc.canonical(dict(tiers=tiers))
    (root / "inventory.json").write_bytes(inventory)
    monkeypatch.setattr(pc, "V4_INVENTORY_SHA256", hashlib.sha256(inventory).hexdigest())
    return items


def test_v4_tool_prefixes_and_unsupported_modes(tmp_path, monkeypatch):
    items = _pack_tool_tiers(tmp_path, monkeypatch)
    options = dict(schema=pc.V4_PREPARED_SCHEMA, long_context_mode="full")
    previous = []
    for name, tranches in zip("ABC", ("AA", "AAB", "AABC")):
        rows = pc.load_token_records(tmp_path / name, full=True, **options)
        assert rows[:len(previous)] == previous
        assert "".join(r["tranche"] for r in rows) == tranches
        assert [(r["id"], r["component"], r["input_ids"]) for r in rows] == items[:len(tranches)]
        previous = rows
    with pytest.raises(ValueError, match="component provenance"):
        pc.load_component_records(tmp_path / "C", **options)
    with pytest.raises(ValueError, match="full=False"):
        pc.load_token_records(tmp_path / "C", full=False, **options)


@pytest.mark.parametrize("tamper,error", [
    (lambda rows, tiers: rows[2].update(tranche="C"), "tranche order"),
    (lambda rows, tiers: rows[1].update(offset=0), "offset differs"),
    (lambda rows, tiers: tiers["B"].update(token_stream_sha256=tiers["A"]["token_stream_sha256"]),
     "cumulative token prefix"),
    (lambda rows, tiers: rows.append(rows[-1]), "unexpected records"),
])
def test_v4_rejects_inconsistent_tiers(tmp_path, monkeypatch, tamper, error):
    _pack_tool_tiers(tmp_path, monkeypatch, tamper)
    with pytest.raises(ValueError, match=error):
        pc.load_token_records(tmp_path / "C", schema=pc.V4_PREPARED_SCHEMA, long_context_mode="full")


@pytest.fixture
def v4_inventory():
    path = os.environ.get("MCQ_TEST_V4_INVENTORY")
    if not path:
        pytest.skip("set MCQ_TEST_V4_INVENTORY to the pinned private panel directory")
    return Path(path)


def test_v4_whole_calibration_tranches(v4_inventory):
    first = next(pc.load_token_batches(v4_inventory / "A", schema=pc.V4_PREPARED_SCHEMA,
                                       long_context_mode="full"))
    assert first["tranche"] == "A" and first["input_ids"].shape == (1, first["tokens"])
    previous = []
    for name, count, tokens in (("A", 2120, 2300000), ("B", 3092, 3800000), ("C", 4085, 5300000)):
        rows = pc.load_token_records(v4_inventory / name, schema=pc.V4_PREPARED_SCHEMA,
                                     long_context_mode="full", require_components=pc.V4_COMPONENT_ORDER)
        assert len(rows) == count
        assert rows[:len(previous)] == previous
        assert all(row["tranche"] == name for row in rows[len(previous):])
        assert sum(len(row["input_ids"]) for row in rows) == tokens
        previous = rows
    assert max(len(row["input_ids"]) for row in previous if row["component"] == "long_context") == 38214


def test_v4_requires_pinned_whole_calibration(v4_inventory, tmp_path):
    root = v4_inventory / "C"
    for kwargs in ({}, {"schema": None}, {"schema": pc.V4_PREPARED_SCHEMA},
                   {"schema": pc.V4_PREPARED_SCHEMA, "long_context_mode": "full", "split": "heldout"},
                   {"schema": pc.V4_PREPARED_SCHEMA, "long_context_mode": "full", "require_components": ["agentic"]}):
        with pytest.raises(ValueError):
            pc.load_token_records(root, **kwargs)

    tier = tmp_path / "C"
    tier.mkdir()
    manifest = json.loads((root / "manifest.json").read_bytes())
    manifest["splits"]["calibration"]["records"][0]["tranche"] = "B"
    (tier / "manifest.json").write_bytes(pc.canonical(manifest))
    inventory = (v4_inventory / "inventory.json").read_bytes()
    for data, error in ((inventory + b" ", "inventory hash"), (inventory, "tier manifest")):
        (tmp_path / "inventory.json").write_bytes(data)
        with pytest.raises(ValueError, match=error):
            pc.load_token_records(tier, schema=pc.V4_PREPARED_SCHEMA, long_context_mode="full")


def test_private_slices_require_independent_pin(v4_inventory, tmp_path):
    root = os.environ.get("MCQ_TEST_LOCAL_INVENTORY")
    digest = os.environ.get("MCQ_TEST_LOCAL_SHA256")
    if not root or not digest:
        pytest.skip("local panel and its trusted inventory digest are required")
    root = Path(root)
    with pytest.raises(ValueError, match="hash differs"):
        pc.load_local_token_records(root, inventory_sha256=pc.V4_INVENTORY_SHA256, public_root=v4_inventory)
    for schema in (None, pc.PREPARED_SCHEMA, pc.V4_PREPARED_SCHEMA, pc._LOCAL_SCHEMA):
        with pytest.raises(ValueError):
            pc.load_token_records(root / "D", schema=schema, long_context_mode="full")

    rows = pc.load_local_token_records(root, inventory_sha256=digest, public_root=v4_inventory)
    assert len({r["id"] for r in rows}) == len(rows)
    assert [r["tranche"] for r in rows] == sorted(r["tranche"] for r in rows)
    for tranche, total in (("D", 500_000), ("E", 300_000)):
        selected = [r for r in rows if r["tranche"] == tranche]
        assert selected[0]["offset"] == 0
        assert {r["component"] for r in selected} == {"local_code", "local_convo"}
        assert sum(len(r["input_ids"]) for r in selected) == total

    # Independently pinned local data must still match the public tokenizer.
    inventory = json.loads((root / "inventory.json").read_bytes())
    (tmp_path / "inputs.json").write_bytes((root / "inputs.json").read_bytes())
    (tmp_path / "D").mkdir()
    manifest = json.loads((root / "D/manifest.json").read_bytes())
    manifest["tokenizer"]["vocab_size"] += 1
    (tmp_path / "D/manifest.json").write_bytes(pc.canonical(manifest))
    inventory["tiers"]["D"]["manifest_sha256"] = pc.sha256_file(tmp_path / "D/manifest.json")
    (tmp_path / "inventory.json").write_bytes(pc.canonical(inventory))
    with pytest.raises(ValueError, match="contract differs"):
        pc.load_local_token_records(tmp_path, inventory_sha256=pc.sha256_file(tmp_path / "inventory.json"),
                                    public_root=v4_inventory)


def _pack_local_tools(root, monkeypatch, fault=None):
    public = _pack_tool_tiers(root, monkeypatch)
    local = root / "local"
    local.mkdir()
    target = "another-panel" if fault == "panel" else pc.V4_INVENTORY_SHA256
    (local / "inputs.json").write_bytes(pc.canonical(dict(inventory=target)))
    inputs = pc.sha256_file(local / "inputs.json")
    tiers = {}
    for name, pair in zip("DE", (public[:2], public[2:4]), strict=True):
        folder = local / name
        folder.mkdir()
        # Reuse the generated tools' messages, distinct from the full public records.
        items = [(f"{name}-{rid}", component, list(pc.canonical(json.loads(bytes(ids))["messages"])))
                 for (rid, _, ids), component in zip(pair, ("local_code", "local_convo"), strict=True)]
        if name == "E" and fault in ("id", "tokens"):
            rid, component, ids = items[0]
            items[0] = (public[-1][0] if fault == "id" else rid, component,
                        public[-1][2] if fault == "tokens" else ids)
        report = _build_split(folder, "calibration", items)
        first, second = report["records"]
        first.update(tranche=name, offset=0)
        second.update(tranche=name, offset=first["tokens"])
        components = {r["component"]: dict(count=1, tokens=r["tokens"]) for r in report["records"]}
        if name == "E" and fault in ("offset", "component", "tranche"):
            second[fault] = dict(offset=0, component="tools", tranche="D")[fault]
        manifest = dict(private=True, schema=pc._LOCAL_SCHEMA, status="passed", through=name,
                        checkpoint="tool-sample", tokenizer=dict(vocab_size=256), inputs_sha256=inputs,
                        flags=dict(add_special_tokens=False), components=components, splits=dict(calibration=report))
        (folder / "manifest.json").write_bytes(pc.canonical(manifest))
        tiers[name] = {k: v for k, v in report.items() if k != "records"}
        tiers[name].update(components=components, manifest_sha256=pc.sha256_file(folder / "manifest.json"))
    monkeypatch.setattr(pc, "_LOCAL_BUDGETS", tuple((k, v["tokens"]) for k, v in tiers.items()))
    inventory = dict(private=True, inputs_sha256=inputs, tiers=tiers)
    (local / "inventory.json").write_bytes(pc.canonical(inventory))
    return local, pc.sha256_file(local / "inventory.json")


def test_local_loader_is_explicit_and_marks_records(tmp_path, monkeypatch):
    local, pin = _pack_local_tools(tmp_path, monkeypatch)
    rows = pc.load_local_token_records(local, inventory_sha256=pin, public_root=tmp_path)
    assert "".join(r["tranche"] for r in rows) == "DDEE"
    assert all(r["local"] is True for r in rows)
    with pytest.raises(ValueError, match="hash differs"):
        pc.load_local_token_records(local, inventory_sha256=pc.V4_INVENTORY_SHA256, public_root=tmp_path)
    with pytest.raises(ValueError, match="requires load_local_token_records"):
        pc.load_token_records(local / "D", schema=pc._LOCAL_SCHEMA)


@pytest.mark.parametrize("fault", ["id", "tokens", "offset", "tranche", "component", "panel"])
def test_local_loader_rejects_repinned_inconsistency(tmp_path, monkeypatch, fault):
    local, pin = _pack_local_tools(tmp_path, monkeypatch, fault)
    error = "another calibration panel" if fault == "panel" else "duplicate or misplaced"
    with pytest.raises(ValueError, match=error):
        pc.load_local_token_records(local, inventory_sha256=pin, public_root=tmp_path)


def test_v5_pinned_whole_calibration(tmp_path, monkeypatch):
    assert pc.V5_COMPONENTS == {"code", "tools", "chat", "structured", "exam", "long_context", "multilingual", "raw"}
    items = _pack_tool_tiers(tmp_path, monkeypatch)
    root = tmp_path / "C"
    path = root / "manifest.json"
    report = json.loads(path.read_bytes())["splits"]["calibration"]
    pins = dict(checkpoint="Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    manifest = dict(schema=pc.V5_PREPARED_SCHEMA, status="passed", **pins, tokenizer=dict(vocab_size=256),
                    **{key: report[key] for key in ("tokens", "records", "sha256")})
    path.write_bytes(pc.canonical(manifest))
    pins["manifest_sha256"] = pc.sha256_file(path)
    with pytest.raises(ValueError, match="components"):
        pc.load_v5_token_records(root, **pins)
    monkeypatch.setattr(pc, "V5_COMPONENTS", {"tools"})
    rows = pc.load_v5_token_records(root, **pins)
    assert [(r["id"], r["component"], r["input_ids"]) for r in rows] == items
    for schema in (None, pc.PREPARED_SCHEMA, pc.V5_PREPARED_SCHEMA):
        with pytest.raises(ValueError):
            pc.load_token_records(root, schema=schema)
    for key, value in (("checkpoint", "zai-org/GLM-5.3-Flash-BF16"), ("revision", pc.V3_PANEL.revision),
                       ("revision", None), ("manifest_sha256", pc.V4_INVENTORY_SHA256)):
        with pytest.raises(ValueError):
            pc.load_v5_token_records(root, **{**pins, key: value})

    def rejects_repinned(corrupted):
        path.write_bytes(pc.canonical(corrupted))
        with pytest.raises(ValueError):
            pc.load_v5_token_records(root, **dict(pins, manifest_sha256=pc.sha256_file(path)))

    for target, key, bad in (("row", "offset", 1), ("row", "split", "heldout"),
                             ("row", "input_ids_sha256", report["sha256"]),
                             ("manifest", "sha256", pins["manifest_sha256"]),
                             ("manifest", "tokens", report["tokens"] - 1),
                             ("manifest", "tokenizer", dict(vocab_size=1))):
        corrupted = deepcopy(manifest)
        (corrupted["records"][0] if target == "row" else corrupted)[key] = bad
        rejects_repinned(corrupted)

    # Validate shape before indexing nested fields or hashing record identities.
    for malformed in (None, [], dict(manifest, tokenizer=[]), dict(manifest, records={}),
                      dict(manifest, sha256=[]), dict(manifest, records=[None])):
        rejects_repinned(malformed)
    for key in manifest:
        rejects_repinned({k: v for k, v in manifest.items() if k != key})
    row = manifest["records"][0]
    for key in ("id", "component", "input_ids_sha256", "offset", "tokens"):
        for bad_row in ({k: v for k, v in row.items() if k != key}, dict(row, **{key: []})):
            rejects_repinned(dict(manifest, records=[bad_row, *manifest["records"][1:]]))
