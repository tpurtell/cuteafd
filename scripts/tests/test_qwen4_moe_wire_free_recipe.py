"""CPU-only wire-free planning and padding protocol tests; no model output."""
from pathlib import Path
import importlib.util
from types import SimpleNamespace
import copy
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.qwen4_moe import hosted_text as ht, sources, wire_free_recipe as recipe

spec = importlib.util.spec_from_file_location("wire_free_builder_test", ROOT / "scripts/bench/fidelity-set.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def test_exact_fixed_inventory_and_public_corpus():
    assert tuple(builder.REPO_FILES) == recipe.ORIGINAL_REPO_FILES
    for path in builder.REPO_FILES:
        assert (ROOT / path).is_file(), f"REPO_FILES entry missing on disk: {path}"
    assert len(recipe.CASE_IDS) == len(set(recipe.CASE_IDS)) == 53
    assert recipe.CASE_IDS[:26] == tuple(f"a{i:02d}" for i in range(26))
    assert recipe.CASE_IDS[26:38] == tuple(f"b{i:02d}" for i in range(12))
    assert recipe.CASE_IDS[38:44] == tuple(f"d{i:02d}" for i in range(6))
    assert recipe.CASE_IDS[44:] == tuple(f"e{i:02d}" for i in range(9))
    selected, decisions, corpus = recipe.public_source_inventory(ROOT)
    assert [x["path"] for x in decisions] == builder.REPO_FILES
    assert selected == [x["path"] for x in decisions if x["admitted"]]
    assert corpus == "\n\n".join(f"File: {path}\n{(ROOT / path).read_text()}" for path in selected)
    for decision in decisions:
        if decision["admitted"]:
            assert decision["sha256"] == ht.sha((ROOT / decision["path"]).read_bytes())
        else:
            # No rejected-file contents or excerpts in the public B/E corpus.
            assert set(decision) == {"path", "admitted"}
            assert f"File: {decision['path']}\n" not in corpus


@pytest.mark.parametrize("wid,content,status,fenced", [
    ("d00", "", "absent", False),
    ("d01", '{"x":1}', "valid", False),
    ("d02", '{"x":', "invalid-json", False),
    ("d00", '{"x":1,"x":2}', "invalid-json", False),
    ("d01", '{"n":NaN}', "invalid-json", False),
    ("d02", '[]', "not-object", False),
    ("d00", '```json\n{"x":1}\n```', "valid", True),
    ("d00", '```json\n{"x":1}', "invalid-json", True),
    ("d03", '{"name":"read_file","arguments":{"path":"README.md","start_line":1}}', "valid", False),
    ("d03", '{"name":"read_file","arguments":{"path":"README.md","start_line":true}}', "invalid-tool-selection", False),
    ("d04", '{"name":"read_file","arguments":{"path":"README.md","start_line":1.0}}', "invalid-tool-selection", False),
    ("d05", '{"name":"read_file","arguments":{"path":"README.md","start_line":0}}', "invalid-tool-selection", False),
    ("d03", '{"name":"read_file","arguments":{}}', "invalid-tool-selection", False),
    ("d04", '{"name":"list_dir","arguments":{"path":".","additional":"no"}}', "invalid-tool-selection", False),
    ("d05", '{"name":"unknown","arguments":{}}', "invalid-tool-selection", False),
    ("d03", '{"tool":"list_dir","arguments":{"path":"."}}', "invalid-tool-selection", False),
])
def test_d_json_is_read_only_provenance(wid, content, status, fenced):
    result = recipe.json_validity(wid, content, recipe.tool_schemas())
    assert result == {"status": status, "markdown_fenced": fenced, "valid": status == "valid"}


def test_standard_v2_padding_preserves_full_prefix_and_marks_only_tail(monkeypatch):
    # Protocol-only ids, not a golden or reference. The stub isolates the
    # exact native-tail comparison from model behavior.
    monkeypatch.setattr(recipe, "public_source_inventory", lambda root: ([], [], "public fixture"))
    prefix = [7, 12]
    request = {"messages": [{"role": "user", "content": "question"}]}
    message = {"role": "assistant", "content": "reply", "reasoning_content": "why"}
    seen = []

    class Renderer:
        tokenizer = SimpleNamespace()
        def conversation_ids(self, body, messages):
            seen.append((body, messages))
            return prefix + [31, 43, 47]
    tail, kind = recipe.padding_tail(Renderer(), request, message, prefix, 2)
    assert tail == [31, 43] and kind == "native user turn"
    assert seen == [(request, [*request["messages"], message, {"role": "user", "content": "public fixture"}])]
    assert prefix == [7, 12]
    # Rewrites fail the native prefix comparison; use only plain public corpus.
    Renderer.conversation_ids = lambda self, body, messages: [999] + prefix
    monkeypatch.setattr(recipe, "token_ids", lambda tokenizer, text: [99, 101, 103])
    assert recipe.padding_tail(Renderer(), request, message, prefix, 2) == (
        [99, 101], "raw repository text (renderer rewrites the scored turn)")
    with pytest.raises(ValueError, match="shorter"):
        recipe.padding_tail(Renderer(), request, message, prefix, 4)
    with pytest.raises(ValueError, match="tool turn"):
        recipe.padding_tail(Renderer(), request, {**message, "tool_calls": [{}]}, prefix, 2)
    for bad in (0, -1, 513, True):
        with pytest.raises(ValueError, match="invalid"):
            recipe.padding_tail(Renderer(), request, message, prefix, bad)


def test_sealed_plan_deterministic_order_guard(monkeypatch):
    # Isolate the precommit file comparison from the full native tokenizer job.
    generic = {"model": sources.CHECKPOINT, "messages": [{"role": "user", "content": "public fixture"}],
               "temperature": 0, "seed": 0, "max_tokens": 1024, "reasoning_effort": "high", "stream": False}
    wire = ht.public_wire(ht.resolved_request(generic, recipe.ROUTE_PREVIEW))
    plan = {"manifest": {"cases": [{"ordered_request_sha256": ht.sha(wire)}]}, "bodies": [generic]}
    monkeypatch.setattr(ht, "validate_policy", lambda policy: None)
    monkeypatch.setattr(ht, "validate_deviation_manifest", lambda manifest, policy: None, raising=False)
    monkeypatch.setattr(recipe, "prepare", lambda *args: plan)
    assert builder.verify_wire_free_plan(copy.deepcopy(plan), None, {}, recipe.ROUTE_PREVIEW) == plan
    bad = copy.deepcopy(plan)
    body = bad["bodies"][0]
    # Same logical body with a different ordered wire must not replay.
    body["model"] = body.pop("model")
    with pytest.raises(ValueError, match="deterministic local recipe"):
        builder.verify_wire_free_plan(bad, None, {}, recipe.ROUTE_PREVIEW)
    with pytest.raises(ValueError, match="actual policy differs"):
        builder.verify_wire_free_plan(plan, None, {}, {**recipe.ROUTE_PREVIEW, "provider_slug": "other"})


def test_precommit_cli_cannot_accept_key_or_http(tmp_path):
    with pytest.raises(SystemExit):
        builder.main(["--qwen4-moe-wire-free-precommit", str(tmp_path / "plan"), "--snapshot", str(tmp_path),
                      "--qwen4-moe-hosted-live"])
    assert not (tmp_path / "plan").exists()
