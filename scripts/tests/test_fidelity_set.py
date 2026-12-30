"""Lean generated-vs-context provenance contract tests for scripts/bench/fidelity-set.py."""
import importlib.util
import io
import json
import pathlib
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fidelity_set_builder", ROOT / "scripts/bench/fidelity-set.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[(b % 61) + 1 for b in text.encode("latin1", "replace")[::3]])


@pytest.fixture
def fidelity_corpus(tmp_path):
    files = [f"source_{i}.py" for i in range(10)]
    for i, name in enumerate(files):
        (tmp_path / name).write_text(f"# Synthetic module {i}\n" + "value = 1234567890\n" * 384)
    for name in ("scripts/bench/bench-agentic-session.py", "rust/crates/cuteafd-bench/src/panels/quality.rs"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Fixed recipe provenance fixture\n")
    return {"root": tmp_path, "files": files}


class TemplateRenderer:
    @staticmethod
    def message(m):
        text = m.get("reasoning_content", "") + "|" + (m.get("content") or "")
        for call in m.get("tool_calls") or []:
            text += "{" + call["function"]["name"] + ":" + call["function"]["arguments"] + "}"
        return f"<{m['role']}>" + text + f"</{m['role']}>"

    @staticmethod
    def ids(text):
        return [b + 100 for b in text.encode("latin1", "replace")[::4]]

    def render(self, messages, generation=False):
        out = []
        for m in messages:
            head = f"<{m['role']}>"
            out += [7] + self.ids(self.message(m)[len(head):]) if m["role"] == "assistant" else self.ids(self.message(m))
        return out + ([7] if generation else [])

    def conversation_ids(self, body, messages):
        return self.render(messages)


class FakeAPI:
    def __init__(self, generated=40, calls=2, tool_windows=("a", "b", "d", "e")):
        self.renderer, self.generated, self.calls = TemplateRenderer(), generated, calls
        self.tool_windows, self.identity, self.requests = tool_windows, {"text_source": "api"}, []

    def prompt(self, body):
        return {"probe": {"prompt_ids": self.renderer.render(body["messages"], True)}}

    def conversation(self, body, messages):
        return self.renderer.conversation_ids(body, messages)

    def __call__(self, body):
        self.requests.append(body)
        name = body["messages"][0]["content"].split("Fidelity fixture ")[-1][:3]
        own = sum(1 for m in body["messages"] if m["role"] == "tool" and m.get("tool_call_id", "").startswith("c"))
        message = {"role": "assistant", "reasoning_content": "r" * 8, "content": "x" * self.generated}
        if name[0] in self.tool_windows and own < self.calls:
            tool = "list_dir" if body.get("tools") else "bash"
            message["tool_calls"] = [{"id": f"c{own}", "type": "function",
                                      "function": {"name": tool, "arguments": "{\"path\":\".\"}"}}]
        prompt = self.renderer.render(body["messages"], True)
        generated = self.renderer.render(body["messages"] + [message])[len(prompt):]
        return {
            "probe": {"prompt_ids": prompt, "generated": generated, "engine": "api"},
            "content": message["content"],
            "reasoning": message["reasoning_content"],
            "tool_calls": message.get("tool_calls", []),
            "server": {},
        }


class HistoryRewritingAPI(FakeAPI):
    def conversation(self, body, messages):
        rewritten = [dict(m, reasoning_content="") if m["role"] == "assistant" else m for m in messages]
        return self.renderer.conversation_ids(body, rewritten)


def make_api(probe, recipe, corpus, *, family="mistral_large4", arm=None):
    if arm is None:
        arm = {"checkpoint": "test-model", "snapshot_revision": "r", "config_sha256": "c", "tokenizer_sha256": "t"}
    return builder.build_set(
        family=family,
        model=arm["checkpoint"],
        checkpoint=arm["checkpoint"],
        version="t",
        arm=arm,
        tokenizer=FakeTokenizer(),
        probe=probe,
        recipe=recipe,
        **corpus,
        legacy_reference={"schema": "cuteafd.bench.reference/1", "score_from": 64, "tokens": list(range(576))},
        legacy_provenance={"path": "synthetic-test-anchor", "sha256": "b" * 64},
    )


def test_v2_earlier_turns_stay_generated_only_on_exact_prefix(fidelity_corpus):
    probe = FakeAPI(generated=800, calls=2)
    manifest = make_api(probe, "v2", fidelity_corpus)
    e00 = next(w for w in manifest["windows"] if w["id"] == "e00")
    assert e00["provenance"]["earlier_turns_ctx"] == 0
    # Tool results stay ctx: the gen ids are exactly the generated assistant spans.
    assert e00["roles"].count("gen") == sum(t["generated_tokens"] for t in e00["provenance"]["turns"])
    assert e00["roles"][e00["score_from"]:].count("gen") >= 400


def test_v2_trailing_context_marks_ctx_and_falls_back_when_renderer_rewrites_history(fidelity_corpus):
    native = make_api(FakeAPI(generated=30, calls=0), "v2", fidelity_corpus)
    e00_native = next(w for w in native["windows"] if w["id"] == "e00")
    padding = e00_native["provenance"]["trailing_ctx"]
    assert padding > 0
    assert set(e00_native["roles"][-padding:]) == {"ctx"}
    assert native["recipe"]["trailing_context_windows"]["native user turn"] > 0

    rewritten = make_api(HistoryRewritingAPI(generated=30, calls=0), "v2", fidelity_corpus)
    e00_rewritten = next(w for w in rewritten["windows"] if w["id"] == "e00")
    assert e00_rewritten["provenance"]["trailing_context"].startswith("raw repository text")
    counts = rewritten["recipe"]["trailing_context_windows"]
    assert counts["raw repository text (renderer rewrites the scored turn)"] > 0
    assert counts["native user turn"] == 0
    assert rewritten["recipe"]["version"]["sha256"] == native["recipe"]["version"]["sha256"]


def test_repo_files_match_wire_free_recipe_and_exist_on_disk():
    import sys
    ref_dir = str(ROOT / "python/reference")
    if ref_dir not in sys.path:
        sys.path.insert(0, ref_dir)
    from families.qwen4_moe import wire_free_recipe

    assert tuple(builder.REPO_FILES) == wire_free_recipe.ORIGINAL_REPO_FILES
    assert len(builder.REPO_FILES) == len(set(builder.REPO_FILES))
    for path in builder.REPO_FILES:
        resolved = (ROOT / path).resolve()
        assert resolved.is_relative_to(ROOT.resolve()), f"REPO_FILES path escapes repo root: {path}"
        assert resolved.is_file(), f"REPO_FILES entry missing on disk: {path}"


@pytest.fixture(params=["flash", "nano"])
def nemo_arm(request):
    import runpy
    sources = runpy.run_path(str(ROOT / "python/reference/families/nemochonk/sources.py"))
    revision = sources["REVISION" if request.param == "flash" else "NANO_REVISION"]
    checkpoint, params, _ = sources["CHECKPOINTS"][revision]
    pin = dict(checkpoint=checkpoint, snapshot_revision=revision,
               tokenizer_sha256=sources["TEKKEN"], config_sha256=params, tokenizer_kind="tekken")
    arm = dict(**pin, head="bf16",
               activations="family_native", kv="family_native", state="family_native",
               speculation=False, prefix_cache=False, core_view="original")
    return dict(arm, engine_commit="34a5d02735193dfd91428a1613dd7846219e85f3"), pin


def test_nemochonk_v2_rejects_unpinned_engine_and_non_original_view(nemo_arm):
    arm, pin = nemo_arm
    with pytest.raises(ValueError, match="pinned original"):
        builder.NemoChonkProbe("", None, 1, dict(arm, engine_commit=None), pin, 0)
    with pytest.raises(ValueError, match="pinned original"):
        builder.NemoChonkProbe("", None, 1, dict(arm, core_view="k8-compact"), pin, 0)
    for invalid in (-2, 1):
        with pytest.raises(ValueError, match="even B topups"):
            builder.NemoChonkProbe("", None, 1, arm, pin, invalid)


def test_nemochonk_v2_transport(monkeypatch, nemo_arm):
    arm, pin = nemo_arm
    probe = builder.NemoChonkProbe("http://localhost", "test", 1, arm, pin, 12)
    server = dict(family="nemochonk", model=pin["checkpoint"], snapshot=pin["snapshot_revision"],
                  build={"commit": arm["engine_commit"], "dirty": False})
    body = {"messages": [{"role": "user", "content": "Inspect files"}], "max_tokens": 1024}
    requests = []
    generated = [2]

    def transport(request, timeout):
        payload = json.loads(request.data)
        assert payload["spec"]["cold"] and payload["spec"]["no_speculation"]
        requests.append(payload["body"])
        record = dict(payload["spec"], prompt_ids=[1], generated=generated, engine="nemochonk")
        return io.BytesIO(json.dumps(dict(server=server, probe=record)).encode())

    monkeypatch.setattr(builder.urllib.request, "urlopen", transport)
    server["build"]["dirty"] = True
    with pytest.raises(ValueError, match="pinned generation arm"):
        probe(body)
    server["build"]["dirty"] = False
    # Before the first valid response, only the revision pin can catch this.
    server["snapshot"] = arm["engine_commit"]
    with pytest.raises(ValueError, match="pinned generation arm"):
        probe(body)
    server["snapshot"] = pin["snapshot_revision"]
    assert probe(body)["probe"]["generated"] == [2]
    calls = [{"id": cid, "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}
             for cid in ("c2", "c1")]
    messages = [*body["messages"], {"role": "assistant", "tool_calls": calls},
                {"role": "user", "content": "Repository context"}]
    provenance = {}
    assert probe.conversation(body, messages, provenance=provenance) == [1]
    replies = [{"role": "tool", "tool_call_id": cid, "content": builder.V2_TOOL_UNAVAILABLE}
               for cid in ("c2", "c1")]
    assert requests[-1] == {"messages": [*messages[:-1], *replies, messages[-1]], "max_tokens": 1}
    assert provenance["trailing_render_tool_replies"] == {
        "count": 2, "content": builder.V2_TOOL_UNAVAILABLE, "role": "ctx"}
    assert len(messages) == 3 and len(body["messages"]) == 1 and body["max_tokens"] == 1024
    generated = [1]
    assert probe.prompt(body) == {"probe": {"prompt_ids": [1]}}
    with pytest.raises(ValueError, match="without EOS"):
        probe(body)
    generated = [1, 2]
    with pytest.raises(ValueError, match="exceeded max_tokens"):
        probe.prompt(body)
    generated = [2]
    server["settings"] = ["changed"]
    with pytest.raises(ValueError, match="pinned generation arm"):
        probe.prompt(body)


def test_nemochonk_v2_builder_pads_pending_tool_call_as_context(monkeypatch, nemo_arm, fidelity_corpus):
    arm, pin = nemo_arm
    probe = builder.NemoChonkProbe("", None, 1, arm, pin, 0)
    # Leave the last call unanswered at the turn limit. Use the existing
    # renderer for engine responses, keeping the probe's conversation path.
    api = FakeAPI(tool_windows=("e",), calls=builder.V2_MAX_TURNS)
    monkeypatch.setattr(builder.NemoChonkProbe, "__call__",
                        lambda self, body: api.prompt(body) if body["max_tokens"] == 1 else api(body))
    manifest = make_api(probe, "v2", fidelity_corpus, family="nemochonk", arm={**arm, **probe.identity})
    window = next(w for w in manifest["windows"] if w["id"] == "e00")
    provenance = window["provenance"]
    assert provenance["ended_with_tool_calls"]
    assert provenance["trailing_context"] == "native user turn"
    assert provenance["trailing_render_tool_replies"] == {
        "count": 1, "content": builder.V2_TOOL_UNAVAILABLE, "role": "ctx"}
    padding = provenance["trailing_ctx"]
    assert padding > 0
    assert set(window["roles"][-padding:]) == {"ctx"}
