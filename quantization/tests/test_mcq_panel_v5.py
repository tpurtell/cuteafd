"""Panel v5 rendering: the reasoning effort in each record's header, per family with its official template.

Tokenizers come from the local HF hub cache; a missing snapshot skips its family.
"""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import panel_corpus as pc
from mcq import panel_v5
from test_mcq_panel_corpus import _require_snapshot

# repo directory, revision, tokenizer subfolder, header with reasoning, header without reasoning
OFFICIAL = {
    "hy4_flash": ("models--tencent--Hy4-flash", "d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959", "",
                  "reasoning_effort:high", "reasoning_effort:no_think"),
    "hy4_1_flash": ("models--tencent--Hy4.1-flash", "0db369642c550cab91645d0c4a6bc1739da2ac0c", "",
                    "reasoning_effort:high", "reasoning_effort:no_think"),
    "hy4": ("models--tencent--Hy4", "c10c0de5b6f850703fb0a90e65d1c32b558b9167", "",
            "reasoning_effort:high", "reasoning_effort:no_think"),
    "inkling2_mini": ("models--thinkingmachines--Inkling-2-Mini", "7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6", "",
                      "Thinking effort level: 0.9<", "Thinking effort level: 0<"),
    "inkling2_small": ("models--thinkingmachines--Inkling-2-Small", "aac974122acd33ddb0d3e1f54433a9c5dd2249ce", "",
                       "Thinking effort level: 0.9<", "Thinking effort level: 0<"),
    "glm5_flash": ("models--zai-org--GLM-5.3-Flash-BF16", "a5b45eb41df6402735dedc900be14a42e8d5e538", "",
                   "Reasoning Effort: High", "Reasoning Effort: High"),
    "glm5": ("models--zai-org--GLM-5.3-BF16", "9d2398f478cab2de883137db3a36ad2c96205e24", "",
             "Reasoning Effort: High", "Reasoning Effort: High"),
    "glm54": ("models--zai-org--GLM-5.4-BF16", "a546af7b525aac32187222e5fcff6a67ed960a08", "",
              "Reasoning Effort: High", "Reasoning Effort: High"),
    "qwen4": ("models--Qwen--Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", "tokenizer-compat",
              "Reasoning effort is set to high.", "Reasoning effort is set to high."),
}
TOOLS = [dict(type="function", function=dict(name="look_up", description="Find a word.", parameters=dict(
    type="object", properties=dict(word=dict(type="string")), required=["word"])))]


def user(text):
    return dict(role="user", content=text)


def answer(text, reasoning=None, **extra):
    return dict(role="assistant", content=text, **({} if reasoning is None else {"reasoning_content": reasoning}), **extra)


CALL = dict(id="call_1", type="function", function=dict(name="look_up", arguments=dict(word="gate")))
RESULT = dict(role="tool", content="A hinged barrier.", name="look_up", tool_call_id="call_1")
DIRECT = [
    dict(id="direct", messages=[user("Name a prime."), answer("Seven.")], tools=[]),
    dict(id="blank", messages=[user("Name a prime."), answer("Seven.", " \n")], tools=[]),
    dict(id="tools", messages=[user("Define gate."), answer("", tool_calls=[CALL]), RESULT, answer("A barrier.")],
         tools=TOOLS),
]
REASONED = [
    dict(id="all", messages=[user("Name a prime."), answer("Seven.", "Seven has no divisors.")], tools=[]),
    # Reasoning only before the last user turn, without tools: the Hy4 template drops it unless told to keep it.
    dict(id="early", messages=[user("Name a prime."), answer("Seven.", "Seven has no divisors."), user("Thanks."),
                               answer("You're welcome.")], tools=[]),
    dict(id="late", messages=[user("Hello."), answer("Hi."), user("Name a prime."),
                              answer("Seven.", "Seven has no divisors.")], tools=[]),
]


@pytest.fixture(params=OFFICIAL)
def official(request):
    from transformers import AutoTokenizer

    repo, revision, subfolder, *headers = OFFICIAL[request.param]
    snapshot = _require_snapshot(repo, revision)
    family = panel_v5.FAMILIES[json.loads((snapshot / "config.json").read_text())["model_type"]]
    return AutoTokenizer.from_pretrained(snapshot / subfolder, local_files_only=True), family, *headers


def test_header_follows_the_answers(official):
    tokenizer, family, reasoned, direct = official
    for record in DIRECT:
        ids, effort = panel_v5.render_record(record, tokenizer, family)
        assert direct in tokenizer.decode(ids) and effort == (family.off or "high"), record["id"]
    for record in REASONED:
        ids, effort = panel_v5.render_record(record, tokenizer, family)
        text = tokenizer.decode(ids)
        assert reasoned in text and "Seven has no divisors." in text and effort == "high", record["id"]
    text = "Plain text.\nNo header."
    assert panel_v5.render_record(dict(id="raw", text=text), tokenizer, family) \
        == (tokenizer.encode(text, add_special_tokens=False), None)


def test_family_without_off_ignores_unknown_effort(official):
    """The GLM templates treat "none" and "no_think" like any unknown effort: there is no "off" to set."""
    tokenizer, family, reasoned, _ = official
    if not reasoned.startswith("Reasoning Effort"):
        pytest.skip("not a GLM template")
    texts = {tokenizer.apply_chat_template(DIRECT[0]["messages"], tokenize=False, reasoning_effort=effort)
             for effort in ("none", "no_think", "off", "unknown")}
    assert family.off is None and len(texts) == 1


class StubTokenizer:
    """Write the effort, or the constant ``fixed``, as the header; drop reasoning when ``drop`` is set."""

    def __init__(self, fixed=None, drop=False):
        self.fixed, self.drop = fixed, drop

    def __len__(self):
        return 256

    def get_vocab(self):
        return {str(i): i for i in range(256)}

    def encode(self, text, add_special_tokens):
        return list(text.encode())

    def decode(self, ids, **_):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, *, reasoning_effort, **_):
        return self.encode("\n".join([self.fixed or reasoning_effort, *(
            ("" if self.drop else m.get("reasoning_content") or "") + m["content"] for m in messages)]), False)


FAMILY = panel_v5.Family(dict(reasoning_effort="high"), "none")


def test_refuses_an_off_value_without_effect_and_dropped_reasoning():
    with pytest.raises(ValueError, match="direct: effort 'none' does not change the rendered header"):
        panel_v5.render_record(DIRECT[0], StubTokenizer(fixed="high"), FAMILY)
    with pytest.raises(ValueError, match="early: the template dropped reasoning"):
        panel_v5.render_record(REASONED[1], StubTokenizer(drop=True), FAMILY)


@pytest.mark.parametrize("off", ["none", None])
def test_prepare(tmp_path, monkeypatch, capsys, off):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: StubTokenizer())
    monkeypatch.setitem(panel_v5.FAMILIES, "stub", FAMILY._replace(off=off))
    source = tmp_path / ("a" * 40)
    source.mkdir()
    (source / "config.json").write_text('{"model_type": "stub"}')
    (source / "tokenizer.json").write_text("{}")
    rows = [dict(DIRECT[0], id=name, component=name) for name in sorted(pc.V5_COMPONENTS - {"raw", "exam"})]
    rows += [dict(REASONED[0], component="exam"), dict(id="raw", component="raw", text="Plain text.")]
    panel = tmp_path / "calibration.jsonl"
    panel.write_text("".join(json.dumps(row) + "\n" for row in rows))
    pins = dict(source_repo="org/stub", panel_sha256=pc.sha256_file(panel))

    manifest = panel_v5.prepare_panel_v5(source, panel, tmp_path / "out", **pins)
    assert manifest.get("reasoning_effort_rows") == (dict(none=6, high=1) if off else None)
    printed = capsys.readouterr().out
    assert ("effort none: 6 rows" in printed and "effort high: 1 rows" in printed) if off else "effort high: 7 rows" in printed
    loaded = pc.load_v5_token_records(tmp_path / "out", checkpoint="org/stub", revision=source.name,
                                      manifest_sha256=pc.sha256_file(tmp_path / "out/manifest.json"))
    assert [r["id"] for r in loaded] == [r["id"] for r in rows]
    assert bytes(loaded[0]["input_ids"]).decode().startswith(off or "high")

    with pytest.raises(ValueError, match="output exists"):
        panel_v5.prepare_panel_v5(source, panel, tmp_path / "out", **pins)
    with pytest.raises(ValueError, match="hash differs"):
        panel_v5.prepare_panel_v5(source, panel, tmp_path / "other", source_repo="org/stub")
    (source / "config.json").write_text('{"model_type": "new_family"}')
    with pytest.raises(ValueError, match="no reasoning setting for model_type 'new_family'"):
        panel_v5.prepare_panel_v5(source, panel, tmp_path / "other", **pins)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a" * 40, "calibration.jsonl", "out"]
