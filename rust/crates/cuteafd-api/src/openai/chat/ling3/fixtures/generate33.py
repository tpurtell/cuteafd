"""Regenerate the Ling-3.3 parallel tool-response oracle with Transformers."""
import hashlib
import json
import sys
from pathlib import Path

import transformers

root = Path(__file__).parent
snapshot = Path(sys.argv[1])
assert snapshot.name == "dc830a57e4d00d675978946b7a48f33115a6af6c"
baseline = json.loads((root / "goldens.json").read_text())
for filename in ("generation_config.json", "tokenizer.json"):
    assert hashlib.sha256((snapshot / filename).read_bytes()).hexdigest() == baseline["files"][filename]
template = (snapshot / "chat_template.jinja").read_text()
assert hashlib.sha256(template.encode()).hexdigest() == "5c9fb177a887e8010f294cfd04dfa31978ce7681fde5482e35a9eda6881bb09c"
(root / "ling33.jinja").write_text(template)
tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_file=str(snapshot / "tokenizer.json"))


def case(name, calls, results, media=None, **kwargs):
    messages = [{"role": "user", "content": "Compare"},
                {"role": "assistant", "content": "", "reasoning_content": "Plan", "tool_calls": [
                    dict({"type": "function", "function": {"name": "get", "arguments": {"n": i}}},
                         **({"id": ident} if ident is not None else {})) for i, ident in enumerate(calls)]}]
    for i, ident in enumerate(results):
        content = str(i)
        if media and i == 0:
            content = [{"type": media}, {"type": "text", "text": content}]
        messages.append(dict(role="tool", content=content, **({"tool_call_id": ident} if ident is not None else {})))
    prompt = tokenizer.apply_chat_template(messages, chat_template=template, add_generation_prompt=True,
                                           tokenize=False, **kwargs)
    return dict(name=name, messages=messages, kwargs=kwargs, tools=[], prompt=prompt)


cases = [
    case("reversed", "ab", "ba"),
    case("integer", [0, 1, 2], [1, 2, 0], enable_thinking=False),
    case("missing", ["a", None], [None, "a"]),
    case("duplicate", "aa", "ba"),
    case("duplicate_result", "ab", "bb"),
    case("image", "ab", "ba", "image"),
    case("video", "ab", "ba", "video"),
]
(root / "ling33.json").write_text(json.dumps(dict(transformers=transformers.__version__, cases=cases),
                                            ensure_ascii=False, indent=2) + "\n")
