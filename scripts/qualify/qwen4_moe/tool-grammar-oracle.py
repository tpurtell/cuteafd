#!/usr/bin/env python3
"""Compile Rust API structural tags with the checkpoint-native XGrammar tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
import xgrammar as xgr

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--snapshot", required=True, type=Path)
parser.add_argument("--grammars", required=True, type=Path)
args = parser.parse_args()
for name, digest in {
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tiktoken.model": "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
}.items():
    if hashlib.sha256((args.snapshot / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"wrong official {name}")
tokenizer = AutoTokenizer.from_pretrained(args.snapshot, trust_remote_code=True, local_files_only=True)
info, stops = tokenizer.init_xgrammar()
# Mirror the production native/shared/src/xgrammar_adapter.cc LoadTokenizer
# path using the actual Rust-exported tokenizer document.
document = (args.grammars / "grammar-tokenizer.json").read_text(encoding="utf-8")
data = json.loads(document)
vocab = [""] * info.vocab_size
for text, token in data["model"]["vocab"].items():
    vocab[token] = text
for token in data["added_tokens"]:
    vocab[token["id"]] = token["content"]
metadata = xgr.TokenizerInfo._detect_metadata_from_hf(document)
runtime_info = xgr.TokenizerInfo(vocab, stop_token_ids=[248046, 248044], **metadata)
if runtime_info.decoded_vocab != info.decoded_vocab:
    raise ValueError("native API grammar tokenizer differs from official decoded vocabulary")
if set(runtime_info.special_token_ids) != set(info.special_token_ids):
    raise ValueError(f"native grammar specials {runtime_info.special_token_ids} differ from official {info.special_token_ids}")
print(f"all {info.vocab_size} token byte sequences and special IDs match the official raw vocabulary", flush=True)
compiler = xgr.GrammarCompiler(runtime_info, max_threads=4)
def ids(s, protocol=False):
    return tokenizer.tokenize_segment(s, allow_special=protocol)

close_think, open_call, close_call = (ids(s, True) for s in ("</think>", "<tool_call>", "</tool_call>"))
def call(value, name="weather"):
    return open_call + ids(f"\n<function={name}>\n<parameter=code>\n{value}\n</parameter>\n</function>\n") + close_call

decisions = []
for policy in ("required", "auto", "thinking"):
    grammar = compiler.compile_structural_tag((args.grammars / f"grammar-{policy}.json").read_text(encoding="utf-8"))
    prefix = ids("consider") + close_think if policy == "thinking" else []
    for label, body, expected in [
        ("string", call('"123"'), True), ("utf8", call('"台北"'), True),
        ("two", call('"x"') + call('"y"'), True), ("wrong-type", call("123"), False),
        ("unknown-name", call('"yes"', "other"), False),
        ("ordinary-controls", ids("<tool_call>text</tool_call>"), policy == "auto"),
    ]:
        for eos in [248046, 248044]:
            matcher = xgr.GrammarMatcher(grammar, override_stop_tokens=[248046, 248044])
            accepted = all(matcher.accept_token(i) for i in prefix + body + [eos]) and matcher.is_terminated()
            decisions.append(dict(policy=policy, label=label, ids=prefix + body + [eos], accepted=expected))
            if accepted != expected:
                raise ValueError(f"{policy}/{label}/{eos}: accepted={accepted}, expected={expected}")
    print(f"{policy}: 12 token-level decisions passed", flush=True)

for policy, cases in [
    ("fallback", [("free-value", call("arbitrary text"), True), ("wrong-function", call("arbitrary", "other"), False)]),
    ("additional", [("minimum", call("2"), True), ("below-minimum", call("1"), False), ("wrong-type", call('"3"'), False)]),
    ("pattern", [("upper", call('"OK"'), True), ("lower", call('"ok"'), False)]),
]:
    for label, body, accepted in cases:
        for eos in [248046, 248044]:
            decisions.append(dict(policy=policy, label=label, ids=body + [eos], accepted=accepted))

for policy in ("json", "regex"):
    for text, expected in ([('{"code":"台北"}', True), ('{"code":123}', False)]
                           if policy == "json" else [("OK", True), ("NO", False)]):
        for eos in [248046, 248044]:
            decisions.append(dict(policy=policy, label=text, ids=ids(text) + [eos], accepted=expected))
(args.grammars / "grammar-decisions.json").write_text(json.dumps(decisions), encoding="utf-8")
