"""A Mistral tekken tokenizer (``tekken.json``, no ``tokenizer.json`` or chat template) for the panel corpus.

The checkpoint renders requests with mistral-common, at the release the engine's tekken goldens were made with
(``scripts/qualify/nemochonk/tekken-goldens.py``, ``adapters/nemochonk.requirements.txt``). ``ChatTokenizer`` is the
interface ``panel_corpus`` renders through (``apply_chat_template``, ``decode``, ``len``); ``RawText`` encodes the
raw-text exl3_standard rows with the same tekken vocabulary (``panel_corpus.pack_exl3_standard``).

A request ending in a user or tool turn is rendered as the vendor's server renders it (mistral-common ``test`` mode;
a Mistral prompt has no separate generation prompt). A whole conversation that ends in an assistant turn is rendered
complete, its final turn closed by ``</s>`` (``finetuning`` mode): mistral-common renders a final assistant turn no
other way.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

MISTRAL_COMMON = "2.0.0rc1"
FILE = "tekken.json"
_ARGUMENTS = frozenset({"tokenize", "add_generation_prompt", "reasoning_effort", "tools", "padding", "truncation",
                        "return_dict"})


def _mistral_common():
    import mistral_common
    if mistral_common.__version__ != MISTRAL_COMMON:
        raise ValueError(f"mistral-common {mistral_common.__version__} is imported; the tekken renderer pins "
                         f"{MISTRAL_COMMON} (quantization/mcq/adapters/nemochonk.requirements.txt)")
    return mistral_common


class ChatTokenizer:
    """The checkpoint's own chat rendering, with the call shape of a Transformers tokenizer's."""

    chat_template = None       # mistral-common renders tools, tool calls and reasoning itself

    def __init__(self, snapshot):
        _mistral_common()
        from mistral_common.protocol.instruct.validator import ValidationMode
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        path = Path(snapshot) / FILE
        self.prompt = MistralTokenizer.from_file(str(path), mode=ValidationMode.test)
        self.complete = MistralTokenizer.from_file(str(path), mode=ValidationMode.finetuning)
        self.raw = self.prompt.instruct_tokenizer.tokenizer

    def __len__(self):
        return self.raw.n_words

    def apply_chat_template(self, messages, **kwargs):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        unknown = kwargs.keys() - _ARGUMENTS
        if unknown or kwargs.get("padding") or kwargs.get("truncation") or kwargs.get("return_dict"):
            raise ValueError(f"the tekken renderer takes no {sorted(unknown) or 'padding, truncation or dict'}")
        complete = messages[-1]["role"] == "assistant"
        if complete and kwargs.get("add_generation_prompt", False):
            raise ValueError("a generation prompt follows a user or tool turn, never a finished assistant turn")
        request = ChatCompletionRequest.from_openai(messages=list(messages), tools=kwargs.get("tools") or None,
                                                    reasoning_effort=kwargs.get("reasoning_effort"))
        tokens = (self.complete if complete else self.prompt).encode_chat_completion(request).tokens
        return list(tokens) if kwargs.get("tokenize", True) else self.decode(tokens)

    def decode(self, ids, skip_special_tokens=False):
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
        policy = SpecialTokenPolicy.IGNORE if skip_special_tokens else SpecialTokenPolicy.KEEP
        return self.prompt.decode(list(ids), policy)


class RawText:
    """Raw text in the tekken vocabulary, with the call shape of the ExLlamaV3 tokenizer the panel's exl3_standard
    packer drives: ``encode(text, add_bos, add_eos)`` as a ``[1, n]`` tensor. Control tokens are never produced from
    text."""

    def __init__(self, snapshot):
        self.file = FILE
        self.tokenizer_sha256 = hashlib.sha256((Path(snapshot) / FILE).read_bytes()).hexdigest()
        self.raw = ChatTokenizer(snapshot).raw
        self.bos_token_id, self.eos_token_id = self.raw.bos_id, self.raw.eos_id
        self.actual_vocab_size = self.raw.n_words

    def encode(self, text, add_bos=False, add_eos=False):
        import torch
        return torch.tensor([self.raw.encode(text, bos=add_bos, eos=add_eos)], dtype=torch.int64)
