"""Own-text generation backends for the fixed fidelity recipe, not hardware drivers."""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time
import urllib.error
import urllib.parse
import urllib.request

from fidelity_windows import canonical


def qwen4_native(tokenizer):
    files = (getattr(tokenizer, "_fidelity_identity", None) or {}).get("tokenizer_files", {})
    return (hasattr(tokenizer, "tokenize_segment")
            and {"encoding_qwen4.py", "tokenization_qwen4.py"} <= set(files))


def token_ids(tokenizer, text):
    # Plain corpus/code is data, not a chat protocol. Qwen4's native encode
    # defaults to interpreting literal control strings as special IDs.
    if qwen4_native(tokenizer):
        return list(tokenizer.tokenize_segment(text, allow_special=False))
    encoded = (tokenizer.encode(text) if getattr(tokenizer, "_fidelity_identity", None)
               else tokenizer.encode(text, add_special_tokens=False))
    return encoded.ids if hasattr(encoded, "ids") else list(encoded)


def normalized_messages(messages):
    messages = copy.deepcopy(messages)
    for message in messages:
        for call in message.get("tool_calls", []):
            function = call.get("function", call)
            if isinstance(function.get("arguments"), str):
                try:
                    function["arguments"] = json.loads(function["arguments"])
                except json.JSONDecodeError:
                    pass  # A length-cut call keeps the provider's exact partial text.
    return messages


def valid_arguments(call):
    arguments = (call.get("function") or {}).get("arguments")
    if not isinstance(arguments, str):
        return True
    try:
        json.loads(arguments)
        return True
    except json.JSONDecodeError:
        return False


class ChatRenderer:
    def __init__(self, tokenizer, template_date=None, template_kwargs=None):
        self.tokenizer = tokenizer
        # Fixed template variables for checkpoints whose template defaults differ between
        # tokenizer_config.json and chat_template.jinja (Ling: enable_thinking).
        self.template_kwargs = dict(template_kwargs or {})
        # Templates that print a "current date" (Muse Spark: strftime_now) render the
        # provider's request date; pin it so local re-renders are date-independent.
        self.template_date = template_date
        self.native = getattr(tokenizer, "_fidelity_identity", None)
        self.encoder = getattr(tokenizer, "_fidelity_encode_messages", None)
        self.prompt_tokenizer = getattr(tokenizer, "_fidelity_tokenize_prompt", None)
        self.segment_renderer = getattr(tokenizer, "_fidelity_render_chat", None)
        if template_date is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", template_date):
            raise ValueError("template date must be YYYY-MM-DD")
        if self.encoder or self.segment_renderer:
            self.identity = tokenizer._fidelity_chat_identity
        elif self.native:
            self.identity = {**self.native, "chat_template_kind": "checkpoint_python",
                             "chat_template_sha256": self.native["tokenizer_sha256"]}
            if qwen4_native(tokenizer):
                self.identity["template_kwargs"] = {"preserve_thinking": True}
        else:
            template = tokenizer.get_chat_template()
            if not template:
                raise ValueError("generation requires the checkpoint's own chat template")
            self.identity = {"chat_template_sha256": hashlib.sha256(template.encode()).hexdigest()}
            if template_date is not None and re.search(r"\bcurrent_date\b", template):
                self.identity["template_current_date"] = template_date
            if self.template_kwargs:
                self.identity["template_kwargs"] = self.template_kwargs

    def template_options(self, body):
        effort = body.get("reasoning_effort")
        nested = (body.get("reasoning") or {}).get("effort")
        if effort is not None and nested is not None and effort != nested:
            raise ValueError("conflicting reasoning efforts in generation request")
        effort = nested if nested is not None else effort
        if qwen4_native(self.tokenizer):
            options = {"preserve_thinking": True}
            if effort is not None:
                if effort not in ("xhigh", "high", "low", "off"):
                    raise ValueError("unsupported Qwen4 reasoning effort")
                options["reasoning_effort"] = effort
            if body.get("thinking", {}).get("type") == "disabled":
                if effort not in (None, "off"):
                    raise ValueError("conflicting Qwen4 thinking controls")
                options["enable_thinking"] = False
            return options
        if self.native:
            return {"thinking_effort": effort} if effort is not None else {}
        if self.encoder or self.segment_renderer:
            # Checkpoint encoders take effort/thinking directly in render(); no Jinja options.
            return {}
        template = self.tokenizer.get_chat_template()
        options = {key: effort for key in ("thinking_effort", "reasoning_effort")
                   if effort is not None and re.search(r"\b" + key + r"\b", template)}
        if self.template_date is not None and re.search(r"\bcurrent_date\b", template):
            options["current_date"] = self.template_date
        options.update(self.template_kwargs)
        if body.get("response_format") is not None and re.search(r"\bresponse_format\b", template):
            # Templates that render the response format (Mistral [MODEL_SETTINGS]) must
            # see it, as the provider's own renderer does.
            options["response_format"] = body["response_format"]
        return options

    def _render_segments(self, body, messages, *, add_generation_prompt):
        effort = (body.get("reasoning") or {}).get("effort") or body.get("reasoning_effort") or "high"
        enable_thinking = body.get("thinking", {}).get("type") != "disabled"
        return self.segment_renderer(
            normalized_messages(messages),
            tools=body.get("tools"),
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=effort,
        )

    def render(self, body, assistant=None):
        messages = normalized_messages(body["messages"])
        if assistant is not None:
            messages += normalized_messages([assistant])
        if self.segment_renderer:
            return self._render_segments(body, messages, add_generation_prompt=assistant is None).text
        if self.encoder:
            if body.get("tools"):
                if not messages or messages[0]["role"] != "system":
                    messages.insert(0, {"role": "system", "content": ""})
                messages[0]["tools"] = copy.deepcopy(body["tools"])
            mode = "chat" if body.get("thinking", {}).get("type") == "disabled" else "thinking"
            # Preserve 1017/1214 fidelity-recipe rendering:
            # - response_format is intentionally omitted here because EngineClient.generate
            #   drops response_format on the wire (window prompts carry their own JSON
            #   instruction), whereas the live OpenAI server renders a Response Format section.
            # - reasoning_effort defaults to official encoding.py's "high" (75; the live server
            #   maps named "high" to 50). Windows carry explicit prompt_ids, so KL is unaffected.
            return self.encoder(messages, thinking_mode=mode,
                                reasoning_effort=body.get("reasoning_effort", "high"))
        return self.tokenizer.apply_chat_template(
            messages, tools=body.get("tools"), tokenize=False,
            add_generation_prompt=assistant is None, **self.template_options(body))

    def _encode_prompt(self, rendered):
        if self.prompt_tokenizer is not None:
            return list(self.prompt_tokenizer(rendered, self.tokenizer))
        return token_ids(self.tokenizer, rendered)

    def conversation_ids(self, body, messages):
        """Render a full conversation (no generation prompt) to checkpoint token ids."""
        rendered = copy.deepcopy(body)
        rendered["messages"] = messages
        if self.segment_renderer:
            chat = self._render_segments(rendered, messages, add_generation_prompt=False)
            ids = self.tokenizer.encode_segments(chat.segments)
            if self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != chat.text:
                raise ValueError("conversation does not re-tokenize losslessly")
            return ids
        if self.native:
            options = self.template_options(rendered)
            conversation = normalized_messages(messages)
            ids = list(self.tokenizer.apply_chat_template(
                conversation, tools=body.get("tools"), tokenize=True,
                add_generation_prompt=False, **options))
            text = self.tokenizer.apply_chat_template(
                conversation, tools=body.get("tools"), tokenize=False,
                add_generation_prompt=False, **options)
            if self.tokenizer.decode(ids) != text:
                raise ValueError("conversation does not re-tokenize losslessly")
            return ids
        if self.encoder:
            text = self.render(rendered)
            ids = self._encode_prompt(text)
            if self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
                raise ValueError("conversation does not re-tokenize losslessly")
            return ids
        text = self.tokenizer.apply_chat_template(
            normalized_messages(messages), tools=body.get("tools"), tokenize=False,
            add_generation_prompt=False, **self.template_options(rendered))
        ids = token_ids(self.tokenizer, text)
        if self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError("conversation does not re-tokenize losslessly")
        return ids

    def prompt(self, body):
        if self.segment_renderer:
            chat = self._render_segments(body, body["messages"], add_generation_prompt=True)
            return self.tokenizer.encode_segments(chat.segments)
        if self.native:
            return list(self.tokenizer.apply_chat_template(
                normalized_messages(body["messages"]), tools=body.get("tools"),
                tokenize=True, add_generation_prompt=True, **self.template_options(body)))
        if self.encoder:
            return self._encode_prompt(self.render(body))
        return token_ids(self.tokenizer, self.render(body))

    def completion(self, body, assistant):
        prompt, full = self.render(body), self.render(body, assistant)
        if not full.startswith(prompt):
            raise ValueError("checkpoint template rewrites the generation prefix; cannot reconstruct API span")
        text = full[len(prompt):]
        prompt_ids = self.prompt(body)
        if self.segment_renderer:
            chat = self._render_segments(body, body["messages"] + [assistant], add_generation_prompt=False)
            full_ids = self.tokenizer.encode_segments(chat.segments)
            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError("checkpoint tokenizer rewrites the generation prefix")
            generated = full_ids[len(prompt_ids):]
        elif self.native:
            full_ids = list(self.tokenizer.apply_chat_template(
                normalized_messages(body["messages"] + [assistant]), tools=body.get("tools"),
                tokenize=True, add_generation_prompt=False, **self.template_options(body)))
            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError("checkpoint tokenizer rewrites the generation prefix")
            generated = full_ids[len(prompt_ids):]
        elif self.prompt_tokenizer:
            full_ids = self._encode_prompt(full)
            if full_ids[:len(prompt_ids)] != prompt_ids:
                raise ValueError("checkpoint tokenizer rewrites the generation prefix")
            generated = full_ids[len(prompt_ids):]
        else:
            full_ids = token_ids(self.tokenizer, full)
            generated = token_ids(self.tokenizer, text)
        decoded = (self.tokenizer.decode(generated) if self.native else
                   self.tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        if decoded != text:
            raise ValueError("generated span does not re-tokenize losslessly")
        # Do not accept a token crossing the conditioning/generated boundary.
        if full_ids != prompt_ids + generated:
            raise ValueError("generated span crosses the prompt token boundary")
        return generated


class ResponseCache:
    def __init__(self, directory, identity):
        self.directory, self.identity = Path(directory), identity
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    def binding_key(self, binding):
        backend = binding["backend"]
        if backend.get("text_source") == "api":
            # Hosted responses depend on wire inputs, not local rendering code.
            request = binding["request"]
            key = {"endpoint": backend["endpoint"], "model": request["model"],
                   "provider": request.get("provider"), "request": request}
            if backend.get("wire_order", "sorted") != "sorted":
                # Key order on the wire is a provider input (tojson templates render it).
                key["wire_order"] = backend["wire_order"]
            return key
        return binding

    def find(self, body):
        binding = {"backend": self.identity, "request": body}
        expected = self.binding_key(binding)
        path = self.directory / (hashlib.sha256(canonical(expected)).hexdigest() + ".json")
        candidates = [path] if path.exists() else []
        if self.identity.get("text_source") == "api" and not candidates:
            # Read old source-bound records in place; never rewrite their dates or hashes.
            candidates = sorted(self.directory.glob("*.json"))
        for candidate in candidates:
            record = json.loads(candidate.read_bytes())
            if self.binding_key(record["binding"]) == expected:
                return record
            if candidate == path:
                raise ValueError("cached generation binding mismatch")
        return None

    def get(self, body, generate):
        binding = {"backend": self.identity, "request": body}
        key = hashlib.sha256(canonical(self.binding_key(binding))).hexdigest()
        path = self.directory / (key + ".json")
        record = self.find(body)
        if record is not None:
            return record
        response = generate()
        record = {"binding": binding, "response": response,
                  "date": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        # A killed write cannot become a valid cached response. Never persist a key/header.
        temporary = path.with_suffix(f".{os.getpid()}.pending")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as output:
            output.write(canonical(record) + b"\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
        return record


class TextGenerator:
    def __init__(self, renderer, cache, *, checkpoint, family, identity):
        self.renderer, self.checkpoint, self.family = renderer, checkpoint, family
        self.identity = {**identity, **renderer.identity, "checkpoint": checkpoint}
        self.cache = ResponseCache(cache, self.identity)

    def prompt(self, body):
        return {"probe": {"prompt_ids": self.renderer.prompt(body)}}

    def conversation(self, body, messages):
        """Full conversation ids rendered exactly as this backend renders its prompts."""
        return self.renderer.conversation_ids(body, messages)

    def result(self, body, generated, message, provenance):
        if not generated:
            raise ValueError("backend returned no generated tokens")
        return {"probe": {"prompt_ids": self.renderer.prompt(body), "generated": generated,
                          "engine": self.identity["text_source"]},
                "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
                "content": message.get("content") or "", "tool_calls": message.get("tool_calls") or [],
                "server": {"model": self.checkpoint, "family": self.family, **self.identity},
                "generation_provenance": provenance}


class APIClient(TextGenerator):
    def __init__(self, renderer, cache, *, checkpoint, family, base, model, key_file,
                 timeout=1800, retries=4, extra_body=None, identity=None, wire_order="request"):
        if wire_order not in ("request", "sorted"):
            raise ValueError("wire order must be request or sorted")
        self.wire_order = wire_order
        parts = urllib.parse.urlsplit(base)
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("API base must not contain credentials, query or fragment")
        if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1")):
            raise ValueError("API generation requires HTTPS (except a local test server)")
        self.endpoint = base.rstrip("/") + "/chat/completions"
        self.model, self.key_file = model, Path(key_file)
        self.timeout, self.retries, self.extra_body = timeout, retries, extra_body or {}
        if set(self.extra_body) & {"model", "messages", "temperature", "max_tokens", "stream", "tools"}:
            raise ValueError("API options may not override the fixed generation recipe")
        super().__init__(renderer, cache, checkpoint=checkpoint, family=family,
                         identity={**(identity or {}), "text_source": "api", "endpoint": self.endpoint, "model_id": model,
                                   **({"wire_order": wire_order} if wire_order != "sorted" else {})})

    def wire_bytes(self, body):
        # Providers render tools/messages in the order received; send what we render.
        return (canonical(body) if self.wire_order == "sorted"
                else json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())

    def decode_response(self, response):
        return json.load(response)

    def request(self, body):
        if stat.S_IMODE(self.key_file.stat().st_mode) != 0o600:
            raise ValueError("API key file must have mode 0600")
        key = self.key_file.read_text().strip()
        if not key:
            raise ValueError("empty API key file")
        payload = self.wire_bytes(body)
        request = urllib.request.Request(self.endpoint, payload,
            {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return self.decode_response(response)
            except urllib.error.HTTPError as error:
                error.close()
                if error.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    # Providers can echo credentials/request text in error bodies.
                    raise ValueError(f"generation API HTTP {error.code}") from None
                time.sleep(min(60, 2 ** attempt))
        raise AssertionError("unreachable")

    def resolved_request(self, body):
        request = copy.deepcopy(body)
        request["model"] = self.model
        request.update(self.extra_body)
        explicit_effort = (self.family in ("inkling2", "inkling2_mini", "ernie55_flash")
            and (request.get("reasoning") or {}).get("effort") is not None)
        if explicit_effort:
            request.pop("reasoning_effort", None)
        record = self.cache.find(request)
        if (record is None and not explicit_effort
                and urllib.parse.urlsplit(self.endpoint).hostname == "openrouter.ai"):
            # Reuse old exact requests first; budget only newly purchased responses.
            reasoning_options = copy.deepcopy(request.get("reasoning") or {})
            reasoning_options.pop("effort", None)
            reasoning_options["max_tokens"] = body["max_tokens"]
            request["reasoning"] = reasoning_options
            request.pop("reasoning_effort", None)
            record = self.cache.find(request)
        return request, record

    def cut_completion(self, body, message):
        """Reconstructible prefix of a turn cut inside a tool call's arguments.

        The partial arguments cannot be rendered exactly, so keep the calls before
        the cut and stop where a render with the cut call omitted and a render with
        a complete placeholder call first diverge: everything before that point is
        identical model text in both, nothing after it is claimed.
        """
        calls = message["tool_calls"]
        first = next(i for i, call in enumerate(calls) if not valid_arguments(call))
        kept = {**message, "tool_calls": calls[:first]}
        if not kept["tool_calls"]:
            kept.pop("tool_calls")
        placeholder = copy.deepcopy(calls[first])
        placeholder["function"]["arguments"] = "{}"
        probe = {**message, "tool_calls": calls[:first] + [placeholder]}
        if not kept.get("content") and not kept.get("reasoning_content") and "tool_calls" not in kept:
            kept["content"] = ""
        prompt = self.renderer.prompt(body)
        renders = []
        for candidate in (kept, probe):
            try:
                renders.append(self.renderer.completion(body, candidate))
            except ValueError:
                renders.append(None)
        if renders[1] is None:
            raise ValueError("cut tool call cannot be bounded by a placeholder render")
        if renders[0] is None:
            renders[0] = []
        common = 0
        for left, right in zip(renders[0], renders[1]):
            if left != right:
                break
            common += 1
        if not common or not prompt:
            raise ValueError("cut tool-call turn has no reconstructible prefix")
        return renders[1][:common]

    def rendering_body(self, request):
        rendered = copy.deepcopy(request)
        if self.family in ("kimi_k3", "kimi_k31") and not (request.get("reasoning_effort")
                or (request.get("reasoning") or {}).get("effort")):
            # Official K3 API docs and native template both default to max.
            rendered["reasoning_effort"] = "max"
        return rendered

    def conversation(self, body, messages):
        lookup = copy.deepcopy(body)
        lookup["max_tokens"] = 1024
        request, _ = self.resolved_request(lookup)
        return self.renderer.conversation_ids(self.rendering_body(request), messages)

    def prompt(self, body):
        lookup = copy.deepcopy(body)
        if lookup.get("max_tokens") == 1:
            # The fixed recipe sizes locally before its 1024-token cached call.
            lookup["max_tokens"] = 1024
        request, _ = self.resolved_request(lookup)
        return super().prompt(self.rendering_body(request))

    def __call__(self, body):
        request, record = self.resolved_request(body)
        if record is None:
            record = self.cache.get(request, lambda: self.request(request))
        cached = record["binding"]["request"]
        # Cached records are canonical (sorted-key) JSON; templates that serialize
        # tools or messages with tojson must see the caller's original key order.
        ordered = {**cached, **{key: copy.deepcopy(request[key]) for key in ("messages", "tools")
                                if key in request and request[key] == cached.get(key)}}
        rendered_body = self.rendering_body(ordered)
        raw = record["response"]
        pinned = self.renderer.identity.get("template_current_date")
        if pinned is not None and record["date"][:10] != pinned:
            # The provider rendered its own date; a different day is a different prompt.
            raise ValueError(f"cached response date {record['date'][:10]} differs from template date {pinned}")
        if raw.get("error") or not raw.get("choices"):
            raise ValueError("API returned an error or no choices (raw response cached)")
        choice = raw["choices"][0]
        message = copy.deepcopy(choice["message"])
        message["role"] = "assistant"
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        message["reasoning_content"] = reasoning
        if not message.get("content") and not reasoning and not message.get("tool_calls"):
            raise ValueError("API returned no accessible text or tool calls")
        cut = [call for call in message.get("tool_calls") or [] if not valid_arguments(call)]
        if cut:
            generated_full = self.cut_completion(rendered_body, message)
        else:
            generated_full = self.renderer.completion(rendered_body, message)
        generated = generated_full[:body["max_tokens"]]
        visible_message = message
        if len(generated) < len(generated_full) or not all(
                valid_arguments(call) for call in message.get("tool_calls") or []):
            # A cut response is unfinished; never execute calls from its discarded suffix.
            visible_message = {**message, "tool_calls": []}
        return self.result(rendered_body, generated, visible_message, {
            **self.identity, "date": record["date"], "provider": raw.get("provider"),
            "rendered_reasoning": {"template_options": self.renderer.template_options(rendered_body),
                "source": "documented Kimi K3 provider default max" if self.family in ("kimi_k3", "kimi_k31")
                    and rendered_body != record["binding"]["request"]
                    else "local template pin, not sent to the provider" if self.renderer.template_kwargs
                    else "cached wire request"},
            "response_model": raw.get("model"), "response_id": raw.get("id"),
            "usage": raw.get("usage"), "finish_reason": choice.get("finish_reason"),
            "reasoning_content": reasoning, "content": message.get("content") or "",
            "tool_calls": message.get("tool_calls") or [],
            "recipe_options": {k: v for k, v in record["binding"]["request"].items()
                               if k in self.extra_body or k == "reasoning"},
            "cached_generator_sha256": record["binding"]["backend"].get("generator_sha256"),
            "current_generator_sha256": self.identity.get("generator_sha256"),
            "raw_response_sha256": hashlib.sha256(canonical(raw)).hexdigest(),
            "generated_ids_full": len(generated_full), "generated_ids_kept": len(generated),
            "reconstructed_tokens": len(generated), "retokenization": "lossless full completion; checkpoint chat template; recipe ID prefix"})


class EngineClient(TextGenerator):
    """Greedy text from our engine serving the official checkpoint (bench probe).

    The prompt is rendered locally exactly as for the API backend and sent as
    ``prompt_ids``; the engine returns the generated ids, which are kept verbatim.
    The assistant message for tool execution and history comes from the
    checkpoint's own completion parser; it must re-render to exactly those ids,
    else the turn is treated as unfinished (no calls executed).
    """

    def __init__(self, renderer, cache, *, checkpoint, family, base, token, identity, timeout=1800):
        parts = urllib.parse.urlsplit(base)
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("engine base must not contain credentials, query or fragment")
        self.url, self.token, self.timeout = base.rstrip("/") + "/v1/bench/probe", token, timeout
        self.parse = getattr(renderer.tokenizer, "_fidelity_parse_completion", None)
        if self.parse is None:
            raise ValueError("engine generation needs the checkpoint's own completion parser")
        super().__init__(renderer, cache, checkpoint=checkpoint, family=family,
                         identity={**identity, "text_source": "engine", "do_sample": False})

    def generate(self, body, prompt_ids):
        spec = {"cold": True, "no_speculation": True, "prompt_ids": prompt_ids,
                "output_dependent": True, "record_rows": 0, "top_k": 1}
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["x-cuteafd-bench"] = self.token
            headers["Authorization"] = "Bearer " + self.token
        # The engine samples nothing and applies no provider JSON mode; the window prompt
        # itself asks for JSON (as in the staged API set, where response_format was dropped).
        wire = {k: v for k, v in body.items() if k not in ("seed", "response_format")}
        wire["temperature"] = 0
        request = urllib.request.Request(self.url, canonical({"body": wire, "spec": spec}), headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            chat = json.load(response)
        record = chat.get("probe") or {}
        if record.get("error") or not record.get("generated") or record.get("prompt_ids") != prompt_ids:
            raise ValueError("engine did not run the given prompt ids or returned no tokens")
        if not record.get("cold") or not record.get("no_speculation") or record.get("cached_tokens", 0):
            raise ValueError("engine generation must be cold and speculation-free")
        server = chat.get("server", {})
        for setting in server.get("settings", []) if isinstance(server.get("settings"), list) else []:
            if (setting.get("name") in ("CUTEAFD_V41_FP8_HEAD", "fp8-head")
                    and str(setting.get("value")).lower() not in ("off", "false", "0", "none", "bf16")):
                raise ValueError("engine reports an enabled FP8 head, not the checkpoint-precision arm")
        return {"generated": record["generated"], "engine": record.get("engine"), "server": server}

    def __call__(self, body):
        rendered = self.rendering_body(body) if hasattr(self, "rendering_body") else body
        prompt_ids = self.renderer.prompt(rendered)
        record = self.cache.get({**body, "prompt_ids_sha256": hashlib.sha256(canonical(prompt_ids)).hexdigest()},
                                lambda: self.generate(body, prompt_ids))
        generated = list(record["response"]["generated"])[:body["max_tokens"]]
        text = self.renderer.tokenizer.decode(generated, skip_special_tokens=False)
        mode = "chat" if body.get("thinking", {}).get("type") == "disabled" else "thinking"
        message, finished = {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": []}, False
        try:
            message = self.parse(text, mode)
            for k, call in enumerate(message.get("tool_calls") or []):
                # The checkpoint format has no call ids; tool results pair by position.
                call.setdefault("id", f"call_{len(body['messages'])}_{k}")
                call.setdefault("type", "function")
            finished = self.renderer.completion(rendered, message) == generated
        except (AssertionError, ValueError, KeyError):
            pass
        if not finished:
            # A length cut or an unparsed turn: keep the exact ids, never execute calls.
            prefix = text.split("</think>", 1)
            message = {"role": "assistant", "content": "", "tool_calls": [],
                       "reasoning_content": prefix[0] if len(prefix) == 1 else prefix[0]}
        return self.result(rendered, generated, message, {
            **self.identity, "date": record["date"], "engine": record["response"].get("engine"),
            "engine_server": record["response"].get("server", {}),
            "finished_turn": finished, "generated_ids": len(generated),
            "reasoning_content": message.get("reasoning_content", ""), "content": message.get("content", ""),
            "tool_calls": message.get("tool_calls") or [],
            "raw_response_sha256": hashlib.sha256(canonical(record["response"])).hexdigest(),
            "retokenization": "none: engine ids kept verbatim; checkpoint parser re-render checked"})

    def rendering_body(self, body):
        return copy.deepcopy(body)

    def conversation(self, body, messages):
        return self.renderer.conversation_ids(self.rendering_body(body), messages)


def parse_qwen_response(text, tools, *, thinking_prefix=False):
    """Parse the checkpoint's Qwen XML envelope; the fixture validates and executes calls."""
    reasoning = ""
    if "</think>" in text:
        reasoning, text = text.split("</think>", 1)
        reasoning = reasoning.removeprefix("<think>").strip()
    elif thinking_prefix:
        return {"role": "assistant", "reasoning_content": text, "content": "", "tool_calls": []}
    calls = []
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools or []}
    for index, match in enumerate(re.finditer(r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", text, re.S)):
        name, parameters = match.groups()
        arguments = {}
        for key, value in re.findall(r"<parameter=([^>]+)>(.*?)</parameter>", parameters, re.S):
            value = value.strip("\n")
            kind = schemas.get(name, {}).get("properties", {}).get(key, {}).get("type")
            if kind != "string":
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass  # Retain bad arguments for the fixture runner's normal error path.
            arguments[key] = value
        calls.append({"id": f"call_{index}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(arguments)}})
    content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    return {"role": "assistant", "reasoning_content": reasoning, "content": content, "tool_calls": calls}


def parse_muse_glimmer_response(text, tools):
    """Parse Muse-Glimmer channel blocks (to=self / commentary / user / ATEM tool calls)."""
    import html

    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools or []}
    reasoning_parts, content_parts, calls = [], [], []
    segments = [seg for seg in text.split("<|start|>assistant") if seg]
    for seg in segments:
        match = re.match(r"^\s*to=([^\n]+?)<\|message\|>(.*)$", seg, re.S)
        if not match:
            continue
        recipient, body = match.group(1).strip(), match.group(2)
        for stop in ("<|eot|>", "<|eom|>", "<|end_of_text|>"):
            body = body.removesuffix(stop)
        if recipient == "self":
            reasoning_parts.append(body)
        elif recipient in ("user", "commentary"):
            content_parts.append(body)
        else:
            for invoke in re.finditer(
                r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', body, re.S
            ):
                name = html.unescape(invoke.group(1))
                parameters = invoke.group(2)
                arguments = {}
                for raw_key, raw_val in re.findall(
                    r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', parameters, re.S
                ):
                    key = html.unescape(raw_key)
                    kind = schemas.get(name, {}).get("properties", {}).get(key, {}).get("type")
                    value = raw_val
                    if kind != "string":
                        try:
                            value = json.loads(raw_val)
                        except json.JSONDecodeError:
                            pass
                    arguments[key] = value
                calls.append({
                    "id": f"call_{len(calls)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                })
    return {
        "role": "assistant",
        "reasoning_content": "\n".join(reasoning_parts),
        "content": "\n".join(content_parts),
        "tool_calls": calls,
    }


class HFClient(TextGenerator):
    def __init__(self, renderer, cache, *, checkpoint, family, snapshot, identity):
        if family == "lfm3":
            import torch
            import transformers
            from families.lfm3.model import CHECKPOINT, REVISION, SOURCE_HASHES
            if checkpoint != CHECKPOINT or Path(snapshot).name != REVISION:
                raise ValueError("LFM3 HF generation requires the pinned official BF16 checkpoint")
            identity = {**identity, "source_pin": SOURCE_HASHES, "attention": "eager",
                        "greedy_driver": "vendor.forward(past_key_values=previous_output.past_key_values)",
                        "repetition_penalty": 1.0, "torch": torch.__version__, "cuda": torch.version.cuda,
                        "transformers": transformers.__version__}
        elif family == "muse_glimmer":
            import torch
            import transformers
            from families.muse_glimmer import model as mg
            if checkpoint != mg.CHECKPOINT or Path(snapshot).name != mg.REVISION:
                raise ValueError("Muse-Glimmer HF generation requires the pinned official BF16 checkpoint")
            self._mg_eos_ids, self._mg_pad_id = mg.generation_stop_ids(snapshot)
            identity = {**identity, "source_pin": mg.source_identity(), "attention": "sdpa",
                        "prefill_chunk": 1024, "logits_to_keep": 1,
                        "eos_token_id": list(self._mg_eos_ids), "pad_token_id": self._mg_pad_id,
                        "torch": torch.__version__, "cuda": torch.version.cuda,
                        "transformers": transformers.__version__}
        elif family != "qwen3_5":
            raise ValueError("unsupported local HF generation family")
        self.snapshot, self.model = Path(snapshot), None
        super().__init__(renderer, cache, checkpoint=checkpoint, family=family,
                         identity={**identity, "text_source": "hf", "dtype": "bf16", "do_sample": False})

    def generate(self, body):
        import importlib.util
        import torch
        if self.model is None and self.family == "lfm3":
            from families.lfm3.model import load_model
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            self.model = load_model(self.snapshot)
        elif self.model is None and self.family == "muse_glimmer":
            from families.muse_glimmer.model import load_model_bf16
            self.model = load_model_bf16(self.snapshot, device="cuda:0", attn_implementation="sdpa", load_vision=False)
        elif self.model is None:
            path = Path(__file__).resolve().parents[2] / "scripts/qualify/qwen3_5/reference.py"
            spec = importlib.util.spec_from_file_location("qwen35_generation_reference", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            golden_path = Path(__file__).resolve().parent / "families/qwen3_5/golden.py"
            golden_spec = importlib.util.spec_from_file_location("qwen35_generation_golden", golden_path)
            golden = importlib.util.module_from_spec(golden_spec)
            golden_spec.loader.exec_module(golden)
            _, _, _, source = module.reference_identity(self.snapshot)
            golden.verify_reference_source(source)
            torch.manual_seed(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            from transformers.models.qwen3_5 import modeling_qwen3_5 as reference
            from shape_invariant import install_eager
            install_eager(reference)
            self.model, _ = module.load_reference(self.snapshot)
            self.model.eval()
        prompt = self.renderer.prompt(body)
        if self.family == "lfm3":
            from families.lfm3.model import greedy_ids
            return {"generated": greedy_ids(self.model, prompt, body["max_tokens"])}
        if self.family == "muse_glimmer":
            from families.muse_glimmer.model import greedy_ids
            return {"generated": greedy_ids(
                self.model, prompt, body["max_tokens"],
                eos_token_ids=self._mg_eos_ids, prefill_chunk=1024,
            )}
        ids = torch.tensor([prompt], dtype=torch.long, device="cuda:0")
        gen_kwargs = dict(do_sample=False, max_new_tokens=body["max_tokens"], use_cache=True)
        with torch.inference_mode():
            output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **gen_kwargs)
        return {"generated": output[0, len(prompt):].tolist()}

    def __call__(self, body):
        record = self.cache.get(body, lambda: self.generate(body))
        generated = record["response"]["generated"]
        text = self.renderer.tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if self.family == "lfm3":
            # The checkpoint parser takes the pre-filled thinking prefix. Preserve generated
            # IDs verbatim even if adjacent BPE pieces have a shorter canonical spelling.
            message = self.renderer.tokenizer.parse_response(
                text, prefix=self.renderer.render(body), tools=body.get("tools"))
            calls = message.get("tool_calls") or []
            if calls and generated[-1] == self.renderer.tokenizer.eos_token_id:
                for i, call in enumerate(calls):
                    call["id"] = f"call_{len(body['messages'])}_{i}"
                    call["function"]["arguments"] = json.dumps(call["function"]["arguments"])
            else:
                calls = []
            message["tool_calls"] = calls
            return self.result(body, generated, message, {
                **self.identity, "date": record["date"], "reasoning_content": message.get("reasoning_content", ""),
                "content": message.get("content", ""), "tool_calls": calls,
                "raw_response_sha256": hashlib.sha256(canonical(record["response"])).hexdigest(),
                "retokenization": "none: native generated ids and checkpoint response_template"})
        if self.family == "muse_glimmer":
            # Native token IDs from local HF generation are scored verbatim (just like lfm3 above),
            # so a text re-tokenization round-trip check is unnecessary and would falsely reject
            # adjacent BPE tokens that merge differently when decoded and re-encoded.
            message = parse_muse_glimmer_response(text, body.get("tools"))
            calls = message.get("tool_calls") or []
            if calls and generated and generated[-1] in self._mg_eos_ids:
                for i, call in enumerate(calls):
                    call["id"] = f"call_{len(body['messages'])}_{i}"
            else:
                calls = []
            message["tool_calls"] = calls
            return self.result(body, generated, message, {
                **self.identity, "date": record["date"], "reasoning_content": message.get("reasoning_content", ""),
                "content": message.get("content", ""), "tool_calls": calls,
                "raw_response_sha256": hashlib.sha256(canonical(record["response"])).hexdigest(),
                "retokenization": "none: native generated ids; checkpoint channel/ATEM parser"})
        if token_ids(self.renderer.tokenizer, text) != generated:
            raise ValueError("HF generated span does not re-tokenize losslessly")
        # The stop token is scored, but is not assistant content on the next fixture turn.
        for stop in ("<|im_end|>", "<|endoftext|>"):
            text = text.removesuffix(stop)
        message = parse_qwen_response(text, body.get("tools"),
                                     thinking_prefix=self.renderer.render(body).endswith("<think>\n"))
        return self.result(body, generated, message, {
            **self.identity, "date": record["date"], "reasoning_content": message["reasoning_content"],
            "content": message["content"], "tool_calls": message["tool_calls"],
            "raw_response_sha256": hashlib.sha256(canonical(record["response"])).hexdigest(),
            "recipe_deviations": ["JSON response_format is an instruction, not a constrained decoder"]
                if body.get("response_format") else [], "retokenization": "lossless; native generated IDs"})
