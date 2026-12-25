# Client APIs: Claude Code, Codex and Realtime

Besides OpenAI Chat Completions (`/v1/chat/completions`), cuteafd serves the
APIs that the Claude Code and Codex CLIs and Realtime voice clients speak, so
they can run against your own model with no proxy in between.

- **Anthropic Messages:**
  - `POST /v1/messages`, streaming and non-streaming, with tools, thinking,
    images and stop reasons;
  - `POST /v1/messages/count_tokens`;
  - the Anthropic model listing.
- **OpenAI Responses:**
  - `POST /v1/responses`, over SSE or WebSocket;
  - `GET`/`DELETE /v1/responses/{id}` and `input_items`;
  - `previous_response_id`;
  - function, custom (freeform) and `local_shell` tools;
  - `/v1/responses/compact` and `input_tokens`;
  - a Codex model catalog at `/v1/codex/models.json`.
- **OpenAI Realtime:** a `GET /v1/realtime` WebSocket, with GA and beta event
  names.
  - Text and function calling work. Audio input works on audio-capable models.
  - Speech output and transcription are not available yet. Requests for them
    get an explicit error.

Every serving family mounts these routes beside `/v1/chat/completions`, over
the same engine: a Messages or Responses turn renders through the model's own
chat template, tool syntax and grammar, exactly as the chat route would. Turn
them off with `--gateway off` (launchers: `GATEWAY=off`). Messages and
Responses use the same native structured-output constraints and completion
validation as Chat Completions, including `json_schema`, `json_object` and
strict tools where the served encoding supports them. Check
`capabilities.json_schema` and `capabilities.strict_tools` in `/v1/models`;
these describe path availability, not a claim that every schema compiles or
a generated-output quality probe passed. Realtime does not expose JSON-schema
answers or strict tool schemas. `count_tokens` is exact (the checkpoint's
tokenizer) for text turns.

**Chat speculation usage.** When speculation proposes tokens, Chat Completions
adds `usage.speculation = {request_id, proposed, accepted, cycles}`. The request
id is the usage-history record's `rid`; all counters belong to that request,
including at concurrency greater than one. Non-streamed JSON includes it in
`usage`; streamed requests with `stream_options.include_usage=true` include it
in the final usage-only chunk. It is absent when no drafts were proposed.
Benchmark request records retain these counters and derive tokens/cycle from
emitted decode tokens, without subtracting overlapping global counters.

**Stop controls (`ignore_eos`, `min_tokens`).** OpenAI/vLLM-compatible
`ignore_eos` (boolean, default `false`) and `min_tokens` (non-negative integer,
default `0`) are accepted on `/v1/chat/completions`, `/v1/responses`, and
`/v1/messages` across all served model families:
- Invalid types, `min_tokens > max_tokens` (`max_output_tokens` on Responses),
  `min_tokens` exceeding the server's `--max-output-tokens` limit, or combining
  a structured `response_format` (`json_object`, `json_schema`, or `regex`;
  likewise non-`text` `text.format` on Responses and `output_config.format` on
  Messages) with `min_tokens > 0` or `ignore_eos: true` fail closed with
  HTTP 400 (`{"type": "text"}` remains allowed).
- `min_tokens`: while fewer than `min_tokens` tokens have been generated
  (0-based emitted index `< min_tokens`), model stop/EOS token IDs are masked
  out of logits before sampling (preserving a strict grammar mask if only stop
  tokens remain legal), model EOS/protocol-marker halts are suppressed, client
  `stop` / `stop_sequences` strings are skipped (retaining up to
  `max(len) - 1` trailing bytes as context so stop strings straddling the
  `min_tokens` boundary match once reached), and the repetition loop guard
  is suppressed. Once `min_tokens` tokens have been generated, EOS, explicit
  client `stop` strings, and the loop guard resume normally.
- `ignore_eos`: suppresses model EOS/protocol-marker termination without
  masking logits, disables the repetition loop guard so fixed-length runs reach
  `max_tokens` (`finish_reason: "length"`), and still honors explicit client
  `stop` / `stop_sequences` once `min_tokens` is satisfied.
- Active tool grammars (`strict` tools or `tool_decoding_assistance`): if a
  grammar terminates on a stop token while stop is suppressed (`ignore_eos: true`
  or below `min_tokens`), the finished grammar is dropped and generation
  continues unconstrained while maintaining bitwise `spec == decode` invariance.
- Chat/output parsers suppress post-EOS protocol-marker errors and halts while
  stop is suppressed, and ignore subsequent tool-call markers after the first
  suppressed stop so unconstrained continuation tokens stream as plain content
  without triggering `CompletionValidator` failures across every family.

**Request capacity failures.** A request refused for decode-lane capacity or
an attributable host-side decode validation failure is retryable: JSON returns
HTTP 429 with `Retry-After: 1`. Chat errors carry `type: rate_limit_error`,
`code: retry` and `status: 429`. Once SSE headers have been sent, HTTP stays 200
and the terminal error event carries that same retry classification (no success
finish or `[DONE]`). Gateway protocols preserve the rate-limit class in their
own error envelopes. Only the failed request is retired; its peers keep running.
Transport, GPU and unattributable packed-buffer extent faults still fail the
round and reset its connections.

**Prompts that do not fit.** A prompt longer than the context (after image and
audio expansion) or than the KV pool can hold is refused with HTTP 400 before
any output. Messages answers with that API's wording, `prompt is too long: N
tokens > M maximum`, which makes Claude Code compact the conversation; Chat
Completions and Responses keep the engine's own text. M is the longest prompt
that would have been accepted. `cuteafd gateway` in front of another server
reports only that server's status, without the numbers.

**Messages details.**
- `message_start` carries the prompt's tokens: `input_tokens` are the fresh ones
  and `cache_read_input_tokens` those the prefix cache restored. That cache works
  by itself (`cache_control` is accepted and ignored), so
  `cache_creation_input_tokens` stays 0. A chat upstream behind `cuteafd gateway`
  counts only at the end; there `message_start` has zeros and `message_delta` the
  real counts.
- `output_tokens_details.thinking_tokens` counts reasoning; `stop_details` is
  `null` except for a refusal.
- A response the engine aborts ends in an error, never in `end_turn`.
- An effort the model does not have runs as the nearest one it has. `medium` runs
  as `high` on GLM, DeepSeek, Kimi K3, Qwen4 MoE and Hy4 (as does `low` on Hy4).
  `xhigh` runs as `max` on GLM, Kimi, Hy4-flash and Tekken Mistral models, and as
  `high` on DeepSeek V4. ERNIE, Mistral Large 4, Hy4 and Hy4.1-flash stop at
  `high`; Muse, Qwen3.8 and Qwen4 MoE stop at `xhigh`. Ergo, Ling, LFM3 and MiMo
  only turn thinking on or off. Responses maps the same way; Chat Completions
  leaves `medium` to GLM's template, which renders it as Max.
- A request without `thinking`, or with `between_tools`, runs with thinking off.
  Step-5, Mistral and MiniMax cannot turn it off, nor can Muse when the request
  has tools: they run at `low` instead and return their thinking as blocks, and
  only an explicit `"thinking": {"type": "disabled"}` gets a 400.
- With `"display": "omitted"` inside `thinking`, JSON and streaming responses
  keep the thinking block and signature but leave its text empty. Usage still
  counts thinking tokens. Local signatures cannot restore omitted text, so
  replaying that response on the next turn can shorten the cached prefix.
- A PDF or another document the server cannot read becomes a short note to the
  model that says so; the rest of the conversation runs.
- Mistral models take a system message right after an answer or a tool result too: an empty user turn goes in front of it, the order their template allows.
- A tool with `defer_loading: true` stays out of the prompt until a
  `tool_reference` in a tool result names it. Its definition then stands at that
  place, so everything before it stays in the prefix cache, and grammars for
  `strict` tools know it from that response on. Claude Code's ToolSearch works
  this way. The server-side `tool_search_tool_*` types are not supported.
- `tool_addition` and `tool_removal` blocks work the same way: the model reads the
  change where the block is. Two cases still change the start of the prompt, so
  that turn misses the prefix cache: adding or removing the hosted web search, and
  the first tool of a conversation that had none (chat templates explain how to
  call tools only there).
- A chat upstream behind `cuteafd gateway` gets loaded tools in its normal tool
  list.

**Browser sockets.** A Responses or Realtime WebSocket opened from a web
page of another origin is refused unless it carries the key or the origin is
listed with `--gateway-allow-origin URL`; CLIs and SDKs send no Origin and
are unaffected.

**Keys.** Start the server with `--api-key-file FILE`. Clients send that key
the way they would to the real service:
- `x-api-key` or `Authorization: Bearer` for Messages;
- Bearer for Responses;
- Bearer or the `openai-insecure-api-key.<key>` WebSocket subprotocol for
  Realtime.

**Model names.** `--official-model-names` (on by default when serving)
accepts any requested model id and runs the served model. It also advertises the ids the CLIs look for: Claude
Code's model discovery lists only `claude-*` ids, and Codex has a fixed set of
slugs. To refresh those lists without a rebuild, generate a file with
`scripts/gateway/official-model-names.py` and pass it as
`--official-model-names-file`.

**Web search.** Claude Code's WebSearch and Codex's web search run on the
server: `--gateway-search exa` (needs `EXA_API_KEY`; `--search` on the
`cuteafd gateway` test harness) or `--gateway-search searxng=URL` (no
key; `scripts/gateway/searxng/` runs a local SearXNG).

**Claude Code:**

```sh
export ANTHROPIC_BASE_URL=http://HOST:PORT
export ANTHROPIC_API_KEY=$(cat FILE)
export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1   # optional: /model picker
claude
```

All of its model slots (`ANTHROPIC_MODEL`,
`ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL`)
map to the served model.

Use manual tool approvals with local models. CuteAFD's `/v1/messages` ignores
`safeguards` and provides no classifier for Claude Code's auto mode. In a
headless test with Claude Code 2.1.332, auto mode denied an MCP tool call
without prompting and still exited successfully. Check `permission_denials`
in the SDK result.

**Codex CLI,** in `~/.codex/config.toml`:

```toml
model = "gpt-6.1-sol"          # a slug Codex knows, so it keeps its full tool set
model_provider = "cuteafd"
web_search = "live"            # optional: server-side web search

[model_providers.cuteafd]
name = "cuteafd"
base_url = "http://HOST:PORT/v1"
wire_api = "responses"
env_key = "CUTEAFD_API_KEY"    # export CUTEAFD_API_KEY=$(cat FILE)
supports_standalone_web_search = true
# Optional: the served model's real context window and output limit, so
# Codex compacts at the right point instead of using its built-in numbers.
model_catalog_url = "http://HOST:PORT/v1/codex/models.json"
```

Codex's responses-lite mode uses the client-executed `web.run` extension,
not a hosted Responses tool. `supports_standalone_web_search = true` enables
its authenticated `POST /v1/alpha/search` calls. Queries work with either search
provider; Exa also supports page `open`, and `find` searches opened text cached
for the session. `time` works locally; image search, click, screenshot, finance,
weather and sports return explicit unsupported tool output. Cached-mode searches
use the provider's index; page opens only reuse already-opened session pages,
never fetching uncached pages. Reference/page caches
are bounded and expire after an hour of inactivity; reopen URLs if refs expire.

**Realtime:** any client that accepts a custom URL can connect to
`ws://HOST:PORT/v1/realtime?model=...`. These run headless against it:
- the openai-python and openai-node SDKs (Node requires `wss://`);
- Agents JS/Python;
- Pipecat.

Runners are in `scripts/gateway/realtime-clients/`.
