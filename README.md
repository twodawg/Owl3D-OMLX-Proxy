# omlx-anthropic-proxy

A tiny, dependency-free shim that lets Anthropic-Messages-API clients — such as
Owl3D's assistant — talk to a
[OLMX](https://github.com/jundot/omlx) local server while keeping
**JSON-schema grammar enforcement** that OLMX's native `/v1/messages`
endpoint does not provide.

## Why this exists

Clients that need structured replies (Owl3D's Sophia assistant sends its reply
schema as `output_config.format`, a JSON Schema) expect the server to constrain
generation to that schema. OLMX implements the Anthropic Messages API, but its
`/v1/messages` handler ignores `output_config.format`: the model answers with
free prose and the client's `JSON.parse` fails every turn.

OLMX's OpenAI-compatible endpoint, by contrast, accepts
`response_format={"type":"json_schema", ...}` and compiles it into a
constrained-decoding grammar. This proxy sits in between:

```
Anthropic client  --/v1/messages-->  proxy  --/v1/chat/completions-->  OLMX
                  <-- Anthropic SSE <--        <-- OpenAI SSE ----------
```

It translates the request (schema → `response_format`, `output_config.effort`
→ `reasoning_effort`, system/messages → OpenAI roles) and translates the
response back, including the streaming SSE event sequence
(`message_start`, `content_block_start/delta/stop`, `message_delta`,
`message_stop`). Errors are translated to Anthropic-shaped error bodies with
mapped status codes, so client-side retry logic keeps working.

## Requirements

- Python 3.9+ (standard library only — no pip installs)
- A running OLMX server with a loaded model
- OLMX installed with grammar support (`pip install 'omlx[grammar]'`) — without
  it OLMX cannot compile schemas and enforcement degrades to prompt injection

## Setup

### 1. OLMX side

Serve your model, then:

- **Grammar support**: install the `grammar` extra so OLMX can compile JSON
  schemas into constrained-decoding grammars:

  ```bash
  pip install 'omlx[grammar]'
  ```

  Without it OLMX logs `grammar-constrained decoding is unavailable` per
  request and falls back to best-effort prompt injection.

- **API key**: clients that validate the `sk-ant-` prefix (Owl3D does) need a
  sub key with that prefix:

  ```bash
  curl -X POST http://127.0.0.1:8000/admin/api/sub-keys \
    -H "Authorization: Bearer <main-key>" -H 'Content-Type: application/json' \
    -d '{"key":"sk-ant-local","name":"local-client"}'
  ```

- **Model name**: either alias your model in OLMX
  (`PUT /admin/api/models/<model-id>/settings` with
  `{"model_alias":"claude-sonnet-5-5"}`) or map the name in the proxy with
  `PROXY_MODEL_MAP` (below). The alias shows up in `/v1/models`, which is
  handy for verification.

### 2. Run the proxy

```bash
python3 proxy.py
```

It listens on `127.0.0.1:8001` by default. Check `curl http://127.0.0.1:8001/healthz`.

### 3. Point your client at it

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8001
```

Use the sub key from step 1 as the API key. For Owl3D specifically: set the
variable with `launchctl setenv ANTHROPIC_BASE_URL http://127.0.0.1:8001`
(does not survive reboots), relaunch the app, then paste the key into the
assistant wizard. Paste the key **exactly** — copied backticks or trailing
whitespace produce a 401 (OLMX logs the rejected key's fingerprint, which makes
this easy to confirm).

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `PROXY_PORT` | `8001` | Listen port (binds loopback only) |
| `PROXY_UPSTREAM` | `http://127.0.0.1:8000` | OLMX base URL |
| `PROXY_MODEL_MAP` | `{}` | JSON object mapping requested model ids to upstream ids, e.g. `{"claude-sonnet-5-5":"my-model"}` |

Auth headers (`x-api-key`, `Authorization`) are forwarded verbatim; the proxy
itself is stateless and does not check keys.

## What is translated

- `system` (string or content blocks) → OpenAI `system` message
- `messages` → OpenAI roles; content blocks are flattened to text
- `output_config.format` (`json_schema`) → `response_format` (grammar-enforced)
- `output_config.effort` → `reasoning_effort`
- `max_tokens`, `temperature`, `top_p`, `stop_sequences`
- Streaming: OpenAI SSE → Anthropic SSE; usage is reported from
  `stream_options.include_usage`
- Non-streaming: OpenAI JSON → Anthropic message object
- `finish_reason` → `stop_reason` (`stop`→`end_turn`, `length`→`max_tokens`, …)
- `/v1/messages/count_tokens` and `GET /v1/models` are passed through verbatim

## Limitations

- **Text only.** Tool-use round trips are not reproduced: `tool_use`/
  `tool_result` blocks are flattened to placeholder text, and tool definitions
  in the request are dropped. Clients that rely on tool calls should not use
  this proxy.
- **No vision/audio blocks.** Image and audio content blocks become
  placeholders.
- **Reasoning deltas are dropped.** Chain-of-thought streamed by OLMX
  (`reasoning_content`) is not forwarded as Anthropic thinking blocks.
- **Single static upstream.** No load balancing, no failover.
- Schema enforcement quality depends on OLMX's grammar compiler for your
  model; when OLMX cannot compile a grammar it falls back to prompt injection,
  which is best-effort.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `401 authentication_error` from the proxy with a key that works against OLMX directly | The key string differs — compare OLMX's `Rejected API key (fp=…)` log fingerprint with `sha256` of candidate strings; pasted backticks/whitespace are the usual culprit |
| Client reports `bad-json` / parse failures | Grammar not enforced: OLMX logs `grammar-constrained decoding is unavailable` when the `grammar` extra is missing (`pip install 'omlx[grammar]'`); also check that `output_config.format` reached the proxy |
| `502` from the proxy | OLMX is not running at `PROXY_UPSTREAM` |
| Model not found | Alias missing (OLMX side) or missing entry in `PROXY_MODEL_MAP` |

## License

MIT — see [LICENSE](LICENSE).