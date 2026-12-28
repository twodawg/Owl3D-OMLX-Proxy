#!/usr/bin/env python3
"""Anthropic Messages API shim in front of an OLMX server.

Owl3D's assistant speaks the Anthropic Messages API and sends its reply
schema as ``output_config.format`` (JSON schema). OLMX implements
``/v1/messages`` but ignores that field, so schema-less prose replies come
back and the client fails to parse them. OLMX's OpenAI-compatible endpoint,
however, compiles ``response_format`` into a grammar and enforces it.

This proxy therefore translates Anthropic ``/v1/messages`` requests into
OLMX ``/v1/chat/completions`` requests (with the schema as
``response_format``) and translates the replies — streaming SSE included —
back into the Anthropic wire format.

Standard library only; no third-party dependencies.

Configuration (environment variables):
    PROXY_PORT              listen port (default 8001)
    PROXY_UPSTREAM          upstream base URL (default http://127.0.0.1:8000)
    PROXY_MODEL_MAP         optional JSON object mapping requested model ids
                            to upstream model ids, e.g.
                            '{"claude-sonnet-5-5":"my-local-model"}'
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = os.environ.get("PROXY_UPSTREAM", "http://127.0.0.1:8000").rstrip("/")
PORT = int(os.environ.get("PROXY_PORT", "8001"))
try:
    MODEL_MAP = json.loads(os.environ.get("PROXY_MODEL_MAP", "{}") or "{}")
    if not isinstance(MODEL_MAP, dict):
        raise ValueError("PROXY_MODEL_MAP must be a JSON object")
except ValueError as exc:
    sys.exit(f"PROXY_MODEL_MAP: {exc}")

FINISH_TO_STOP_REASON = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "refusal",
}

STATUS_TO_ERROR_TYPE = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    429: "rate_limit_error",
}


class AnthropicError(Exception):
    """Error surfaced to the client as an Anthropic-shaped error body."""

    def __init__(self, status: int, message: str, error_type: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type or STATUS_TO_ERROR_TYPE.get(status, "api_error")


def _text_of_content(content) -> str:
    """Best-effort plain-text extraction from an Anthropic message content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "tool_result":
                parts.append(_text_of_content(block.get("content")))
            elif btype == "tool_use":
                parts.append(f"[tool call: {block.get('name', '')}]")
            elif btype == "image":
                parts.append("[image]")
        return "\n".join(p for p in parts if p)
    return str(content)


def translate_request(body: dict) -> dict:
    """Anthropic Messages request -> OpenAI Chat Completions request."""
    messages = []
    system = _text_of_content(body.get("system"))
    if system:
        messages.append({"role": "system", "content": system})
    for msg in body.get("messages") or []:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            role = "user"
        text = _text_of_content(msg.get("content"))
        if text or not messages or messages[-1]["role"] != role:
            messages.append({"role": role, "content": text})
    if not messages or messages[-1]["role"] != "user":
        messages.append({"role": "user", "content": ""})

    out: dict = {
        "model": MODEL_MAP.get(body.get("model"), body.get("model")),
        "messages": messages,
        "stream": bool(body.get("stream")),
    }
    if body.get("max_tokens"):
        out["max_tokens"] = body["max_tokens"]
    for key in ("temperature", "top_p"):
        if key in body and body[key] is not None:
            out[key] = body[key]
    if body.get("stop_sequences"):
        out["stop"] = body["stop_sequences"]

    output_config = body.get("output_config") or {}
    effort = output_config.get("effort")
    if effort is not None:
        out["reasoning_effort"] = effort

    fmt = output_config.get("format")
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
        schema = fmt.get("schema")
        if isinstance(schema, dict):
            json_schema = {"schema": schema}
            if fmt.get("name"):
                json_schema["name"] = fmt["name"]
            if fmt.get("strict") is not None:
                json_schema["strict"] = fmt["strict"]
            out["response_format"] = {
                "type": "json_schema",
                "json_schema": json_schema,
            }
    if out["stream"]:
        out["stream_options"] = {"include_usage": True}
    return out


def _upstream_request(openai_body: dict, headers: dict):
    """POST the OpenAI body upstream; return the HTTP response."""
    url = UPSTREAM + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(openai_body).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": headers.get("authorization", ""),
            "x-api-key": headers.get("x-api-key", ""),
        },
    )
    return urllib.request.urlopen(req, timeout=600)


def _read_upstream_error(resp) -> AnthropicError:
    try:
        payload = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        payload = None
    message = f"upstream returned HTTP {resp.status}"
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = err.get("message") or message
        elif isinstance(err, str):
            message = err
        elif isinstance(payload.get("detail"), str):
            message = payload["detail"]
    return AnthropicError(resp.status, message)


def sse_send(handler, event: str, data: dict) -> None:
    payload = json.dumps(data, ensure_ascii=False)
    handler.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode("utf-8"))
    handler.wfile.flush()


def proxy_stream(handler, resp, requested_model: str) -> None:
    """Translate an OpenAI SSE stream into Anthropic SSE events."""
    message_id = "msg_" + secrets.token_hex(12)
    started = False
    stop_reason = "end_turn"
    usage = {"input_tokens": 0, "output_tokens": 0}

    def start_message():
        nonlocal started
        if started:
            return
        started = True
        sse_send(handler, "message_start", {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": requested_model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": dict(usage),
            },
        })
        sse_send(handler, "content_block_start", {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        })

    while True:
        line = resp.readline()
        if not line:
            break
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if chunk.get("usage"):
            usage["input_tokens"] = chunk["usage"].get("prompt_tokens", 0) or 0
            usage["output_tokens"] = chunk["usage"].get("completion_tokens", 0) or 0
        for choice in chunk.get("choices") or []:
            if choice.get("finish_reason"):
                stop_reason = FINISH_TO_STOP_REASON.get(
                    choice["finish_reason"], "end_turn"
                )
            delta_text = (choice.get("delta") or {}).get("content")
            if delta_text:
                start_message()
                sse_send(handler, "content_block_delta", {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": delta_text},
                })
    if not started:
        # Upstream produced no content deltas; still emit a valid message.
        start_message()
    sse_send(handler, "content_block_stop", {"type": "content_block_stop", "index": 0})
    sse_send(handler, "message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": usage["output_tokens"]},
    })
    sse_send(handler, "message_stop", {"type": "message_stop"})


def proxy_non_stream(handler, resp, requested_model: str) -> None:
    try:
        chunk = json.loads(resp.read().decode("utf-8", "replace"))
    except json.JSONDecodeError as exc:
        raise AnthropicError(502, f"upstream returned invalid JSON: {exc}") from exc
    choices = chunk.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    finish = choices[0].get("finish_reason") if choices else None
    stop_reason = FINISH_TO_STOP_REASON.get(finish, "end_turn") if finish else "end_turn"
    usage_in = chunk.get("usage") or {}
    body = {
        "id": "msg_" + secrets.token_hex(12),
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": message.get("content") or ""}],
        "model": requested_model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage_in.get("prompt_tokens", 0) or 0,
            "output_tokens": usage_in.get("completion_tokens", 0) or 0,
        },
    }
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def handle_messages(handler, body: dict, headers: dict) -> None:
    openai_body = translate_request(body)
    requested_model = body.get("model")
    try:
        resp = _upstream_request(openai_body, headers)
    except urllib.error.HTTPError as exc:
        raise _read_upstream_error(exc) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise AnthropicError(502, f"cannot reach upstream OLMX at {UPSTREAM}: {exc}")
    with resp:
        if openai_body["stream"]:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("Connection", "close")
            handler.end_headers()
            # An HTTP/1.1 stream has no Content-Length, so the body ends when
            # the connection closes. Without this the client waits forever
            # for more events after message_stop.
            handler.close_connection = True
            proxy_stream(handler, resp, requested_model)
        else:
            proxy_non_stream(handler, resp, requested_model)


def handle_passthrough(handler, body, headers: dict) -> None:
    """Forward a request verbatim to upstream (count_tokens, /v1/models)."""
    req = urllib.request.Request(
        UPSTREAM + handler.path,
        data=body,
        method=handler.command,
        headers={
            "Content-Type": headers.get("content-type", "application/json"),
            "Authorization": headers.get("authorization", ""),
            "x-api-key": headers.get("x-api-key", ""),
        },
    )
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as exc:
        raise _read_upstream_error(exc) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise AnthropicError(502, f"cannot reach upstream OLMX at {UPSTREAM}: {exc}")
    with resp:
        raw = resp.read()
        handler.send_response(resp.status)
        handler.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        handler.wfile.write(raw)


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "omlx-anthropic-proxy/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send_error(self, err: AnthropicError) -> None:
        raw = json.dumps({
            "type": "error",
            "error": {"type": err.error_type, "message": err.message},
        }, ensure_ascii=False).encode("utf-8")
        self.send_response(err.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/healthz":
            raw = json.dumps({"ok": True, "upstream": UPSTREAM}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/v1/models":
            try:
                handle_passthrough(self, None, self.headers)
            except AnthropicError as err:
                self._send_error(err)
            return
        self._send_error(AnthropicError(404, f"proxy route not found: {self.path}"))

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        try:
            if path == "/v1/messages":
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    raise AnthropicError(400, f"invalid JSON body: {exc}") from exc
                handle_messages(self, parsed, self.headers)
            elif path.startswith("/v1/"):
                handle_passthrough(self, body, self.headers)
            else:
                raise AnthropicError(404, f"proxy route not found: {self.path}")
        except AnthropicError as err:
            self._send_error(err)
        except BrokenPipeError:
            pass


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PORT), ProxyHandler)
    server.daemon_threads = True
    print(f"omlx-anthropic-proxy listening on 127.0.0.1:{PORT} -> {UPSTREAM}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()