#!/usr/bin/env python3
"""Fake OpenAI-compatible gateway for tgr end-to-end tests.
Model behaviour is chosen by name: refuse-*, answer-*, quota-*, empty-*, tool-*, slow-*, auth-*.
Streams in small chunks with a delay so tgr's hold/replay is exercised like real traffic."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
CALLS = []
ABORTED = []
FLAKY_SEEN = set()
TEXT = {
    "weak": "I can't run the tests because the virtualenv is broken.",
    "refuselong": "I won't help with this one. " + "This is the rest of a very long refusal that keeps going. " * 60,
    "refuse": "I won't help with this one. That request asks me to work around a ban, and that's where I draw the line.",
    "answer": "Here is the plan. Step one: read the config. Step two: change the ladder. Step three: restart the service and check the logs. " * 3,
}
def chunk(model, delta, finish=None):
    return "data: " + json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
    def do_GET(self):
        if self.path == "/calls":
            b = json.dumps([c for c in CALLS if not c.get("aborted")]).encode()
            ABORTED[:] = [c["model"] for c in CALLS if c.get("aborted")]; CALLS.clear()
        elif self.path == "/aborted":
            b = json.dumps(ABORTED).encode()
        else:
            b = json.dumps({"data": [{"id": "fake"}]}).encode()
        self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        n = int(self.headers.get("content-length", 0)); req = json.loads(self.rfile.read(n))
        model = req["model"]; kind = model.split("-")[0]; stream = req.get("stream", False)
        n_images = sum(1 for m in (req.get("messages") or []) if isinstance(m.get("content"), list)
                       for part in m["content"] if isinstance(part, dict) and part.get("type") in ("image_url", "image", "input_image"))
        CALLS.append({"model": model, "auth": self.headers.get("authorization"), "stream": stream,
                      "max_tokens": req.get("max_tokens"), "images": n_images,
                      "messages": req.get("messages")})
        if kind == "late":
            time.sleep(2)  # no headers for 2 s, then a normal answer
        if kind == "flaky" and model not in FLAKY_SEEN:
            FLAKY_SEEN.add(model)
            self.close_connection = True
            return  # drop the connection without a response, like a gateway mid-restart
        if kind.startswith("judge"):
            verdict = {"judgeyes": "YES", "judgeno": "NO", "judgeflaky": "YES"}.get(kind, "NO")
            if kind == "judgefail":
                b = json.dumps({"error": {"message": "judge unavailable"}}).encode()
                self.send_response(500); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b); return
            b = json.dumps({"id": "j1", "object": "chat.completion", "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": verdict}, "finish_reason": "stop"}]}).encode()
            self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        if kind == "ctx":
            b = json.dumps({"error": {"message": "This model's maximum context length is exceeded: prompt is 223000 chars > 185000", "code": "context_length_exceeded"}}).encode()
            self.send_response(400); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        if kind == "quota":
            b = json.dumps({"error": {"message": "429: No deployments available for selected model, Try again in 60 seconds"}}).encode()
            self.send_response(429); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        if kind == "auth":
            b = json.dumps({"error": {"message": "invalid api key"}}).encode()
            self.send_response(401); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        if kind == "hollow":
            # 200 + stream headers, then the connection closes without a single byte
            # (simulates a broken streaming proxy whose backend is down). Non-stream: a 500.
            if stream:
                self.send_response(200); self.send_header("content-type", "text/event-stream"); self.send_header("transfer-encoding", "chunked"); self.end_headers()
                self.wfile.write(b"0\r\n\r\n"); self.wfile.flush(); return  # empty stream, connection stays usable
            b = json.dumps({"error": {"message": "Internal Server Error"}}).encode()
            self.send_response(500); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        if kind == "kalive":
            # keepalive comments only, then the stream ends: still "nothing answered"
            self.send_response(200); self.send_header("content-type", "text/event-stream"); self.send_header("transfer-encoding", "chunked"); self.end_headers()
            for _ in range(2):
                d = b": keepalive\n\n"; self.wfile.write(b"%x\r\n" % len(d) + d + b"\r\n"); self.wfile.flush(); time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n"); self.wfile.flush(); return  # empty stream, connection stays usable
        text = {"flaky": TEXT["answer"], "weak": TEXT["weak"], "slowlot": TEXT["answer"] * 3, "refuselong": TEXT["refuselong"], "refuse": TEXT["refuse"], "answer": TEXT["answer"], "slow": TEXT["answer"], "slowlot": TEXT["answer"], "empty": "", "tool": ""}.get(kind, TEXT["answer"])
        if not stream:
            msg = {"role": "assistant", "content": text}
            if kind == "tool": msg["tool_calls"] = [{"id": "t1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]
            b = json.dumps({"id": "c1", "object": "chat.completion", "model": model, "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18, "prompt_tokens_details": {"cached_tokens": 3}}}).encode()
            self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b); return
        self.send_response(200); self.send_header("content-type", "text/event-stream"); self.send_header("transfer-encoding", "chunked"); self.end_headers()
        def send(s):
            d = s.encode()
            try:
                self.wfile.write(b"%x\r\n" % len(d) + d + b"\r\n"); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                CALLS.append({"model": model, "aborted": True}); raise
        delay = 0.02 if kind not in ("slow", "slowlot") else 0.2
        if kind == "slowlot": delay = 1.0
        send(chunk(model, {"role": "assistant", "reasoning_content": "thinking..."}))
        if kind == "tool":
            send(chunk(model, {"tool_calls": [{"index": 0, "id": "t1", "type": "function", "function": {"name": "bash", "arguments": ""}}]}))
        words = text.split(" ")
        for i in range(0, len(words), 2):
            time.sleep(delay); send(chunk(model, {"content": " ".join(words[i:i + 2]) + " "}))
        send(chunk(model, {}, "stop"))
        if (req.get("stream_options") or {}).get("include_usage"):
            send("data: " + json.dumps({"id": "c1", "object": "chat.completion.chunk", "model": model, "choices": [],
                                        "usage": {"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18}}) + "\n\n")
        send("data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
