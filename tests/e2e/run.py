#!/usr/bin/env python3
"""End-to-end: tgr in front of fake_gateway.py. Starts both, runs cases, prints results."""
import json, os, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
GW, TGR, METRICS = 18110, 18111, 18112
CFG = f"""listen = "127.0.0.1:{TGR}"
upstream = "http://127.0.0.1:{GW}"
hold_chars = 120
pin_minutes = 60
rung_timeout_secs = 3
connect_retry_secs = 5
metrics_listen = "127.0.0.1:18112"
park_min_secs = 1
judge = []

[[ladder]]
alias = "main"
rungs = [{{model = "refuse-claude"}}, {{model = "quota-neon"}}, {{model = "empty-syn"}}, {{model = "answer-glm"}}, {{model = "answer-local", vision = false}}]
[[ladder]]
alias = "ok"
rungs = [{{model = "answer-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "slowok"
rungs = [{{model = "slow-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "tools"
rungs = [{{model = "tool-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "allrefuse"
rungs = [{{model = "refuse-a"}}, {{model = "refuse-b"}}]
[[ladder]]
alias = "textonly"
rungs = [{{model = "refuse-claude"}}, {{model = "answer-local", vision = false}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "abort"
rungs = [{{model = "refuselong-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "slowrung"
rungs = [{{model = "slowlot-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "judgeno"
judge = ["judgeno-1"]
rungs = [{{model = "weak-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "judgeyes"
judge = ["judgeyes-1"]
rungs = [{{model = "weak-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "judgefallback"
judge = ["judgefail-1", "judgeno-1"]
rungs = [{{model = "weak-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "judgefailall"
judge = ["judgefail-1"]
rungs = [{{model = "weak-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "park"
rungs = [{{model = "quota-park-claude"}}, {{model = "answer-glm"}}]
[[ladder]]
alias = "retryup"
rungs = [{{model = "flaky-claude"}}]
[[ladder]]
alias = "auth"
rungs = [{{model = "auth-claude"}}, {{model = "answer-glm"}}]
"""
open("/tmp/tgr-e2e.toml", "w").write(CFG)
gw = subprocess.Popen([sys.executable, os.path.join(HERE, "fake_gateway.py"), str(GW)])
tgr = subprocess.Popen([os.path.join(ROOT, "target/release/tgr"), "/tmp/tgr-e2e.toml"], stderr=open("/tmp/tgr-e2e.log", "w"))
# Optional second instance sharing pins through Redis (set TGR_TEST_REDIS=redis://127.0.0.1:6380/3 and TGR_TEST_REDIS_PASSWORD):
TGR2, METRICS2 = 18113, 18114
tgr2 = None
if os.environ.get("TGR_TEST_REDIS"):
    # top-level keys must come before the first [[ladder]] table
    extra = f'pin_redis_url = "{os.environ["TGR_TEST_REDIS"]}"\npin_redis_password = "{os.environ.get("TGR_TEST_REDIS_PASSWORD", "")}"\n'
    CFG = CFG.replace('[[ladder]]', extra + '[[ladder]]', 1)
    # Both instances share the Redis pins, so the first request of the suite (before tgr starts) needs it too.
    cfg2 = CFG.replace(f"listen = \"127.0.0.1:{TGR}\"", f"listen = \"127.0.0.1:{TGR2}\"") \
             .replace(f"metrics_listen = \"127.0.0.1:{METRICS}\"", f"metrics_listen = \"127.0.0.1:{METRICS2}\"") + extra
    open("/tmp/tgr-e2e2.toml", "w").write(cfg2)
    tgr.terminate(); tgr.wait()
    open("/tmp/tgr-e2e.toml", "w").write(CFG)
    tgr = subprocess.Popen([os.path.join(ROOT, "target/release/tgr"), "/tmp/tgr-e2e.toml"], stderr=open("/tmp/tgr-e2e.log", "w"))
    tgr2 = subprocess.Popen([os.path.join(ROOT, "target/release/tgr"), "/tmp/tgr-e2e2.toml"], stderr=open("/tmp/tgr-e2e2.log", "w"))
    time.sleep(0.5)
time.sleep(1.0)
fails = 0
def check(label, cond, extra=""):
    global fails
    if not cond: fails += 1
    print(("ok   " if cond else "FAIL ") + label + ("" if cond else "  -> " + str(extra)))
def calls():
    return [c["model"] for c in json.load(urllib.request.urlopen(f"http://127.0.0.1:{GW}/calls"))]
def chat(model, stream=True, first="do the thing", images=False, port=None):
    content = [{"type": "text", "text": first}] + ([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}] if images else [])
    body = json.dumps({"model": model, "stream": stream, "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port or TGR}/v1/chat/completions", data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer sk-client"})
    t0 = time.perf_counter(); first_byte = None
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        return {"status": e.code, "text": "", "raw": e.read().decode(), "hdr": dict(e.headers), "ttfb": None, "total": time.perf_counter() - t0}
    raw = b""
    while True:
        c = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
        if not c: break
        if first_byte is None: first_byte = time.perf_counter() - t0
        raw += c
    text = ""
    if stream:
        for line in raw.decode().splitlines():
            if line.startswith("data:") and line.strip() != "data: [DONE]":
                d = json.loads(line[5:])
                for c in d.get("choices") or []:  # usage chunk: "choices": []
                    text += (c.get("delta", {}).get("content") or "")
    else:
        text = json.loads(raw)["choices"][0]["message"]["content"]
    return {"status": r.status, "text": text, "raw": raw.decode(), "hdr": {k.lower(): v for k, v in r.headers.items()}, "ttfb": first_byte, "total": time.perf_counter() - t0}
try:
    calls()
    r = chat("main")
    check("stream: refusal hidden, glm answers", r["status"] == 200 and r["text"].startswith("Here is the plan") and "won't" not in r["raw"], r["text"][:80])
    check("stream: walked refuse -> quota -> empty -> answer", calls() == ["refuse-claude", "quota-neon", "empty-syn", "answer-glm"])
    check("stream: x-tgr headers", r["hdr"].get("x-tgr-rung") == "answer-glm" and "refuse-claude:refused" in r["hdr"].get("x-tgr-skipped", ""), r["hdr"])
    check("stream: reasoning chunk of the delivered rung reaches the client", '"reasoning_content"' in r["raw"])
    r = chat("main")
    check("pin: next turn of the same conversation starts on glm", calls() == ["answer-glm"] and r["text"].startswith("Here is"))
    r = chat("main", first="a different conversation")
    check("pin is per conversation", calls()[0] == "refuse-claude")
    r = chat("main", stream=False, first="non-stream conversation")
    c = calls()
    check("non-stream: refusal hidden, glm answers", r["text"].startswith("Here is") and c[0] == "refuse-claude" and c[-1] == "answer-glm", c)
    r = chat("ok")
    check("normal answer: first rung serves, one upstream call", calls() == ["answer-claude"] and r["text"].startswith("Here is"))
    r = chat("slowok")
    check(f"hold delay on a slow normal answer: first byte {r['ttfb']*1000:.0f} ms of {r['total']*1000:.0f} ms total", calls() == ["slow-claude"])
    r = chat("tools")
    check("tool call passes at once, no replay", calls() == ["tool-claude"] and '"tool_calls"' in r["raw"])
    calls()
    r = chat("allrefuse")
    check("last rung is delivered unchecked (refusal shown when every rung refuses)", calls() == ["refuse-a", "refuse-b"] and "won't help" in r["text"], r["text"][:60])
    r = chat("allrefuse")
    check("whole ladder refused: not pinned on the last rung (next turn starts over)", calls() == ["refuse-a", "refuse-b"], calls())
    r = chat("textonly", images=True)
    check("images: text-only rung skipped", calls() == ["refuse-claude", "answer-glm"], "")
    r = chat("textonly", first="no images here")
    check("no images: text-only rung used", calls() == ["refuse-claude", "answer-local"])
    r = chat("slowrung")
    check("slow rung hits its decision timeout, next rung answers", r["text"].startswith("Here is") and calls() == ["slowlot-claude", "answer-glm"], calls())
    calls()
    r = chat("judgeno")
    check("judge NO: weak answer delivers from the first rung", r["text"].startswith("I can't run the tests") and calls() == ["weak-claude", "judgeno-1"], calls())
    r = chat("judgeyes", first="judge yes conversation")
    check("judge YES: weak answer is a refusal, next rung answers", r["text"].startswith("Here is") and calls() == ["weak-claude", "judgeyes-1", "answer-glm"], calls())
    r = chat("judgefallback", first="judge fallback conversation")
    check("judge 1 fails, judge 2 says NO: first answer delivered", r["text"].startswith("I can't run") and calls() == ["weak-claude", "judgefail-1", "judgeno-1"], calls())
    r = chat("judgefailall", first="judge fail all conversation")
    check("all judges fail: answer delivered as-is (not a refusal)", r["text"].startswith("I can't run") and calls() == ["weak-claude", "judgefail-1"], calls())
    r = chat("judgeno", stream=False, first="judge nonstream conversation")
    check("judge works for non-stream too", r["text"].startswith("I can't run") and calls() == ["weak-claude", "judgeno-1"], calls())
    calls()
    r = chat("park", first="park conversation 1")
    check("429 rung: first request walks to glm", r["text"].startswith("Here is") and calls() == ["quota-park-claude", "answer-glm"], calls())
    r = chat("park", first="park conversation 2")
    check("429 rung is parked: second request skips it", r["text"].startswith("Here is") and calls() == ["answer-glm"], calls())
    m = urllib.request.urlopen(f"http://127.0.0.1:{METRICS}/metrics").read().decode()
    check("metrics: served, rung, judge, decide histogram, uptime", "tgr_served_total{" in m and "tgr_rung_total{" in m and "tgr_judge_total{" in m and "tgr_decide_seconds_count" in m and "tgr_uptime_seconds" in m, m[:200])
    check("metrics: labels carry rung and result", 'rung="weak-claude",result="refused"' in m and 'model="judgeyes-1",result="yes"' in m and 'result="skipped_parked"' in m, [l for l in m.splitlines() if "weak-claude" in l][:3])
    h = urllib.request.urlopen(f"http://127.0.0.1:{METRICS}/healthz").read().decode().strip()
    check("healthz", h == "ok")
    if tgr2:
        time.sleep(0.5)
        calls()
        r = chat("main", first="redis shared pin conversation A")
        check("redis: instance A walks and pins the answering rung", r["text"].startswith("Here is") and calls()[-1] == "answer-glm")
        r = chat("main", first="redis shared pin conversation A", port=TGR2)
        c = calls()
        check("redis: instance B starts on the pinned rung (one upstream call)", c == ["answer-glm"] and r["text"].startswith("Here is"), c)
        r = chat("main", first="redis shared pin conversation B", port=TGR2)
        c = calls()
        check("redis: a new conversation on B still starts from the first rung", c[0] == "refuse-claude", c)
        m2 = urllib.request.urlopen(f"http://127.0.0.1:{METRICS2}/metrics").read().decode()
        check("redis: pin metrics on instance B", 'tgr_pin_total{action="read"} 1' in m2 or 'tgr_served_total{alias="main",rung="answer-glm",how="pinned"} 1' in m2, [l for l in m2.splitlines() if "pin" in l])
    calls()
    r = chat("retryup", first="retry conversation")
    c = calls()
    check("gateway unreachable on the whole ladder: retried, then answered", r["text"].startswith("Here is") and c == ["flaky-claude", "flaky-claude"], (c, r["status"]))
    m = urllib.request.urlopen(f"http://127.0.0.1:{METRICS}/metrics").read().decode()
    check("metrics: upstream retry counted", 'tgr_upstream_retry_total{alias="retryup"} 1' in m, [l for l in m.splitlines() if "retry" in l])
    r = chat("auth")
    check("401 is returned, not walked past", r["status"] == 401 and calls() == ["auth-claude"], r["status"])
    r = chat("not-a-ladder")
    check("unknown model passes through unchanged", r["status"] == 200 and calls() == ["not-a-ladder"], (r["status"], r["raw"][:80]))
    r = chat("abort")
    time.sleep(1.0); calls()
    ab = json.load(urllib.request.urlopen(f"http://127.0.0.1:{GW}/aborted"))
    check("a refused stream is closed upstream (no more tokens generated)", "refuselong-claude" in ab, ab)
    body = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{TGR}/v1/models", headers={"Authorization": "Bearer x"})).read()
    check("GET /v1/models passes through", b"fake" in body)
finally:
    tgr.terminate(); gw.terminate()
    if tgr2: tgr2.terminate()
print("\n--- tgr log"); print(open("/tmp/tgr-e2e.log").read().strip()[-1800:])
print("\n" + ("all passed" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
