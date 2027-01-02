#!/usr/bin/env python3
"""End-to-end for smart routing (model `auto`) and the local-model pause gate.

tgr runs in native mode against tests/e2e/fake_gateway.py (every provider) and a fake
Prometheus that serves ai_quota_remaining_percent, ai_quota_status and llm_paused, which the
test changes between cases."""
import json, os, subprocess, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GW, TGR, METRICS, PROM, REDIS = 18160, 18161, 18162, 18163, 18164

# explicit quota_provider maps each provider to its Prometheus exporter label;
# local-a / local-b have no quota_provider (local)
CFG = f"""
client_auth_env = "TGR_TEST_CLIENT_KEY"
listen = "127.0.0.1:{TGR}"
mode = "native"
upstream = "http://127.0.0.1:{GW}"
hold_chars = 120
pin_minutes = 0
pin_redis_url = "redis://127.0.0.1:{REDIS}/0"
rung_timeout_secs = 3
connect_retry_secs = 0
park_min_secs = 1
metrics_listen = "127.0.0.1:{METRICS}"
judge = []
host_guard = false
prom_url = "http://127.0.0.1:{PROM}"
exporter_verdict = true

[pause_providers]
gpu-node = ["local-a", "local-b"]

[security]
enabled = true
target = "local-sec"
extra_patterns = ["secret_tag:SECRET-PROJ-[0-9]{{4}}"]
ignore_patterns = ["AKIAIOSFODNN7IGNORED"]
skip_target_over_tokens = 150

[[provider]]
name = "provider-a"
base_url = "http://127.0.0.1:{GW}/v1"
api_key = "k"
quota_provider = "claude"
[[provider]]
name = "provider-b"
base_url = "http://127.0.0.1:{GW}/v1"
api_key = "k"
quota_provider = "zai"
[[provider]]
name = "provider-c"
base_url = "http://127.0.0.1:{GW}/v1"
api_key = "k"
quota_provider = "minimax"
[[provider]]
name = "local-a"
base_url = "http://127.0.0.1:{GW}/v1"
api_key = "k"
[[provider]]
name = "local-b"
base_url = "http://127.0.0.1:{GW}/v1"
api_key = "k"

[[group]]
name = "claude"
  [[group.deployment]]
  provider = "provider-a"
  model = "answer-claude"
[[group]]
name = "glm"
  [[group.deployment]]
  provider = "provider-b"
  model = "answer-glm"
[[group]]
name = "mm"
  [[group.deployment]]
  provider = "provider-c"
  model = "answer-mm"
[[group]]
name = "mm-quota"
  [[group.deployment]]
  provider = "provider-c"
  model = "quota-mm"
[[group]]
name = "local"
  [[group.deployment]]
  provider = "local-a"
  model = "answer-local"
  vision = false
[[group]]
name = "local-sec"
fallbacks = ["glm"]
  [[group.deployment]]
  provider = "local-a"
  model = "answer-local"
  vision = false
[[group]]
name = "hs"
fallbacks = ["glm"]
  [[group.deployment]]
  provider = "local-b"
  model = "slow-hs"
[[group]]
name = "slow"
  [[group.deployment]]
  provider = "provider-c"
  model = "late-mm"
  timeout_secs = 1

[[group]]
name = "late1"
  [[group.deployment]]
  provider = "provider-c"
  model = "late-1"
  timeout_secs = 1
[[group]]
name = "late2"
  [[group.deployment]]
  provider = "provider-c"
  model = "late-2"
  timeout_secs = 1
[[group]]
name = "late3"
  [[group.deployment]]
  provider = "provider-c"
  model = "late-3"
  timeout_secs = 1

[[smart]]
alias = "auto"
local = "local"
low_pct = 20
windows = ["5h", "7d"]
candidates = ["claude", "glm", "mm"]
  [[smart.reserve]]
  model = "claude"
  pct = 10

[[smart]]
alias = "auto-dry"
local = "local"
windows = ["5h", "7d"]
candidates = ["mm-quota"]

[[smart]]
alias = "auto-weighted"
local = "local"
low_pct = 20
windows = ["5h", "7d"]
candidates = ["claude", "glm", "mm"]
  [smart.bonus]
  claude = 20
  glm = -5

[[smart]]
alias = "auto-tiered"
local = "local"
low_pct = 20
windows = ["5h", "7d"]
stick_upgrade = true
candidates = ["claude", "glm", "mm"]
  [smart.bonus]
  claude = 10
  [smart.light_bonus]
  glm = 30
  claude = -30
  [smart.hard_bonus]
  claude = 70
  glm = -50

[[smart]]
alias = "auto-slow"
local = "local"
windows = ["5h", "7d"]
candidates = ["slow"]
  rung_timeouts = {{ slow = 5 }}

[[smart]]
alias = "auto-stuck"
local = "local"
windows = ["5h", "7d"]
candidates = ["late1", "late2", "late3", "glm"]
skip_provider_after_timeouts = {{ provider-c = 2 }}

[[smart]]
alias = "auto-stuck-control"
local = "local"
windows = ["5h", "7d"]
candidates = ["late1", "late2", "late3", "glm"]

[[smart]]
alias = "auto-slow-capped"
local = "local"
windows = ["5h", "7d"]
candidates = ["slow"]
"""

STATE = {"quota": {}, "paused": {}}


class Prom(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        q = parse_qs(urlparse(self.path).query).get("query", [""])[0]
        rows = []
        if q == "ai_quota_remaining_percent":
            for prov, wins in STATE["quota"].items():
                for w, v in wins.items():
                    rows.append({"metric": {"provider": prov, "window": w}, "value": [0, str(v)]})
        elif q == "llm_paused":
            for host, v in STATE["paused"].items():
                rows.append({"metric": {"host": host}, "value": [0, str(v)]})
        b = json.dumps({"status": "success", "data": {"resultType": "vector", "result": rows}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


# stickiness is kept in the pin Redis (shared between tgr nodes, survives a restart)
redis = subprocess.Popen(["redis-server", "--port", str(REDIS), "--save", "", "--appendonly", "no"], stdout=subprocess.DEVNULL)
prom = ThreadingHTTPServer(("127.0.0.1", PROM), Prom)
threading.Thread(target=prom.serve_forever, daemon=True).start()
open("/tmp/tgr-smart-e2e.toml", "w").write(CFG)
env = dict(os.environ, TGR_TEST_CLIENT_KEY="sk-smart")
gw = subprocess.Popen([sys.executable, os.path.join(HERE, "fake_gateway.py"), str(GW)])
tgr = None
fails = 0


def check(label, cond, extra=None):
    global fails
    if not cond:
        fails += 1
        print("FAIL " + label + "  -> " + str(extra() if callable(extra) else extra))
    else:
        print("ok   " + label)


def raw_calls():
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{GW}/calls"))


def calls():
    return [c["model"] for c in raw_calls()]


def chat(model, text="hi", stream=False, msgs=None, images=0, tools=None):
    content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}] * images
    body = {"model": model, "stream": stream, "messages": msgs or [{"role": "user", "content": content}]}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(f"http://127.0.0.1:{TGR}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer sk-smart"})
    try:
        r = urllib.request.urlopen(req, timeout=60)
        return {"status": r.status, "hdr": {k.lower(): v for k, v in r.headers.items()}, "raw": r.read().decode()}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "hdr": {k.lower(): v for k, v in e.headers.items()}, "raw": e.read().decode()}


def start():
    global tgr
    tgr = subprocess.Popen([os.path.join(ROOT, "target/release/tgr"), "/tmp/tgr-smart-e2e.toml"],
                           stderr=open("/tmp/tgr-smart-e2e.log", "a"), env=env)
    time.sleep(1.5)


def restart():
    tgr.terminate()
    tgr.wait()
    start()



try:
    start()
    calls()
    # --- no quota data: the preference order ------------------------------------------------
    r = chat("auto", "hi")
    check("no quota data -> first candidate (claude)", r["status"] == 200 and r["hdr"].get("x-tgr-rung") == "claude" and r["hdr"].get("x-tgr-smart-stick") == "new", lambda: (r["status"], r["hdr"]))
    calls()

    # --- quota balancing among healthy providers: highest remaining quota first -------------
    STATE["quota"] = {"claude": {"5h": 60, "7d": 60}, "zai": {"5h": 95, "7d": 95}, "minimax": {"5h": 70, "7d": 70}}
    restart()
    r = chat("auto", "quota-balanced fresh conv")
    check("healthy quota order -> highest remaining quota (glm 95% > mm 70% > claude 60%)", r["hdr"].get("x-tgr-rung") == "glm" and calls() == ["answer-glm"], lambda: (r["hdr"].get("x-tgr-rung"), calls()))
    # with bonus: claude 60+20=80 vs mm 70+0=70 vs glm 95-5=90 -> glm still wins at 90;
    # at claude=65 (85) vs mm=70 (70) vs glm=80 (75) -> claude wins
    STATE["quota"] = {"claude": {"5h": 65, "7d": 65}, "zai": {"5h": 80, "7d": 80}, "minimax": {"5h": 70, "7d": 70}}
    restart()
    r = chat("auto-weighted", "weighted fresh conv")
    check("quality bonus prefers claude (65+20=85) over glm (80-5=75) and mm (70)", r["hdr"].get("x-tgr-rung") == "claude" and calls() == ["answer-claude"], lambda: (r["hdr"].get("x-tgr-rung"), calls()))

    # --- tiered routing: light picks glm, hard turn upgrades session to claude -------------
    STATE["quota"] = {"claude": {"5h": 40, "7d": 40}, "zai": {"5h": 85, "7d": 85}, "minimax": {"5h": 90, "7d": 90}}
    restart()
    conv_t = [{"role": "user", "content": "tiered conv hi"}]
    r_tl = chat("auto-tiered", msgs=conv_t)
    check("tiered light -> glm (85+30=115 > mm 90)", r_tl["hdr"].get("x-tgr-rung") == "glm" and r_tl["hdr"].get("x-tgr-smart-tier") == "light" and calls() == ["answer-glm"], lambda: (r_tl["hdr"], calls()))
    # Escalate to Hard (xhigh reasoning) in the same session -> stick_upgrade moves from glm to claude
    req_th = urllib.request.Request(
        f"http://127.0.0.1:{TGR}/v1/chat/completions",
        data=json.dumps({
            "model": "auto-tiered",
            "reasoning_effort": "xhigh",
            "messages": conv_t + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "debug this deep race"}],
        }).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer sk-smart"},
    )
    r_th = urllib.request.urlopen(req_th, timeout=60)
    h_th = {k.lower(): v for k, v in r_th.headers.items()}
    check("tiered hard -> stick_upgrade moves session to claude (40+70=110 > mm 90)", h_th.get("x-tgr-rung") == "claude" and h_th.get("x-tgr-smart-tier") == "hard" and h_th.get("x-tgr-smart-stick") == "move_upgrade" and calls() == ["answer-claude"], lambda: (h_th, calls()))

    # --- quota: a provider low on quota moves behind the healthy ones -----------------------
    STATE["quota"] = {"claude": {"5h": 0, "7d": 60}, "zai": {"5h": 90, "7d": 80}, "minimax": {"5h": 50, "7d": 50}}
    restart()  # quotas are read at start and every 10-30 s
    r = chat("auto", "a new conversation")
    check("claude 5h window spent -> a new conversation goes to glm", r["hdr"].get("x-tgr-rung") == "glm" and calls() == ["answer-glm"], lambda: (r["hdr"].get("x-tgr-rung"), calls()))

    # --- stickiness: the conversation stays on glm when claude is healthy again -------------
    STATE["quota"] = {"claude": {"5h": 95, "7d": 95}, "zai": {"5h": 80, "7d": 80}, "minimax": {"5h": 50, "7d": 50}}
    restart()
    conv = [{"role": "user", "content": "a new conversation"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go on"}]
    r = chat("auto", msgs=conv)
    check("same conversation stays on its model (glm) after a restart, claude higher quota now", r["hdr"].get("x-tgr-rung") == "glm" and r["hdr"].get("x-tgr-smart-stick") == "stay", lambda: (r["hdr"].get("x-tgr-rung"), r["hdr"].get("x-tgr-smart-stick")))
    r = chat("auto", "yet another conversation")
    check("a different conversation starts on the highest-quota candidate (claude 95%)", r["hdr"].get("x-tgr-rung") == "claude", lambda: r["hdr"].get("x-tgr-rung"))
    # glm's quota turns low -> the conversation moves
    STATE["quota"] = {"claude": {"5h": 90, "7d": 90}, "zai": {"5h": 0, "7d": 80}, "minimax": {"5h": 50, "7d": 50}}
    restart()
    r = chat("auto", msgs=conv + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}])
    check("its model's quota turns low -> conversation moves (to claude)", r["hdr"].get("x-tgr-rung") == "claude" and r["hdr"].get("x-tgr-smart-stick") == "move_quota", lambda: (r["hdr"].get("x-tgr-rung"), r["hdr"].get("x-tgr-smart-stick")))
    r = chat("auto", msgs=conv + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}])
    check("... and then stays on the model it moved to", r["hdr"].get("x-tgr-rung") == "claude" and r["hdr"].get("x-tgr-smart-stick") == "stay", lambda: (r["hdr"].get("x-tgr-rung"), r["hdr"].get("x-tgr-smart-stick")))
    calls()

    # --- reserve: claude below its reserve goes behind the healthy ones -----------------------
    STATE["quota"] = {"claude": {"5h": 5, "7d": 8}, "zai": {"5h": 80, "7d": 80}}
    restart()
    r = chat("auto", "fresh conversation with claude reserved")
    check("claude below its 10% reserve -> glm serves", r["hdr"].get("x-tgr-rung") == "glm", lambda: (r["hdr"].get("x-tgr-rung"), calls()))
    calls()

    # --- local is the last step: only when every paid candidate failed -----------------------
    STATE["quota"] = {}
    restart()
    r = chat("auto-dry", "anything")
    c = calls()
    check("paid candidate 429 -> local serves as the last step", r["status"] == 200 and r["hdr"].get("x-tgr-rung") == "local" and c == ["quota-mm", "answer-local"], lambda: (r["status"], r["hdr"].get("x-tgr-rung"), c))
    r = chat("auto", "hi")
    c = calls()
    check("local is never first: a healthy paid model serves", r["hdr"].get("x-tgr-rung") != "local" and "answer-local" not in c, lambda: (r["hdr"].get("x-tgr-rung"), c))

    # --- images skip text-only models ----------------------------------------------------------
    r = chat("auto-dry", "look", images=1)
    c = calls()
    check("image request: text-only local is not in the plan (502 after the paid 429)", r["status"] in (429, 502) and "answer-local" not in c, lambda: (r["status"], c))

    # --- streaming works the same way ----------------------------------------------------------
    r = chat("auto", "stream me", stream=True)
    check("streamed auto request served", r["status"] == 200 and "data: [DONE]" in r["raw"], lambda: (r["status"], r["raw"][:200]))
    calls()

    # --- /v1/models lists auto -------------------------------------------------------------------
    req = urllib.request.Request(f"http://127.0.0.1:{TGR}/v1/models", headers={"Authorization": "Bearer sk-smart"})
    ids = [m["id"] for m in json.load(urllib.request.urlopen(req))["data"]]
    check("/v1/models lists auto", "auto" in ids and "auto-dry" in ids, lambda: ids)

    # --- metrics + log ----------------------------------------------------------------------------
    m = urllib.request.urlopen(f"http://127.0.0.1:{METRICS}/metrics").read().decode()
    check("tgr_smart_stick_total + tgr_smart_served_total + tgr_smart_tier_total", 'tgr_smart_stick_total{alias="auto",result="new"}' in m and 'tgr_smart_served_total{alias="auto",model=' in m and 'tgr_smart_tier_total{alias="auto",tier=' in m, lambda: [l for l in m.splitlines() if "smart" in l])
    log = open("/tmp/tgr-smart-e2e.log").read()
    check("plan logged", "[smart] alias=auto " in log and "est_tokens=" in log and "stick=stay" in log and "plan=[" in log, lambda: log[-300:])

    # --- compaction on auto: rerouted to local, falls back to auto when local is paused ------
    SUM = [{"role": "system", "content": "You are a context summarization assistant."},
           {"role": "user", "content": "Here is a conversation to summarize: [User]: hi [Assistant]: hello"}]
    calls()
    r = chat("auto", msgs=SUM)
    check("auto compaction reroutes to local", r["status"] == 200 and r["hdr"].get("x-tgr-rung") == "local" and calls() == ["answer-local"], lambda: (r["status"], r["hdr"].get("x-tgr-rung"), calls()))

    # --- security routing: credentials go to local only (fail-closed, never to cloud) ---------
    calls()
    r_sec = chat("auto", "please check -----BEGIN OPENSSH PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecretstuff")
    c_sec = calls()
    check("security: private key reroutes auto -> local-sec (never touches cloud)", r_sec["status"] == 200 and r_sec["hdr"].get("x-tgr-security-reroute") == "private_key" and c_sec == ["answer-local"], lambda: (r_sec["status"], r_sec["hdr"], c_sec))
    r_ig = chat("auto", "ignored fixture AKIAIOSFODNN7IGNORED")
    c_ig = calls()
    check("security: ignore_patterns allows fixture to stay on cloud", r_ig["status"] == 200 and not r_ig["hdr"].get("x-tgr-security-reroute") and "answer-local" not in c_ig, lambda: (r_ig["status"], r_ig["hdr"], c_ig))
    r_ext = chat("auto", "see SECRET-PROJ-9912")
    c_ext = calls()
    check("security: extra_patterns routes to local-sec", r_ext["status"] == 200 and r_ext["hdr"].get("x-tgr-security-reroute") == "secret_tag" and c_ext == ["answer-local"], lambda: (r_ext["status"], r_ext["hdr"], c_ext))
    r_img = chat("auto", "check -----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC", images=1)
    c_img = calls()
    check("security: image request strips images for text-only local-sec and succeeds (200)", r_img["status"] == 200 and r_img["hdr"].get("x-tgr-security-reroute") == "private_key" and c_img == ["answer-local"], lambda: (r_img["status"], r_img["hdr"], c_img))
    # Bare PEM header line without base64 key body (e.g. "1 key imported.") must NOT trigger private_key
    r_bare = chat("auto", "-----BEGIN PRIVATE KEY-----\n1 key imported.")
    c_bare = calls()
    check("security: bare PEM header without key body routes to cloud", r_bare["status"] == 200 and "x-tgr-security-reroute" not in r_bare["hdr"] and "answer-local" not in c_bare, lambda: (r_bare["status"], r_bare["hdr"], c_bare))

    # --- pause gate: llm_paused = 1 skips the local providers at once ----------------------------
    calls()
    STATE["paused"] = {"gpu-node": 0}
    r0 = time.time()
    r = chat("hs", "memory job")
    took0 = time.time() - r0
    c0 = calls()
    STATE["paused"] = {"gpu-node": 1}
    restart()
    r0 = time.time()
    r = chat("hs", "memory job")
    took1 = time.time() - r0
    c1 = calls()
    check("not paused: the local deployment is tried first", c0[:1] == ["slow-hs"], lambda: c0)
    check("paused: local deployment skipped at once, fallback serves", r["status"] == 200 and c1 == ["answer-glm"] and took1 < 2.0, lambda: (r["status"], c1, round(took1, 2)))
    # while local is paused, auto compaction falls back to auto (paid model), NOT 404!
    calls()
    r_fb = chat("auto", msgs=SUM)
    c_fb = calls()
    check("auto compaction when local is paused -> falls back to auto (paid model)", r_fb["status"] == 200 and r_fb["hdr"].get("x-tgr-summary-fallback") == "auto" and c_fb == ["answer-claude"], lambda: (r_fb["status"], r_fb["hdr"], c_fb))
    # fail-closed: while local-a is paused, a secret-bearing request MUST return 503 and NEVER
    # follow local-sec's fallback ["glm"]!
    calls()
    r_blk = chat("auto", "tool output: ghp_1234567890abcdefghijklmnopqrstuvwxyz")
    c_blk = calls()
    check("security fail-closed: local paused -> 503, NEVER leaks to cloud fallback", r_blk["status"] == 503 and r_blk["hdr"].get("x-tgr-security-reroute") == "github_token" and c_blk == [], lambda: (r_blk["status"], r_blk["hdr"], c_blk))
    m_sec = urllib.request.urlopen(f"http://127.0.0.1:{METRICS}/metrics").read().decode()
    check("security metric counted (blocked)", 'tgr_security_reroute_total{rule="github_token",outcome="blocked"}' in m_sec, lambda: [l for l in m_sec.splitlines() if "security" in l])
    log = open("/tmp/tgr-smart-e2e.log").read()
    check("security log never prints secret values", "MIIEpAIBAAKCAQEAsecretstuff" not in log and "ghp_1234567890abcdefghijklmnopqrstuvwxyz" not in log and "[security-reroute] model=auto -> local-sec rules=[github_token]" in log, lambda: [l for l in log.splitlines() if "security" in l][-4:])
    check("pause logged", "pause-gate: paused providers=[local-a,local-b]" in log, lambda: [l for l in log.splitlines() if "pause" in l][-3:])
    STATE["paused"] = {"gpu-node": 0}
    time.sleep(11)  # the gate polls every 10 s while pause_providers is configured
    chat("hs", "memory job")
    c2 = calls()
    check("unpaused: local deployment back without a restart", c2[:1] == ["slow-hs"], lambda: c2)
    r_srv = chat("auto", "private key after unpause -----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC")
    m_srv = urllib.request.urlopen(f"http://127.0.0.1:{METRICS}/metrics").read().decode()
    check("security metric counted (served)", r_srv["status"] == 200 and 'tgr_security_reroute_total{rule="private_key",outcome="served"}' in m_srv, lambda: [l for l in m_srv.splitlines() if "security" in l])

    # --- on_unavailable = "redact": anonymise creds and fall back to cloud when local paused ---
    STATE["paused"] = {"gpu-node": 1}
    open("/tmp/tgr-smart-e2e.toml", "w").write(CFG.replace('target = "local-sec"', 'target = "local-sec"\non_unavailable = "redact"'))
    restart()
    calls()
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAsecretline123456\n-----END RSA PRIVATE KEY-----"
    btok = "mF_9.B5f-4.1JqM2x9kL0pQz"
    r_red = chat("auto", f"k:\n{pem}\nAuthorization: Bearer {btok}\ndb: postgres://u:S3cur3P4ss99@db:5432/x", images=1)
    rc_red = raw_calls()
    sent_json = json.dumps(rc_red[-1].get("messages", [])) if rc_red else ""
    m_red = urllib.request.urlopen(f"http://127.0.0.1:{METRICS}/metrics").read().decode()
    log_red = open("/tmp/tgr-smart-e2e.log").read()
    check(
        "security redact fallback: local paused -> anonymises secrets & serves on cloud (preserving images)",
        r_red["status"] == 200
        and rc_red[-1]["model"] == "answer-claude"
        and rc_red[-1]["images"] == 1
        and "<REDACTED:private_key#1>" in sent_json
        and "<REDACTED:bearer_token#1>" in sent_json
        and "postgres://u:<REDACTED:url_credentials#1>@db:5432/x" in sent_json
        and "MIIEowIBAAKCAQEAsecretline123456" not in sent_json
        and btok not in sent_json
        and "S3cur3P4ss99" not in sent_json
        and "private_key" in r_red["hdr"].get("x-tgr-security-redacted", "")
        and 'tgr_security_reroute_total{rule="bearer_token",outcome="redacted"}' in m_red
        and "MIIEowIBAAKCAQEAsecretline123456" not in log_red
        and btok not in log_red
        and "[security-redacted]" in log_red,
        lambda: (r_red["status"], r_red["hdr"], rc_red, sent_json[:250]),
    )
    # --- skip_target_over_tokens (redact mode, local is UP): big -> straight to cloud, small -> local ---
    STATE["paused"] = {}
    STATE["quota"] = {}
    restart()
    raw_calls()
    big = "x " * 200 + "\n-----BEGIN PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecretstuff"
    r_big = chat("auto", big)
    raw = raw_calls()
    models = [c["model"] for c in raw]
    sent_big = json.dumps([c.get("messages") for c in raw])
    check("security: over the token limit -> redacted, local never called, cloud serves",
          r_big["status"] == 200 and models == ["answer-claude"] and "<REDACTED:private_key#1>" in sent_big
          and "secretstuff" not in sent_big and r_big["hdr"].get("x-tgr-security-redacted") == "private_key",
          lambda: (r_big["status"], r_big["hdr"], models))
    r_small = chat("auto", big.replace("x " * 200, ""))
    c_small = calls()
    check("security: under the token limit -> local still serves", r_small["status"] == 200 and c_small == ["answer-local"], lambda: (r_small["status"], c_small))
    # --- smart rung_timeouts: answers after 2 s; deployment timeout 1 s ---
    r_slow = chat("auto-slow", "slow but patient")
    check("rung_timeouts overrides the deployment timeout", r_slow["status"] == 200 and r_slow["hdr"].get("x-tgr-rung") == "slow", lambda: (r_slow["status"], r_slow["hdr"]))
    r_cap = chat("auto-slow-capped", "slow and capped")
    check("control: without rung_timeouts the deployment timeout still cuts it off", r_cap["status"] == 200 and r_cap["hdr"].get("x-tgr-rung") == "local", lambda: (r_cap["status"], r_cap["hdr"]))
    calls()
    # --- a provider that timed out twice in one request: its third model is not tried ---
    calls()
    r_st = chat("auto-stuck", "stuck provider")
    c_st = calls()
    check("two timeouts of a provider -> its other models are skipped, next provider serves",
          r_st["hdr"].get("x-tgr-rung") == "glm" and c_st == ["late-1", "late-2", "answer-glm"]
          and "late3:provider-timeouts" in r_st["hdr"].get("x-tgr-skipped", ""), lambda: (r_st["hdr"], c_st))
    r_sc = chat("auto-stuck-control", "stuck provider, no limit")
    c_sc = calls()
    check("control: without the limit all three are tried", r_sc["hdr"].get("x-tgr-rung") == "glm" and c_sc == ["late-1", "late-2", "late-3", "answer-glm"], lambda: (r_sc["hdr"], c_sc))
    # --- emptiest window decides: new conversations avoid < 20%, a running one stays until 5% ---
    STATE["quota"] = {"claude": {"5h": 90, "7d": 90}, "zai": {"5h": 50, "7d": 50}, "minimax": {"5h": 40, "7d": 40}}
    restart()
    low_conv = [{"role": "user", "content": "emptiest window conv"}]
    r_l0 = chat("auto", msgs=low_conv)
    STATE["quota"]["claude"] = {"5h": 12, "7d": 90}
    restart()
    r_l1 = chat("auto", msgs=low_conv)
    r_l2 = chat("auto", "another new one, claude 5h at 12")
    STATE["quota"]["claude"] = {"5h": 4, "7d": 90}
    restart()
    r_l3 = chat("auto", msgs=low_conv)
    got = [(r["hdr"].get("x-tgr-rung"), r["hdr"].get("x-tgr-smart-stick")) for r in (r_l0, r_l1, r_l2, r_l3)]
    check("quota rule: running conv stays at 12%, new one avoids it, running one leaves at 4%",
          got == [("claude", "new"), ("claude", "stay"), ("glm", "new"), ("glm", "move_quota")], lambda: got)
    calls()
    # Short planning ask with tools -> Hard directly (claude 40+70=110 > mm 90 > glm 85-50=35).
    # The same ask without the keyword is Normal and goes to mm (90 > glm 85 > claude 40+10=50).
    STATE["quota"] = {"claude": {"5h": 40, "7d": 40}, "zai": {"5h": 85, "7d": 85}, "minimax": {"5h": 90, "7d": 90}}
    restart()
    bash_tool = [{"type": "function", "function": {"name": "bash"}}]
    r_go = chat("auto-tiered", msgs=[{"role": "user", "content": "go"}], tools=bash_tool)
    check("tiered control: no keyword -> not hard, not claude", r_go["hdr"].get("x-tgr-rung") != "claude" and r_go["hdr"].get("x-tgr-smart-tier") != "hard", lambda: r_go["hdr"])
    r_plan = chat("auto-tiered", msgs=[{"role": "user", "content": "plan the auth refactor"}], tools=[{"type": "function", "function": {"name": "bash"}}])
    check("tiered plan keyword -> hard (claude)", r_plan["hdr"].get("x-tgr-rung") == "claude" and r_plan["hdr"].get("x-tgr-smart-tier") == "hard", lambda: r_plan["hdr"])
finally:
    if tgr:
        tgr.terminate()
    gw.terminate()
    redis.terminate()
    prom.shutdown()
print("\n" + ("all passed" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
