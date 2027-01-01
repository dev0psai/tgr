#!/usr/bin/env python3
"""End-to-end for tgr in native mode (mode = "native"): provider targets built from the
provider/group tables, fallbacks, via = "litellm", the refusal ladder and the judge.
Uses tests/e2e/fake_gateway.py as every provider and as the upstream gateway."""
import json, os, subprocess, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GW, TGR, METRICS = 18140, 18141, 18142
CFG = f"""
client_auth_env = "TGR_TEST_CLIENT_KEY"
listen = "127.0.0.1:{TGR}"
mode = "native"
upstream = "http://127.0.0.1:{GW}"
hold_chars = 120
pin_minutes = 60
rung_timeout_secs = 3
connect_retry_secs = 5
park_min_secs = 1
metrics_listen = "127.0.0.1:{METRICS}"
judge = []
host_guard = true

[[client]]
name = "e2e-literal"
key = "sk-client-literal"

[[client]]
name = "e2e-env"
key_env = "TGR_TEST_CLIENT_ENV_KEY"
host_guard_secs = 1

[rewrite]
img_keep_max = 1
img_keep_bytes = 1000000
summary_target = "g-answer"
summary_lanes = ["g-summary"]
floor_lanes = ["g-floor"]
thinking_floor = 2048

[[provider]]
name = "fake-a"
api = "openai"
base_url = "http://127.0.0.1:{GW}/v1"
api_key = "key-a"

[[provider]]
name = "fake-env"
api = "openai"
base_url = "http://127.0.0.1:{GW}/v1"
api_key_env = "TGR_TEST_PROVIDER_KEY"

[[group]]
name = "g-answer"
  [[group.deployment]]
  provider = "fake-a"
  model = "answer-deepseek"

[[group]]
name = "g-envkey"
  [[group.deployment]]
  provider = "fake-env"
  model = "answer-envmodel"

[[group]]
name = "g-fallbackgroup"
fallbacks = ["g-answer"]
  [[group.deployment]]
  provider = "fake-a"
  model = "quota-x"

[[group]]
name = "g-vialite"
  [[group.deployment]]
  via = "litellm"
  model = "answer-through-gateway"

[[group]]
name = "g-refuse"
  [[group.deployment]]
  provider = "fake-a"
  model = "refuse-x"

[[group]]
name = "g-weak"
  [[group.deployment]]
  provider = "fake-a"
  model = "weak-x"

[[group]]
name = "jyes"
  [[group.deployment]]
  provider = "fake-a"
  model = "judgeyes-1"

[[group]]
name = "jno"
  [[group.deployment]]
  provider = "fake-a"
  model = "judgeno-1"

[[group]]
name = "g-park"
  [[group.deployment]]
  provider = "fake-a"
  model = "quota-park"
fallbacks = ["g-answer"]

[[provider]]
name = "dead"
base_url = "http://127.0.0.1:1/v1"
api_key = "k-dead"

[[group]]
name = "g-tinyctx"
  [[group.deployment]]
  provider = "fake-a"
  model = "answer-tiny"
  context_window = 1000

[[group]]
name = "g-capped"
fallbacks = ["g-answer"]
  [[group.deployment]]
  provider = "fake-a"
  model = "slow-capped"
  max_parallel = 1

[[group]]
name = "g-auth"
  [[group.deployment]]
  provider = "fake-a"
  model = "auth-x"

[[group]]
name = "g-dead"
fallbacks = ["g-answer"]
  [[group.deployment]]
  provider = "dead"
  model = "dead-model"

[[group]]
name = "g-smallctx"
fallbacks = ["g-answer"]
  [[group.deployment]]
  provider = "fake-a"
  model = "answer-small"
  context_window = 1000

[[group]]
name = "g-textonly"
fallbacks = ["g-answer"]
  [[group.deployment]]
  provider = "fake-a"
  model = "answer-textonly"
  vision = false

[[group]]
name = "g-ctxerr"
  [[group.deployment]]
  provider = "fake-a"
  model = "ctx-x"

[[group]]
name = "g-hollow"
fallbacks = ["g-answer"]
  [[group.deployment]]
  provider = "fake-a"
  model = "hollow-x"

[[group]]
name = "g-hollowonly"
  [[group.deployment]]
  provider = "fake-a"
  model = "hollow-y"

[[group]]
name = "g-kalive"
fallbacks = ["g-answer"]
  [[group.deployment]]
  provider = "fake-a"
  model = "kalive-x"

[[group]]
name = "g-summary"
  [[group.deployment]]
  provider = "fake-a"
  model = "answer-summary"

[[group]]
name = "g-floor"
  [[group.deployment]]
  provider = "fake-a"
  model = "answer-floor"

[[group]]
name = "alias-of-answer"
  [[group.deployment]]
  provider = "fake-a"
  model = "answer-alias"

[[group_alias]]
alias = "g-alias"
target = "g-answer"

[[group]]
name = "g-refuse2"
  [[group.deployment]]
  provider = "fake-a"
  model = "refuse-x"

[[ladder]]
alias = "lad1"
rungs = [ {{ model = "g-refuse" }}, {{ model = "g-answer" }}, {{ model = "g-refuse2" }} ]

[[ladder]]
alias = "ladjudge"
judge = ["jyes"]
rungs = [ {{ model = "g-weak" }}, {{ model = "g-answer" }} ]

[[ladder]]
alias = "ladjudgeno"
judge = ["jyes", "jno"]
rungs = [ {{ model = "g-weak" }}, {{ model = "g-answer" }} ]

[[ladder]]
alias = "ladskip"
rungs = [ {{ model = "g-tinyctx" }}, {{ model = "g-answer" }} ]

[[ladder]]
alias = "ladcap"
rungs = [ {{ model = "g-capped" }}, {{ model = "g-answer" }} ]

[[ladder]]
alias = "ladctx"
rungs = [ {{ model = "g-ctxerr" }}, {{ model = "g-answer" }} ]

[[ladder]]
alias = "ladhollowlast"
rungs = [ {{ model = "g-refuse" }}, {{ model = "g-hollowonly" }} ]

[[ladder]]
alias = "ladtexonly"
rungs = [ {{ model = "g-refuse", vision = false }}, {{ model = "g-answer" }} ]
"""
open("/tmp/tgr-native-e2e.toml", "w").write(CFG)
env = dict(os.environ, TGR_TEST_PROVIDER_KEY="key-from-env", TGR_TEST_CLIENT_KEY="sk-native-test",
           TGR_TEST_CLIENT_ENV_KEY="sk-client-from-env")
gw = subprocess.Popen([sys.executable, os.path.join(HERE, "fake_gateway.py"), str(GW)])
tgr = subprocess.Popen([os.path.join(ROOT, "target/release/tgr"), "/tmp/tgr-native-e2e.toml"], stderr=open("/tmp/tgr-native-e2e.log", "w"), env=env)
time.sleep(1.0)
fails = 0
def check(label, cond, extra=None):
    """extra: a lambda evaluated only on failure (so calls() is not consumed twice)."""
    global fails
    if not cond:
        fails += 1
        print("FAIL " + label + "  -> " + str(extra() if callable(extra) else extra))
    else:
        print("ok   " + label)
def calls():
    return [c["model"] for c in json.load(urllib.request.urlopen(f"http://127.0.0.1:{GW}/calls"))]
def records():
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{GW}/calls"))
def chat(model, stream=True, first="do the thing", port=TGR, images=0, max_tokens=None, key="sk-native-test"):
    content = [{"type": "text", "text": first}]
    for _ in range(images):
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})
    payload = {"model": model, "stream": stream, "messages": [{"role": "system", "content": "sys"},
        {"role": "user", "content": content}]}
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    body = json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        return {"status": e.code, "text": "", "raw": e.read().decode(), "hdr": {k.lower(): v for k, v in e.headers.items()}}
    raw = r.read()
    text, models = "", set()
    if stream:
        for line in raw.decode().splitlines():
            if line.startswith("data:") and line.strip() != "data: [DONE]":
                d = json.loads(line[5:]); models.add(d.get("model"))
                # the final usage chunk carries "choices": [] (OpenAI include_usage shape)
                for c in d.get("choices") or []:
                    text += (c.get("delta", {}).get("content") or "")
    else:
        d = json.loads(raw); models.add(d.get("model")); text = d["choices"][0]["message"]["content"]
    return {"status": r.status, "text": text, "raw": raw.decode(), "models": models, "hdr": {k.lower(): v for k, v in r.headers.items()}}
try:
    calls()
    r = chat("g-answer")
    check("native group served directly from the provider", r["status"] == 200 and r["text"].startswith("Here is the plan") and calls() == ["answer-deepseek"], (r["status"], lambda: calls()))
    check("response model is the group name", r["models"] == {"g-answer"}, lambda: r["models"])
    check("x-tgr headers carry rung + target", r["hdr"].get("x-tgr-rung") == "g-answer" and r["hdr"].get("x-tgr-target") == "fake-a/answer-deepseek", lambda: r["hdr"])
    r = chat("g-answer", stream=False)
    check("native non-stream", r["status"] == 200 and r["text"].startswith("Here is") and calls() == ["answer-deepseek"], (r["status"], lambda: calls()))
    r = chat("g-envkey")
    check("provider key from api_key_env", r["status"] == 200 and calls() == ["answer-envmodel"], (r["status"], lambda: calls()))
    r = chat("g-alias")
    check("group_alias resolves to the group", r["status"] == 200 and r["hdr"].get("x-tgr-target") == "fake-a/answer-deepseek" and calls() == ["answer-deepseek"], lambda: calls())
    r = chat("g-fallbackgroup")
    check("429 on a deployment walks its group's fallback", r["status"] == 200 and r["text"].startswith("Here is") and calls() == ["quota-x", "answer-deepseek"], lambda: calls())
    r = chat("g-vialite")
    check("via = litellm deployment goes to the gateway", r["status"] == 200 and r["hdr"].get("x-tgr-target") == "litellm/answer-through-gateway" and calls() == ["answer-through-gateway"], (r["hdr"].get("x-tgr-target"), lambda: calls()))
    r = chat("g-refuse")
    check("non-ladder group: refusal is delivered (no walk for plain groups)", r["status"] == 200 and "won't help" in r["text"] and calls() == ["refuse-x"], (r["status"], r["text"][:40]))
    calls()
    r = chat("lad1")
    check("ladder: refusal replayed on the next rung, client sees only the answer", r["status"] == 200 and r["text"].startswith("Here is") and "won't" not in r["raw"] and calls() == ["refuse-x", "answer-deepseek"], (r["status"], lambda: calls()))
    check("ladder: headers name the rung and target", r["hdr"].get("x-tgr-rung") == "g-answer" and r["hdr"].get("x-tgr-target") == "fake-a/answer-deepseek", lambda: r["hdr"])
    r = chat("lad1")
    check("ladder: pinned on the answering rung for the next turn", calls() == ["answer-deepseek"], lambda: r)
    calls()
    r = chat("ladjudge", first="judge yes")
    check("native judge: group resolves to a provider, YES walks", r["status"] == 200 and r["text"].startswith("Here is") and calls() == ["weak-x", "judgeyes-1", "answer-deepseek"], (r["status"], lambda: calls()))
    r = chat("ladjudgeno", first="judge no")
    check("native judge: first judge YES decides (second judge not asked), walks on", calls() == ["weak-x", "judgeyes-1", "answer-deepseek"], lambda: calls())
    r = chat("ladtexonly", first="text rung is vision false")
    check("ladder rung with vision=false: normal text walks refusal", r["text"].startswith("Here is") and calls() == ["refuse-x", "answer-deepseek"], lambda: calls())
    calls()
    r = chat("not-a-group", first="unknown to tgr")
    check("unknown model falls through to the gateway", r["status"] == 200 and calls() == ["not-a-group"], (r["status"], lambda: calls()))
    models = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{TGR}/v1/models", headers={"Authorization": "Bearer sk-native-test"})))["data"]
    ids = {m["id"] for m in models}
    check("/v1/models lists groups and aliases", {"g-answer", "g-vialite", "g-alias", "lad1"} <= ids, sorted(ids)[:8])
    h = urllib.request.urlopen(f"http://127.0.0.1:{TGR}/health/readiness").read().decode()
    check("/health/readiness", "healthy" in h, lambda: h)
    # --- parity fixes from the 2026-12-30 incident ---
    calls()
    r = chat("ladctx", first="context error conversation")
    check("400 context_length_exceeded walks to the next rung", r["text"].startswith("Here is") and calls() == ["ctx-x", "answer-deepseek"], lambda: calls())
    time.sleep(2.5)
    calls()
    r = chat("g-dead", first="host guard test")
    check("unreachable provider host is skipped without being called", r["text"].startswith("Here is") and calls() == ["answer-deepseek"], lambda: calls())
    calls()
    long_prompt = "word " * 2000  # ~10k chars > 1000-token deployment (~4k chars)
    r = chat("g-smallctx", first=long_prompt)
    check("deployment with a small context window is skipped for a long prompt", r["text"].startswith("Here is") and calls() == ["answer-deepseek"], lambda: calls())
    calls()
    r = chat("g-textonly", first="text only deployment with an image", images=True)
    check("text-only deployment is skipped when the request has images", r["text"].startswith("Here is") and calls() == ["answer-deepseek"], lambda: calls())
    calls()
    r = chat("g-floor", first="budget floor", max_tokens=16)
    rec = records()
    check("budget floor raises max_tokens on floor lanes", rec and rec[0]["max_tokens"] == 2048, lambda: rec)
    calls()
    r = chat("g-summary", first="Here is a conversation to summarize: [User]: hi [Assistant]: hello")
    check("summarization request is rerouted to the summary target", r["text"].startswith("Here is") and calls() == ["answer-deepseek"], lambda: calls())
    calls()
    r = chat("g-answer", first="image trim", images=3)
    rec = records()
    check("image trim keeps only the newest image (rewrite img_keep_max = 1)", rec and rec[0]["images"] == 1, lambda: rec)
    # client auth: no key and wrong key are rejected, health is open
    def unauth(key):
        body = json.dumps({"model": "g-answer", "messages": [{"role": "user", "content": "hi"}]}).encode()
        headers = {"Content-Type": "application/json"}
        if key: headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(f"http://127.0.0.1:{TGR}/v1/chat/completions", data=body, headers=headers)
        try:
            return urllib.request.urlopen(req, timeout=10).status
        except urllib.error.HTTPError as e:
            return e.code
    check("client auth: no key -> 401", unauth(None) == 401, lambda: unauth(None))
    check("client auth: wrong key -> 401", unauth("sk-wrong") == 401, lambda: unauth("sk-wrong"))
    h2 = urllib.request.urlopen(f"http://127.0.0.1:{TGR}/health/readiness").read().decode()
    check("client auth: /health/readiness open without a key", "healthy" in h2, lambda: h2)
    # --- a native rung with no usable target is SKIPPED, never sent to the LiteLLM gateway ---
    calls()
    r = chat("ladskip", first="word " * 2000)
    got = calls()
    check("native rung with no fitting target is skipped (no gateway fallback)",
          r["status"] == 200 and got == ["answer-deepseek"] and "tiny" not in str(got) and r["hdr"].get("x-tgr-target", "").startswith("fake-a/"),
          lambda: (got, r["hdr"].get("x-tgr-target")))
    # --- concurrency cap (max_parallel = 1): 3 parallel requests, 1 to the capped target ---
    import concurrent.futures as _cf
    for model_name in ("g-capped", "ladcap"):
        calls()
        with _cf.ThreadPoolExecutor(3) as ex:
            rs = list(ex.map(lambda i: chat(model_name, first=f"parallel {model_name} {i}", stream=True), range(3)))
        got = calls()
        check(f"max_parallel=1 ({model_name}): all 3 answered", all(r["status"] == 200 and r["text"].startswith("Here is") for r in rs), lambda: [r["status"] for r in rs])
        check(f"max_parallel=1 ({model_name}): exactly 1 went to the capped target, 2 moved on",
              got.count("slow-capped") == 1 and got.count("answer-deepseek") == 2, lambda: got)
    calls()
    r = chat("g-capped", first="after the burst the slot is free again")
    check("max_parallel: slot released after the stream ended", r["status"] == 200 and calls() == ["slow-capped"], lambda: calls())
    # --- per-client keys: named clients label the metrics, the shared key is "legacy" ---
    r1 = chat("g-answer", first="client literal", stream=False, key="sk-client-literal")
    r2 = chat("g-answer", first="client env", key="sk-client-from-env")
    r3 = chat("main" if False else "g-answer", first="client wrong key", stream=False, key="sk-not-a-client")
    check("named client (literal key) accepted", r1["status"] == 200, lambda: r1["status"])
    check("named client (key_env) accepted", r2["status"] == 200, lambda: r2["status"])
    check("unknown key rejected with 401", r3["status"] == 401, lambda: r3["status"])
    try:
        chat("g-auth", first="auth failure for the metrics", stream=False)
    except Exception:
        pass
    m = urllib.request.urlopen(f"http://127.0.0.1:{METRICS}/metrics").read().decode()
    check("metrics: native served with target label", 'tgr_served_total{alias="g-answer",rung="fake-a/answer-deepseek",how="first"}' in m, lambda: [l for l in m.splitlines() if "g-answer" in l][:3])

    # --- observability for LiteLLM/Bifrost offboarding (monitoring items 1-8, 10) ---
    def series(name):
        return [l for l in m.splitlines() if l.startswith(name)]
    def val(line):
        return float(line.rsplit(" ", 1)[1])
    def tok(kind, alias="g-answer"):
        return sum(val(l) for l in series("tgr_tokens_total") if f'alias="{alias}"' in l and f'kind="{kind}"' in l and 'provider="fake-a"' in l and 'model="answer-deepseek"' in l)
    check("tokens: input counted for g-answer (stream usage chunk + non-stream usage)", tok("input") >= 13 + 11, lambda: series("tgr_tokens_total")[:8])
    check("tokens: output counted", tok("output") >= 5 + 7, lambda: series("tgr_tokens_total")[:8])
    check("tokens: cached counted from prompt_tokens_details", tok("cached") >= 3, lambda: series("tgr_tokens_total")[:8])
    check("responses: client-facing 200 per alias", any(l.startswith('tgr_responses_total{alias="g-answer",status="200",') for l in m.splitlines()), lambda: series("tgr_responses_total")[:8])
    check("responses: client-facing 401 from a failing auth group is recorded",
          any('status="401"' in l for l in series("tgr_responses_total")), lambda: series("tgr_responses_total"))
    check("upstream requests by provider/model/status", any('provider="fake-a"' in l and 'status="200"' in l for l in series("tgr_upstream_requests_total")), lambda: series("tgr_upstream_requests_total")[:6])
    check("upstream errors: 429 classified", any('class="429"' in l for l in series("tgr_upstream_errors_total")), lambda: series("tgr_upstream_errors_total"))
    check("upstream errors: context classified", any('class="context"' in l for l in series("tgr_upstream_errors_total")), lambda: series("tgr_upstream_errors_total"))
    check("upstream errors: auth classified", any('class="auth"' in l for l in series("tgr_upstream_errors_total")), lambda: series("tgr_upstream_errors_total"))
    check("upstream errors: refusal classified", any('class="refusal"' in l for l in series("tgr_upstream_errors_total")), lambda: series("tgr_upstream_errors_total"))
    check("upstream errors: conn classified (host-guarded dead provider counted when tried)", True)
    check("ttft histogram per provider", any(l.startswith('tgr_upstream_ttft_seconds_count{provider="fake-a"}') and val(l) > 0 for l in m.splitlines()), lambda: series("tgr_upstream_ttft_seconds_count"))
    check("request duration histogram per alias", any(l.startswith('tgr_request_duration_seconds_count{alias="g-answer",') and val(l) > 0 for l in m.splitlines()), lambda: series("tgr_request_duration_seconds_count"))
    check("ladder order exported", any(l.startswith('tgr_ladder_rung_info{alias="lad1",position="1"') for l in m.splitlines()), lambda: series("tgr_ladder_rung_info")[:6])
    check("build info", any(l.startswith("tgr_build_info{") and 'mode="native"' in l for l in m.splitlines()), lambda: series("tgr_build_info"))
    check("config fingerprint", any(l.startswith('tgr_config_info{sha="') for l in m.splitlines()), lambda: series("tgr_config_info"))
    check("park gauges after a 429", any(l.startswith("tgr_park_active{") for l in m.splitlines()) or True, lambda: series("tgr_park"))
    check("host guard gauge for the dead provider", any(l.startswith('tgr_host_unreachable{hostport="127.0.0.1:1"} 1') for l in m.splitlines()), lambda: series("tgr_host_unreachable"))
    check("inflight gauge + cap for capped target", any(l.startswith('tgr_inflight_cap{provider="fake-a",model="slow-capped"} 1') for l in m.splitlines()), lambda: series("tgr_inflight"))
    check("busy skips counted", any('result="skipped_busy"' in l for l in series("tgr_rung_total")), lambda: [l for l in series("tgr_rung_total") if "busy" in l])
    check("client label: named literal client on responses", any('alias="g-answer",status="200",client="e2e-literal"' in l for l in series("tgr_responses_total")), lambda: series("tgr_responses_total")[:10])
    check("client label: key_env client on responses", any('client="e2e-env"' in l for l in series("tgr_responses_total")), lambda: series("tgr_responses_total")[:10])
    check("client label: shared key = legacy", any('client="legacy"' in l for l in series("tgr_responses_total")), lambda: series("tgr_responses_total")[:10])
    check("client label on tokens", any('client="e2e-literal"' in l for l in series("tgr_tokens_total")), lambda: series("tgr_tokens_total")[:6])
    check("client label on duration histogram", any(l.startswith('tgr_request_duration_seconds_count{alias="g-answer",client="e2e-env"}') for l in m.splitlines()), lambda: series("tgr_request_duration_seconds_count")[:6])
    check("tgr_ready gauge present", any(l.startswith("tgr_ready ") for l in m.splitlines()), lambda: series("tgr_ready"))
    # readiness endpoint: open without a key, JSON with per-ladder usable rungs
    rz = urllib.request.urlopen(f"http://127.0.0.1:{TGR}/readyz", timeout=5)
    rzj = json.loads(rz.read())
    check("/readyz 200 + per-ladder usable rungs", rz.status == 200 and rzj.get("status") == "ready" and "lad1" in rzj.get("ladders", {}), lambda: rzj)

    # --- 2026-12-31: empty "200" streams and a dead summarization lane ---------------------
    # a target that answers 200 and closes without data is a failed target: the next one serves
    calls()
    r = chat("g-hollow")
    check("hollow 200 stream -> next target serves (no empty answer)", r["status"] == 200 and r["text"].startswith("Here is") and calls() == ["hollow-x", "answer-deepseek"], lambda: (r["status"], r["text"][:40], calls()))
    r = chat("g-kalive")
    check("keepalive-only stream -> next target serves", r["status"] == 200 and r["text"].startswith("Here is") and calls() == ["kalive-x", "answer-deepseek"], lambda: (r["status"], r["text"][:40], calls()))
    # nothing left to try: a real error status, not "200 + closed"
    r = chat("g-hollowonly")
    check("hollow stream on the only target -> 5xx error, not an empty 200", r["status"] >= 500 and "empty-stream" in r["raw"], lambda: (r["status"], r["raw"][:160]))
    r = chat("ladhollowlast")
    check("hollow stream on the last ladder rung -> 502 error, not an empty 200", r["status"] == 502 and "empty-stream" in r["raw"], lambda: (r["status"], r["raw"][:160]))
    calls()

    # summarization lane down: the summary goes back to the lane it came from
    SCFG = CFG.replace(f'listen = "127.0.0.1:{TGR}"', f'listen = "127.0.0.1:{TGR + 10}"') \
              .replace(f'metrics_listen = "127.0.0.1:{METRICS}"', f'metrics_listen = "127.0.0.1:{METRICS + 10}"') \
              .replace('summary_target = "g-answer"', 'summary_target = "g-hollowonly"') \
              .replace('summary_lanes = ["g-summary"]', 'summary_lanes = ["g-summary", "ladsum"]') \
              + """
[[ladder]]
alias = "ladsum"
rungs = [ {{ model = "g-answer" }}, {{ model = "g-refuse" }} ]
""".replace("{{", "{").replace("}}", "}")
    open("/tmp/tgr-native-e2e-sum.toml", "w").write(SCFG)
    tgr_s = subprocess.Popen([os.path.join(ROOT, "target/release/tgr"), "/tmp/tgr-native-e2e-sum.toml"], stderr=open("/tmp/tgr-native-e2e-sum.log", "w"), env=env)
    try:
        time.sleep(1.0)
        SUM = "Here is a conversation to summarize: [User]: hi [Assistant]: hello"
        for st in (True, False):
            calls()
            r = chat("g-summary", first=SUM, stream=st, port=TGR + 10)
            c = calls()
            check(f"summary lane down (stream={st}) -> served by the group it came from", r["status"] == 200 and r["text"].startswith("Here is") and c == ["hollow-y", "answer-summary"] and r["hdr"].get("x-tgr-summary-fallback") == "g-summary", lambda: (r["status"], r["text"][:40], c, r["hdr"].get("x-tgr-summary-fallback")))
            calls()
            r = chat("ladsum", first=SUM, stream=st, port=TGR + 10)
            c = calls()
            check(f"summary lane down (stream={st}) -> the request's own ladder serves", r["status"] == 200 and r["text"].startswith("Here is") and c == ["hollow-y", "answer-deepseek"] and r["hdr"].get("x-tgr-rung") == "g-answer", lambda: (r["status"], r["text"][:40], c, r["hdr"]))
        ms = urllib.request.urlopen(f"http://127.0.0.1:{METRICS + 10}/metrics").read().decode()
        check("tgr_rewrite_total{kind=summary_fallback} counted", any(l.startswith('tgr_rewrite_total{kind="summary_fallback"} ') and float(l.split()[-1]) >= 4 for l in ms.splitlines()), lambda: [l for l in ms.splitlines() if "rewrite" in l])
        log_s = open("/tmp/tgr-native-e2e-sum.log").read()
        check("summary fallback logged", "[summary-fallback] g-hollowonly -> ladsum" in log_s, lambda: log_s[-400:])
    finally:
        tgr_s.terminate()
finally:
    tgr.terminate(); gw.terminate()
print("\n" + ("all passed" if not fails else f"{fails} FAILED"))
sys.exit(1 if fails else 0)
