#!/usr/bin/env python3
# Published English bench for the P1001 engine comparison (Strata vs Basalt, RTX 5050).
# One run = correctness probe + cold prefill at ~4k/32k/64k + warm decode estimate + pure decode probe.
import json, time, urllib.request, random, sys
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
req = urllib.request.Request(BASE + "/v1/models")
model = json.load(urllib.request.urlopen(req, timeout=30))["data"][0]["id"]
print("model:", model)

random.seed(12345)
WORDS = ["system","level","memory","stream","address","block","cache","module","schema","source",
         "sink","layer","weight","mask","window","step","event","request","answer","buffer"]
def big_prompt(ntarget_words):
    parts = []
    n = 0
    while n < ntarget_words:
        parts.append(" ".join(random.choice(WORDS) for _ in range(8)))
        n += 9
    return ". ".join(parts) + ". How many sentences are in the text above? Answer with a single number."

def chat(prompt, maxtok=150, timeout=1800):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": 0.0}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}), timeout=timeout))
    return r, time.time() - t0

r, d = chat("What is 7*8? Answer with a number.", 40)
txt = r["choices"][0]["message"].get("content") or r["choices"][0]["message"].get("reasoning_content", "")
print(f"CORRECT probe {d:.1f}s text={str(txt)[:60]!r}")

for tw, name in ((900, "CTX~4k"), (7500, "CTX~32k"), (15000, "CTX~64k")):
    p = big_prompt(tw)
    r, d = chat(p, 150)
    u = r["usage"]; pt, ct = u["prompt_tokens"], u["completion_tokens"]
    print(f"{name} prompt={pt} total={d:.1f}s rate={pt/d:5.0f} tok/s (prefill+decode mixed, 150 out)")
    r2, d2 = chat(p, 60)
    u2 = r2["usage"]; ct2 = u2["completion_tokens"]
    print(f"{name} WARM out={ct2} in {d2:.1f}s -> ~{ct2/d2:5.1f} tok/s")

r3, d3 = chat("Write 300 words about how RAM and SSD tiers interact in hybrid inference. No headings.", 300)
u3 = r3["usage"]
print(f"DECODE out={u3['completion_tokens']} in {d3:.1f}s -> ~{u3['completion_tokens']/d3:5.1f} tok/s")
