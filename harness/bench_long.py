#!/usr/bin/env python3
# Long-context arm probe: prefill throughput at depth, needle recall, warm decode.
# usage: bench_long.py <base-url>  (OpenAI-compatible)
import sys, time, urllib.request, json

BASE = sys.argv[1].rstrip("/")
req = urllib.request.Request(BASE + "/v1/models")
model = json.load(urllib.request.urlopen(req, timeout=30))["data"][0]["id"]
print("model:", model)
h = json.load(urllib.request.urlopen(BASE + "/health", timeout=10))
print("max_context:", h.get("max_context"), "loaded:", h.get("loaded"))

PARA = ("The harbormaster keeps a ledger of every ship that passes the narrow strait. "
        "Each entry records the mast colour, the cargo manifest, and the hour of passage. "
        "Clerks copy the ledger nightly so that no single page can be lost to weather. ")

def prompt_tokens(n_words):
    words = (PARA.split() * (n_words // len(PARA.split()) + 1))[:n_words]
    return " ".join(words)

def chat(content, max_tokens, timeout=1800):
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0}
    for attempt in range(4):
        t0 = time.time()
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                headers = {"Content-Type": "application/json"}), timeout=timeout))
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(6)
    dt = time.time() - t0
    u = r.get("usage", {})
    pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    txt = r["choices"][0]["message"]["content"] or ""
    return pt, ct, dt, txt

# ~40k and ~100k word English fixtures (~1.3 tok/word on this vocab)
for name, words in (("CTX~40k", 30000), ("CTX~100k", 78000)):
    p = prompt_tokens(words)
    pt, ct, dt, txt = chat(p + "\nQuestion: what do the clerks copy nightly? Answer with three words.", 8)
    print(f"{name} prompt={pt} total={dt:.1f}s rate={(pt+ct)/dt:6.0f} tok/s (mixed) text={txt[:40]!r}")
    pt2, ct2, dt2, _ = chat(p + "\nQuestion: what do the clerks copy nightly? Answer with three words.", 60)
    print(f"{name} WARM out={ct2} in {dt2:.1f}s -> ~ {ct2/dt2:4.1f} tok/s")

# needle recall deep in a ~100k prompt
needle = "The amber lighthouse keeper signed the page with the number 4471."
p = prompt_tokens(78000)
idx = int(len(p) * 0.88)
p2 = p[:idx] + "\n" + needle + "\n" + p[idx:]
pt, ct, dt, txt = chat(p2 + "\nQuestion: what number did the amber lighthouse keeper sign? Answer with the digits only.", 40)
print(f"NEEDLE@~{pt} prompt total={dt:.1f}s found={'4471' in txt} text={txt[:60]!r}")
