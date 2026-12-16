#!/usr/bin/env python3
"""The tree chooses a real language model's words (local, offline).

Usage:
  export OMLX_API_KEY='your-key'        # if your local server needs a key
  python3 canopy_llm.py --list           # show the server's models
  python3 canopy_llm.py --model NAME     # write with canopy randomness

Talks to any local OpenAI-compatible server (tested with oMLX on an Apple silicon
Mac: Qwen 2.5 3B). Uses results/canopy_A.bin and canopy_B.bin from
measure_randomness.py: two half-minutes of wind, two texts.

Two modes, chosen automatically:
- token-by-token (strongest): if the server can continue a partial reply
  ("prefill") and returns each token's top candidates with probabilities, the
  canopy picks every token from those candidates, weighted by probability.
- line-by-line (fallback): the model writes one line at a time and the canopy's
  randomness seeds each line. oMLX does not support prefill, so this is what runs
  there.
Standard library only.
"""
import argparse, csv, json, math, os, sys, time, urllib.request, urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORTS = ["http://localhost:8000/v1", "http://localhost:1234/v1",
         "http://localhost:8080/v1", "http://localhost:11434/v1"]
PROMPT = "The wind"

API_KEY = os.environ.get("OMLX_API_KEY", "")

def call(url, payload=None, timeout=300):
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = "Bearer " + API_KEY
        headers["X-API-Key"] = API_KEY
    req = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise
        body = e.read().decode("utf-8", "replace")[:600]
        sys.exit(f"\nServer error {e.code}: {body}")

def find_server(endpoint):
    for base in ([endpoint] if endpoint else PORTS):
        try:
            data = call(base + "/models", timeout=3)
            return base, [m["id"] for m in data.get("data", [])]
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                if API_KEY:
                    sys.exit(f"Server at {base} rejected the key ({e.code}). Check it matches the key set in oMLX.")
                sys.exit(f"Server at {base} wants an API key, but none is set in this Terminal window. Run:  export OMLX_API_KEY='your-key'")
            continue
        except Exception:
            continue
    return None, []

class Canopy:
    """Uniform numbers in [0,1) from 4 bytes of canopy randomness at a time."""
    def __init__(self, path):
        self.b = path.read_bytes(); self.i = 0
    def u(self):
        if self.i + 4 > len(self.b):
            sys.exit("Ran out of canopy randomness; use fewer --tokens.")
        v = int.from_bytes(self.b[self.i:self.i + 4], "big"); self.i += 4
        return v / 2**32

SYSTEM = "You write poems in the manner of Walt Whitman's Leaves of Grass."
TASK = "Write a poem the wind wrote in the leaves of a tree."

def chat(base, model, prefix, extra):
    """Ask for the next token after an assistant reply that already begins with `prefix`."""
    body = {"model": model, "max_tokens": 1, "temperature": 0,
            "logprobs": True, "top_logprobs": extra.get("k", 20),
            "continue_final_message": True, "add_generation_prompt": False,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": TASK},
                         {"role": "assistant", "content": prefix, "prefix": True, "partial": True}]}
    return call(base + "/chat/completions", body)

def candidates(base, model, text, k):
    r = chat(base, model, text, {"k": k})
    lp = (r.get("choices") or [{}])[0].get("logprobs") or {}
    content = lp.get("content")
    if content and content[0].get("top_logprobs"):
        return [(c["token"], c["logprob"]) for c in content[0]["top_logprobs"]]
    return None

def prefill_works(base, model):
    """True if the server continues a partial assistant reply instead of starting a new one."""
    probes = [("The capital of France is Pa", "ris"), ("Once upon a ti", "me"),
              ("One, two, thr", "ee")]
    hits = 0
    for prefix, want in probes:
        try:
            c = candidates(base, model, prefix, 5)
        except Exception as e:
            print(f"(prefill test failed: {e})"); return False
        toks = [t for t, _ in (c or [])]
        ok = any(t.strip().lower().startswith(want) for t in toks[:3])
        hits += ok
        print(f"(prefill test: {prefix!r} -> {toks[:3]}{'  ok' if ok else ''})")
    return hits >= 2

def run_token_mode(base, model, canopy, prompt, n, k, temp, log):
    text = prompt
    for step in range(n):
        cands = candidates(base, model, text, k)
        if cands is None:
            return None
        w = [math.exp(lp / temp) for _, lp in cands]; tot = sum(w)
        x = canopy.u() * tot; acc = 0.0
        for (tok, lp), wi in zip(cands, w):
            acc += wi
            if x < acc:
                break
        log.append({"step": step, "canopy_value": round(x / tot, 4), "chosen": tok,
                    "chosen_prob": round(wi / tot, 3), "n_candidates": len(cands),
                    "top_candidate": cands[0][0]})
        text += tok
        print(tok, end="", flush=True)
    print()
    return text

def run_line_mode(base, model, canopy, prompt, n_lines, temp):
    """Fallback: the model writes one line at a time; the canopy seeds each line."""
    text = prompt; seeds = []
    for i in range(n_lines):
        seed = int(canopy.u() * 2**31); seeds.append(seed)
        ask = (f"{TASK} Here is the poem so far:\n\n{text}\n\n"
               + ("Finish this first line." if i == 0 else "Write only the next single line.")
               + " Reply with that text only.")
        r = call(base + "/chat/completions", {"model": model, "max_tokens": 40, "temperature": temp,
            "seed": seed, "messages": [{"role": "system", "content": SYSTEM},
                                       {"role": "user", "content": ask}]})
        lines = [l.strip() for l in r["choices"][0]["message"]["content"].strip().split("\n") if l.strip()]
        if i == 0 and len(lines) > 1 and lines[0].lower().rstrip(",.;:") == prompt.lower():
            lines = lines[1:]          # model repeated the prompt on its own line
        line = lines[0] if lines else ""
        if i == 0:
            if line.lower().startswith(prompt.lower()):
                line = line[len(prompt):]
            text = (prompt + (" " if line and line[0].isalnum() else "") + line.strip())
            print(text[len(prompt):])
        else:
            text += "\n" + line; print(line)
    return text, seeds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint"); ap.add_argument("--model")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--top", type=int, default=20, help="candidates per step")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--sources", default="A,B", help="which half-minutes of wind")
    ap.add_argument("--list", action="store_true", help="list the server's models and stop")
    a = ap.parse_args()

    base, models = find_server(a.endpoint)
    if not base:
        sys.exit("No local server found. Open oMLX, load Inkling-2-Mini-oQ4e-mtp and start its server.")
    print("Models on the server:", ", ".join(models) or "(none)")
    if a.list:
        return
    model = a.model or next((m for m in models if "nkling" in m), None)
    if not model:
        sys.exit("Choose one of the models above with --model NAME.")
    print(f"Server: {base}   Model: {model}\n")

    token_ok = prefill_works(base, model)
    print("Mode:", "the canopy picks every token" if token_ok else "prefill unsupported; the canopy seeds each line", "\n")
    report = [f"Prompt:\n{a.prompt}\n"]
    for s in a.sources.split(","):
        canopy = Canopy(HERE / "results" / f"canopy_{s.strip()}.bin")
        print(f"--- Wind {s} ---\n{a.prompt}", end="")
        log = []; t0 = time.time()
        if token_ok:
            text = run_token_mode(base, model, canopy, a.prompt, a.tokens, a.top, a.temperature, log)
            mode = "token-by-token: canopy picks each token from the model's top candidates"
        else:
            text, seeds = run_line_mode(base, model, canopy, a.prompt, max(1, a.tokens // 10), a.temperature)
            mode = f"line-by-line: canopy randomness seeds each line (seeds {seeds})"
        report.append(f"=== Wind {s} ({mode}; {time.time()-t0:.0f} s) ===\n{text}\n")
        if log:
            with open(HERE / "results" / f"llm_choices_{s.strip()}.csv", "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(log[0])); wr.writeheader(); wr.writerows(log)
        print()
    (HERE / "results" / "llm_passages.txt").write_text("\n".join(report))
    print("Saved results/llm_passages.txt (and llm_choices_*.csv in token mode).")

if __name__ == "__main__":
    main()
