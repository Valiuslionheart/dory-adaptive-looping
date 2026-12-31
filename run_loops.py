#!/usr/bin/env python3
"""Fixed-loop baseline for Dory 2.0 via an OpenAI-compatible server."""
import argparse, csv, json, os, time, urllib.request

FIELDS = ["id", "backend", "loops", "expected", "got", "correct", "latency_s",
          "prompt_tokens", "output_tokens", "finish_reason", "temperature",
          "top_p", "response"]

def ask(args, question, loops):
    body = {"model": args.model, "temperature": args.temperature,
            "top_p": args.top_p, "max_tokens": args.max_tokens,
            "messages": [{"role": "user", "content": question +
                          "\nEnd with a line: Answer: <value>"}]}
    if args.backend == "vllm":  # documented per-request loop count
        body["vllm_xargs"] = {"num_loops": loops}
    req = urllib.request.Request(args.url + "/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.load(r)
    return data, time.perf_counter() - start

def extract(text):
    for line in reversed(text.splitlines()):
        clean = line.replace("*", "").replace("$", "").strip()
        if clean.lower().startswith("answer:"):
            return clean.split(":", 1)[1].strip().rstrip(".")
    return ""

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["vllm", "llamacpp"], required=True)
    p.add_argument("--loops", type=int, nargs="+", required=True,
                   help="llamacpp: ONE value, matching how the server was started")
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--model", default="dory")
    p.add_argument("--questions", default="questions.jsonl")
    p.add_argument("--out", default="results/baseline.csv")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    args = p.parse_args()
    if args.backend == "llamacpp" and len(args.loops) != 1:
        p.error("llama.cpp fixes the loop count at server start: pass one value")
    if any(k not in (1, 2, 3, 4) for k in args.loops):
        p.error("Dory2.0 supports loop counts 1, 2, 3, or 4")

    with open(args.questions, encoding="utf-8") as f:
        questions = [json.loads(l) for l in f if l.strip()]
    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for q in questions:
            for k in args.loops:
                data, secs = ask(args, q["question"], k)
                choice, usage = data["choices"][0], data.get("usage", {})
                text = choice["message"].get("content") or ""
                got = extract(text)
                w.writerow({"id": q["id"], "backend": args.backend, "loops": k,
                            "expected": q["answer"], "got": got,
                            "correct": int(got == q["answer"]),
                            "latency_s": round(secs, 2),
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "output_tokens": usage.get("completion_tokens"),
                            "finish_reason": choice.get("finish_reason"),
                            "temperature": args.temperature, "top_p": args.top_p,
                            "response": text})
                f.flush()
                print(f"{q['id']} loops={k} got={got!r} {secs:.1f}s")

if __name__ == "__main__":
    main()
