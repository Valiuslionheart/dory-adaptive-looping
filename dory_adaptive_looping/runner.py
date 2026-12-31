"""CLI runner for request-level adaptive Dory2.0 inference."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

from . import __version__
from .client import InferenceError, VLLMClient
from .policy import DifficultyEstimator


FIELDS = [
    "id", "question", "backend", "controller_version", "loops",
    "difficulty_score", "difficulty_level", "decision_reasons",
    "expected", "got", "correct", "latency_s", "prompt_tokens",
    "output_tokens", "finish_reason", "response",
]


def extract_answer(response: str) -> str:
    """Extract the final Answer: line, matching the fixed-loop baseline."""
    for line in reversed(response.splitlines()):
        clean = line.replace("*", "").replace("$", "").strip()
        if clean.lower().startswith("answer:"):
            return clean.split(":", 1)[1].strip().rstrip(".")
    return ""


def load_questions(path: str) -> list[dict]:
    questions = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                question = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(question, dict) or not isinstance(question.get("question"), str):
                raise ValueError(f"{path}:{line_number}: each item needs a string 'question'")
            if "id" not in question:
                question["id"] = f"line-{line_number}"
            questions.append(question)
    if not questions:
        raise ValueError(f"No questions found in {path}")
    return questions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Choose a Dory2.0 loop budget for each request, then call vLLM."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000",
                        help="vLLM server base URL (with or without trailing /v1)")
    parser.add_argument("--model", default="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16")
    parser.add_argument("--questions", default="questions.jsonl")
    parser.add_argument("--out", default="results/adaptive.csv")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--dry-run", action="store_true",
                        help="show per-question loop decisions without contacting a server")
    return parser


def run(args: argparse.Namespace) -> int:
    questions = load_questions(args.questions)
    estimator = DifficultyEstimator()

    if args.dry_run:
        for question in questions:
            decision = estimator.estimate(question["question"])
            print(json.dumps({
                "id": question["id"],
                "loops": decision.loop_count,
                "score": decision.score,
                "level": decision.level,
                "reasons": decision.reasons,
            }))
        return 0

    client = VLLMClient(
        base_url=args.url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not output_path.exists() or output_path.stat().st_size == 0

    with output_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        for question in questions:
            prompt = question["question"]
            decision = estimator.estimate(prompt)
            # Keep the answer delimiter identical to the fixed-loop baseline,
            # so both runners can use the same exact-match extraction logic.
            request_prompt = prompt + "\nEnd with a line: Answer: <value>"
            try:
                data, elapsed = client.complete(request_prompt, decision.loop_count)
            except InferenceError as exc:
                print(f"ERROR {question['id']}: {exc}", file=sys.stderr)
                return 1

            choice = data["choices"][0]
            message = choice.get("message") or {}
            response_text = message.get("content") or ""
            if not isinstance(response_text, str):
                response_text = json.dumps(response_text, ensure_ascii=False)
            usage = data.get("usage") or {}
            expected = str(question.get("answer", ""))
            got = extract_answer(response_text)

            writer.writerow({
                "id": question["id"],
                "question": prompt,
                "backend": "vllm",
                "controller_version": __version__ + "/" + estimator.version,
                "loops": decision.loop_count,
                "difficulty_score": decision.score,
                "difficulty_level": decision.level,
                "decision_reasons": " | ".join(decision.reasons),
                "expected": expected,
                "got": got,
                "correct": int(got == expected) if expected else "",
                "latency_s": round(elapsed, 3),
                "prompt_tokens": usage.get("prompt_tokens", ""),
                "output_tokens": usage.get("completion_tokens", ""),
                "finish_reason": choice.get("finish_reason", ""),
                "response": response_text,
            })
            handle.flush()
            print(
                f"{question['id']} loops={decision.loop_count} "
                f"level={decision.level} score={decision.score:.2f} "
                f"got={got!r} latency={elapsed:.2f}s"
            )

    print(f"Saved adaptive results to {output_path}")
    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
