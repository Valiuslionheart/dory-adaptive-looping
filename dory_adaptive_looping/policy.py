"""Transparent request-level difficulty estimation and loop selection.

This is a deterministic heuristic baseline, not a trained model or a claim
that prompt difficulty can be inferred perfectly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class LoopDecision:
    loop_count: int
    score: float
    level: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        result = asdict(self)
        result["reasons"] = list(self.reasons)
        return result


class DifficultyEstimator:
    """Map a prompt to a Dory2.0 loop budget in the range 1..4."""

    version = "heuristic-v1"

    _HIGH_COMPLEXITY = (
        "prove", "proof", "derive", "derivation", "theorem", "rigorous",
        "formal verification", "optimize", "optimise", "optimization",
        "optimisation", "debug", "diagnose", "refactor", "architect",
        "architecture", "implement", "research-grade",
    )
    _MEDIUM_COMPLEXITY = (
        "calculate", "compute", "solve", "explain", "analyze", "analyse",
        "compare", "evaluate", "justify", "reason", "how many",
        "step by step", "step-by-step", "show your work", "show the steps",
        "determine", "estimate",
    )
    _MULTI_STEP = (
        "multi-step", "multiple steps", "in several steps", "step by step",
        "step-by-step", "show your work", "show the derivation",
    )
    _CONSTRAINTS = (
        "subject to", "under the constraint", "given that", "such that",
        "if and only if", "with the following constraints",
    )

    @staticmethod
    def _matches(text: str, phrases: tuple[str, ...]) -> list[str]:
        return [phrase for phrase in phrases if phrase in text]

    def estimate(self, prompt: str) -> LoopDecision:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        text = prompt.lower()
        words = re.findall(r"\b[\w']+\b", text)
        word_count = len(words)
        score = 0.0
        reasons: list[str] = []

        high = self._matches(text, self._HIGH_COMPLEXITY)
        if high:
            weight = min(3.0 + 0.6 * (len(high) - 1), 4.2)
            score += weight
            reasons.append("high-complexity cues: " + ", ".join(high))

        medium = self._matches(text, self._MEDIUM_COMPLEXITY)
        if medium:
            weight = min(1.3 + 0.35 * (len(medium) - 1), 2.3)
            score += weight
            reasons.append("reasoning cues: " + ", ".join(medium))

        multi_step = self._matches(text, self._MULTI_STEP)
        if multi_step:
            score += 1.2
            reasons.append("explicit multi-step reasoning")

        constraints = self._matches(text, self._CONSTRAINTS)
        if constraints:
            score += 0.8
            reasons.append("explicit constraints or conditional relationships")

        if chr(96) * 3 in prompt or re.search(r"(?m)^\s{4,}\S", prompt):
            score += 2.0
            reasons.append("code block or indented code detected")
        elif any(token in text for token in ("stack trace", "traceback", "function(", "def ")):
            score += 1.4
            reasons.append("code or debugging context detected")

        # Prompt length is a weak signal only; it must not dominate the decision.
        if word_count > 80:
            score += 0.8
            reasons.append("long prompt (>80 words)")
        if word_count > 200:
            score += 0.8
            reasons.append("very long prompt (>200 words)")
        if word_count > 400:
            score += 0.8
            reasons.append("extended prompt (>400 words)")

        list_items = re.findall(r"(?m)^\s*(?:\d+[.)]|[-*])\s+\S", prompt)
        if len(list_items) >= 2:
            score += 0.8
            reasons.append("multiple explicit subtasks")

        question_count = prompt.count("?")
        if question_count >= 3:
            score += 0.6
            reasons.append("multiple questions in one request")

        score = round(score, 2)

        # Reserve one loop for clearly short, direct requests. Everything else
        # starts at two loops, matching NVIDIA's recommended general baseline.
        if word_count <= 12 and score < 1.3:
            loops, level = 1, "simple"
            reasons.append("short, direct request")
        elif score < 3.5:
            loops, level = 2, "standard"
            if not reasons:
                reasons.append("no strong complexity signals; use two-loop default")
        elif score < 6.5:
            loops, level = 3, "complex"
        else:
            loops, level = 4, "very_complex"

        return LoopDecision(
            loop_count=max(1, min(4, loops)),
            score=score,
            level=level,
            reasons=tuple(reasons),
        )
