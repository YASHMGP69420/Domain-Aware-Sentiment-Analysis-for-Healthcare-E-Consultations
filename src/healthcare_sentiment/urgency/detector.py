"""Decoupled clinical urgency classifier for healthcare e-consultations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

UrgencyLabel = Literal["Critical", "Non-Critical"]
ChunkStrategy = Literal["full", "head_tail"]

_DEFAULT_LEXICON: list[tuple[str, str, float]] = [
    # Cardiac
    (r"\bcrushing chest\b", "crushing chest", 0.90),
    (r"\bchest pain\b", "chest pain", 0.85),
    (r"\bradiating to\b.*?\barm\b", "radiating to arm", 0.70),
    # Respiratory
    (r"\bcannot breathe\b", "cannot breathe", 0.90),
    (r"\bshortness of breath\b", "shortness of breath", 0.85),
    (r"\bdifficulty breathing\b", "difficulty breathing", 0.85),
    (r"\bdyspnea\b", "dyspnea", 0.80),
    (r"\bswollen rapidly\b", "swollen rapidly", 0.65),
    # Neurological
    (r"\bslurred speech\b", "slurred speech", 0.90),
    (r"\bblurred vision\b", "blurred vision", 0.75),
    (r"\bneck stiffness\b", "neck stiffness", 0.80),
    (r"\bconfusion\b", "confusion", 0.65),
    (r"\bunconscious\b", "unconscious", 0.95),
    (r"\bfainting\b", "fainting", 0.75),
    (r"\bseizure\b", "seizure", 0.90),
    # Severe systemic / emergency
    (r"\bhigh fever\b", "high fever", 0.60),
    (r"\b104\s*f\b", "104f", 0.75),
    (r"\bemergency help\b", "emergency help", 0.85),
    (r"\bsuicidal\b", "suicidal", 0.95),
    (r"\bsevere bleeding\b", "severe bleeding", 0.90),
]


@dataclass(frozen=True)
class UrgencyResult:
    """Result of clinical urgency classification."""

    label: UrgencyLabel
    score: float
    matched_flags: list[str]
    negated_flags: list[str]
    chunk_strategy: ChunkStrategy


class UrgencyDetector:
    """Clinical urgency detector independent of sentiment polarity."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._patterns: list[tuple[re.Pattern[str], str, float]] = [
            (re.compile(pattern, re.IGNORECASE), name, weight)
            for pattern, name, weight in _DEFAULT_LEXICON
        ]

    def predict(self, text: str) -> UrgencyResult:
        """Classify text as Critical or Non-Critical with urgency score in [0.0, 1.0]."""
        normalized = " ".join((text or "").split())
        if not normalized:
            return UrgencyResult(
                label="Non-Critical",
                score=0.0,
                matched_flags=[],
                negated_flags=[],
                chunk_strategy="full",
            )

        matched_flags: list[str] = []
        max_weight = 0.0
        extra_weight = 0.0

        for pattern, name, weight in self._patterns:
            if pattern.search(normalized):
                matched_flags.append(name)
                if weight > max_weight:
                    if max_weight > 0.0:
                        extra_weight += 0.05
                    max_weight = weight
                else:
                    extra_weight += 0.05

        score = min(1.0, max(0.0, max_weight + extra_weight)) if matched_flags else 0.0
        label: UrgencyLabel = "Critical" if score >= self.threshold else "Non-Critical"

        return UrgencyResult(
            label=label,
            score=round(score, 4),
            matched_flags=matched_flags,
            negated_flags=[],
            chunk_strategy="full",
        )


def classify_urgency(text: str) -> UrgencyResult:
    """Convenience function to classify clinical urgency of a consultation text."""
    return UrgencyDetector().predict(text)
