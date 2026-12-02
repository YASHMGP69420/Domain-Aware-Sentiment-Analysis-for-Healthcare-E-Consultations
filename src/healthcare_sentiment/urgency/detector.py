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
    (r"\bheart attack\b", "heart attack", 0.95),
    (r"\bradiating to\b.*?\barm\b", "radiating to arm", 0.70),
    # Respiratory
    (r"\bcannot breathe\b", "cannot breathe", 0.90),
    (r"\bcan't breathe\b", "can't breathe", 0.90),
    (r"\bshortness of breath\b", "shortness of breath", 0.85),
    (r"\bdifficulty breathing\b", "difficulty breathing", 0.85),
    (r"\bdyspnea\b", "dyspnea", 0.80),
    (r"\bcoughing up blood\b", "coughing up blood", 0.90),
    (r"\bchoking\b", "choking", 0.95),
    (r"\bswollen rapidly\b", "swollen rapidly", 0.65),
    # Neurological
    (r"\bslurred speech\b", "slurred speech", 0.90),
    (r"\bblurred vision\b", "blurred vision", 0.75),
    (r"\bneck stiffness\b", "neck stiffness", 0.80),
    (r"\bconfusion\b", "confusion", 0.65),
    (r"\bunconscious\b", "unconscious", 0.95),
    (r"\bfainting\b", "fainting", 0.75),
    (r"\bpassed out\b", "passed out", 0.85),
    (r"\bseizure\b", "seizure", 0.90),
    (r"\bstroke\b", "stroke", 0.95),
    # Severe systemic / emergency
    (r"\bhigh fever\b", "high fever", 0.60),
    (r"\b104\s*f\b", "104f", 0.75),
    (r"\bemergency help\b", "emergency help", 0.85),
    (r"\bemergency\b", "emergency", 0.60),
    (r"\bambulance\b", "ambulance", 0.70),
    (r"\bsuicidal\b", "suicidal", 0.95),
    (r"\boverdose\b", "overdose", 0.95),
    (r"\bsevere bleeding\b", "severe bleeding", 0.90),
    (r"\bheavy bleeding\b", "heavy bleeding", 0.90),
    (r"\bunbearable pain\b", "unbearable pain", 0.75),
    (r"\bsevere pain\b", "severe pain", 0.65),
    # Routine / moderate clinical symptoms (Non-Critical unless combined with red flags)
    (r"\bfever\b", "fever", 0.30),
    (r"\bvomiting\b", "vomiting", 0.35),
    (r"\binfection\b", "infection", 0.30),
    (r"\bsevere headache\b", "severe headache", 0.40),
    (r"\bheadache\b", "headache", 0.25),
    (r"\babdominal pain\b", "abdominal pain", 0.35),
    (r"\bstomach pain\b", "stomach pain", 0.30),
    (r"\bpersistent cough\b", "persistent cough", 0.25),
    (r"\bcough\b", "cough", 0.20),
    (r"\bsore throat\b", "sore throat", 0.20),
    (r"\bnausea\b", "nausea", 0.25),
    (r"\bdiarrhea\b", "diarrhea", 0.25),
    (r"\brash\b", "rash", 0.20),
    (r"\bfatigue\b", "fatigue", 0.20),
    (r"\bpain\b", "pain", 0.25),
]

_CLAUSE_SPLIT_RE = re.compile(
    r"[.,;!?]+|\b(?:but|however|although|yet)\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:no|not|denies|denied|without|negative for|absent|ruled out|neither|nor)\b",
    re.IGNORECASE,
)

_TEMPORAL_RE = re.compile(
    r"\b(?:resolved|years ago|months ago|history of|past|previously|no longer)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class UrgencyResult:
    """Result of clinical urgency classification."""

    label: UrgencyLabel
    score: float
    matched_flags: list[str]
    negated_flags: list[str]
    chunk_strategy: ChunkStrategy


def _is_negated_or_historical(clause: str, match_start: int, match_end: int) -> bool:
    """Check 6-token lookback for negation and +/-6-token window for temporal cues."""
    prefix_tokens = clause[:match_start].split()
    suffix_tokens = clause[match_end:].split()

    lookback_text = " ".join(prefix_tokens[-6:])
    if _NEGATION_RE.search(lookback_text):
        return True

    window_text = " ".join(prefix_tokens[-6:] + suffix_tokens[:6])
    return bool(_TEMPORAL_RE.search(window_text))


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

        tokens = normalized.split()
        if len(tokens) > 128:
            chunk_strategy: ChunkStrategy = "head_tail"
            chunks = [" ".join(tokens[:64]), " ".join(tokens[-64:])]
        else:
            chunk_strategy = "full"
            chunks = [normalized]

        matched_flags: list[str] = []
        negated_flags: list[str] = []
        max_weight = 0.0
        extra_weight = 0.0

        for chunk in chunks:
            for clause in _CLAUSE_SPLIT_RE.split(chunk):
                clause = clause.strip()
                if not clause:
                    continue
                for pattern, name, weight in self._patterns:
                    for match in pattern.finditer(clause):
                        if _is_negated_or_historical(
                            clause, match.start(), match.end()
                        ):
                            if name not in negated_flags:
                                negated_flags.append(name)
                        else:
                            if name not in matched_flags:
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
            negated_flags=negated_flags,
            chunk_strategy=chunk_strategy,
        )


def classify_urgency(text: str) -> UrgencyResult:
    """Convenience function to classify clinical urgency of a consultation text."""
    return UrgencyDetector().predict(text)
