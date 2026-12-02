"""Clinical urgency detection module decoupled from sentiment polarity."""

from healthcare_sentiment.urgency.detector import (
    UrgencyDetector,
    UrgencyResult,
    classify_urgency,
)

__all__ = ["UrgencyDetector", "UrgencyResult", "classify_urgency"]
