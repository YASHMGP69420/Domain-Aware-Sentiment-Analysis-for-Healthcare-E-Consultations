"""Domain-aware sentiment analysis and explainability for healthcare e-consultations."""

from healthcare_sentiment.config import DataConfig, load_config, set_seed

__version__ = "0.1.0"

__all__ = [
    "DataConfig",
    "__version__",
    "load_config",
    "set_seed",
]
