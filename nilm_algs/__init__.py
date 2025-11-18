"""
NILM Algorithms - Comprehensive Non-Intrusive Load Monitoring implementations
Optimized for both real-time and historical data analysis
"""

__version__ = "0.1.0"

from nilm_algs.algorithms import (
    BaseNILMAlgorithm,
    CombinatorialOptimization,
    FHMM,
    Seq2Point,
    Seq2Seq,
    LSTMDisaggregator,
    AttentionDisaggregator,
)

# Export utilities for easy model management
from nilm_algs.export import export_model, load_model, quick_load
from nilm_algs.registry import ModelRegistry

# Export resampling utilities
from nilm_algs.utils.resampling import resample_data

__all__ = [
    # Algorithms
    "BaseNILMAlgorithm",
    "CombinatorialOptimization",
    "FHMM",
    "Seq2Point",
    "Seq2Seq",
    "LSTMDisaggregator",
    "AttentionDisaggregator",
    # Model management
    "export_model",
    "load_model",
    "quick_load",
    "ModelRegistry",
    # Utilities
    "resample_data",
]
