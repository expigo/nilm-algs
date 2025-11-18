"""Base class for all NILM algorithms"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd


class BaseNILMAlgorithm(ABC):
    """
    Abstract base class for NILM algorithms.

    All NILM algorithms should inherit from this class and implement
    the required methods.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize the algorithm.

        Args:
            params: Dictionary of algorithm-specific parameters
        """
        self.params = params or {}
        self.is_trained = False
        self.model = None
        self.appliance_params = {}

    @abstractmethod
    def train(self, X: np.ndarray, y: Dict[str, np.ndarray], **kwargs) -> None:
        """
        Train the algorithm.

        Args:
            X: Aggregate power consumption (mains)
            y: Dictionary mapping appliance names to their power consumption
            **kwargs: Additional training parameters
        """
        pass

    @abstractmethod
    def disaggregate(self, X: np.ndarray, **kwargs) -> Dict[str, np.ndarray]:
        """
        Disaggregate the aggregate power consumption.

        Args:
            X: Aggregate power consumption (mains)
            **kwargs: Additional disaggregation parameters

        Returns:
            Dictionary mapping appliance names to their estimated power consumption
        """
        pass

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model.

        Args:
            filepath: Path to save the model
        """
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'params': self.params,
                'appliance_params': self.appliance_params,
                'is_trained': self.is_trained
            }, f)

    def load_model(self, filepath: str) -> None:
        """
        Load a trained model.

        Args:
            filepath: Path to the saved model
        """
        import pickle
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.params = data['params']
            self.appliance_params = data['appliance_params']
            self.is_trained = data['is_trained']

    def get_params(self) -> Dict[str, Any]:
        """Get algorithm parameters"""
        return self.params.copy()

    def set_params(self, **params) -> None:
        """Set algorithm parameters"""
        self.params.update(params)

    @property
    def name(self) -> str:
        """Get algorithm name"""
        return self.__class__.__name__

    @abstractmethod
    def get_expected_accuracy(self) -> Dict[str, float]:
        """
        Get expected accuracy metrics for this algorithm.

        Returns:
            Dictionary with expected performance metrics (e.g., F1 score, MAE, etc.)
        """
        pass

    def disaggregate_realtime(
        self, X: np.ndarray, interval_seconds: float = 1.0, **kwargs
    ) -> Dict[str, np.ndarray]:
        """
        Disaggregate in real-time mode (optimized for streaming data).

        This method processes data with minimal buffering for low-latency applications.
        Default implementation calls disaggregate(), but algorithms can override
        for optimized real-time processing.

        Args:
            X: Aggregate power (single value or small buffer)
            interval_seconds: Data interval in seconds
            **kwargs: Additional parameters

        Returns:
            Dictionary mapping appliance names to estimated power
        """
        # Ensure X is numpy array
        if isinstance(X, (int, float)):
            X = np.array([X])
        elif not isinstance(X, np.ndarray):
            X = np.array(X)

        # Call standard disaggregate
        return self.disaggregate(X, **kwargs)

    def disaggregate_batch(
        self,
        X: np.ndarray,
        source_interval_seconds: float = 6.0,
        target_interval_seconds: Optional[float] = None,
        batch_size: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """
        Disaggregate in batch mode (optimized for historical data).

        Args:
            X: Aggregate power consumption
            source_interval_seconds: Interval of source data
            target_interval_seconds: Desired output interval (None = same as source)
            batch_size: Processing batch size (for deep learning models)
            **kwargs: Additional parameters

        Returns:
            Dictionary mapping appliance names to estimated power
        """
        # If resampling needed
        if target_interval_seconds and target_interval_seconds != source_interval_seconds:
            from nilm_algs.utils.resampling import resample_data

            X = resample_data(
                X,
                source_interval=source_interval_seconds,
                target_interval=target_interval_seconds,
            )

        # Call standard disaggregate
        return self.disaggregate(X, **kwargs)

    def disaggregate_with_resampling(
        self,
        X: np.ndarray,
        source_interval: float,
        model_interval: float,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """
        Disaggregate with automatic resampling to model's expected interval.

        Args:
            X: Aggregate power consumption
            source_interval: Interval of your data (seconds)
            model_interval: Interval the model was trained on (seconds)
            **kwargs: Additional parameters

        Returns:
            Dictionary mapping appliance names to estimated power (at source_interval)
        """
        from nilm_algs.utils.resampling import resample_data

        # Resample to model interval
        X_resampled = resample_data(X, source_interval, model_interval)

        # Disaggregate
        predictions = self.disaggregate(X_resampled, **kwargs)

        # Resample back to original interval if needed
        if source_interval != model_interval:
            predictions_resampled = {}
            for appliance, power in predictions.items():
                predictions_resampled[appliance] = resample_data(
                    power, model_interval, source_interval
                )
            return predictions_resampled

        return predictions

    def __str__(self) -> str:
        return f"{self.name}(trained={self.is_trained})"

    def __repr__(self) -> str:
        return self.__str__()
