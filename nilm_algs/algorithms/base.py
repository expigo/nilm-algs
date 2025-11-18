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

    def __str__(self) -> str:
        return f"{self.name}(trained={self.is_trained})"

    def __repr__(self) -> str:
        return self.__str__()
