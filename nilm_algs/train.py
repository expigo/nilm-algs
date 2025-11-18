"""
Training pipeline for NILM algorithms.

This module provides a simple interface to train and evaluate NILM algorithms.
"""

from typing import Dict, Optional, List, Tuple
import numpy as np
from nilm_algs.algorithms.base import BaseNILMAlgorithm
from nilm_algs.data.loaders import NILMDataLoader
from nilm_algs.metrics.evaluation import calculate_metrics, print_metrics


class NILMTrainer:
    """
    Trainer for NILM algorithms.

    Provides simple interface for training, evaluation, and comparison.
    """

    def __init__(
        self,
        algorithm: BaseNILMAlgorithm,
        dataset_name: str = "redd",
        building_id: int = 1,
        appliances: Optional[List[str]] = None,
        data_path: Optional[str] = None,
    ):
        """
        Initialize trainer.

        Args:
            algorithm: NILM algorithm instance
            dataset_name: Name of dataset ('redd', 'ukdale', 'iawe')
            building_id: Building identifier
            appliances: List of appliances to disaggregate
            data_path: Path to dataset
        """
        self.algorithm = algorithm
        self.dataset_name = dataset_name
        self.building_id = building_id
        self.appliances = appliances
        self.data_path = data_path

        self.loader = NILMDataLoader(dataset_name, data_path)
        self.train_data = None
        self.test_data = None

    def load_data(self, train_ratio: float = 0.7, sample_period: int = 6):
        """
        Load and split data.

        Args:
            train_ratio: Ratio of training data (0-1)
            sample_period: Sample period in seconds
        """
        print(f"Loading {self.dataset_name} dataset (building {self.building_id})...")

        self.train_data, self.test_data = self.loader.load_train_test_split(
            building_id=self.building_id,
            appliances=self.appliances,
            train_ratio=train_ratio,
            sample_period=sample_period,
        )

        X_train, y_train = self.train_data
        X_test, y_test = self.test_data

        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        print(f"Appliances: {list(y_train.keys())}")

    def train(self, **kwargs):
        """
        Train the algorithm.

        Args:
            **kwargs: Additional training parameters
        """
        if self.train_data is None:
            self.load_data()

        X_train, y_train = self.train_data

        print(f"\nTraining {self.algorithm.name}...")
        self.algorithm.train(X_train, y_train, **kwargs)
        print("Training completed!")

    def evaluate(self, on_train: bool = False, threshold: float = 10.0) -> Dict:
        """
        Evaluate the algorithm.

        Args:
            on_train: Evaluate on training data instead of test data
            threshold: Threshold for state detection

        Returns:
            Dictionary of metrics
        """
        if not self.algorithm.is_trained:
            raise ValueError("Algorithm must be trained before evaluation")

        if self.test_data is None:
            self.load_data()

        # Select data
        if on_train:
            X, y_true = self.train_data
            print("\nEvaluating on training data...")
        else:
            X, y_true = self.test_data
            print("\nEvaluating on test data...")

        # Disaggregate
        print("Disaggregating...")
        y_pred = self.algorithm.disaggregate(X)

        # Calculate metrics
        print("Calculating metrics...")
        metrics = calculate_metrics(y_true, y_pred, threshold=threshold)

        # Print results
        print_metrics(metrics)

        return metrics

    def save_model(self, filepath: str):
        """Save trained model"""
        self.algorithm.save_model(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """Load trained model"""
        self.algorithm.load_model(filepath)
        print(f"Model loaded from {filepath}")


def train_and_evaluate(
    algorithm: BaseNILMAlgorithm,
    dataset_name: str = "redd",
    building_id: int = 1,
    appliances: Optional[List[str]] = None,
    train_ratio: float = 0.7,
    threshold: float = 10.0,
    **train_kwargs,
) -> Tuple[BaseNILMAlgorithm, Dict]:
    """
    Convenience function to train and evaluate an algorithm.

    Args:
        algorithm: NILM algorithm instance
        dataset_name: Name of dataset
        building_id: Building identifier
        appliances: List of appliances
        train_ratio: Training data ratio
        threshold: State detection threshold
        **train_kwargs: Additional training parameters

    Returns:
        Tuple of (trained_algorithm, metrics)
    """
    trainer = NILMTrainer(
        algorithm=algorithm,
        dataset_name=dataset_name,
        building_id=building_id,
        appliances=appliances,
    )

    trainer.load_data(train_ratio=train_ratio)
    trainer.train(**train_kwargs)
    metrics = trainer.evaluate(threshold=threshold)

    return algorithm, metrics


def compare_algorithms(
    algorithms: List[BaseNILMAlgorithm],
    dataset_name: str = "redd",
    building_id: int = 1,
    appliances: Optional[List[str]] = None,
    train_ratio: float = 0.7,
) -> Dict[str, Dict]:
    """
    Compare multiple algorithms.

    Args:
        algorithms: List of NILM algorithm instances
        dataset_name: Name of dataset
        building_id: Building identifier
        appliances: List of appliances
        train_ratio: Training data ratio

    Returns:
        Dictionary mapping algorithm names to their metrics
    """
    from nilm_algs.utils.helpers import print_algorithm_comparison

    results = {}

    for algorithm in algorithms:
        print(f"\n{'=' * 80}")
        print(f"Testing {algorithm.name}")
        print('=' * 80)

        _, metrics = train_and_evaluate(
            algorithm=algorithm,
            dataset_name=dataset_name,
            building_id=building_id,
            appliances=appliances,
            train_ratio=train_ratio,
        )

        # Store average metrics
        if "average" in metrics:
            results[algorithm.name] = metrics["average"]

    # Print comparison
    print_algorithm_comparison(results)

    return results
