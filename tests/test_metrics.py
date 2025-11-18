"""Tests for evaluation metrics"""

import pytest
import numpy as np
from nilm_algs.metrics.evaluation import (
    mean_absolute_error,
    root_mean_squared_error,
    f1_score,
    accuracy_score,
    calculate_metrics,
)


class TestMetrics:
    """Test evaluation metrics"""

    def test_mae(self):
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])

        mae = mean_absolute_error(y_true, y_pred)
        assert mae == 0.0

        y_pred2 = np.array([2, 3, 4, 5, 6])
        mae2 = mean_absolute_error(y_true, y_pred2)
        assert mae2 == 1.0

    def test_rmse(self):
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])

        rmse = root_mean_squared_error(y_true, y_pred)
        assert rmse == 0.0

        y_pred2 = np.array([2, 3, 4, 5, 6])
        rmse2 = root_mean_squared_error(y_true, y_pred2)
        assert rmse2 == 1.0

    def test_f1_score(self):
        # Perfect prediction
        y_true = np.array([0, 0, 100, 100, 0, 100])
        y_pred = np.array([0, 0, 100, 100, 0, 100])

        f1 = f1_score(y_true, y_pred, threshold=10)
        assert f1 == 1.0

        # Imperfect prediction
        y_pred2 = np.array([0, 100, 100, 0, 0, 100])
        f1_2 = f1_score(y_true, y_pred2, threshold=10)
        assert 0 < f1_2 < 1

    def test_accuracy_score(self):
        y_true = np.array([0, 0, 100, 100, 0, 100])
        y_pred = np.array([0, 0, 100, 100, 0, 100])

        acc = accuracy_score(y_true, y_pred, threshold=10)
        assert acc == 1.0

    def test_calculate_metrics(self):
        y_true = {
            "fridge": np.array([50, 50, 150, 150, 50]),
            "microwave": np.array([0, 0, 1000, 0, 0]),
        }

        y_pred = {
            "fridge": np.array([45, 55, 145, 155, 50]),
            "microwave": np.array([0, 0, 950, 0, 0]),
        }

        metrics = calculate_metrics(y_true, y_pred, threshold=10)

        assert "fridge" in metrics
        assert "microwave" in metrics
        assert "average" in metrics

        assert "MAE" in metrics["fridge"]
        assert "F1" in metrics["fridge"]
        assert "Accuracy" in metrics["fridge"]

        # Check that all values are reasonable
        assert 0 <= metrics["average"]["F1"] <= 1
        assert metrics["average"]["MAE"] >= 0

    def test_all_zeros(self):
        """Test edge case with all zeros"""
        y_true = np.zeros(10)
        y_pred = np.zeros(10)

        f1 = f1_score(y_true, y_pred, threshold=10)
        assert f1 == 1.0  # Both predict OFF correctly

        acc = accuracy_score(y_true, y_pred, threshold=10)
        assert acc == 1.0
