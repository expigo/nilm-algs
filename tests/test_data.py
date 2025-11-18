"""Tests for data loading and preprocessing"""

import pytest
import numpy as np
from nilm_algs.data.loaders import NILMDataLoader
from nilm_algs.data.preprocessing import (
    normalize,
    denormalize,
    create_sequences,
    create_seq2point_sequences,
)


class TestNILMDataLoader:
    """Test data loader"""

    def test_synthetic_data_generation(self):
        loader = NILMDataLoader("redd")
        mains_df, appliances_data = loader.load_building(
            building_id=1,
            appliances=["fridge", "microwave"],
        )

        assert len(mains_df) > 0
        assert "fridge" in appliances_data
        assert "microwave" in appliances_data

    def test_train_test_split(self):
        loader = NILMDataLoader("redd")
        (X_train, y_train), (X_test, y_test) = loader.load_train_test_split(
            building_id=1,
            appliances=["fridge"],
            train_ratio=0.7,
        )

        total_samples = len(X_train) + len(X_test)
        train_ratio = len(X_train) / total_samples

        assert 0.65 < train_ratio < 0.75  # Approximately 0.7
        assert len(y_train) == len(y_test)


class TestPreprocessing:
    """Test preprocessing functions"""

    def test_normalize_standard(self):
        data = np.array([1, 2, 3, 4, 5])
        normalized, params = normalize(data, method="standard")

        assert "mean" in params
        assert "std" in params
        assert np.abs(np.mean(normalized)) < 0.01  # Should be close to 0
        assert np.abs(np.std(normalized) - 1.0) < 0.01  # Should be close to 1

    def test_normalize_minmax(self):
        data = np.array([1, 2, 3, 4, 5])
        normalized, params = normalize(data, method="minmax")

        assert "min" in params
        assert "max" in params
        assert np.min(normalized) >= 0
        assert np.max(normalized) <= 1

    def test_denormalize(self):
        data = np.array([1, 2, 3, 4, 5])
        normalized, params = normalize(data, method="standard")
        denormalized = denormalize(normalized, params, method="standard")

        np.testing.assert_allclose(data, denormalized, rtol=1e-5)

    def test_create_sequences(self):
        X = np.arange(100)
        y = np.arange(100) * 2

        X_seq, y_seq = create_sequences(X, y, window_size=10, stride=5)

        assert X_seq.shape[1] == 10  # Window size
        assert y_seq.shape[1] == 10
        assert len(X_seq) == len(y_seq)

    def test_create_seq2point_sequences(self):
        X = np.arange(100)
        y = np.arange(100) * 2

        X_seq, y_points = create_seq2point_sequences(X, y, window_size=11, stride=1)

        assert X_seq.shape[1] == 11  # Window size
        assert len(y_points.shape) == 1  # Should be 1D (points, not sequences)
        assert len(X_seq) == len(y_points)

    def test_normalize_dict(self):
        data = {
            "appliance1": np.array([1, 2, 3, 4, 5]),
            "appliance2": np.array([10, 20, 30, 40, 50]),
        }

        normalized, params = normalize(data, method="standard")

        assert "appliance1" in normalized
        assert "appliance2" in normalized
        assert "appliance1" in params
        assert "appliance2" in params
