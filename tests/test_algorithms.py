"""Tests for NILM algorithms"""

import pytest
import numpy as np
from nilm_algs import (
    CombinatorialOptimization,
    FHMM,
    Seq2Point,
    Seq2Seq,
    LSTMDisaggregator,
    AttentionDisaggregator,
)


@pytest.fixture
def synthetic_data():
    """Generate synthetic data for testing"""
    np.random.seed(42)
    n_samples = 1000

    # Create simple synthetic data
    fridge = 50 + 100 * (np.sin(np.linspace(0, 10 * np.pi, n_samples)) > 0.5)
    microwave = np.zeros(n_samples)
    microwave[100:120] = 1000
    microwave[500:515] = 1000

    aggregate = fridge + microwave + 50 + np.random.normal(0, 10, n_samples)

    X = aggregate
    y = {
        "fridge": fridge,
        "microwave": microwave,
    }

    return X, y


class TestCombinatorialOptimization:
    """Test CO algorithm"""

    def test_train_and_disaggregate(self, synthetic_data):
        X, y = synthetic_data

        algo = CombinatorialOptimization(params={"num_states": 2})
        algo.train(X, y)

        assert algo.is_trained
        assert len(algo.appliance_params) == 2

        predictions = algo.disaggregate(X)
        assert "fridge" in predictions
        assert "microwave" in predictions
        assert len(predictions["fridge"]) == len(X)

    def test_save_load(self, synthetic_data, tmp_path):
        X, y = synthetic_data

        algo = CombinatorialOptimization()
        algo.train(X, y)

        # Save
        model_path = tmp_path / "co_model.pkl"
        algo.save_model(str(model_path))

        # Load
        algo2 = CombinatorialOptimization()
        algo2.load_model(str(model_path))

        assert algo2.is_trained
        assert len(algo2.appliance_params) == len(algo.appliance_params)

    def test_expected_accuracy(self):
        algo = CombinatorialOptimization()
        accuracy = algo.get_expected_accuracy()

        assert "F1" in accuracy
        assert "MAE" in accuracy
        assert isinstance(accuracy["F1"], (int, float))


class TestFHMM:
    """Test FHMM algorithm"""

    def test_train_and_disaggregate(self, synthetic_data):
        X, y = synthetic_data

        algo = FHMM(params={"num_states": 2, "max_iterations": 10})
        algo.train(X, y)

        assert algo.is_trained

        predictions = algo.disaggregate(X)
        assert "fridge" in predictions
        assert "microwave" in predictions

    def test_expected_accuracy(self):
        algo = FHMM()
        accuracy = algo.get_expected_accuracy()

        assert "F1" in accuracy
        assert accuracy["F1"] > 0


class TestSeq2Point:
    """Test Seq2Point algorithm"""

    def test_train_and_disaggregate(self, synthetic_data):
        X, y = synthetic_data

        algo = Seq2Point(params={
            "window_size": 49,
            "epochs": 2,
            "batch_size": 32,
        })
        algo.train(X, y)

        assert algo.is_trained

        predictions = algo.disaggregate(X)
        assert "fridge" in predictions
        assert "microwave" in predictions

    def test_expected_accuracy(self):
        algo = Seq2Point()
        accuracy = algo.get_expected_accuracy()

        assert "F1" in accuracy
        assert accuracy["F1"] > 0.7  # Should have high expected accuracy


class TestSeq2Seq:
    """Test Seq2Seq algorithm"""

    def test_train_and_disaggregate(self, synthetic_data):
        X, y = synthetic_data

        algo = Seq2Seq(params={
            "window_size": 49,
            "epochs": 2,
            "batch_size": 32,
        })
        algo.train(X, y)

        assert algo.is_trained

        predictions = algo.disaggregate(X)
        assert "fridge" in predictions

    def test_expected_accuracy(self):
        algo = Seq2Seq()
        accuracy = algo.get_expected_accuracy()

        assert "F1" in accuracy


class TestLSTM:
    """Test LSTM algorithm"""

    def test_train_and_disaggregate(self, synthetic_data):
        X, y = synthetic_data

        algo = LSTMDisaggregator(params={
            "window_size": 49,
            "epochs": 2,
            "batch_size": 32,
        })
        algo.train(X, y)

        assert algo.is_trained

        predictions = algo.disaggregate(X)
        assert "fridge" in predictions


class TestAttention:
    """Test Attention algorithm"""

    def test_train_and_disaggregate(self, synthetic_data):
        X, y = synthetic_data

        algo = AttentionDisaggregator(params={
            "window_size": 49,
            "epochs": 2,
            "batch_size": 32,
        })
        algo.train(X, y)

        assert algo.is_trained

        predictions = algo.disaggregate(X)
        assert "fridge" in predictions

    def test_expected_accuracy(self):
        algo = AttentionDisaggregator()
        accuracy = algo.get_expected_accuracy()

        assert "F1" in accuracy
        assert accuracy["F1"] > 0.75  # Should have high expected accuracy
