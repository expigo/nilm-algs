"""
Basic training example for NILM algorithms.

This script demonstrates how to train a single algorithm on a dataset.
"""

import sys
sys.path.insert(0, '..')

from nilm_algs import Seq2Point, CombinatorialOptimization, FHMM
from nilm_algs.train import train_and_evaluate


def main():
    """Train and evaluate a single algorithm"""

    print("=" * 80)
    print("NILM Algorithm Training Example")
    print("=" * 80)

    # Choose an algorithm
    # Options: CombinatorialOptimization, FHMM, Seq2Point, Seq2Seq, LSTMDisaggregator, AttentionDisaggregator

    # Example 1: Combinatorial Optimization (fast, no GPU needed)
    print("\n1. Training Combinatorial Optimization...")
    algorithm = CombinatorialOptimization(params={
        "num_states": 3,
        "optimization_method": "greedy",
    })

    _, metrics = train_and_evaluate(
        algorithm=algorithm,
        dataset_name="redd",  # or "ukdale", "iawe"
        building_id=1,
        appliances=["fridge", "microwave"],  # None = all appliances
        train_ratio=0.7,
    )

    print("\nExpected accuracy for this algorithm:")
    print(algorithm.get_expected_accuracy())

    # Example 2: FHMM (good accuracy, moderate speed)
    print("\n2. Training FHMM...")
    algorithm = FHMM(params={
        "num_states": 2,
        "max_iterations": 100,
    })

    _, metrics = train_and_evaluate(
        algorithm=algorithm,
        dataset_name="redd",
        building_id=1,
        appliances=["fridge", "microwave"],
        train_ratio=0.7,
    )

    print("\nExpected accuracy for this algorithm:")
    print(algorithm.get_expected_accuracy())

    # Example 3: Seq2Point (best accuracy, requires more training time)
    # Uncomment to train deep learning model
    """
    print("\n3. Training Seq2Point...")
    algorithm = Seq2Point(params={
        "window_size": 99,
        "epochs": 5,  # Use 10-20 for better results
        "batch_size": 512,
    })

    _, metrics = train_and_evaluate(
        algorithm=algorithm,
        dataset_name="redd",
        building_id=1,
        appliances=["fridge"],  # Train one appliance at a time for faster training
        train_ratio=0.7,
    )

    print("\nExpected accuracy for this algorithm:")
    print(algorithm.get_expected_accuracy())

    # Save the model
    algorithm.save_model("models/seq2point_redd.pkl")
    """


if __name__ == "__main__":
    main()
