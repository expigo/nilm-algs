"""
Algorithm comparison example.

This script compares multiple NILM algorithms on the same dataset.
"""

import sys
sys.path.insert(0, '..')

from nilm_algs import (
    CombinatorialOptimization,
    FHMM,
    Seq2Point,
    Seq2Seq,
    LSTMDisaggregator,
    AttentionDisaggregator,
)
from nilm_algs.train import compare_algorithms


def main():
    """Compare multiple algorithms"""

    print("=" * 80)
    print("NILM Algorithms Comparison")
    print("=" * 80)

    # Define algorithms to compare
    algorithms = [
        CombinatorialOptimization(params={
            "num_states": 3,
            "optimization_method": "greedy",
        }),
        FHMM(params={
            "num_states": 2,
            "max_iterations": 50,
        }),
        # Add deep learning algorithms (commented out for faster testing)
        # Uncomment to include them in comparison
        """
        Seq2Point(params={
            "window_size": 99,
            "epochs": 5,
            "batch_size": 512,
        }),
        Seq2Seq(params={
            "window_size": 99,
            "epochs": 5,
            "batch_size": 256,
        }),
        LSTMDisaggregator(params={
            "window_size": 99,
            "epochs": 5,
            "batch_size": 256,
        }),
        AttentionDisaggregator(params={
            "window_size": 99,
            "epochs": 5,
            "batch_size": 256,
        }),
        """
    ]

    # Compare algorithms
    results = compare_algorithms(
        algorithms=algorithms,
        dataset_name="redd",
        building_id=1,
        appliances=["fridge", "microwave"],
        train_ratio=0.7,
    )

    # Print expected accuracies
    print("\n" + "=" * 80)
    print("EXPECTED ACCURACIES (from literature)")
    print("=" * 80)
    for algo in algorithms:
        print(f"\n{algo.name}:")
        for metric, value in algo.get_expected_accuracy().items():
            print(f"  {metric}: {value}")


if __name__ == "__main__":
    main()
