"""Helper utility functions"""

from typing import Dict, Optional
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Re-export resampling functions for convenience
from nilm_algs.utils.resampling import resample_data, align_to_interval, estimate_interval

__all__ = [
    "plot_predictions",
    "save_results",
    "load_results",
    "print_algorithm_comparison",
    "resample_data",
    "align_to_interval",
    "estimate_interval",
]


def plot_predictions(
    y_true: Dict[str, np.ndarray],
    y_pred: Dict[str, np.ndarray],
    X: Optional[np.ndarray] = None,
    appliances: Optional[list] = None,
    max_samples: int = 1000,
    save_path: Optional[str] = None,
):
    """
    Plot predictions vs ground truth for multiple appliances.

    Args:
        y_true: Dictionary of ground truth values per appliance
        y_pred: Dictionary of predicted values per appliance
        X: Aggregate power (optional, for reference)
        appliances: List of appliances to plot (None = all)
        max_samples: Maximum number of samples to plot
        save_path: Path to save the figure (None = display)
    """
    if appliances is None:
        appliances = list(y_true.keys())

    num_appliances = len(appliances)
    fig, axes = plt.subplots(num_appliances + (1 if X is not None else 0), 1,
                             figsize=(15, 3 * (num_appliances + 1)))

    if not isinstance(axes, np.ndarray):
        axes = [axes]

    plot_idx = 0

    # Plot aggregate if provided
    if X is not None:
        axes[plot_idx].plot(X[:max_samples], label='Aggregate', color='black', alpha=0.7)
        axes[plot_idx].set_ylabel('Power (W)')
        axes[plot_idx].set_title('Aggregate Power')
        axes[plot_idx].legend()
        axes[plot_idx].grid(True, alpha=0.3)
        plot_idx += 1

    # Plot each appliance
    for appliance_name in appliances:
        if appliance_name not in y_true or appliance_name not in y_pred:
            continue

        true_values = y_true[appliance_name][:max_samples]
        pred_values = y_pred[appliance_name][:max_samples]

        axes[plot_idx].plot(true_values, label='Ground Truth', alpha=0.7)
        axes[plot_idx].plot(pred_values, label='Prediction', alpha=0.7)
        axes[plot_idx].set_ylabel('Power (W)')
        axes[plot_idx].set_title(f'{appliance_name.title()}')
        axes[plot_idx].legend()
        axes[plot_idx].grid(True, alpha=0.3)
        plot_idx += 1

    axes[-1].set_xlabel('Time (samples)')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    else:
        plt.show()

    plt.close()


def save_results(
    results: Dict,
    filepath: str,
    format: str = 'json',
):
    """
    Save results to file.

    Args:
        results: Dictionary of results
        filepath: Path to save file
        format: File format ('json' or 'npy')
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    if format == 'json':
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                json_results[key] = value.tolist()
            elif isinstance(value, dict):
                json_results[key] = {}
                for k, v in value.items():
                    if isinstance(v, np.ndarray):
                        json_results[key][k] = v.tolist()
                    else:
                        json_results[key][k] = v
            else:
                json_results[key] = value

        with open(filepath, 'w') as f:
            json.dump(json_results, f, indent=2)

    elif format == 'npy':
        np.save(filepath, results)

    else:
        raise ValueError(f"Unknown format: {format}")

    print(f"Results saved to {filepath}")


def load_results(filepath: str, format: str = 'json') -> Dict:
    """
    Load results from file.

    Args:
        filepath: Path to results file
        format: File format ('json' or 'npy')

    Returns:
        Dictionary of results
    """
    if format == 'json':
        with open(filepath, 'r') as f:
            results = json.load(f)

        # Convert lists back to numpy arrays
        for key, value in results.items():
            if isinstance(value, list):
                results[key] = np.array(value)
            elif isinstance(value, dict):
                for k, v in value.items():
                    if isinstance(v, list):
                        results[key][k] = np.array(v)

    elif format == 'npy':
        results = np.load(filepath, allow_pickle=True).item()

    else:
        raise ValueError(f"Unknown format: {format}")

    return results


def print_algorithm_comparison(algorithms_metrics: Dict[str, Dict[str, float]]):
    """
    Print comparison table of multiple algorithms.

    Args:
        algorithms_metrics: Dictionary mapping algorithm names to their metrics
    """
    if not algorithms_metrics:
        return

    # Get all metric names
    first_algo = list(algorithms_metrics.keys())[0]
    metric_names = list(algorithms_metrics[first_algo].keys())

    # Print header
    print("\n" + "=" * 100)
    print("ALGORITHM COMPARISON")
    print("=" * 100)
    print(f"{'Algorithm':<25}", end="")
    for metric in metric_names:
        print(f"{metric:>12}", end="")
    print()
    print("-" * 100)

    # Print each algorithm
    for algo_name, metrics in algorithms_metrics.items():
        print(f"{algo_name:<25}", end="")
        for metric in metric_names:
            value = metrics.get(metric, 0.0)
            print(f"{value:>12.4f}", end="")
        print()

    print("=" * 100 + "\n")
