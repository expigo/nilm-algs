"""Evaluation metrics for NILM algorithms"""

from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import f1_score as sklearn_f1_score, precision_recall_fscore_support


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error (MAE).

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        MAE value
    """
    return np.mean(np.abs(y_true - y_pred))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error (RMSE).

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        RMSE value
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def normalized_error_in_assigned_power(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 10.0
) -> float:
    """
    Calculate Normalized Error in Assigned Power (EAP).

    This metric measures the error in total energy assigned.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        threshold: Threshold for considering appliance as ON

    Returns:
        Normalized EAP (0-1, lower is better)
    """
    total_energy_true = np.sum(y_true)
    total_energy_pred = np.sum(y_pred)

    if total_energy_true == 0:
        return 0.0 if total_energy_pred == 0 else 1.0

    eap = np.abs(total_energy_true - total_energy_pred) / total_energy_true
    return min(eap, 1.0)


def total_energy_correctly_assigned(
    y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    """
    Calculate Total Energy Correctly Assigned (TECA).

    Args:
        y_true: Ground truth values
        y_pred: Predicted values

    Returns:
        TECA value (0-1, higher is better)
    """
    total_energy_true = np.sum(y_true)
    if total_energy_true == 0:
        return 1.0 if np.sum(y_pred) == 0 else 0.0

    min_energy = np.minimum(y_true, y_pred)
    correctly_assigned = np.sum(min_energy)
    return correctly_assigned / total_energy_true


def f1_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 10.0,
    **kwargs
) -> float:
    """
    Calculate F1 score for appliance state detection.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        threshold: Threshold for considering appliance as ON
        **kwargs: Additional arguments passed to sklearn's f1_score

    Returns:
        F1 score (0-1, higher is better)
    """
    y_true_binary = (y_true > threshold).astype(int)
    y_pred_binary = (y_pred > threshold).astype(int)

    if np.sum(y_true_binary) == 0 and np.sum(y_pred_binary) == 0:
        return 1.0

    return sklearn_f1_score(y_true_binary, y_pred_binary, **kwargs)


def accuracy_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 10.0
) -> float:
    """
    Calculate accuracy for appliance state detection.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        threshold: Threshold for considering appliance as ON

    Returns:
        Accuracy (0-1, higher is better)
    """
    y_true_binary = (y_true > threshold).astype(int)
    y_pred_binary = (y_pred > threshold).astype(int)

    return np.mean(y_true_binary == y_pred_binary)


def precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 10.0
) -> Tuple[float, float, float]:
    """
    Calculate precision, recall, and F1 score.

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        threshold: Threshold for considering appliance as ON

    Returns:
        Tuple of (precision, recall, f1)
    """
    y_true_binary = (y_true > threshold).astype(int)
    y_pred_binary = (y_pred > threshold).astype(int)

    if np.sum(y_true_binary) == 0 and np.sum(y_pred_binary) == 0:
        return 1.0, 1.0, 1.0

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_binary, y_pred_binary, average='binary', zero_division=0
    )

    return precision, recall, f1


def calculate_metrics(
    y_true: Dict[str, np.ndarray],
    y_pred: Dict[str, np.ndarray],
    threshold: float = 10.0
) -> Dict[str, Dict[str, float]]:
    """
    Calculate all metrics for multiple appliances.

    Args:
        y_true: Dictionary of ground truth values per appliance
        y_pred: Dictionary of predicted values per appliance
        threshold: Threshold for considering appliance as ON

    Returns:
        Dictionary of metrics per appliance
    """
    results = {}

    for appliance_name in y_true.keys():
        if appliance_name not in y_pred:
            continue

        y_t = y_true[appliance_name]
        y_p = y_pred[appliance_name]

        # Ensure arrays have the same length
        min_len = min(len(y_t), len(y_p))
        y_t = y_t[:min_len]
        y_p = y_p[:min_len]

        precision, recall, f1 = precision_recall_f1(y_t, y_p, threshold)

        results[appliance_name] = {
            "MAE": mean_absolute_error(y_t, y_p),
            "RMSE": root_mean_squared_error(y_t, y_p),
            "EAP": normalized_error_in_assigned_power(y_t, y_p, threshold),
            "TECA": total_energy_correctly_assigned(y_t, y_p),
            "F1": f1,
            "Precision": precision,
            "Recall": recall,
            "Accuracy": accuracy_score(y_t, y_p, threshold),
        }

    # Calculate average metrics
    if results:
        avg_metrics = {}
        metric_names = list(results[list(results.keys())[0]].keys())

        for metric_name in metric_names:
            values = [results[app][metric_name] for app in results.keys()]
            avg_metrics[metric_name] = np.mean(values)

        results["average"] = avg_metrics

    return results


def print_metrics(metrics: Dict[str, Dict[str, float]]) -> None:
    """
    Pretty print metrics.

    Args:
        metrics: Dictionary of metrics from calculate_metrics()
    """
    print("\n" + "=" * 80)
    print("EVALUATION METRICS")
    print("=" * 80)

    for appliance_name, appliance_metrics in metrics.items():
        if appliance_name == "average":
            print("\n" + "-" * 80)
            print(f"{'AVERAGE ACROSS ALL APPLIANCES':^80}")
            print("-" * 80)
        else:
            print(f"\n{appliance_name.upper():^80}")
            print("-" * 80)

        for metric_name, value in appliance_metrics.items():
            print(f"{metric_name:.<30} {value:.4f}")

    print("=" * 80 + "\n")
