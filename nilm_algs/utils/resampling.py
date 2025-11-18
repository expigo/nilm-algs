"""Data resampling utilities for handling different intervals"""

from typing import Union, Literal
import numpy as np
import pandas as pd


def resample_data(
    data: np.ndarray,
    source_interval: float,
    target_interval: float,
    method: Literal["mean", "downsample", "interpolate"] = "mean",
) -> np.ndarray:
    """
    Resample data from one interval to another.

    Args:
        data: Input data array
        source_interval: Current interval in seconds
        target_interval: Desired interval in seconds
        method: Resampling method:
            - 'mean': Average values in each bin (default)
            - 'downsample': Take every Nth sample
            - 'interpolate': Linear interpolation

    Returns:
        Resampled data array

    Examples:
        # Downsample from 1s to 6s
        data_6s = resample_data(data_1s, source_interval=1, target_interval=6)

        # Upsample from 10s to 6s
        data_6s = resample_data(data_10s, source_interval=10, target_interval=6)
    """
    if source_interval == target_interval:
        return data

    # Create time index
    source_times = np.arange(len(data)) * source_interval

    # Downsample (target > source)
    if target_interval > source_interval:
        return _downsample(data, source_interval, target_interval, method)

    # Upsample (target < source)
    else:
        return _upsample(data, source_interval, target_interval, method)


def _downsample(
    data: np.ndarray,
    source_interval: float,
    target_interval: float,
    method: str,
) -> np.ndarray:
    """Downsample data to lower frequency"""

    factor = target_interval / source_interval

    if method == "downsample":
        # Simple downsampling: take every Nth sample
        indices = np.arange(0, len(data), int(factor))
        return data[indices]

    elif method == "mean":
        # Average values in bins
        num_bins = int(len(data) / factor)
        trimmed_length = int(num_bins * factor)
        trimmed_data = data[:trimmed_length]
        reshaped = trimmed_data.reshape(num_bins, int(factor))
        return np.mean(reshaped, axis=1)

    elif method == "interpolate":
        # Use pandas for resampling
        df = pd.DataFrame({"value": data})
        df.index = pd.to_timedelta(np.arange(len(data)) * source_interval, unit="s")
        resampled = df.resample(f"{target_interval}s").mean()
        return resampled["value"].values

    else:
        raise ValueError(f"Unknown method: {method}")


def _upsample(
    data: np.ndarray,
    source_interval: float,
    target_interval: float,
    method: str,
) -> np.ndarray:
    """Upsample data to higher frequency"""

    # Create original and target time grids
    source_times = np.arange(len(data)) * source_interval
    target_times = np.arange(0, source_times[-1], target_interval)

    if method == "interpolate" or method == "mean":
        # Linear interpolation
        return np.interp(target_times, source_times, data)

    elif method == "downsample":
        # Repeat values
        factor = int(source_interval / target_interval)
        return np.repeat(data, factor)[: len(target_times)]

    else:
        raise ValueError(f"Unknown method: {method}")


def align_to_interval(
    data: np.ndarray,
    timestamps: np.ndarray,
    target_interval: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align irregular data to a regular interval.

    Useful for data with missing samples or irregular timestamps.

    Args:
        data: Data values
        timestamps: Corresponding timestamps (in seconds)
        target_interval: Desired regular interval (seconds)

    Returns:
        Tuple of (aligned_data, aligned_timestamps)
    """
    # Create regular time grid
    start_time = timestamps[0]
    end_time = timestamps[-1]
    regular_times = np.arange(start_time, end_time, target_interval)

    # Interpolate to regular grid
    aligned_data = np.interp(regular_times, timestamps, data)

    return aligned_data, regular_times


def estimate_interval(timestamps: np.ndarray) -> float:
    """
    Estimate the sampling interval from timestamps.

    Args:
        timestamps: Array of timestamps (in seconds)

    Returns:
        Estimated interval in seconds
    """
    diffs = np.diff(timestamps)
    # Use median to be robust to outliers
    return float(np.median(diffs))


def detect_missing_samples(
    timestamps: np.ndarray, expected_interval: float, tolerance: float = 0.1
) -> np.ndarray:
    """
    Detect locations of missing samples.

    Args:
        timestamps: Array of timestamps (seconds)
        expected_interval: Expected sampling interval (seconds)
        tolerance: Tolerance factor (default: 0.1 = 10%)

    Returns:
        Boolean array indicating where samples are missing
    """
    diffs = np.diff(timestamps)
    threshold = expected_interval * (1 + tolerance)
    return diffs > threshold


def fill_missing_samples(
    data: np.ndarray,
    timestamps: np.ndarray,
    expected_interval: float,
    method: Literal["linear", "forward", "zero"] = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fill in missing samples.

    Args:
        data: Data values
        timestamps: Corresponding timestamps (seconds)
        expected_interval: Expected sampling interval
        method: Fill method ('linear', 'forward', 'zero')

    Returns:
        Tuple of (filled_data, filled_timestamps)
    """
    # Create regular time grid
    start_time = timestamps[0]
    end_time = timestamps[-1]
    regular_times = np.arange(start_time, end_time, expected_interval)

    # Fill based on method
    if method == "linear":
        filled_data = np.interp(regular_times, timestamps, data)
    elif method == "forward":
        filled_data = np.zeros(len(regular_times))
        j = 0
        for i, t in enumerate(regular_times):
            while j < len(timestamps) - 1 and timestamps[j + 1] <= t:
                j += 1
            filled_data[i] = data[j]
    elif method == "zero":
        filled_data = np.zeros(len(regular_times))
        for i, t in enumerate(regular_times):
            idx = np.argmin(np.abs(timestamps - t))
            if np.abs(timestamps[idx] - t) < expected_interval / 2:
                filled_data[i] = data[idx]
    else:
        raise ValueError(f"Unknown method: {method}")

    return filled_data, regular_times
