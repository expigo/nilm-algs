"""
Example of handling different data intervals.

Demonstrates automatic resampling for various data frequencies.
"""

import sys
sys.path.insert(0, "..")

import numpy as np
from nilm_algs import CombinatorialOptimization, resample_data


def main():
    """Demonstrate handling different intervals"""

    print("=" * 80)
    print("Handling Different Data Intervals")
    print("=" * 80)

    # Train model on standard 6-second data
    print("\n1. Training model on 6-second interval data...")

    np.random.seed(42)
    n_samples = 5000

    fridge = 50 + 100 * (np.sin(np.linspace(0, 50 * np.pi, n_samples)) > 0.5)
    microwave = np.zeros(n_samples)

    aggregate = fridge + microwave + 200 + np.random.normal(0, 10, n_samples)

    model = CombinatorialOptimization(params={"num_states": 2})
    model.train(aggregate, {"fridge": fridge, "microwave": microwave})

    print("Model trained on 6-second interval data ✓")

    # Scenario 1: Your data is 1-second interval
    print("\n" + "-" * 80)
    print("Scenario 1: Your data at 1-second intervals")
    print("-" * 80)

    # Simulate 1-second data
    your_data_1s = np.random.uniform(200, 300, 1000)

    print(f"Your data: {len(your_data_1s)} samples at 1-second intervals")

    # Method A: Resample to 6 seconds, then disaggregate
    print("\nMethod A: Manual resampling")
    resampled_6s = resample_data(your_data_1s, source_interval=1, target_interval=6)
    predictions = model.disaggregate(resampled_6s)
    print(f"  Resampled to: {len(resampled_6s)} samples")
    print(f"  Predictions: {len(predictions['fridge'])} values")

    # Method B: Use automatic resampling
    print("\nMethod B: Automatic resampling")
    predictions_auto = model.disaggregate_with_resampling(
        your_data_1s, source_interval=1, model_interval=6
    )
    print(f"  Predictions: {len(predictions_auto['fridge'])} values (at 1s interval)")

    # Scenario 2: Your data is 1-minute interval
    print("\n" + "-" * 80)
    print("Scenario 2: Your data at 1-minute (60s) intervals")
    print("-" * 80)

    your_data_60s = np.random.uniform(200, 300, 100)

    print(f"Your data: {len(your_data_60s)} samples at 60-second intervals")

    # Upsample to 6 seconds
    print("\nUpsampling to model interval...")
    upsampled_6s = resample_data(
        your_data_60s, source_interval=60, target_interval=6, method="interpolate"
    )
    predictions = model.disaggregate(upsampled_6s)
    print(f"  Upsampled to: {len(upsampled_6s)} samples")
    print(f"  Predictions: {len(predictions['fridge'])} values")

    # Scenario 3: Variable/irregular intervals
    print("\n" + "-" * 80)
    print("Scenario 3: Irregular intervals")
    print("-" * 80)

    from nilm_algs.utils.resampling import fill_missing_samples

    # Simulate irregular data
    irregular_timestamps = np.array([0, 1, 2, 5, 6, 10, 11, 15, 20, 25, 30])
    irregular_data = np.random.uniform(200, 300, len(irregular_timestamps))

    print(f"Your data: {len(irregular_data)} samples at irregular intervals")
    print(f"Timestamps: {irregular_timestamps}")

    # Fill to regular 6-second grid
    print("\nFilling missing samples...")
    filled_data, filled_timestamps = fill_missing_samples(
        irregular_data, irregular_timestamps, expected_interval=6, method="linear"
    )

    predictions = model.disaggregate(filled_data)
    print(f"  Filled to: {len(filled_data)} regular samples")
    print(f"  Predictions: {len(predictions['fridge'])} values")

    # Comparison table
    print("\n" + "=" * 80)
    print("Summary: Handling Different Intervals")
    print("=" * 80)

    print(
        """
Your Data         | Model Trained | Solution
------------------|---------------|----------------------------------
1s intervals      | 6s intervals  | Downsample to 6s (or use auto)
10s intervals     | 6s intervals  | Upsample to 6s with interpolation
60s intervals     | 6s intervals  | Upsample to 6s with interpolation
Irregular         | 6s intervals  | Fill missing + align to 6s grid
Variable          | Any           | Use disaggregate_with_resampling()

Methods:
1. resample_data(data, source_interval, target_interval)
2. model.disaggregate_with_resampling(data, source_interval, model_interval)
3. fill_missing_samples(data, timestamps, expected_interval)
    """
    )

    # Real-world example
    print("\n" + "=" * 80)
    print("Real-World Example: Smart Meter with Variable Reporting")
    print("=" * 80)

    print(
        """
# Your smart meter reports every 5-15 seconds (variable)
from nilm_algs import quick_load
from nilm_algs.utils.resampling import fill_missing_samples, resample_data

# Load your data
import pandas as pd
df = pd.read_csv("smart_meter_data.csv", parse_dates=['timestamp'])

# Convert timestamps to seconds
timestamps = (df['timestamp'] - df['timestamp'].iloc[0]).dt.total_seconds().values
data = df['power'].values

# Option 1: Fill missing samples first
regular_data, regular_times = fill_missing_samples(
    data, timestamps, expected_interval=6
)

# Option 2: Or resample if you have a regular interval
# regular_data = resample_data(data, source_interval=10, target_interval=6)

# Load model and disaggregate
model = quick_load("models/my_model.pkl")
predictions = model.disaggregate(regular_data)

# Save results
df_out = pd.DataFrame({
    'timestamp': pd.to_datetime(regular_times, unit='s', origin=df['timestamp'].iloc[0]),
    'aggregate': regular_data,
    **{f'{app}_predicted': pred for app, pred in predictions.items()}
})
df_out.to_csv("results.csv", index=False)
    """
    )

    print("\n" + "=" * 80)
    print("Different intervals handling complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
