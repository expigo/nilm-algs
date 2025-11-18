"""
Historical data analysis example.

This demonstrates how to use NILM algorithms for batch processing
of historical smart meter data.
"""

import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from nilm_algs import Seq2Point
from nilm_algs.train import train_and_evaluate
from nilm_algs.export import export_model, load_model


def generate_historical_data(days=30, interval_seconds=6):
    """
    Generate synthetic historical data for demonstration.

    In a real application, replace this with:
    - CSV file loading
    - Database query
    - API data fetch
    """
    print(f"Generating {days} days of synthetic data (interval: {interval_seconds}s)...")

    samples_per_day = 24 * 3600 // interval_seconds
    n_samples = samples_per_day * days

    # Create timestamps
    start_date = datetime(2024, 1, 1)
    timestamps = [start_date + timedelta(seconds=i * interval_seconds) for i in range(n_samples)]

    # Generate realistic patterns
    hours = np.array([t.hour + t.minute / 60 for t in timestamps])

    # Fridge: always cycling
    fridge = 50 + 100 * (np.sin(np.linspace(0, days * 50 * np.pi, n_samples)) > 0.5)

    # Microwave: peaks during meal times
    microwave = np.zeros(n_samples)
    for i, hour in enumerate(hours):
        # Breakfast, lunch, dinner
        if 7 <= hour <= 8 or 12 <= hour <= 13 or 18 <= hour <= 20:
            if np.random.random() < 0.05:  # 5% chance during meal times
                length = min(20, n_samples - i)
                microwave[i : i + length] = 1000

    # Base load varies by time of day
    base_load = 100 + 50 * np.sin((hours - 12) * np.pi / 12)

    # Aggregate
    aggregate = fridge + microwave + base_load + np.random.normal(0, 15, n_samples)

    # Create DataFrame
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "aggregate_power": aggregate,
            "fridge_true": fridge,
            "microwave_true": microwave,
        }
    )

    df = df.set_index("timestamp")

    print(f"Generated {len(df):,} samples\n")

    return df


def main():
    """Historical data analysis demonstration"""

    print("=" * 80)
    print("NILM Historical Data Analysis")
    print("=" * 80)

    # Generate or load historical data
    df = generate_historical_data(days=30, interval_seconds=6)

    print("Data overview:")
    print(df.head())
    print(f"\nDate range: {df.index[0]} to {df.index[-1]}")
    print(f"Total samples: {len(df):,}")
    print(f"Average power: {df['aggregate_power'].mean():.1f}W")
    print(f"Max power: {df['aggregate_power'].max():.1f}W")

    # Split into train/test
    split_idx = int(len(df) * 0.7)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    print(f"\nTrain: {len(train_df):,} samples ({train_df.index[0]} to {train_df.index[-1]})")
    print(f"Test:  {len(test_df):,} samples ({test_df.index[0]} to {test_df.index[-1]})")

    # Train model
    print("\n" + "=" * 80)
    print("Training Model (Seq2Point)")
    print("=" * 80)

    X_train = train_df["aggregate_power"].values
    y_train = {
        "fridge": train_df["fridge_true"].values,
        "microwave": train_df["microwave_true"].values,
    }

    model = Seq2Point(params={"window_size": 99, "epochs": 3, "batch_size": 512})  # Quick demo

    model.train(X_train, y_train)

    # Save model for future use
    print("\nSaving model...")
    export_model(
        model,
        "models/seq2point_historical_demo.pkl",
        metadata={
            "trained_on": "Synthetic data (30 days)",
            "appliances": ["fridge", "microwave"],
            "interval": "6 seconds",
            "train_samples": len(train_df),
            "date": datetime.now().isoformat(),
        },
    )

    # Batch disaggregation on test data
    print("\n" + "=" * 80)
    print("Batch Disaggregation on Test Data")
    print("=" * 80)

    X_test = test_df["aggregate_power"].values

    predictions = model.disaggregate_batch(
        X_test, source_interval_seconds=6, batch_size=1024  # Efficient batch processing
    )

    # Add predictions to dataframe
    for appliance, power in predictions.items():
        # Handle length mismatch (padding from model)
        if len(power) != len(test_df):
            power = power[: len(test_df)]
        test_df[f"{appliance}_predicted"] = power

    # Calculate errors
    print("\nResults:")
    for appliance in ["fridge", "microwave"]:
        true_col = f"{appliance}_true"
        pred_col = f"{appliance}_predicted"

        mae = np.mean(np.abs(test_df[true_col] - test_df[pred_col]))
        rmse = np.sqrt(np.mean((test_df[true_col] - test_df[pred_col]) ** 2))

        print(f"\n{appliance.upper()}:")
        print(f"  MAE:  {mae:.2f}W")
        print(f"  RMSE: {rmse:.2f}W")

    # Save results
    print("\nSaving results...")
    test_df.to_csv("results/historical_analysis_results.csv")
    print("Results saved to: results/historical_analysis_results.csv")

    # Analysis examples
    print("\n" + "=" * 80)
    print("Analysis Examples")
    print("=" * 80)

    # Daily consumption
    print("\nDaily Energy Consumption (kWh):")
    daily = test_df.resample("D")[["fridge_predicted", "microwave_predicted"]].sum() / 1000
    daily.columns = ["Fridge (kWh)", "Microwave (kWh)"]
    print(daily.head())

    # Peak usage times
    print("\nAverage Hourly Power (W):")
    hourly = test_df.copy()
    hourly["hour"] = hourly.index.hour
    hourly_avg = hourly.groupby("hour")[["fridge_predicted", "microwave_predicted"]].mean()
    print(hourly_avg)

    print("\n" + "=" * 80)
    print("Historical analysis complete!")
    print("=" * 80)


def example_load_and_use():
    """Example of loading and using a saved model"""

    print("\n\nExample: Loading and using a saved model")
    print("=" * 80)

    print(
        """
# Load model from file
from nilm_algs import load_model

model, metadata = load_model("models/seq2point_historical_demo.pkl")

print(f"Model: {metadata['algorithm']}")
print(f"Trained on: {metadata['metadata']['trained_on']}")
print(f"Interval: {metadata['metadata']['interval']}")

# Use on new data
import pandas as pd
new_data = pd.read_csv("new_meter_data.csv")

predictions = model.disaggregate_batch(
    new_data['power'].values,
    source_interval_seconds=6
)

# Save results
for appliance, power in predictions.items():
    new_data[appliance] = power

new_data.to_csv("disaggregated_new_data.csv")
    """
    )


if __name__ == "__main__":
    import os

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    main()
    example_load_and_use()
