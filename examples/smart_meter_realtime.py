"""
Real-time smart meter disaggregation example.

This demonstrates how to use NILM algorithms for real-time data streams
from smart meters, IoT devices, or other streaming sources.
"""

import sys
sys.path.insert(0, "..")

import time
import numpy as np
from nilm_algs import CombinatorialOptimization, quick_load


def simulate_smart_meter():
    """
    Simulate a smart meter data stream.

    In a real application, replace this with:
    - MQTT subscriber
    - Serial port reader
    - REST API call
    - Database query
    """
    # Simulate varying load
    base_load = 200  # Base household load
    fridge_cycle = 0

    while True:
        # Simulate fridge cycling
        fridge_cycle += 1
        fridge_power = 150 if (fridge_cycle // 60) % 2 == 0 else 50

        # Simulate occasional microwave use
        microwave_power = 1000 if (fridge_cycle % 300) < 20 else 0

        # Aggregate with some noise
        aggregate = base_load + fridge_power + microwave_power + np.random.normal(0, 10)

        yield aggregate, fridge_power, microwave_power


def main():
    """Real-time disaggregation demonstration"""

    print("=" * 80)
    print("NILM Real-Time Smart Meter Disaggregation")
    print("=" * 80)

    # Option 1: Use a pre-trained model
    # Uncomment if you have a trained model
    # model = quick_load("models/co_realtime.pkl")

    # Option 2: Train a quick model for demonstration
    print("\nTraining a quick model for demonstration...")
    print("(In production, you would load a pre-trained model)")

    # Generate synthetic training data
    np.random.seed(42)
    n_samples = 5000

    fridge_train = 50 + 100 * (np.sin(np.linspace(0, 50 * np.pi, n_samples)) > 0.5)
    microwave_train = np.zeros(n_samples)
    for i in range(0, n_samples, 300):
        if i + 20 < n_samples:
            microwave_train[i : i + 20] = 1000

    aggregate_train = fridge_train + microwave_train + 200 + np.random.normal(0, 10, n_samples)

    y_train = {"fridge": fridge_train, "microwave": microwave_train}

    # Train CO (very fast for real-time)
    model = CombinatorialOptimization(params={"num_states": 2, "optimization_method": "greedy"})

    model.train(aggregate_train, y_train)

    print("Model trained!\n")

    # Real-time disaggregation
    print("Starting real-time disaggregation...")
    print("Press Ctrl+C to stop\n")

    print(f"{'Time':<8} {'Aggregate':>10} {'Fridge':>10} {'Microwave':>10} {'Total Pred':>12}")
    print("-" * 80)

    meter_stream = simulate_smart_meter()
    start_time = time.time()

    try:
        for i in range(200):  # Run for 200 samples
            # Get meter reading
            aggregate, true_fridge, true_microwave = next(meter_stream)

            # Real-time disaggregation
            predictions = model.disaggregate_realtime(aggregate, interval_seconds=1.0)

            # Display results (every 10 samples)
            if i % 10 == 0:
                elapsed = time.time() - start_time
                total_pred = predictions["fridge"] + predictions["microwave"]

                print(
                    f"{elapsed:>6.1f}s {aggregate:>9.1f}W "
                    f"{predictions['fridge']:>9.1f}W "
                    f"{predictions['microwave']:>9.1f}W "
                    f"{total_pred:>11.1f}W"
                )

            # Simulate 1-second interval
            time.sleep(0.1)  # Fast for demo (would be 1.0 in production)

    except KeyboardInterrupt:
        print("\n\nStopped by user")

    print("\n" + "=" * 80)
    print("Real-time disaggregation complete!")
    print("=" * 80)


def example_mqtt_integration():
    """
    Example of integrating with MQTT (commented out - requires paho-mqtt).

    Install with: pip install paho-mqtt
    """
    print("\nExample MQTT integration (commented):")
    print(
        """
    import paho.mqtt.client as mqtt
    from nilm_algs import quick_load

    # Load model
    model = quick_load("models/co_realtime.pkl")

    # MQTT callback
    def on_message(client, userdata, msg):
        aggregate_power = float(msg.payload.decode())
        predictions = model.disaggregate_realtime(aggregate_power)

        # Publish predictions
        for appliance, power in predictions.items():
            client.publish(f"nilm/{appliance}", power)

    # Connect to MQTT broker
    client = mqtt.Client()
    client.on_message = on_message
    client.connect("localhost", 1883)
    client.subscribe("smart_meter/aggregate_power")
    client.loop_forever()
    """
    )


if __name__ == "__main__":
    main()
    example_mqtt_integration()
