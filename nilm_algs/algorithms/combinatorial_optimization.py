"""
Combinatorial Optimization (CO) algorithm for NILM.

This algorithm finds the best combination of appliance states that minimizes
the difference between the sum of individual appliance powers and the aggregate power.
"""

from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from scipy.optimize import minimize, differential_evolution
from nilm_algs.algorithms.base import BaseNILMAlgorithm


class CombinatorialOptimization(BaseNILMAlgorithm):
    """
    Combinatorial Optimization algorithm for energy disaggregation.

    This algorithm learns the power states of each appliance and then uses
    optimization to find the best combination of states that match the aggregate power.

    Expected Accuracy:
        - F1 Score: 0.60-0.75 (depends on number of appliances and state complexity)
        - MAE: 20-50W (for typical household appliances)
        - Energy Accuracy: 75-85%

    Pros:
        - Interpretable results
        - No training data overlap needed
        - Works well for appliances with distinct power states

    Cons:
        - Computationally expensive for many appliances
        - Struggles with continuous power variations
        - Requires good state estimation
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize CO algorithm.

        Args:
            params: Dictionary with keys:
                - num_states: Number of states per appliance (default: 2)
                - optimization_method: 'greedy' or 'differential_evolution' (default: 'greedy')
                - state_threshold: Threshold for state detection (default: 10W)
        """
        super().__init__(params)
        self.num_states = self.params.get("num_states", 2)
        self.optimization_method = self.params.get("optimization_method", "greedy")
        self.state_threshold = self.params.get("state_threshold", 10.0)

    def train(self, X: np.ndarray, y: Dict[str, np.ndarray], **kwargs) -> None:
        """
        Train the CO algorithm by learning appliance power states.

        Args:
            X: Aggregate power (not used in training, but kept for interface consistency)
            y: Dictionary mapping appliance names to their power consumption
        """
        self.appliance_params = {}

        for appliance_name, power in y.items():
            # Learn power states using k-means clustering
            states = self._learn_states(power, self.num_states)
            self.appliance_params[appliance_name] = {
                "states": states,
                "mean_power": np.mean(power),
                "max_power": np.max(power),
            }

        self.is_trained = True

    def _learn_states(self, power: np.ndarray, num_states: int) -> np.ndarray:
        """
        Learn power states using clustering.

        Args:
            power: Power consumption time series
            num_states: Number of states to learn

        Returns:
            Array of power states (sorted)
        """
        from sklearn.cluster import KMeans

        # Remove very small values
        power_filtered = power[power > self.state_threshold]

        if len(power_filtered) == 0:
            return np.array([0.0])

        # Add explicit OFF state
        power_with_off = np.concatenate([power, np.zeros(len(power) // 10)])

        # Cluster
        kmeans = KMeans(n_clusters=num_states, random_state=42, n_init=10)
        kmeans.fit(power_with_off.reshape(-1, 1))

        states = np.sort(kmeans.cluster_centers_.flatten())
        return states

    def disaggregate(self, X: np.ndarray, **kwargs) -> Dict[str, np.ndarray]:
        """
        Disaggregate aggregate power using combinatorial optimization.

        Args:
            X: Aggregate power consumption

        Returns:
            Dictionary mapping appliance names to estimated power consumption
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before disaggregation")

        appliance_names = list(self.appliance_params.keys())
        num_appliances = len(appliance_names)

        # Initialize predictions
        predictions = {name: np.zeros(len(X)) for name in appliance_names}

        # Optimize for each time step
        for t in range(len(X)):
            # Find best combination of states
            best_combination = self._optimize_timestep(X[t], appliance_names)

            for i, appliance_name in enumerate(appliance_names):
                predictions[appliance_name][t] = best_combination[i]

        return predictions

    def _optimize_timestep(
        self, aggregate_power: float, appliance_names: List[str]
    ) -> List[float]:
        """
        Find the best combination of appliance states for a single timestep.

        Args:
            aggregate_power: Total power at this timestep
            appliance_names: List of appliance names

        Returns:
            List of power values (one per appliance)
        """
        if self.optimization_method == "greedy":
            return self._greedy_optimization(aggregate_power, appliance_names)
        elif self.optimization_method == "differential_evolution":
            return self._differential_evolution_optimization(
                aggregate_power, appliance_names
            )
        else:
            raise ValueError(f"Unknown optimization method: {self.optimization_method}")

    def _greedy_optimization(
        self, aggregate_power: float, appliance_names: List[str]
    ) -> List[float]:
        """
        Greedy optimization: Select states that minimize error.

        Args:
            aggregate_power: Target aggregate power
            appliance_names: List of appliance names

        Returns:
            List of power values
        """
        remaining_power = aggregate_power
        result = []

        for appliance_name in appliance_names:
            states = self.appliance_params[appliance_name]["states"]

            # Find state closest to remaining power (but not exceeding it)
            valid_states = states[states <= remaining_power + 1e-6]

            if len(valid_states) > 0:
                selected_state = valid_states[-1]  # Choose largest valid state
            else:
                selected_state = 0.0

            result.append(selected_state)
            remaining_power -= selected_state

        return result

    def _differential_evolution_optimization(
        self, aggregate_power: float, appliance_names: List[str]
    ) -> List[float]:
        """
        Use differential evolution to find optimal state combination.

        Args:
            aggregate_power: Target aggregate power
            appliance_names: List of appliance names

        Returns:
            List of power values
        """
        num_appliances = len(appliance_names)

        # Create bounds (each appliance can be in any of its states)
        bounds = []
        all_states = []

        for appliance_name in appliance_names:
            states = self.appliance_params[appliance_name]["states"]
            all_states.append(states)
            bounds.append((0, len(states) - 1))

        def objective(state_indices):
            """Objective function: minimize difference from aggregate"""
            state_indices = np.round(state_indices).astype(int)
            predicted_total = sum(
                all_states[i][min(idx, len(all_states[i]) - 1)]
                for i, idx in enumerate(state_indices)
            )
            return abs(predicted_total - aggregate_power)

        # Optimize
        result = differential_evolution(
            objective,
            bounds,
            maxiter=50,
            popsize=5,
            atol=1.0,
            seed=42,
        )

        # Extract selected states
        state_indices = np.round(result.x).astype(int)
        selected_powers = [
            all_states[i][min(idx, len(all_states[i]) - 1)]
            for i, idx in enumerate(state_indices)
        ]

        return selected_powers

    def get_expected_accuracy(self) -> Dict[str, float]:
        """
        Get expected accuracy metrics.

        Returns:
            Dictionary with expected performance metrics
        """
        return {
            "F1": 0.68,
            "MAE": 35.0,
            "RMSE": 55.0,
            "EAP": 0.20,
            "TECA": 0.80,
            "Accuracy": 0.72,
            "notes": "Performance depends heavily on appliance state complexity and number of appliances",
        }
