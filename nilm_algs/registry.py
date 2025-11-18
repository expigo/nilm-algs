"""Model registry for managing multiple trained models"""

from typing import Dict, List, Optional, Any
from pathlib import Path
import json
import datetime
from nilm_algs.algorithms.base import BaseNILMAlgorithm
from nilm_algs.export import export_model, load_model, load_metadata


class ModelRegistry:
    """
    Registry for managing multiple NILM models.

    Provides functionality to register, search, and load models
    based on various criteria.

    Example:
        ```python
        registry = ModelRegistry("./models")

        # Register model
        registry.register(
            model=trained_model,
            name="seq2point_redd_v1",
            tags=["production", "redd"],
            metrics={"F1": 0.85},
        )

        # List models
        models = registry.list(tags=["production"])

        # Load best model
        best = registry.load_best(metric="F1", appliance="fridge")
        ```
    """

    def __init__(self, registry_path: str = "./model_registry"):
        """
        Initialize model registry.

        Args:
            registry_path: Path to store registry and models
        """
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)

        self.index_file = self.registry_path / "registry_index.json"
        self.index = self._load_index()

    def _load_index(self) -> Dict[str, Any]:
        """Load registry index"""
        if self.index_file.exists():
            with open(self.index_file, "r") as f:
                return json.load(f)
        return {"models": {}, "version": "1.0"}

    def _save_index(self) -> None:
        """Save registry index"""
        with open(self.index_file, "w") as f:
            json.dump(self.index, f, indent=2)

    def register(
        self,
        model: BaseNILMAlgorithm,
        name: str,
        tags: Optional[List[str]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Register a model in the registry.

        Args:
            model: Trained NILM algorithm
            name: Unique name for the model
            tags: List of tags for categorization
            metrics: Performance metrics
            description: Model description
            metadata: Additional metadata

        Returns:
            Path to saved model
        """
        # Generate model path
        model_path = self.registry_path / f"{name}.pkl"

        # Prepare metadata
        full_metadata = metadata or {}
        full_metadata.update(
            {
                "tags": tags or [],
                "metrics": metrics or {},
                "description": description or "",
                "registered_date": datetime.datetime.now().isoformat(),
            }
        )

        # Save model
        export_model(model, str(model_path), metadata=full_metadata)

        # Update index
        self.index["models"][name] = {
            "path": str(model_path),
            "algorithm": model.name,
            "tags": tags or [],
            "metrics": metrics or {},
            "description": description or "",
            "registered_date": full_metadata["registered_date"],
            "appliances": list(model.appliance_params.keys())
            if hasattr(model, "appliance_params")
            else [],
        }

        self._save_index()

        print(f"Model '{name}' registered successfully")
        print(f"Path: {model_path}")

        return str(model_path)

    def list(
        self,
        tags: Optional[List[str]] = None,
        algorithm: Optional[str] = None,
        appliance: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        List models matching criteria.

        Args:
            tags: Filter by tags (AND logic)
            algorithm: Filter by algorithm name
            appliance: Filter by appliance

        Returns:
            List of model information dictionaries
        """
        models = []

        for name, info in self.index["models"].items():
            # Filter by tags
            if tags:
                if not all(tag in info.get("tags", []) for tag in tags):
                    continue

            # Filter by algorithm
            if algorithm and info.get("algorithm") != algorithm:
                continue

            # Filter by appliance
            if appliance and appliance not in info.get("appliances", []):
                continue

            models.append({"name": name, **info})

        return models

    def load(self, name: str) -> BaseNILMAlgorithm:
        """
        Load a model by name.

        Args:
            name: Model name

        Returns:
            Loaded model
        """
        if name not in self.index["models"]:
            raise ValueError(f"Model '{name}' not found in registry")

        model_path = self.index["models"][name]["path"]
        model, _ = load_model(model_path)

        return model

    def load_best(
        self,
        metric: str = "F1",
        appliance: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> BaseNILMAlgorithm:
        """
        Load the best model based on a metric.

        Args:
            metric: Metric to use for selection (e.g., 'F1', 'MAE')
            appliance: Specific appliance to optimize for
            tags: Filter by tags first

        Returns:
            Best model
        """
        # Get matching models
        models = self.list(tags=tags, appliance=appliance)

        if not models:
            raise ValueError("No models match the criteria")

        # Find best by metric
        best_model = None
        best_value = None
        is_lower_better = metric in ["MAE", "RMSE", "EAP"]  # Lower is better

        for model_info in models:
            metrics = model_info.get("metrics", {})

            if appliance:
                # Get appliance-specific metric
                value = metrics.get(appliance, {}).get(metric)
            else:
                # Get average metric
                value = metrics.get("average", {}).get(metric)

            if value is None:
                continue

            if best_value is None:
                best_value = value
                best_model = model_info["name"]
            elif is_lower_better and value < best_value:
                best_value = value
                best_model = model_info["name"]
            elif not is_lower_better and value > best_value:
                best_value = value
                best_model = model_info["name"]

        if best_model is None:
            raise ValueError(f"No models with metric '{metric}' found")

        print(f"Loading best model: {best_model} ({metric}={best_value})")
        return self.load(best_model)

    def get_info(self, name: str) -> Dict[str, Any]:
        """
        Get model information without loading it.

        Args:
            name: Model name

        Returns:
            Model information dictionary
        """
        if name not in self.index["models"]:
            raise ValueError(f"Model '{name}' not found in registry")

        return {"name": name, **self.index["models"][name]}

    def delete(self, name: str) -> None:
        """
        Delete a model from the registry.

        Args:
            name: Model name
        """
        if name not in self.index["models"]:
            raise ValueError(f"Model '{name}' not found in registry")

        # Delete files
        model_path = Path(self.index["models"][name]["path"])
        if model_path.exists():
            model_path.unlink()

        metadata_path = model_path.with_suffix(".json")
        if metadata_path.exists():
            metadata_path.unlink()

        # Remove from index
        del self.index["models"][name]
        self._save_index()

        print(f"Model '{name}' deleted from registry")

    def update_metrics(self, name: str, metrics: Dict[str, Any]) -> None:
        """
        Update metrics for a model.

        Args:
            name: Model name
            metrics: New metrics dictionary
        """
        if name not in self.index["models"]:
            raise ValueError(f"Model '{name}' not found in registry")

        self.index["models"][name]["metrics"] = metrics
        self._save_index()

        print(f"Metrics updated for model '{name}'")

    def compare(
        self,
        models: Optional[List[str]] = None,
        metric: str = "F1",
        appliance: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Compare multiple models by a metric.

        Args:
            models: List of model names (None = all models)
            metric: Metric to compare
            appliance: Specific appliance (None = average)

        Returns:
            Dictionary mapping model names to metric values
        """
        if models is None:
            models = list(self.index["models"].keys())

        comparison = {}

        for model_name in models:
            if model_name not in self.index["models"]:
                continue

            metrics = self.index["models"][model_name].get("metrics", {})

            if appliance:
                value = metrics.get(appliance, {}).get(metric)
            else:
                value = metrics.get("average", {}).get(metric)

            if value is not None:
                comparison[model_name] = value

        # Sort by value
        is_lower_better = metric in ["MAE", "RMSE", "EAP"]
        comparison = dict(
            sorted(comparison.items(), key=lambda x: x[1], reverse=not is_lower_better)
        )

        return comparison

    def export_registry(self, output_path: str) -> None:
        """
        Export the entire registry to a new location.

        Args:
            output_path: Destination path
        """
        import shutil

        output = Path(output_path)
        output.mkdir(parents=True, exist_ok=True)

        # Copy index
        shutil.copy(self.index_file, output / "registry_index.json")

        # Copy all models
        for name, info in self.index["models"].items():
            model_path = Path(info["path"])
            if model_path.exists():
                shutil.copy(model_path, output / model_path.name)

            metadata_path = model_path.with_suffix(".json")
            if metadata_path.exists():
                shutil.copy(metadata_path, output / metadata_path.name)

        print(f"Registry exported to {output_path}")
