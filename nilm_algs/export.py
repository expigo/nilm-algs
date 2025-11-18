"""Model export and import utilities for production use"""

from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import pickle
import json
import datetime
from nilm_algs.algorithms.base import BaseNILMAlgorithm


def export_model(
    model: BaseNILMAlgorithm,
    filepath: str,
    metadata: Optional[Dict[str, Any]] = None,
    version: str = "1.0",
) -> None:
    """
    Export a trained model with metadata for production use.

    Args:
        model: Trained NILM algorithm
        filepath: Path to save the model
        metadata: Additional metadata (training info, accuracy, etc.)
        version: Model version string

    Example:
        ```python
        export_model(
            model,
            "models/seq2point_v1.pkl",
            metadata={
                "trained_on": "REDD building 1",
                "appliances": ["fridge", "microwave"],
                "interval": "6 seconds",
                "accuracy": {"F1": 0.85, "MAE": 20.5},
            }
        )
        ```
    """
    # Ensure directory exists
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    # Prepare export data
    export_data = {
        "model": model,
        "metadata": metadata or {},
        "version": version,
        "algorithm": model.name,
        "export_date": datetime.datetime.now().isoformat(),
        "is_trained": model.is_trained,
    }

    # Save model
    with open(filepath, "wb") as f:
        pickle.dump(export_data, f)

    # Also save metadata as JSON for easy inspection
    metadata_path = str(filepath).replace(".pkl", "_metadata.json")
    metadata_export = {
        "algorithm": model.name,
        "version": version,
        "export_date": export_data["export_date"],
        "is_trained": model.is_trained,
        "metadata": metadata or {},
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata_export, f, indent=2)

    print(f"Model exported to {filepath}")
    print(f"Metadata saved to {metadata_path}")


def load_model(filepath: str) -> Tuple[BaseNILMAlgorithm, Dict[str, Any]]:
    """
    Load an exported model with metadata.

    Args:
        filepath: Path to the model file

    Returns:
        Tuple of (model, metadata)

    Example:
        ```python
        model, metadata = load_model("models/seq2point_v1.pkl")
        print(f"Model: {metadata['algorithm']}")
        print(f"Trained on: {metadata['metadata']['trained_on']}")
        predictions = model.disaggregate(data)
        ```
    """
    with open(filepath, "rb") as f:
        export_data = pickle.load(f)

    model = export_data["model"]
    metadata = {
        "algorithm": export_data["algorithm"],
        "version": export_data.get("version", "unknown"),
        "export_date": export_data.get("export_date", "unknown"),
        "is_trained": export_data.get("is_trained", False),
        "metadata": export_data.get("metadata", {}),
    }

    return model, metadata


def load_metadata(filepath: str) -> Dict[str, Any]:
    """
    Load only the metadata without loading the full model.

    Useful for quickly inspecting model information without memory overhead.

    Args:
        filepath: Path to the model file (or metadata JSON)

    Returns:
        Dictionary with metadata
    """
    # Try JSON metadata file first
    metadata_path = str(filepath).replace(".pkl", "_metadata.json")

    if Path(metadata_path).exists():
        with open(metadata_path, "r") as f:
            return json.load(f)

    # Fall back to loading from pickle (slower)
    _, metadata = load_model(filepath)
    return metadata


def export_for_deployment(
    model: BaseNILMAlgorithm,
    output_dir: str,
    model_name: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Export model in deployment-ready format with all necessary files.

    Creates:
    - model.pkl: The trained model
    - metadata.json: Model information
    - config.json: Runtime configuration
    - README.txt: Usage instructions

    Args:
        model: Trained NILM algorithm
        output_dir: Output directory
        model_name: Name for the model
        metadata: Model metadata

    Returns:
        Dictionary mapping file types to paths
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    files = {}

    # 1. Save model
    model_path = output_path / f"{model_name}.pkl"
    export_model(model, str(model_path), metadata)
    files["model"] = str(model_path)

    # 2. Create config file
    config = {
        "model_name": model_name,
        "algorithm": model.name,
        "expected_interval_seconds": metadata.get("metadata", {}).get("interval", "6 seconds")
        if metadata
        else "6 seconds",
        "appliances": list(model.appliance_params.keys())
        if hasattr(model, "appliance_params")
        else [],
        "parameters": model.get_params(),
    }

    config_path = output_path / f"{model_name}_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    files["config"] = str(config_path)

    # 3. Create README
    readme_content = f"""# {model_name}

## Model Information
- Algorithm: {model.name}
- Exported: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- Appliances: {', '.join(config['appliances'])}

## Usage

### Python
```python
from nilm_algs.export import load_model

# Load model
model, metadata = load_model("{model_name}.pkl")

# Disaggregate data
predictions = model.disaggregate(aggregate_power)

# For real-time
predictions = model.disaggregate_realtime(current_power)
```

### Expected Data Format
- Interval: {config['expected_interval_seconds']}
- Format: NumPy array of aggregate power values (watts)

## Files
- {model_name}.pkl: Trained model
- {model_name}_config.json: Configuration
- {model_name}_metadata.json: Training metadata
- {model_name}_README.txt: This file
"""

    readme_path = output_path / f"{model_name}_README.txt"
    with open(readme_path, "w") as f:
        f.write(readme_content)
    files["readme"] = str(readme_path)

    print(f"\nDeployment package created in: {output_dir}")
    print("Files:")
    for file_type, file_path in files.items():
        print(f"  - {file_type}: {file_path}")

    return files


def quick_load(filepath: str) -> BaseNILMAlgorithm:
    """
    Quickly load a model (without metadata).

    Args:
        filepath: Path to model file

    Returns:
        Loaded model
    """
    model, _ = load_model(filepath)
    return model
