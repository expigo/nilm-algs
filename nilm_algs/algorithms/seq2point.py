"""
Seq2Point neural network for NILM.

Seq2Point takes a sequence of aggregate power as input and predicts
a single point (the middle point) of appliance power.
"""

from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from nilm_algs.algorithms.base import BaseNILMAlgorithm


class Seq2PointNet(nn.Module):
    """
    Seq2Point neural network architecture.

    Architecture: Conv1D layers followed by fully connected layers.
    """

    def __init__(
        self,
        window_size: int = 99,
        num_filters: int = 30,
        filter_size: int = 10,
        hidden_size: int = 1024,
    ):
        """
        Initialize Seq2Point network.

        Args:
            window_size: Input sequence length
            num_filters: Number of convolutional filters
            filter_size: Size of convolutional filters
            hidden_size: Size of hidden layer
        """
        super(Seq2PointNet, self).__init__()

        self.conv1 = nn.Conv1d(1, num_filters, filter_size, padding=filter_size // 2)
        self.conv2 = nn.Conv1d(num_filters, num_filters, filter_size, padding=filter_size // 2)
        self.conv3 = nn.Conv1d(num_filters, num_filters, filter_size, padding=filter_size // 2)
        self.conv4 = nn.Conv1d(num_filters, num_filters, filter_size, padding=filter_size // 2)
        self.conv5 = nn.Conv1d(num_filters, num_filters, filter_size, padding=filter_size // 2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(num_filters * window_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        """Forward pass"""
        # x shape: (batch, window_size)
        x = x.unsqueeze(1)  # (batch, 1, window_size)

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.relu(self.conv5(x))

        x = self.flatten(x)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)

        return x.squeeze()


class Seq2Point(BaseNILMAlgorithm):
    """
    Seq2Point algorithm for energy disaggregation.

    This deep learning approach uses CNNs to map a sequence of aggregate
    power to a single point prediction for each appliance.

    Expected Accuracy:
        - F1 Score: 0.75-0.85 (state-of-the-art for many appliances)
        - MAE: 10-30W (very good)
        - Energy Accuracy: 85-92%

    Pros:
        - High accuracy
        - Fast inference
        - Captures both temporal and power patterns
        - Works well with limited data

    Cons:
        - Requires training data
        - Black box model
        - Needs separate model per appliance
        - GPU recommended for training
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize Seq2Point algorithm.

        Args:
            params: Dictionary with keys:
                - window_size: Input sequence length (default: 99)
                - batch_size: Training batch size (default: 512)
                - epochs: Number of training epochs (default: 10)
                - learning_rate: Learning rate (default: 0.001)
                - num_filters: Number of conv filters (default: 30)
                - hidden_size: Hidden layer size (default: 1024)
        """
        super().__init__(params)
        self.window_size = self.params.get("window_size", 99)
        self.batch_size = self.params.get("batch_size", 512)
        self.epochs = self.params.get("epochs", 10)
        self.learning_rate = self.params.get("learning_rate", 0.001)
        self.num_filters = self.params.get("num_filters", 30)
        self.hidden_size = self.params.get("hidden_size", 1024)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}

    def train(self, X: np.ndarray, y: Dict[str, np.ndarray], **kwargs) -> None:
        """
        Train Seq2Point models for each appliance.

        Args:
            X: Aggregate power consumption
            y: Dictionary mapping appliance names to their power consumption
        """
        from nilm_algs.data.preprocessing import create_seq2point_sequences, normalize

        # Normalize data
        X_norm, norm_params_X = normalize(X, method="standard")

        for appliance_name, power in y.items():
            print(f"Training Seq2Point for {appliance_name}...")

            # Normalize appliance data
            y_norm, norm_params_y = normalize(power, method="standard")

            # Create sequences
            X_seq, y_points = create_seq2point_sequences(
                X_norm, y_norm, window_size=self.window_size, stride=self.window_size // 2
            )

            # Convert to PyTorch tensors
            X_tensor = torch.FloatTensor(X_seq).to(self.device)
            y_tensor = torch.FloatTensor(y_points).to(self.device)

            # Create data loader
            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(
                dataset, batch_size=self.batch_size, shuffle=True, drop_last=True
            )

            # Initialize model
            model = Seq2PointNet(
                window_size=self.window_size,
                num_filters=self.num_filters,
                hidden_size=self.hidden_size,
            ).to(self.device)

            # Training
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)

            model.train()
            for epoch in range(self.epochs):
                total_loss = 0
                for batch_X, batch_y in dataloader:
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()

                avg_loss = total_loss / len(dataloader)
                if (epoch + 1) % 2 == 0:
                    print(f"  Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.6f}")

            # Store model and normalization params
            self.models[appliance_name] = model.cpu()
            self.appliance_params[appliance_name] = {
                "norm_params_y": norm_params_y,
            }

        # Store global normalization params
        self.appliance_params["_global_"] = {"norm_params_X": norm_params_X}

        self.is_trained = True

    def disaggregate(self, X: np.ndarray, **kwargs) -> Dict[str, np.ndarray]:
        """
        Disaggregate using trained Seq2Point models.

        Args:
            X: Aggregate power consumption

        Returns:
            Dictionary mapping appliance names to estimated power consumption
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before disaggregation")

        from nilm_algs.data.preprocessing import create_seq2point_sequences, normalize, denormalize

        # Normalize input
        norm_params_X = self.appliance_params["_global_"]["norm_params_X"]
        X_norm, _ = normalize(X, method="standard", params=norm_params_X)

        predictions = {}

        for appliance_name, model in self.models.items():
            model.to(self.device)
            model.eval()

            # Create sequences
            X_seq, _ = create_seq2point_sequences(
                X_norm, X_norm, window_size=self.window_size, stride=1
            )

            # Predict in batches
            num_sequences = len(X_seq)
            y_pred_norm = np.zeros(num_sequences)

            with torch.no_grad():
                for i in range(0, num_sequences, self.batch_size):
                    batch = X_seq[i:i + self.batch_size]
                    batch_tensor = torch.FloatTensor(batch).to(self.device)
                    predictions_batch = model(batch_tensor).cpu().numpy()
                    y_pred_norm[i:i + len(predictions_batch)] = predictions_batch

            # Denormalize
            norm_params_y = self.appliance_params[appliance_name]["norm_params_y"]
            y_pred = denormalize(y_pred_norm, norm_params_y, method="standard")

            # Pad to match original length
            padding = len(X) - len(y_pred)
            if padding > 0:
                y_pred = np.concatenate([
                    np.zeros(padding // 2),
                    y_pred,
                    np.zeros(padding - padding // 2)
                ])

            # Ensure non-negative
            y_pred = np.maximum(y_pred, 0)

            predictions[appliance_name] = y_pred

            model.cpu()

        return predictions

    def get_expected_accuracy(self) -> Dict[str, float]:
        """
        Get expected accuracy metrics.

        Returns:
            Dictionary with expected performance metrics
        """
        return {
            "F1": 0.80,
            "MAE": 20.0,
            "RMSE": 35.0,
            "EAP": 0.10,
            "TECA": 0.88,
            "Accuracy": 0.82,
            "notes": "State-of-the-art performance, especially for high-power appliances",
        }
