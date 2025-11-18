"""
LSTM-based neural network for NILM.

Uses bidirectional LSTM layers to capture temporal patterns in both directions.
"""

from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from nilm_algs.algorithms.base import BaseNILMAlgorithm


class LSTMNet(nn.Module):
    """
    Bidirectional LSTM network for sequence prediction.
    """

    def __init__(
        self,
        window_size: int = 99,
        hidden_size: int = 128,
        num_layers: int = 3,
        bidirectional: bool = True,
    ):
        """
        Initialize LSTM network.

        Args:
            window_size: Input sequence length
            hidden_size: Size of LSTM hidden state
            num_layers: Number of LSTM layers
            bidirectional: Use bidirectional LSTM
        """
        super(LSTMNet, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=0.2 if num_layers > 1 else 0,
        )

        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size

        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        """Forward pass"""
        # x shape: (batch, window_size)
        x = x.unsqueeze(-1)  # (batch, window_size, 1)

        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, window_size, hidden_size * 2)

        # Apply FC to each timestep
        output = self.fc(lstm_out)  # (batch, window_size, 1)
        output = output.squeeze(-1)  # (batch, window_size)

        return output


class LSTMDisaggregator(BaseNILMAlgorithm):
    """
    LSTM-based algorithm for energy disaggregation.

    Uses bidirectional LSTM to capture temporal dependencies in both
    forward and backward directions.

    Expected Accuracy:
        - F1 Score: 0.76-0.84
        - MAE: 15-32W
        - Energy Accuracy: 84-91%

    Pros:
        - Excellent for temporal patterns
        - Captures long-term dependencies
        - Bidirectional context
        - Good generalization

    Cons:
        - Slower than CNN-based methods
        - Requires more training data
        - Can be memory intensive
        - Sensitive to hyperparameters
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        """
        Initialize LSTM algorithm.

        Args:
            params: Dictionary with keys:
                - window_size: Sequence length (default: 99)
                - batch_size: Training batch size (default: 256)
                - epochs: Number of training epochs (default: 15)
                - learning_rate: Learning rate (default: 0.001)
                - hidden_size: LSTM hidden size (default: 128)
                - num_layers: Number of LSTM layers (default: 3)
                - bidirectional: Use bidirectional LSTM (default: True)
        """
        super().__init__(params)
        self.window_size = self.params.get("window_size", 99)
        self.batch_size = self.params.get("batch_size", 256)
        self.epochs = self.params.get("epochs", 15)
        self.learning_rate = self.params.get("learning_rate", 0.001)
        self.hidden_size = self.params.get("hidden_size", 128)
        self.num_layers = self.params.get("num_layers", 3)
        self.bidirectional = self.params.get("bidirectional", True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}

    def train(self, X: np.ndarray, y: Dict[str, np.ndarray], **kwargs) -> None:
        """
        Train LSTM models for each appliance.

        Args:
            X: Aggregate power consumption
            y: Dictionary mapping appliance names to their power consumption
        """
        from nilm_algs.data.preprocessing import create_sequences, normalize

        # Normalize data
        X_norm, norm_params_X = normalize(X, method="standard")

        for appliance_name, power in y.items():
            print(f"Training LSTM for {appliance_name}...")

            # Normalize appliance data
            y_norm, norm_params_y = normalize(power, method="standard")

            # Create sequences
            X_seq, y_seq = create_sequences(
                X_norm, y_norm, window_size=self.window_size, stride=self.window_size // 3
            )

            # Convert to PyTorch tensors
            X_tensor = torch.FloatTensor(X_seq).to(self.device)
            y_tensor = torch.FloatTensor(y_seq).to(self.device)

            # Create data loader
            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(
                dataset, batch_size=self.batch_size, shuffle=True, drop_last=True
            )

            # Initialize model
            model = LSTMNet(
                window_size=self.window_size,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                bidirectional=self.bidirectional,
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
                if (epoch + 1) % 3 == 0:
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
        Disaggregate using trained LSTM models.

        Args:
            X: Aggregate power consumption

        Returns:
            Dictionary mapping appliance names to estimated power consumption
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before disaggregation")

        from nilm_algs.data.preprocessing import normalize, denormalize

        # Normalize input
        norm_params_X = self.appliance_params["_global_"]["norm_params_X"]
        X_norm, _ = normalize(X, method="standard", params=norm_params_X)

        predictions = {}

        for appliance_name, model in self.models.items():
            model.to(self.device)
            model.eval()

            # Predict using sliding window with overlap
            stride = self.window_size // 2
            num_windows = (len(X_norm) - self.window_size) // stride + 1

            # Accumulate predictions
            prediction_sum = np.zeros(len(X_norm))
            prediction_count = np.zeros(len(X_norm))

            with torch.no_grad():
                for i in range(num_windows):
                    start = i * stride
                    end = start + self.window_size

                    if end > len(X_norm):
                        break

                    window = X_norm[start:end]
                    window_tensor = torch.FloatTensor(window).unsqueeze(0).to(self.device)

                    pred = model(window_tensor).cpu().numpy().flatten()

                    prediction_sum[start:end] += pred
                    prediction_count[start:end] += 1

            # Average overlapping predictions
            prediction_count[prediction_count == 0] = 1
            y_pred_norm = prediction_sum / prediction_count

            # Denormalize
            norm_params_y = self.appliance_params[appliance_name]["norm_params_y"]
            y_pred = denormalize(y_pred_norm, norm_params_y, method="standard")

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
            "MAE": 22.0,
            "RMSE": 38.0,
            "EAP": 0.12,
            "TECA": 0.87,
            "Accuracy": 0.81,
            "notes": "Strong performance on temporal patterns, bidirectional context helps",
        }
