"""
Model architectures: LSTM, FinBERT-LSTM, Bi-LSTM, FinBERT-Bi-LSTM.

Implements the exact architectures described in the paper:
- LSTM / FinBERT-LSTM: 3 stacked LSTM layers + Dense output
- Bi-LSTM / FinBERT-Bi-LSTM: 3 stacked Bidirectional LSTM layers + Dense output
"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    Stacked LSTM model for price prediction.

    Architecture (BTC default): LSTM(50) -> LSTM(30) -> LSTM(20) -> Dense(1)
    The FinBERT variant uses the same architecture; it simply receives
    an extra sentiment feature in the input.
    """

    def __init__(self, input_size: int, units: list[int]):
        super().__init__()
        layers = []
        in_size = input_size
        for i, hidden_size in enumerate(units):
            layers.append(nn.LSTM(
                input_size=in_size,
                hidden_size=hidden_size,
                batch_first=True,
            ))
            in_size = hidden_size
        self.lstm_layers = nn.ModuleList(layers)
        self.fc = nn.Linear(units[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
        # Take the output at the last time step
        out = x[:, -1, :]
        return self.fc(out)


class BiLSTMModel(nn.Module):
    """
    Stacked Bidirectional LSTM model for price prediction.

    Architecture: BiLSTM(55) -> BiLSTM(25) -> BiLSTM(20) -> Dense(1)
    Bidirectional doubles the hidden size for subsequent layers.
    """

    def __init__(self, input_size: int, units: list[int]):
        super().__init__()
        layers = []
        in_size = input_size
        for hidden_size in units:
            layers.append(nn.LSTM(
                input_size=in_size,
                hidden_size=hidden_size,
                batch_first=True,
                bidirectional=True,
            ))
            in_size = hidden_size * 2  # bidirectional doubles output
        self.lstm_layers = nn.ModuleList(layers)
        self.fc = nn.Linear(units[-1] * 2, 1)  # *2 for bidirectional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
        out = x[:, -1, :]
        return self.fc(out)


def build_model(model_type: str, input_size: int, units: list[int]) -> nn.Module:
    """
    Factory function to build models.

    Args:
        model_type: 'lstm' or 'bilstm'
        input_size: Number of input features per time step.
                    1 for plain models (price only),
                    2 for FinBERT models (price + sentiment).
        units: List of hidden units for each layer.

    Returns:
        PyTorch model instance.
    """
    if model_type == "lstm":
        return LSTMModel(input_size, units)
    elif model_type == "bilstm":
        return BiLSTMModel(input_size, units)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
