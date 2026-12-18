"""PyTorch model definitions (no training code here)."""
import torch
from torch import nn


class RiskClassifier(nn.Module):
    """Feed-forward network: structured engagement features -> dropout logit."""

    def __init__(self, input_size, first_hidden=64, second_hidden=32, dropout_rate=0.2):
        super().__init__()
        self.first_layer = nn.Linear(input_size, first_hidden)
        self.second_layer = nn.Linear(first_hidden, second_hidden)
        self.output_layer = nn.Linear(second_hidden, 1)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

    def embed(self, feature_batch):
        """32-d latent representation (the layer just before the output)."""
        hidden = self.activation(self.first_layer(feature_batch))
        hidden = self.dropout(hidden)
        hidden = self.activation(self.second_layer(hidden))
        return hidden

    def forward(self, feature_batch):
        latent = self.embed(feature_batch)
        logit = self.output_layer(latent)
        return logit.squeeze(1)


class SequencePredictor(nn.Module):
    """LSTM over the 5 weekly quiz steps -> predicted project score (0-1)."""

    def __init__(self, input_size=2, hidden_size=32):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, 1)
        self._start_with_open_forget_gate()

    def _start_with_open_forget_gate(self):
        """Forget-gate bias = 1 so the cell remembers by default (standard LSTM practice)."""
        with torch.no_grad():
            hidden = self.hidden_size
            # PyTorch gate order inside the bias vector: input, forget, cell, output.
            self.lstm.bias_ih_l0[hidden:2 * hidden].fill_(1.0)

    def forward(self, sequence_batch):
        all_hidden_states, (last_hidden, last_cell) = self.lstm(sequence_batch)
        final_hidden = last_hidden[-1]
        prediction = self.output_layer(final_hidden)
        return prediction.squeeze(1)


def compute_forget_gate_activations(model, sequence_batch):
    """Recompute the forget gate f_t at every week so we can inspect it.

    f_t = sigmoid(W_f x_t + U_f h_(t-1) + b_f). Values near 0 mean the cell
    state is erased at that week; values near 1 mean it is kept.
    Returns array shape (batch, weeks, hidden).
    """
    hidden = model.hidden_size
    weight_input = model.lstm.weight_ih_l0.detach()
    weight_hidden = model.lstm.weight_hh_l0.detach()
    bias_total = (model.lstm.bias_ih_l0 + model.lstm.bias_hh_l0).detach()

    batch_size, number_of_weeks, _ = sequence_batch.shape
    hidden_state = torch.zeros(batch_size, hidden)
    cell_state = torch.zeros(batch_size, hidden)
    forget_values = []
    for week_index in range(number_of_weeks):
        week_input = sequence_batch[:, week_index, :]
        gate_inputs = week_input @ weight_input.T + hidden_state @ weight_hidden.T + bias_total
        input_gate = torch.sigmoid(gate_inputs[:, 0:hidden])
        forget_gate = torch.sigmoid(gate_inputs[:, hidden:2 * hidden])
        candidate = torch.tanh(gate_inputs[:, 2 * hidden:3 * hidden])
        output_gate = torch.sigmoid(gate_inputs[:, 3 * hidden:4 * hidden])
        cell_state = forget_gate * cell_state + input_gate * candidate
        hidden_state = output_gate * torch.tanh(cell_state)
        forget_values.append(forget_gate.unsqueeze(1))
    return torch.cat(forget_values, dim=1).numpy()
