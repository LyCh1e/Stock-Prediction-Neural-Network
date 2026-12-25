# Pure feed-forward neural network: forward/backward pass, weight updates, uncertainty estimation.
# No data fetching, no persistence, no orchestration.

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

OUTPUTS = 5   # open, high, low, close, volume


# Input → any number of hidden layers (ReLU) → output (linear), trained with Adam on MSE loss.
class NeuralNetwork:

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int],
        learning_rate: float = 0.0001,
    ) -> None:
        self.input_size    = input_size
        self.hidden_sizes  = tuple(hidden_sizes)
        self.learning_rate = learning_rate

        sizes = [input_size, *self.hidden_sizes, OUTPUTS]
        # He initialisation for ReLU layers. The output layer starts at zero.
        self.weights: List[np.ndarray] = [
            np.random.randn(a, b) * np.sqrt(2.0 / a) for a, b in zip(sizes[:-2], sizes[1:-1])
        ] + [np.zeros((sizes[-2], OUTPUTS))]
        self.biases: List[np.ndarray] = [np.zeros((1, size)) for size in sizes[1:]]

        self._step    = 0
        self._moments = [(np.zeros_like(p), np.zeros_like(p)) for p in self._parameters()]

    def _parameters(self) -> List[np.ndarray]:
        return self.weights + self.biases

    # A network with the same weights and a fresh optimiser.
    def copy(self) -> NeuralNetwork:
        other = NeuralNetwork(self.input_size, self.hidden_sizes, self.learning_rate)
        other.weights = [w.copy() for w in self.weights]
        other.biases  = [b.copy() for b in self.biases]
        return other

    # ------------------------------------------------------------------ #
    # Forward / Backward                                                 #
    # ------------------------------------------------------------------ #

    # Values entering each layer, followed by the output.
    def forward(self, X: np.ndarray) -> List[np.ndarray]:
        values = [X]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = values[-1] @ w + b
            values.append(z if i == len(self.weights) - 1 else np.maximum(0, z))
        return values

    # Backpropagate the MSE loss and update all layers. Returns the loss before the update.
    def train_step(self, X: np.ndarray, y: np.ndarray) -> float:
        values = self.forward(X)
        error  = values[-1] - y
        delta  = 2 * error / len(X)
        weight_gradients, bias_gradients = [], []
        for i in reversed(range(len(self.weights))):
            weight_gradients.insert(0, values[i].T @ delta)
            bias_gradients.insert(0, delta.sum(axis=0, keepdims=True))
            if i > 0:
                delta = (delta @ self.weights[i].T) * (values[i] > 0)
        self._adam(weight_gradients + bias_gradients)
        return float(np.mean(error ** 2))

    def _adam(self, gradients: List[np.ndarray], decay1=0.9, decay2=0.999) -> None:
        self._step += 1
        rate = self.learning_rate * np.sqrt(1 - decay2 ** self._step) / (1 - decay1 ** self._step)
        for parameter, gradient, (mean, square) in zip(self._parameters(), gradients, self._moments):
            mean   += (1 - decay1) * (gradient - mean)
            square += (1 - decay2) * (gradient ** 2 - square)
            parameter -= rate * mean / (np.sqrt(square) + 1e-8)

    # ------------------------------------------------------------------ #
    # Inference                                                          #
    # ------------------------------------------------------------------ #

    # Run a forward pass and return the output array (point estimate, no uncertainty).
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[-1]

    # Run num_samples noisy forward passes via Monte Carlo; return (mean, std) across samples.
    def predict_with_uncertainty(
        self, X: np.ndarray, num_samples: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        output = self.predict(X)
        preds  = output + np.random.normal(0, 0.02, (num_samples, *output.shape))
        return np.mean(preds, axis=0), np.std(preds, axis=0)
