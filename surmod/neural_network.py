"""
Functions for neural network surrogates.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from surmod.utils import save_figure, save_parity_plot

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingRunHistory:
    """
    Per-run loss history for a specific hyperparameter combination.
    """

    train_losses: list[float]
    test_losses: list[float]


LossSweepResult = dict[tuple[int, float], TrainingRunHistory]


class NeuralNet(nn.Module):
    """
    A customizable feedforward neural network for regression tasks.
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: list[int],
        output_size: int,
        initialize_weights_normal: bool,
        activation: str = "relu",
    ):
        """
        Initialize the NeuralNet.

        Args:
            input_size: Number of input features.
            hidden_sizes: Sizes of hidden layers. An empty list gives a linear
                model with no hidden layers.
            output_size: Number of output features.
            initialize_weights_normal: Whether to initialize weights with a
                normal distribution.
            activation: Activation function to use. Supported: 'relu', 'sigmoid', 'tanh'.
        """
        super().__init__()
        self.layers = nn.ModuleList()

        # Map activation string to PyTorch activation class
        activation_map = {
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
        }
        if activation not in activation_map:
            raise ValueError(
                f"Unsupported activation '{activation}'. "
                f"Supported: {list(activation_map.keys())}"
            )
        activation_fn = activation_map[activation]

        # One linear layer between each pair of widths, with an activation after
        # every layer except the last. An empty hidden_sizes gives a single
        # linear layer from input to output.
        widths = [input_size, *hidden_sizes, output_size]
        for i in range(len(widths) - 1):
            if i > 0:
                self.layers.append(activation_fn())
            self.layers.append(nn.Linear(widths[i], widths[i + 1]))

        # Initialize weights
        if initialize_weights_normal:
            self._normal_weight_init()

    def _normal_weight_init(self) -> None:
        """
        Initialize all weights of the neural network with normal distribution
        (mean=0.0, std=0.1) and biases to zero.
        """
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                # Initialize weights with normal distribution
                nn.init.normal_(layer.weight, mean=0.0, std=0.1)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)  # Initialize biases to zero

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the neural network.

        Args:
            x: Input tensor.

        Returns:
            Output tensor after passing through the network.
        """
        for layer in self.layers:
            x = layer(x)
        return x


def train(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    hidden_sizes: list[int],
    n_epochs: int,
    learning_rate: float,
    batch_size: int,
    *,
    initialize_weights_normal: bool,
    seed: int = 42,
    activation: str = "relu",
) -> tuple[nn.Module, list[float], list[float]]:
    """
    Train a feedforward neural network and evaluate its performance.

    Args:
        x_train: Training input features of shape ``(n_samples, n_features)``.
        y_train: Training target values of shape ``(n_samples,)`` or
            ``(n_samples, 1)``.
        x_test: Test input features of shape ``(n_test_samples, n_features)``.
        y_test: Test target values of shape ``(n_test_samples,)`` or
            ``(n_test_samples, 1)``.
        hidden_sizes: Number of units in each hidden layer.
        n_epochs: Number of epochs to train the network.
        learning_rate: Learning rate for the optimizer.
        batch_size: Number of samples per training batch.
        initialize_weights_normal: If ``True``, initialize weights with a
            normal distribution. Keyword-only.
        seed: Random seed for reproducibility. Keyword-only.
        activation: Activation function to use. Supported: 'relu', 'sigmoid',
            'tanh'. Keyword-only.

    Returns:
        A tuple containing the trained model, training losses per epoch, and
        test losses per epoch.

    Raises:
        ValueError: If ``n_epochs`` is less than 1, since there would be no
            training and no losses to report.
    """
    if n_epochs < 1:
        raise ValueError(f"n_epochs must be at least 1, got {n_epochs}.")

    # Create a seeded random number generator for reproducibility
    generator = torch.Generator().manual_seed(seed)

    # Specify fixed output and input sizes
    input_size = x_train.shape[1]
    output_size = 1

    # Create a TensorDataset and DataLoader
    dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator
    )

    # Initialize the neural network. Weights are drawn from the global generator, so
    # seed it only for this block and leave the caller's random state untouched.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = NeuralNet(
            input_size,
            hidden_sizes,
            output_size,
            initialize_weights_normal,
            activation,
        )

    # Define the loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Lists to store losses
    train_losses = []
    test_losses = []

    # Training loop
    for epoch in range(n_epochs):
        model.train()  # Set the model to training mode
        epoch_loss = 0.0

        for inputs, targets in train_loader:
            # Forward pass
            outputs = model(inputs)

            # Compute the loss
            loss = criterion(outputs, targets.view(-1, 1))

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        # Average loss for the epoch
        avg_train_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Evaluate on the test set
        model.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            test_outputs = model(x_test)
            test_loss = criterion(test_outputs, y_test.view(-1, 1))
            test_losses.append(test_loss.item())

        # Print the loss every 10 epochs
        if (epoch + 1) % 10 == 0:
            logger.info(
                "Epoch [%d/%d], Training Loss (MSE): %.5f, Testing Loss (MSE): %.5f",
                epoch + 1,
                n_epochs,
                avg_train_loss,
                test_loss.item(),
            )

    logger.info("Training finished!\n")

    return model, train_losses, test_losses


def to_original_units(
    values: torch.Tensor | np.ndarray,
    y_scaler: Any = None,
    exp: bool = False,
) -> np.ndarray:
    """
    Convert outputs from the units the network trained in back to original units.

    The inverse scaling is applied first, then the exponential, which undoes a
    scaling applied after a log transform.

    Args:
        values: Targets or predictions in training units.
        y_scaler: Optional fitted scaler with an ``inverse_transform`` method.
        exp: Whether to exponentiate, to undo a log transform of the outputs.

    Returns:
        A flat array of values in original units.
    """
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    original = np.asarray(values, dtype=float).reshape(-1, 1)
    if y_scaler is not None:
        original = y_scaler.inverse_transform(original)
    original = original.reshape(-1)
    return np.exp(original) if exp else original


def rmse(observed: np.ndarray, predicted: np.ndarray) -> float:
    """
    Compute the root mean squared error between two arrays of equal size.

    Args:
        observed: Observed values.
        predicted: Predicted values.

    Returns:
        The RMSE, in the units of the inputs.
    """
    diff = np.asarray(observed, dtype=float) - np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean(np.square(diff))))


def _check_loss_histories(train_losses: list[float], test_losses: list[float]) -> None:
    """
    Check that loss histories can be plotted.

    Args:
        train_losses: Training loss values for each epoch.
        test_losses: Testing loss values for each epoch.

    Raises:
        ValueError: If either list is empty or the lists differ in length.
    """
    if len(train_losses) == 0 or len(test_losses) == 0:
        raise ValueError("Loss histories are empty, so there is nothing to plot.")
    if len(train_losses) != len(test_losses):
        raise ValueError(
            "train_losses and test_losses must have the same length, got "
            f"{len(train_losses)} and {len(test_losses)}."
        )


def plot_losses(
    train_losses: list[float],
    test_losses: list[float],
    dataset: str,
    plots_dir: Path = Path("plots"),
    final_test_rmse: float | None = None,
) -> None:
    """
    Plot and save the training and testing loss curves across epochs.

    Args:
        train_losses: Training loss values for each epoch.
        test_losses: Testing loss values for each epoch.
        dataset: Dataset name used in the plot title and filename.
        plots_dir: Directory where plots are saved. Defaults to "plots".
        final_test_rmse: Final test RMSE in original output units, shown in the
            title. If omitted, the title shows the RMSE of the final test loss,
            which is in the units the network trained in.

    Raises:
        ValueError: If the loss lists are empty or differ in length.
    """
    _check_loss_histories(train_losses, test_losses)
    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    filepath = plots_dir / f"loss_vs_epoch_{dataset}_{timestamp}.png"

    if final_test_rmse is None:
        rmse_label = "Final Test Loss (RMSE, training units)"
        final_test_rmse = float(np.sqrt(test_losses[-1]))
    else:
        rmse_label = "Final Test RMSE (original units)"

    n_epochs = len(train_losses)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(range(1, n_epochs + 1), train_losses, label="Training Loss (MSE)")
    ax.plot(range(1, n_epochs + 1), test_losses, label="Testing Loss (MSE)")
    ax.set_yscale("log")
    ax.set_title(
        f"Training and Testing Losses - {dataset}\n{rmse_label}: {final_test_rmse:.5f}"
    )
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Loss (log scale)")
    ax.legend()
    ax.grid()
    save_figure(fig, filepath)


def plot_losses_multiplot(
    results: LossSweepResult,
    learning_rates: list[float],
    hid_dims: list[int],
    fig: Figure,
    axs: Sequence[Sequence[matplotlib.axes.Axes]],
    dataset: str,
    plots_dir: Path = Path("plots"),
) -> None:
    """
    Plots training and test losses for multiple runs on a grid of subplots.

    Each subplot corresponds to a specific combination of hidden dimension and
    learning rate, displaying the training and test loss curves over epochs.
    The final test loss (RMSE) is shown in each subplot title. The resulting
    multiplot figure is saved to the specified plots directory with a filename
    that includes the dataset name and a timestamp.

    Args:
        results: Mapping from ``(hidden_dim, learning_rate)`` to per-epoch
            training and test losses for that run.
        learning_rates: Learning rates corresponding to the subplot columns.
        hid_dims: Hidden dimensions corresponding to the subplot rows.
        fig: Figure containing the axes.
        axs: Grid of Matplotlib axes with one row per hidden dimension and one
            column per learning rate. Create it with ``squeeze=False`` so a sweep
            with a single row or column is still a 2D grid.
        dataset: Dataset name used in the saved filename.
        plots_dir: Directory where plots are saved. Defaults to "plots".

    Raises:
        ValueError: If any run's loss lists are empty or differ in length.
    """
    for history in results.values():
        _check_loss_histories(history.train_losses, history.test_losses)

    axs = np.asarray(axs, dtype=object).reshape(len(hid_dims), len(learning_rates))

    for i, hid_sz in enumerate(hid_dims):
        for j, lr in enumerate(learning_rates):
            ax = axs[i, j]
            history = results[(hid_sz, lr)]
            train_losses = history.train_losses
            test_losses = history.test_losses
            n_epochs = len(train_losses)

            # Calculate final test RMSE
            final_test_rmse = np.sqrt(test_losses[-1])

            ax.plot(range(1, n_epochs + 1), train_losses, label="Train Loss")
            ax.plot(range(1, n_epochs + 1), test_losses, label="Test Loss")
            ax.set_yscale("log")
            ax.set_title(
                f"hid_dim={hid_sz}, lr={lr}\nFinal Test Loss (RMSE, training units): "
                f"{final_test_rmse:.5f}"
            )
            ax.set_xlabel("Epochs")
            ax.set_ylabel("Loss (log scale)")
            ax.legend()
            ax.grid()

    # Save the multiplot figure
    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    filepath = plots_dir / f"multi_loss_vs_epoch_{dataset}_{timestamp}.png"
    fig.tight_layout()
    save_figure(fig, filepath)


def plot_test_predictions(
    y_test: torch.Tensor,
    predictions: torch.Tensor,
    dataset: str,
    plots_dir: Path = Path("plots"),
) -> None:
    """
    Plots the actual test values against the predicted values.

    This function creates a parity plot comparing the true test values to the
    model's predictions. A reference line for perfect prediction is included,
    and the RMSE of the plotted values is shown in the plot. Pass values in the
    original output units, so the RMSE matches them and not the (possibly
    scaled) units the network trained in. The plot is saved in the specified
    plots directory, with a filename that includes the dataset name and a
    timestamp.

    Args:
        y_test: True target values for the test set.
        predictions: Predicted values for the test set.
        dataset: Dataset name used in the filename.
        plots_dir: Directory where plots are saved. Defaults to "plots".
    """
    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    filepath = plots_dir / f"prediction_vs_test_{dataset}_{timestamp}.png"

    save_parity_plot(
        observed_values=y_test.cpu().numpy(),
        predicted_values=predictions.cpu().numpy(),
        output_path=filepath,
        title="Test Output vs Predicted Output",
    )
