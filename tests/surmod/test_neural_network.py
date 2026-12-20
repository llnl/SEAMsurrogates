import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
import torch
from torch import nn

from surmod.neural_network import (
    NeuralNet,
    TrainingRunHistory,
    plot_losses,
    plot_losses_multiplot,
    train,
)


def _layer_types(model: NeuralNet) -> list[type]:
    return [type(layer) for layer in model.layers]


@pytest.mark.parametrize(
    "hidden_sizes, expected_layers",
    [
        ([], [nn.Linear]),
        ([4], [nn.Linear, nn.ReLU, nn.Linear]),
        ([4, 3], [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]),
    ],
)
def test_neural_net_layer_structure(hidden_sizes, expected_layers):
    model = NeuralNet(3, hidden_sizes, 2, initialize_weights_normal=False)

    assert _layer_types(model) == expected_layers


@pytest.mark.parametrize("hidden_sizes", [[], [5], [5, 4], [8, 8, 8]])
def test_neural_net_output_shape(hidden_sizes):
    model = NeuralNet(3, hidden_sizes, 2, initialize_weights_normal=False)

    output = model(torch.zeros(7, 3))

    assert output.shape == (7, 2)


def test_neural_net_layer_widths_follow_hidden_sizes():
    model = NeuralNet(3, [6, 4], 2, initialize_weights_normal=False)

    linear_layers = [layer for layer in model.layers if isinstance(layer, nn.Linear)]

    assert [(layer.in_features, layer.out_features) for layer in linear_layers] == [
        (3, 6),
        (6, 4),
        (4, 2),
    ]


@pytest.mark.parametrize(
    "activation, expected",
    [("relu", nn.ReLU), ("sigmoid", nn.Sigmoid), ("tanh", nn.Tanh)],
)
def test_neural_net_uses_requested_activation(activation, expected):
    model = NeuralNet(3, [4], 1, False, activation=activation)

    assert expected in _layer_types(model)


def test_neural_net_rejects_unsupported_activation():
    with pytest.raises(ValueError, match="Unsupported activation"):
        NeuralNet(3, [4], 1, False, activation="swish")


def test_neural_net_normal_init_zeroes_biases():
    model = NeuralNet(3, [5, 5], 1, initialize_weights_normal=True)

    for layer in model.layers:
        if isinstance(layer, nn.Linear):
            assert torch.all(layer.bias == 0)


def test_neural_net_without_hidden_layers_is_linear():
    # With no hidden layers the network is a linear model, so it must be able to
    # fit linear data exactly and cannot represent a nonlinear function.
    torch.manual_seed(0)
    x = torch.linspace(-1, 1, 40).reshape(-1, 1)
    y_linear = 2.0 * x + 0.5
    y_nonlinear = x**2

    def fit_error(y):
        model = NeuralNet(1, [], 1, initialize_weights_normal=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(500):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
        return loss.item()

    assert fit_error(y_linear) < 1e-4
    assert fit_error(y_nonlinear) > 1e-2


def test_train_leaves_the_global_random_state_alone():
    x = torch.linspace(-1, 1, 20).reshape(-1, 1)
    y = 2.0 * x.reshape(-1)
    torch.manual_seed(123)
    expected = torch.get_rng_state().clone()

    train(
        x_train=x,
        y_train=y,
        x_test=x,
        y_test=y,
        hidden_sizes=[4],
        n_epochs=2,
        learning_rate=0.01,
        batch_size=5,
        seed=7,
        initialize_weights_normal=False,
    )

    assert torch.equal(torch.get_rng_state(), expected)


def test_train_is_reproducible_for_a_given_seed():
    x = torch.linspace(-1, 1, 20).reshape(-1, 1)
    y = 2.0 * x.reshape(-1)
    kwargs = {
        "x_train": x,
        "y_train": y,
        "x_test": x,
        "y_test": y,
        "hidden_sizes": [4],
        "n_epochs": 3,
        "learning_rate": 0.01,
        "batch_size": 5,
        "seed": 7,
        "initialize_weights_normal": True,
    }

    torch.manual_seed(1)
    first = train(**kwargs)[1]
    torch.manual_seed(2)
    second = train(**kwargs)[1]

    assert first == second


@pytest.mark.parametrize(
    "hid_dims, learning_rates",
    [([8], [1e-3]), ([8], [1e-3, 1e-4]), ([8, 12], [1e-3]), ([8, 12], [1e-3, 1e-4])],
)
@pytest.mark.parametrize("squeeze", [True, False])
def test_plot_losses_multiplot_handles_any_grid_shape(
    hid_dims, learning_rates, squeeze, tmp_path
):
    history = TrainingRunHistory(train_losses=[1.0, 0.5], test_losses=[1.2, 0.7])
    results = {(h, lr): history for h in hid_dims for lr in learning_rates}
    fig, axs = plt.subplots(len(hid_dims), len(learning_rates), squeeze=squeeze)

    plot_losses_multiplot(results, learning_rates, hid_dims, fig, axs, "demo", tmp_path)

    assert len(list(tmp_path.glob("multi_loss_vs_epoch_demo_*.png"))) == 1


@pytest.mark.parametrize("n_epochs", [0, -1])
def test_train_rejects_fewer_than_one_epoch(n_epochs):
    x = torch.rand(6, 2)
    y = torch.rand(6)

    with pytest.raises(ValueError, match="n_epochs must be at least 1"):
        train(x, y, x, y, [4], n_epochs, 0.01, 3, initialize_weights_normal=False)


@pytest.mark.parametrize(
    "train_losses, test_losses, match",
    [
        ([], [], "empty"),
        ([1.0], [], "empty"),
        ([1.0, 0.5], [1.0], "same length"),
    ],
)
def test_plot_losses_rejects_unusable_histories(
    train_losses, test_losses, match, tmp_path
):
    with pytest.raises(ValueError, match=match):
        plot_losses(train_losses, test_losses, "demo", tmp_path)

    assert not list(tmp_path.glob("*.png"))


def test_plot_losses_multiplot_rejects_empty_histories(tmp_path):
    empty = TrainingRunHistory(train_losses=[], test_losses=[])
    fig, axs = plt.subplots(1, 1, squeeze=False)

    with pytest.raises(ValueError, match="empty"):
        plot_losses_multiplot(
            {(8, 1e-3): empty}, [1e-3], [8], fig, axs, "demo", tmp_path
        )
