"""PyTorch backend.

Presents a small Keras-shaped facade (`fit` / `predict` / `summary` / `save`)
over an ``nn.Module``, so the pipeline scripts are backend-agnostic.

Initialization and optimizer defaults are matched to Keras deliberately rather
than left at PyTorch's own defaults, so that switching backends does not quietly
change the model:

* first hidden layer weights ~ N(0, 0.05), i.e. Keras ``"random_normal"``;
  remaining layers Glorot uniform, which is the Keras ``Dense`` default
* all biases zero, as in Keras
* Adam with ``eps=1e-7`` (Keras' default) rather than PyTorch's ``1e-8``
* mean-reduction MSE

See tests/test_backends.py, which asserts the two backends agree.
"""

import os

import numpy as np
import torch
from torch import nn

NAME = "torch"
EXTENSION = ".pt"


def resolve_device(device="auto"):
    """Pick a compute device.

    ``auto`` deliberately resolves to CPU unless a CUDA device is present. These
    networks have a few thousand parameters, so on Apple's MPS backend the
    per-kernel dispatch overhead outweighs any parallelism -- CPU is measurably
    faster. Pass ``--device mps`` explicitly to override.
    """
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class History:
    """Minimal stand-in for the object Keras' ``fit`` returns."""

    def __init__(self, history):
        self.history = history


class MLP(nn.Module):
    """Dense ReLU stack with a linear output layer."""

    def __init__(self, n_input, n_output, hidden):
        super().__init__()
        layers = []
        previous = n_input
        for units in hidden:
            layers.append(nn.Linear(previous, units))
            layers.append(nn.ReLU())
            previous = units
        layers.append(nn.Linear(previous, n_output))
        self.net = nn.Sequential(*layers)
        self._initialize()

    def _initialize(self):
        linears = [m for m in self.net if isinstance(m, nn.Linear)]
        for i, layer in enumerate(linears):
            if i == 0:
                # Keras kernel_initializer="random_normal": stddev 0.05.
                nn.init.normal_(layer.weight, mean=0.0, std=0.05)
            else:
                nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)


class TorchModel:
    """Keras-shaped facade over `MLP`."""

    def __init__(self, n_input, n_output, hidden, learning_rate=1e-3,
                 device="auto", name="mlp"):
        self.config = {
            "n_input": int(n_input),
            "n_output": int(n_output),
            "hidden": [int(h) for h in hidden],
            "learning_rate": float(learning_rate),
            "name": name,
        }
        self.name = name
        self.device = resolve_device(device)
        self.module = MLP(n_input, n_output, self.config["hidden"]).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.module.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-7,  # Keras' default; PyTorch's is 1e-8
        )
        self.loss_fn = nn.MSELoss()

    # -- training -----------------------------------------------------------

    def fit(self, x, y, epochs=1, batch_size=32, verbose=0, shuffle=True):
        """Train on ``(x, y)``, mirroring the semantics of Keras' ``fit``."""
        inputs = self._to_tensor(x)
        targets = self._to_tensor(y)
        if targets.ndim == 1:
            targets = targets.unsqueeze(1)
        if targets.shape[0] != inputs.shape[0]:
            raise ValueError(
                f"x has {inputs.shape[0]} rows but y has {targets.shape[0]}"
            )

        n_samples = inputs.shape[0]
        batch_size = min(int(batch_size), n_samples)
        losses, maes = [], []

        self.module.train()
        for epoch in range(int(epochs)):
            order = (torch.randperm(n_samples, device=self.device)
                     if shuffle else torch.arange(n_samples, device=self.device))
            running_loss = 0.0
            running_mae = 0.0

            for start in range(0, n_samples, batch_size):
                index = order[start:start + batch_size]
                predicted = self.module(inputs[index])
                loss = self.loss_fn(predicted, targets[index])

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()

                # Weight by batch size so the epoch mean is exact for a final
                # short batch.
                running_loss += loss.item() * len(index)
                with torch.no_grad():
                    running_mae += (predicted - targets[index]).abs().sum().item()

            losses.append(running_loss / n_samples)
            maes.append(running_mae / (n_samples * targets.shape[1]))

            if verbose and (epoch + 1) % max(1, int(epochs) // 10) == 0:
                print(f"    epoch {epoch + 1}/{epochs} - loss {losses[-1]:.5f}")

        return History({"loss": losses, "mse": list(losses), "mae": maes})

    # -- inference ----------------------------------------------------------

    def predict(self, x, verbose=0, batch_size=4096):
        """Predict in batches; returns an ``(n_samples, n_outputs)`` ndarray."""
        inputs = self._to_tensor(x)
        self.module.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, inputs.shape[0], int(batch_size)):
                chunk = self.module(inputs[start:start + int(batch_size)])
                chunks.append(chunk.cpu().numpy())
        if not chunks:
            return np.empty((0, self.config["n_output"]), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def evaluate(self, x, y, verbose=0):
        """Return ``(loss, mse, mae)``, matching the Keras compile metrics."""
        predicted = self.predict(x)
        targets = np.asarray(y, dtype=np.float32)
        if targets.ndim == 1:
            targets = targets[:, None]
        mse = float(np.mean((predicted - targets) ** 2))
        mae = float(np.mean(np.abs(predicted - targets)))
        return mse, mse, mae

    # -- persistence and reporting -----------------------------------------

    def save(self, path):
        parent = os.path.dirname(str(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(
            {"config": self.config, "state_dict": self.module.state_dict()}, path
        )
        return str(path)

    def summary(self, print_fn=print):
        rows = []
        total = 0
        linears = [m for m in self.module.net if isinstance(m, nn.Linear)]
        for i, layer in enumerate(linears):
            count = layer.weight.numel() + layer.bias.numel()
            total += count
            activation = "relu" if i < len(linears) - 1 else "linear"
            rows.append((f"dense_{i} ({activation})", layer.out_features, count))

        width = 62
        print_fn(f'Model: "{self.name}" [torch, device={self.device}]')
        print_fn("_" * width)
        print_fn(f"{'Layer (type)':<34}{'Output Shape':<18}{'Param #':>10}")
        print_fn("=" * width)
        for label, units, count in rows:
            print_fn(f"{label:<34}{f'(None, {units})':<18}{count:>10,}")
        print_fn("=" * width)
        print_fn(f"Total params: {total:,}")
        print_fn("_" * width)

    def count_params(self):
        return sum(p.numel() for p in self.module.parameters())

    def _to_tensor(self, array):
        if isinstance(array, torch.Tensor):
            return array.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(
            np.ascontiguousarray(np.asarray(array, dtype=np.float32)),
            device=self.device,
        )


# -- module-level API expected by miro_nn.models ---------------------------


def build_mlp(n_input, n_output, hidden, learning_rate=1e-3, device="auto",
              name="mlp"):
    return TorchModel(n_input, n_output, hidden, learning_rate=learning_rate,
                      device=device, name=name)


def save(model, path):
    if not isinstance(model, TorchModel):
        raise TypeError(
            f"the torch backend cannot save a {type(model).__name__}. A "
            f"'{EXTENSION}' filename selects the torch backend -- use a "
            "'.keras' filename for a Keras model."
        )
    return model.save(path)


def load(path, device="auto", **_):
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # weights_only predates torch 1.13.
        blob = torch.load(path, map_location="cpu")

    config = blob["config"]
    model = TorchModel(
        config["n_input"], config["n_output"], config["hidden"],
        learning_rate=config.get("learning_rate", 1e-3),
        device=device, name=config.get("name", "mlp"),
    )
    model.module.load_state_dict(blob["state_dict"])
    model.module.to(model.device)
    return model


def seed(value):
    import random

    random.seed(value)
    np.random.seed(value % (2**32))
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
