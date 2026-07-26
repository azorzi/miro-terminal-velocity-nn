"""Network definitions and version-tolerant model persistence.

Everything here sticks to the API surface shared by Keras 2.11+ and Keras 3, so
the same code runs on the original TensorFlow-backed stack and on a current
multi-backend Keras install. Notably: `keras.Input` instead of the removed
``input_dim`` argument, and `keras.models.save_model` / `load_model` rather
than the backend-specific helpers that moved between versions.
"""

import os

import keras


def seed_everything(seed):
    """Seed Python, NumPy and the Keras backend together.

    Seeding NumPy alone is not enough for a reproducible run: the network's
    initial weights come from the backend's own generator, so two runs with the
    same data seed would still train different models. `None` leaves all
    generators untouched.
    """
    if seed is None:
        return
    keras.utils.set_random_seed(int(seed))


def build_inverse_mlp(n_input, hidden=(28, 28), learning_rate=1e-3):
    """Spectrum -> terminal velocity.

    Four layers (input, two hidden, output) as described in Sect. 3 of the
    paper. The output is a single unbounded velocity in km/s, so the last
    activation is linear and the loss is mean squared error.
    """
    model = keras.Sequential(name="inverse_mlp")
    model.add(keras.Input(shape=(n_input,)))
    model.add(keras.layers.Dense(hidden[0], kernel_initializer="random_normal", activation="relu"))
    for units in hidden[1:]:
        model.add(keras.layers.Dense(units, activation="relu"))
    model.add(keras.layers.Dense(1, activation="linear"))
    model.compile(
        loss="mse",
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=["mse", "mae"],
    )
    return model


def build_forward_mlp(n_input, n_output, hidden=(100, 100), learning_rate=1e-3):
    """Atmospheric profiles -> spectrum (or its PCA coefficients).

    Used by the forward-model experiments. `n_output` is the number of spectral
    channels for the direct variant, or the number of retained principal
    components for the PCA variant.
    """
    model = keras.Sequential(name="forward_mlp")
    model.add(keras.Input(shape=(n_input,)))
    model.add(keras.layers.Dense(hidden[0], kernel_initializer="random_normal", activation="relu"))
    for units in hidden[1:]:
        model.add(keras.layers.Dense(units, activation="relu"))
    model.add(keras.layers.Dense(n_output, activation="linear"))
    model.compile(
        loss="mse",
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate, beta_1=0.9, beta_2=0.999, amsgrad=False
        ),
        metrics=["mse", "mae"],
    )
    return model


def save_model(model, path, overwrite=False):
    """Save `model`, refusing to clobber an existing file unless asked.

    The original scripts guarded this with a hand-edited flag and a comment
    warning that the previous model would be overwritten; this makes the guard
    explicit instead.
    """
    path = str(path)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(
            f"{path} already exists. Pass overwrite=True (or --overwrite on the "
            "command line) to replace a trained model."
        )
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    keras.models.save_model(model, path)
    return path


def load_model(path, compile_model=False):
    """Load a model saved as ``.keras`` or legacy ``.h5``.

    `compile_model` defaults to False: for pure inference the optimizer state is
    irrelevant, and skipping it avoids failures on models whose loss or metric
    names were serialized by an older Keras.
    """
    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Train a model first (--mode train) -- no "
            "pre-trained weights are distributed with this repository."
        )
    return keras.models.load_model(path, compile=compile_model)
