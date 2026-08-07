"""Keras backend.

This is the framework the original 2020 scripts were written against, retained
so results can be cross-checked against the PyTorch path. A Keras model already
satisfies the backend interface (`fit`, `predict`, `summary`, `save`), so this
module is only a thin construction and persistence wrapper.

Uses only API common to Keras 2.11+ and Keras 3, so it works on the original
TensorFlow-backed stack and on a current multi-backend install.
"""

import os

import keras

NAME = "keras"
EXTENSION = ".keras"


def build_mlp(n_input, n_output, hidden, learning_rate=1e-3, device="auto",
              name="mlp"):
    """Dense ReLU stack with a linear output layer.

    `device` is accepted for interface parity and ignored: Keras places
    operations itself via its backend, with no per-model device argument.
    """
    del device

    model = keras.Sequential(name=name)
    model.add(keras.Input(shape=(int(n_input),)))
    for i, units in enumerate(hidden):
        # Match the PyTorch backend: N(0, 0.05) on the first layer, the Dense
        # default (Glorot uniform) afterwards.
        if i == 0:
            model.add(keras.layers.Dense(
                int(units), kernel_initializer="random_normal", activation="relu"
            ))
        else:
            model.add(keras.layers.Dense(int(units), activation="relu"))
    model.add(keras.layers.Dense(int(n_output), activation="linear"))

    model.compile(
        loss="mse",
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate, beta_1=0.9, beta_2=0.999, amsgrad=False
        ),
        metrics=["mse", "mae"],
    )
    return model


def load(path, compile_model=False, **_):
    """Load a ``.keras`` or legacy ``.h5`` model.

    `compile_model` defaults to False: for inference the optimizer state is
    irrelevant, and skipping it avoids failures on models whose loss or metric
    names were serialized by an older Keras.
    """
    return keras.models.load_model(path, compile=compile_model)


def save(model, path):
    if not isinstance(model, keras.Model):
        raise TypeError(
            f"the Keras backend cannot save a {type(model).__name__}. A "
            f"'{EXTENSION}' filename selects the Keras backend -- use a '.pt' "
            "filename for a PyTorch model."
        )
    parent = os.path.dirname(str(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    keras.models.save_model(model, path)
    return str(path)


def seed(value):
    keras.utils.set_random_seed(int(value))
