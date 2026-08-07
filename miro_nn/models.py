"""Network definitions, independent of the framework underneath.

Both networks in this project are small dense regressors, so nothing about the
science depends on the framework. This module builds them through a backend
(PyTorch by default, Keras optionally) and returns an object with a Keras-shaped
interface either way: ``fit``, ``predict``, ``summary``, ``save``.

    from miro_nn.models import build_inverse_mlp
    model = build_inverse_mlp(n_input=171)                    # torch
    model = build_inverse_mlp(n_input=171, backend="keras")    # keras

See miro_nn/backends/ for the interface contract.
"""

import os

from .backends import DEFAULT_BACKEND, backend_for_path, get_backend

# Architecture of the retrieval network: four layers (input, two hidden, output)
# as described in Sect. 3 of the paper.
INVERSE_HIDDEN = (28, 28)
# Architecture of the forward (surrogate) network.
FORWARD_HIDDEN = (100, 100)


def seed_everything(seed, backend=None):
    """Seed Python, NumPy and the active framework together.

    Seeding NumPy alone is not enough for a reproducible run: the initial
    weights come from the framework's own generator, so two runs with the same
    data seed would still train different models. `None` leaves all generators
    untouched.
    """
    if seed is None:
        return
    get_backend(backend).seed(int(seed))


def build_inverse_mlp(n_input, hidden=INVERSE_HIDDEN, learning_rate=1e-3,
                      backend=None, device="auto"):
    """Spectrum -> terminal velocity.

    Small on purpose: the input is ~171 channels of a smooth profile with one
    degree of freedom that matters, and a larger network mostly memorizes noise.
    The output is a single unbounded velocity in km/s, so the last activation is
    linear and the loss is mean squared error.
    """
    return get_backend(backend).build_mlp(
        n_input=n_input, n_output=1, hidden=tuple(hidden),
        learning_rate=learning_rate, device=device, name="inverse_mlp",
    )


def build_forward_mlp(n_input, n_output, hidden=FORWARD_HIDDEN,
                      learning_rate=1e-3, backend=None, device="auto"):
    """Atmospheric profiles -> spectrum (or its PCA coefficients).

    `n_output` is the number of spectral channels for the direct variant, or the
    number of retained principal components for the PCA variant.
    """
    return get_backend(backend).build_mlp(
        n_input=n_input, n_output=n_output, hidden=tuple(hidden),
        learning_rate=learning_rate, device=device, name="forward_mlp",
    )


def save_model(model, path, overwrite=False):
    """Save `model`, refusing to clobber an existing file unless asked.

    The original scripts guarded this with a hand-edited flag and a comment
    warning that the previous model would be overwritten; this makes the guard
    explicit instead. The extension determines the format: ``.pt`` for PyTorch,
    ``.keras`` or ``.h5`` for Keras. It must match the backend that built the
    model.
    """
    path = str(path)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(
            f"{path} already exists. Pass overwrite=True (or --overwrite on the "
            "command line) to replace a trained model."
        )

    return get_backend(backend_for_path(path)).save(model, path)


def load_model(path, backend=None, compile_model=False, device="auto"):
    """Load a model, inferring the backend from the file extension.

    ``.pt`` is read by PyTorch, ``.keras`` and ``.h5`` by Keras.
    """
    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Train a model first -- no pre-trained weights "
            "are distributed with this repository."
        )
    name = backend or backend_for_path(path)
    return get_backend(name).load(path, compile_model=compile_model, device=device)


def model_extension(backend=None):
    """Canonical model-file extension for a backend."""
    from .backends import EXTENSIONS

    return EXTENSIONS[(backend or DEFAULT_BACKEND).lower()]
