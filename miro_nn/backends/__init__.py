"""Interchangeable neural-network backends.

The networks in this project are small dense regressors, so nothing about the
science depends on the framework. Both backends therefore implement the same
narrow interface and are expected to give statistically equivalent results
(`tests/test_backends.py` checks that they do).

The interface a backend model must provide -- deliberately Keras-shaped, since
that is what the original code was written against:

* ``fit(x, y, epochs=..., batch_size=..., verbose=...)`` returning an object with
  a ``.history`` dict containing ``"loss"``
* ``predict(x, verbose=...)`` returning an ``(n_samples, n_outputs)`` ndarray
* ``summary()``
* ``save(path)``

Select a backend with ``--backend`` on any script, or by setting
``MIRO_NN_BACKEND``. PyTorch is the default.
"""

import os

#: Backend used when none is given explicitly.
DEFAULT_BACKEND = os.environ.get("MIRO_NN_BACKEND", "torch")

BACKEND_NAMES = ("torch", "keras")

# File extension written by each backend, and the reverse mapping used to infer
# the backend when loading a model.
EXTENSIONS = {"torch": ".pt", "keras": ".keras"}
_BY_EXTENSION = {".pt": "torch", ".pth": "torch", ".keras": "keras", ".h5": "keras"}

_INSTALL_HINT = {
    "torch": "pip install torch",
    "keras": "pip install keras tensorflow",
}


def get_backend(name=None):
    """Import and return a backend module.

    Imports are deferred so that having only one framework installed is enough
    to use it -- nothing imports torch and keras at the same time unless you ask
    for both.
    """
    name = (name or DEFAULT_BACKEND).lower()
    if name not in BACKEND_NAMES:
        raise ValueError(
            f"unknown backend {name!r}; choose from {list(BACKEND_NAMES)}"
        )

    try:
        if name == "torch":
            from . import torch_backend as module
        else:
            from . import keras_backend as module
    except ImportError as exc:
        raise ImportError(
            f"the {name!r} backend requires a package that is not installed "
            f"({exc}). Install it with: {_INSTALL_HINT[name]}"
        ) from exc
    return module


def available_backends():
    """Names of the backends whose framework is actually importable."""
    found = []
    for name in BACKEND_NAMES:
        try:
            get_backend(name)
        except ImportError:
            continue
        found.append(name)
    return tuple(found)


def backend_for_path(path):
    """Infer the backend from a model filename extension."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in _BY_EXTENSION:
        raise ValueError(
            f"cannot tell which backend saved {path!r}: unrecognised extension "
            f"{ext!r}. Expected one of {sorted(_BY_EXTENSION)}."
        )
    return _BY_EXTENSION[ext]


def default_extension(name=None):
    return EXTENSIONS[(name or DEFAULT_BACKEND).lower()]
