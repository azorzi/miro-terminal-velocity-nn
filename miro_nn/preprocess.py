"""Spectrum preparation shared by the training, prediction and demo scripts.

The representation fed to the networks is deliberately scale-free: each
spectrum is regridded onto a common velocity axis, baseline-subtracted,
restricted to its line core, and rescaled to [-1, 0]. What survives is the
*position* of the core within the window, which is what carries the Doppler
shift, and the core *shape*, which carries the opacity.
"""

import numpy as np
from scipy.interpolate import interp1d

from .utils import fwhm_window, normalize_core

# The synthetic forward-model files concatenate both transitions into one
# two-column file: the first CHANNEL_SPLIT rows are o-H2(16)O, the rest are
# o-H2(18)O.
CHANNEL_SPLIT = 320

# Boxcar width used when smoothing measured spectra, per transition. The 18
# line is narrower and noisier, so it takes a shorter window.
SMOOTH_WIDTH = {"16": 8, "18": 3}


def split_transition(x, y, isotope, split=CHANNEL_SPLIT):
    """Extract one transition from a concatenated two-line spectrum file."""
    isotope = str(isotope)
    if isotope == "16":
        return x[:split], y[:split]
    if isotope == "18":
        return x[split:], y[split:]
    raise ValueError(f"isotope must be '16' or '18', got {isotope!r}")


def reference_grid(path, isotope, n16=171):
    """Load the common velocity grid from a measured MIRO spectrum.

    The paper regrids every synthetic spectrum onto the channel grid of one
    reference observation so that synthetic and measured inputs share an axis.
    The reference file holds the 16 line in its first `n16` rows and the 18
    line in the remainder.
    """
    data = np.loadtxt(path, unpack=True)
    isotope = str(isotope)
    if isotope == "16":
        return data[0, :n16]
    if isotope == "18":
        return data[0, n16:]
    raise ValueError(f"isotope must be '16' or '18', got {isotope!r}")


def regrid(x, y, x_ref):
    """Interpolate (x, y) onto `x_ref`, clamping to the end values outside."""
    f = interp1d(x, y, kind="linear", bounds_error=False, fill_value=(y[0], y[-1]))
    return f(x_ref)


def prepare(y, fwhm_fraction=0.5, window=None):
    """Turn a baseline-subtracted spectrum into a network input vector.

    Parameters
    ----------
    y : ndarray
        Baseline-subtracted brightness temperature on the reference grid.
    fwhm_fraction : float
        Fraction of peak-to-peak depth defining the core window.
    window : (int, int), optional
        Precomputed channel bounds. Pass this to window a *noisy* spectrum
        using bounds measured on its noise-free counterpart, which is what the
        training scripts do -- otherwise noise moves the window around and the
        target becomes ill-defined.

    Returns
    -------
    vector : ndarray
        Values in [-1, 0] inside the window, exactly 0 outside.
    window : (int, int)
        The bounds used.
    """
    if window is None:
        window = fwhm_window(y, fwhm_fraction)
    lo, hi = window
    return normalize_core(y, lo, hi), window


def velocity_from_filename(path, field=2, scale=-0.001):
    """Parse the true expansion velocity out of a forward-model filename.

    The synthetic files encode the terminal velocity in m/s as an
    underscore-separated field of the basename; the pipeline converts it to
    km/s and flips the sign, since outflow toward the observer is blueshifted.
    """
    parts = str(path).replace("\\", "/").split("/")[-1].split("_")
    try:
        return float(parts[field]) * scale
    except (IndexError, ValueError) as exc:
        raise ValueError(
            f"cannot read velocity from field {field} of {path!r}: "
            f"got fields {parts}. Adjust `field` for your naming convention."
        ) from exc


def add_noise(y, sigma, rng=None):
    """Add Gaussian noise of width `sigma` [K] to a spectrum."""
    rng = np.random.default_rng() if rng is None else rng
    return y + rng.normal(0.0, sigma, len(y))
