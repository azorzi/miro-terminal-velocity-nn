"""Toy spectrum generator, so the pipeline can be exercised without MIRO data.

These are *not* physical spectra: the real training set in the paper comes from
~2200 non-LTE radiative-transfer simulations. What this reproduces is the one
property that makes the retrieval problem hard -- a Doppler-shifted line whose
core saturates into a flat top, so the position of the intensity minimum stops
being a reliable estimator of the shift while the overall core shape still
constrains it. That is enough to demonstrate the method end to end.
"""

import numpy as np

# Velocity axis roughly matching the o-H2(16)O channel grid of MIRO nadir
# spectra: 171 channels spanning a few km/s around the rest frequency.
N_CHANNELS = 171
V_MIN, V_MAX = -3.0, 1.0

# Terminal velocities are negative (outflow toward the observer is blueshifted)
# and, per the paper, reach about -1.1 km/s near perihelion.
VELOCITY_RANGE = (-1.15, -0.10)


def velocity_axis(n_channels=N_CHANNELS):
    return np.linspace(V_MIN, V_MAX, n_channels)


def synthetic_spectrum(x, v0, rng, noise=1.0):
    """One saturated, Doppler-shifted emission line seen in absorption.

    Random nuisance parameters (depth, width, saturation level, continuum
    slope) stand in for the column density, temperature and beam-filling
    variations that the real training set spans.

    Returns
    -------
    clean, noisy : ndarray
        Baseline-subtracted profiles with and without noise [arbitrary K].
    """
    depth = rng.uniform(4.0, 15.0)
    width = rng.uniform(0.22, 0.45)
    # Saturation level as a fraction of the unsaturated depth. Below 1 the core
    # flattens, which is the regime the network has to cope with.
    sat = depth * rng.uniform(0.45, 1.0)
    slope = rng.uniform(-0.15, 0.15)
    # Mild asymmetry: opacity rises across the line, skewing the profile.
    skew = rng.uniform(-0.25, 0.25)

    u = (x - v0) / width
    profile = -depth * np.exp(-0.5 * u**2) * (1.0 + skew * np.tanh(u))
    profile = np.maximum(profile, -sat)  # flat-topped core
    profile = profile + slope * (x - x[0])

    clean = profile - profile[0]
    noisy = clean + rng.normal(0.0, noise, len(x))
    return clean, noisy


def make_dataset(n_samples, rng, noise=1.0, n_channels=N_CHANNELS):
    """Generate `n_samples` labelled spectra.

    Returns
    -------
    x : ndarray, shape (n_channels,)
        Shared velocity axis.
    clean, noisy : ndarray, shape (n_samples, n_channels)
    v_true : ndarray, shape (n_samples,)
        Terminal velocity of each spectrum [km/s].
    """
    x = velocity_axis(n_channels)
    v_true = rng.uniform(*VELOCITY_RANGE, size=n_samples)

    clean = np.empty((n_samples, n_channels))
    noisy = np.empty((n_samples, n_channels))
    for i, v0 in enumerate(v_true):
        clean[i], noisy[i] = synthetic_spectrum(x, v0, rng, noise=noise)
    return x, clean, noisy, v_true
