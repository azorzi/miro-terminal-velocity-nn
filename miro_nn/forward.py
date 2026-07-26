"""Shared pieces of the forward-model (surrogate) experiments.

Used by ``scripts/forward_nn.py`` and ``scripts/forward_nn_pca.py``: loading the
paired atmosphere/spectrum files produced by the non-LTE code, assembling the
network inputs, scoring reconstructions, and the diagnostic panel grid.
"""

import numpy as np
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

from . import preprocess


# A reconstructed spectrum counts as correct below this RMS residual, in the
# normalized [-1, 0] units the networks work in.
RMS_TOLERANCE = 0.05

# Number of trailing characters of an atmosphere filename to replace in order to
# get its spectrum counterpart ("atmosphere.data" -> "150_.data").
_STEM_TRIM = len("atmosphere.data")


def spectrum_path(atmosphere_path):
    return str(atmosphere_path)[:-_STEM_TRIM] + "150_.data"


def load_spectra(files, isotope, noise, rng):
    """Network targets: normalized spectra, plus their true velocities."""
    spectra, velocities = [], []
    for path in files:
        x, y = np.loadtxt(spectrum_path(path), unpack=True, skiprows=1)
        x, y = preprocess.split_transition(x, y, isotope)
        y = preprocess.add_noise(y, noise, rng)
        # Scale to [-1, 0]; the absolute intensity is not what we emulate.
        y = (y - np.min(y)) / (np.max(y) - np.min(y)) - 1.0

        spectra.append(y)
        velocities.append(preprocess.velocity_from_filename(path, field=3))
    return x, np.asarray(spectra), np.asarray(velocities)


def load_atmospheres(files, v_lo, v_hi):
    """Network inputs: concatenated T, log10(n_H2O) and v_r profiles.

    The three profiles are jointly min-max scaled so their relative dynamic
    ranges survive, then the terminal velocity is appended as a final input,
    scaled against ``[v_lo, v_hi]``.

    Those bounds must come from the training set for both splits. The original
    script rescaled the test inputs against the test set's own velocity range,
    which silently fed the model a differently-scaled feature at prediction
    time; see docs/CHANGES.md.
    """
    inputs = []
    for path in files:
        _, _, _, _, vr, tk, _, h2o = np.loadtxt(path, unpack=True, skiprows=1)
        terminal = (vr[-1] - v_lo) / (v_hi - v_lo)

        profile = np.hstack((tk, np.log10(h2o), vr))
        profile = (profile - np.min(profile)) / (np.max(profile) - np.min(profile))
        inputs.append(np.hstack((profile, terminal)))
    return np.asarray(inputs)


def score(truth, prediction, label):
    rms = np.sqrt(np.nanmean((truth - prediction) ** 2, axis=1))
    correct = np.mean(rms < RMS_TOLERANCE) * 100.0
    print(f"  {label:<12} median RMS {np.median(rms):.4f}, "
          f"{correct:.1f}% below {RMS_TOLERANCE}")
    return rms


def panel_figure(x, truth, prediction, velocities, title, path, n_panels=20):
    """First `n_panels` spectra: target, prediction, and residual underneath."""
    fig = plt.figure(figsize=(15, 9))
    gs = gridspec.GridSpec(4, 5, figure=fig)
    for i in range(min(n_panels, len(truth))):
        outer = plt.subplot(gs[i // 5, i % 5])
        outer.axis("off")
        inner = gridspec.GridSpecFromSubplotSpec(5, 1, outer, hspace=0.03)
        ax0 = plt.subplot(inner[0:4, :])
        ax1 = plt.subplot(inner[4, :])

        ax0.plot(x, truth[i], c="b", lw=0.8)
        ax0.plot(x, prediction[i], c="r", lw=0.8)
        if velocities is not None:
            ax0.axvline(x=velocities[i], c="b", ls=":", lw=0.8)
        ax1.plot(x, truth[i] - prediction[i], c="k", lw=0.6)

        rms = np.sqrt(np.nanmean((truth[i] - prediction[i]) ** 2))
        ax0.text(0.03, 0.06, str(i), transform=ax0.transAxes, fontsize=7)
        ax0.text(0.62, 0.06, "OK" if rms < RMS_TOLERANCE else "NO",
                 transform=ax0.transAxes, fontsize=7,
                 color="tab:green" if rms < RMS_TOLERANCE else "r")
        for ax in (ax0, ax1):
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)
