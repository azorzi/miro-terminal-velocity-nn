"""Small numerical helpers shared across the pipeline.

This module replaces the original private ``routines_andrea`` scratch module,
which was not archived with the paper. ``smooth_box`` and ``read_miro_2col``
are reconstructions of that interface; see docs/DATA.md.
"""

import numpy as np
from scipy.integrate import simpson


def smooth_box(y, width):
    """Boxcar-smooth `y` with a window of `width` channels.

    The output has the same length as the input: near the edges the window is
    truncated rather than zero-padded, so the first and last few channels are
    averaged over fewer points instead of being pulled toward zero. Length
    preservation matters because callers index the smoothed array with channel
    cuts derived from the unsmoothed one.
    """
    y = np.asarray(y, dtype=float)
    width = int(width)
    if width <= 1:
        return y.copy()

    half = width // 2
    out = np.empty_like(y)
    for i in range(len(y)):
        lo = max(0, i - half)
        hi = min(len(y), i + half + 1)
        out[i] = np.nanmean(y[lo:hi])
    return out


def read_miro_2col(path):
    """Read a two-column MIRO spectrum file holding both water lines.

    File layout: an optional ``#`` comment header, the o-H2(16)O block as
    ``velocity  brightness_temperature`` rows, a blank line, then the
    o-H2(18)O block in the same format.

    Returns
    -------
    x16, y16, x18, y18 : ndarray
        Velocity axes [km/s] and baseline-subtracted brightness temperatures
        [K]. Each block has its first channel subtracted off, matching the
        convention used everywhere else in the pipeline.
    """
    blocks = [[], []]
    which = 0
    with open(path) as fh:
        for line in fh:
            fields = line.split()
            if fields and fields[0].startswith("#"):
                continue
            if not fields:
                # Blank line separates the 16 block from the 18 block.
                which = 1
                continue
            blocks[which].append((float(fields[0]), float(fields[1])))

    if not blocks[1]:
        raise ValueError(
            f"{path}: expected two blank-line-separated spectral blocks, "
            "found one. Is this a single-line file?"
        )

    out = []
    for block in blocks:
        arr = np.asarray(block, dtype=float)
        out.extend([arr[:, 0], arr[:, 1] - arr[0, 1]])
    return tuple(out)


def line_area(y, x):
    """Integrated line area [K km/s] via Simpson's rule.

    The original scripts called ``scipy.integrate.simps(y, x, even='first')``.
    Both the function name and the ``even`` keyword were removed in SciPy 1.14,
    so this uses ``simpson`` with SciPy's current default handling of an even
    number of samples. For the 171-channel MIRO grid (odd) the two agree
    exactly; on an even-length grid they can differ in the last interval by of
    order the per-channel contribution.
    """
    return simpson(np.asarray(y, dtype=float), x=np.asarray(x, dtype=float))


def line_noise(y, n_channels=15):
    """Noise estimate from the first `n_channels` line-free channels."""
    return np.nanstd(np.asarray(y, dtype=float)[:n_channels])


def fwhm_window(y, fraction=0.5):
    """Channel indices bounding the line core.

    Walks outward from the deepest channel until the profile has risen by
    `fraction` of the peak-to-peak depth, and returns those two indices. With
    ``fraction=0.5`` this is the full width at half maximum.

    Returns
    -------
    lo, hi : int
        Inclusive channel bounds. Falls back to the array edges when the
        profile never rises by the required amount on that side.
    """
    y = np.asarray(y, dtype=float)
    core = int(np.argmin(y))
    depth = (np.max(y) - np.min(y)) * fraction

    lo = 0
    for t in range(core):
        if y[core - t] - y[core] > depth:
            lo = core - t
            break

    hi = len(y) - 1
    for t in range(core, len(y)):
        if y[t] - y[core] > depth:
            hi = t
            break

    return lo, hi


def normalize_core(y, lo, hi):
    """Scale `y` to [-1, 0] and zero every channel outside ``[lo, hi]``.

    This is the network input representation used throughout the paper: the
    absolute intensity scale is discarded (it carries production rate, not
    velocity) while the position of the line core within the window is
    retained, which is what encodes the Doppler shift.
    """
    y = np.asarray(y, dtype=float)
    span = np.max(y) - np.min(y)
    if span == 0:
        raise ValueError("flat spectrum: cannot normalize a zero-range profile")
    scaled = (y - np.min(y)) / span - 1.0

    out = np.zeros_like(scaled)
    out[lo : hi + 1] = scaled[lo : hi + 1]
    return out
