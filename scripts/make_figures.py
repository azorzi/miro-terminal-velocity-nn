"""Reproduce the validation figures of the paper.

Each figure is a separate function selectable with ``--figures``, so a missing
input file skips only the figure that needs it:

* ``correlation``  -- retrieved vs true velocity on synthetic spectra, per
  transition (paper Fig. 4 style).
* ``residuals``    -- per-sample residual with the 1-sigma band, per transition.
* ``isotope``      -- disagreement between the two transitions against the
  o-H2(18)O line area, which is what motivates the area threshold used when
  merging them in ``write_velocity_table.py``.

    python scripts/make_figures.py --figures residuals isotope

The original script ran the three blocks top to bottom with an ``exit(1)``
wedged between the second and third, so the third never executed.
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FormatStrFormatter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn import ISOTOPES, TOLERANCE  # noqa: E402

COLORS = {"16": "b", "18": "r"}
# Minimum o-H2(18)O line area for that transition to be considered reliable.
AREA_THRESHOLD = 4.5


def apply_style():
    plt.rcParams.update({
        "font.size": 16.0,
        "font.family": "sans-serif",
        "font.weight": "bold",
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "axes.labelweight": "bold",
        "axes.linewidth": 2.5,
    })


def require(*paths):
    """Return True if every path exists, otherwise explain what is missing."""
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print(f"  skipped, missing: {', '.join(missing)}")
        return False
    return True


def figure_correlation(args):
    """Retrieved vs true velocity for the synthetic test spectra."""
    paths = [os.path.join(args.indir, f"syn_predictions_{iso}.txt") for iso in ISOTOPES]
    if not require(*paths):
        return

    fig = plt.figure(figsize=(8, 4.3))
    gs = gridspec.GridSpec(1, 2, figure=fig, hspace=0.01, wspace=0.02)

    for i, iso in enumerate(ISOTOPES):
        v_true, v_exp = np.loadtxt(paths[i], unpack=True)
        keep = v_true < 0.0  # only outflow solutions are physical
        v_true, v_exp = v_true[keep], v_exp[keep]

        ax = plt.subplot(gs[:, i], aspect="equal")
        ax.scatter(v_true, v_exp, c=COLORS[iso], s=5)
        ax.set_xlabel(r"v$_\mathrm{true}$ [km/s]")
        if i == 0:
            ax.set_ylabel(r"v$_\mathrm{exp}$ [km/s]")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_xlim([-1.19, 0.0])
        ax.set_ylim([-1.19, 0.0])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FormatStrFormatter("%.1f"))
            axis.set_major_locator(ticker.MultipleLocator(0.2))
            axis.set_minor_locator(ticker.MultipleLocator(0.1))
        ax.grid(which="major", axis="both", alpha=0.3)

        rms = np.sqrt(np.nanmean((v_true - v_exp) ** 2))
        print(f"  H2({iso})O: {len(v_true)} spectra, RMS {rms * 1000:.1f} m/s")

    percentages = []
    for iso in ISOTOPES:
        path = os.path.join(args.indir, f"syn_perc_{iso}.txt")
        if os.path.exists(path):
            values = np.genfromtxt(path, unpack=True, usecols=[1])
            percentages.append((iso, float(np.nanmean(values))))
    for iso, value in percentages:
        print(f"  H2({iso})O mean per-month correct: {value:.1f}%")

    plt.subplots_adjust(left=0.13, right=0.94, top=0.98, bottom=0.1)
    save(fig, args.outdir, "synthetic_correlation.png")


def figure_residuals(args):
    """Per-sample residual with the 1-sigma band -- the paper's accuracy plot."""
    paths = [
        os.path.join(args.indir, f"syn_samples_{iso}_vexp_la_all.txt")
        for iso in ISOTOPES
    ]
    if not require(*paths):
        return

    fig = plt.figure(figsize=(8, 4.3))
    gs = gridspec.GridSpec(1, 2, figure=fig, hspace=0.01, wspace=0.02)

    for i, iso in enumerate(ISOTOPES):
        _, v_true, v_exp, sigma, area = np.loadtxt(paths[i], unpack=True)

        # Keep converged fits with a physical (outflow) velocity. For the 18
        # line, additionally require the line to be strong enough to trust.
        keep = (sigma > 0) & (v_true < 0.0)
        if iso == "18":
            keep &= area > AREA_THRESHOLD
        v_true, v_exp = v_true[keep], v_exp[keep]

        residual = v_true - v_exp
        scatter = np.nanstd(residual)
        within = np.mean(np.abs(residual) <= TOLERANCE) * 100.0
        print(f"  H2({iso})O: {len(residual)} samples, "
              f"sigma {scatter * 1000:.1f} m/s, "
              f"{within:.1f}% within {TOLERANCE * 1000:.0f} m/s")

        ax = plt.subplot(gs[:, i])
        x = np.arange(1, len(residual) + 1)
        ax.add_patch(patches.Rectangle(
            (0, -scatter), x[-1], scatter * 2,
            color=COLORS[iso], alpha=0.3, ec=None,
        ))
        ax.scatter(x, residual, c=COLORS[iso], s=1)
        ax.axhline(y=-TOLERANCE, c="k", lw=1)
        ax.axhline(y=TOLERANCE, c="k", lw=1)
        ax.tick_params(axis="x", which="both", bottom=False, top=False,
                       labelbottom=False)
        ax.set_xlim([0, len(x)])
        ax.set_ylim([-0.075, 0.075])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.025))
        ax.text(len(x) * 0.78, 0.06, r"H$_2^{" + iso + r"}$O", color=COLORS[iso])
        if i == 0:
            ax.set_ylabel(r"$v_\mathrm{true}-v_\mathrm{exp}$ [km/s]")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

    fig.text(0.54, 0.1, "Samples", ha="center")
    plt.subplots_adjust(left=0.15, right=0.94, top=0.98, bottom=0.2)
    save(fig, args.outdir, "synthetic_residuals.png")


def figure_isotope(args):
    """Disagreement between transitions vs o-H2(18)O line area."""
    needed = []
    for iso in ISOTOPES:
        needed += [
            os.path.join(args.indir, f"syn_samples_{iso}_vexp_la_all.txt"),
            os.path.join(args.indir, f"syn_samples_{iso}_names.txt"),
        ]
    if not require(*needed):
        return

    data, names = {}, {}
    for iso in ISOTOPES:
        _, v_true, v_exp, sigma, area = np.loadtxt(
            os.path.join(args.indir, f"syn_samples_{iso}_vexp_la_all.txt"), unpack=True
        )
        data[iso] = {"v_exp": v_exp, "area": area, "sigma": sigma}
        names[iso] = np.genfromtxt(
            os.path.join(args.indir, f"syn_samples_{iso}_names.txt"),
            usecols=1, dtype="U100",
        )

    # Match the two transitions by spectrum name rather than by row order: the
    # per-transition files need not be written in the same sequence.
    index18 = {name: i for i, name in enumerate(names["18"])}
    areas, differences = [], []
    for i, name in enumerate(names["16"]):
        j = index18.get(name)
        if j is None:
            continue
        areas.append(data["18"]["area"][j])
        differences.append(data["18"]["v_exp"][j] - data["16"]["v_exp"][i])

    if not areas:
        print("  skipped, no spectra common to both transitions")
        return

    areas = np.asarray(areas)
    differences = np.asarray(differences)
    consistent = np.mean(np.abs(differences) < TOLERANCE) * 100.0
    strong = areas > AREA_THRESHOLD
    print(f"  {len(areas)} matched spectra, {consistent:.1f}% agree within "
          f"{TOLERANCE * 1000:.0f} m/s")
    if strong.any():
        print(f"  above area {AREA_THRESHOLD}: "
              f"{np.mean(np.abs(differences[strong]) < TOLERANCE) * 100:.1f}% agree")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(areas, differences, c="steelblue", alpha=0.5, s=2)
    ax.axvline(AREA_THRESHOLD, c="k", ls="--", lw=1,
               label=f"area = {AREA_THRESHOLD} K km/s")
    ax.axhline(0.0, c="k", lw=0.8)
    ax.set_xlabel(r"Line Area 18 [K km/s]")
    ax.set_ylabel(r"$v_{\mathrm{exp},18}-v_{\mathrm{exp},16}$ [km/s]")
    ax.legend(fontsize=10)
    fig.tight_layout()
    save(fig, args.outdir, "isotope_difference.png")


def save(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


FIGURES = {
    "correlation": figure_correlation,
    "residuals": figure_residuals,
    "isotope": figure_isotope,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", nargs="+", choices=sorted(FIGURES),
                        default=sorted(FIGURES))
    parser.add_argument("--indir", default="output_files",
                        help="directory holding the syn_* validation files")
    parser.add_argument("--outdir", default="figures")
    args = parser.parse_args()

    apply_style()
    for name in args.figures:
        print(f"{name}:")
        FIGURES[name](args)


if __name__ == "__main__":
    main()
