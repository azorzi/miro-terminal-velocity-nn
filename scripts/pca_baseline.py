"""Non-network velocity estimate by template shifting in a PCA basis.

An independent cross-check on the neural-network retrieval. A basis of
principal components is built from synthetic spectra that have all been
recentred on their known line centre, so the basis describes line *shape* with
the shift removed. A measured spectrum is then rolled channel by channel until
its projection onto that basis best reproduces it; the shift that wins,
converted to velocity, is the estimate.

    python scripts/pca_baseline.py --isotope 18 --month 2015-May

Output: output_PCA/PCA_results_{month}_h2o{iso}.txt

Caveat worth knowing before trusting the numbers: `CHANNEL_OFFSET` below is an
empirical constant carried over from the original implementation with no
derivation attached. It shifts every result by a fixed amount, so it should be
re-derived against a case of known velocity before this baseline is used
quantitatively. See docs/CHANGES.md.
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import optimize  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn.miro_io import readNCavg  # noqa: E402
from miro_nn.utils import read_miro_2col  # noqa: E402

# Empirical channel offset applied to every fitted shift. Undocumented in the
# original code; see the module docstring.
CHANNEL_OFFSET = 20


def find_nearest(array, value):
    """Index and value of the element of `array` closest to `value`."""
    idx = int(np.abs(array - value).argmin())
    return idx, array[idx]


def read_file_list(path):
    """First whitespace-separated field of every line of a list file."""
    with open(path) as fh:
        return [line.split()[0] for line in fh if line.split()]


def build_basis(files, n_components, velocity_field=3):
    """PCA basis of synthetic spectra recentred on their known line centres.

    Recentring first is what makes the basis shift-free: whatever remains
    describes line shape, so a fitted roll of a measured spectrum can be read as
    its Doppler shift.

    Returns
    -------
    basis16, x16, basis18, x18
    """
    stacks = {"16": [], "18": []}
    axes = {}

    for path in files:
        v0 = -float(str(path).split("_")[velocity_field]) / 1000.0
        x16, y16, x18, y18 = read_miro_2col(path)

        for iso, x, y in (("16", x16, y16), ("18", x18, y18)):
            centre, _ = find_nearest(x, v0)
            stacks[iso].append(np.roll(y, (len(x) // 2) - centre))
            axes[iso] = x

    out = []
    for iso in ("16", "18"):
        matrix = np.asarray(stacks[iso])
        scatter = np.dot(matrix.T, matrix)
        u, _, _ = np.linalg.svd(scatter / np.sqrt(scatter.shape[0] - 1))
        out.extend([u[:, :n_components], axes[iso]])
    return out


def fit_shift(basis, y):
    """Channel shift whose PCA reconstruction best matches `y`.

    Powell's method is used because the objective is piecewise constant in the
    integer shift, which gradient-based minimizers cannot descend.
    """
    def residual(params):
        rolled = np.roll(y, int(params[0]))
        reconstruction = np.dot(basis, np.dot(basis.T, rolled))
        return np.sum((reconstruction - rolled) ** 2)

    result = optimize.minimize(residual, np.array([0.0]), method="Powell")
    shift = int(result.x) + CHANNEL_OFFSET
    reconstruction = np.dot(basis, np.dot(basis.T, np.roll(y, shift)))
    return shift, reconstruction


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isotope", choices=["16", "18"], default="16")
    parser.add_argument("--month", default="2015-May", metavar="YYYY-Mon")
    parser.add_argument("--file-list", default="data/z2",
                        help="text file listing the synthetic spectra to build the basis from")
    parser.add_argument("--data-dir", default="data/miro")
    parser.add_argument("--n-components", type=int, default=1)
    parser.add_argument("--outdir", default="output_PCA")
    parser.add_argument("--plots", action="store_true",
                        help="save a per-spectrum fit figure (slow, one file each)")
    args = parser.parse_args()

    if not os.path.exists(args.file_list):
        sys.exit(f"{args.file_list} not found. See docs/DATA.md.")

    files = read_file_list(args.file_list)
    print(f"building a {args.n_components}-component basis from {len(files)} spectra")
    basis16, x16, basis18, x18 = build_basis(files, args.n_components)
    basis, x_basis = (basis16, x16) if args.isotope == "16" else (basis18, x18)

    nc_path = os.path.join(args.data_dir, f"{args.month}.nc")
    if not os.path.exists(nc_path):
        sys.exit(f"{nc_path} not found. See docs/DATA.md.")
    obj = readNCavg(nc_path)

    x_measured = obj.x16 if args.isotope == "16" else obj.x18
    y_measured = obj.y16 if args.isotope == "16" else obj.y18
    channel_width = x_basis[1] - x_basis[0]

    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(
        args.outdir, f"PCA_results_{args.month}_h2o{args.isotope}.txt"
    )

    velocities = []
    with open(out_path, "w") as fh:
        fh.write("# INDEX\tVELOCITY\n")
        for i, row in enumerate(y_measured):
            y = np.interp(x_basis, x_measured, row)
            shift, reconstruction = fit_shift(basis, y)
            velocity = -shift * channel_width
            velocities.append(velocity)
            fh.write("%.0f\t%.4f\n" % (i, velocity))

            if args.plots:
                fit_figure(x_basis, y, reconstruction, velocity, args.isotope,
                           args.month, os.path.join(args.outdir, f"fit_{i:04d}.png"))

            if (i + 1) % 20 == 0 or i + 1 == len(y_measured):
                print(f"  {i + 1}/{len(y_measured)} spectra")

    velocities = np.asarray(velocities)
    print(f"\nmedian velocity {np.median(velocities):+.3f} km/s, "
          f"spread {np.std(velocities):.3f} km/s")
    print(f"wrote {out_path}")

    summary_figure(velocities, args.isotope, args.month,
                   os.path.join(args.outdir,
                                f"PCA_velocities_{args.month}_h2o{args.isotope}.png"))


def fit_figure(x, y, reconstruction, velocity, isotope, month, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, c="k", lw=1.0, label="measured")
    ax.plot(x, reconstruction, "--", c="r", lw=1.0, label="PCA fit")
    ax.axvline(velocity, c="b", lw=0.8, label=f"{velocity:+.3f} km/s")
    ax.set_xlabel("Doppler velocity [km/s]")
    ax.set_ylabel("Brightness temperature [K]")
    ax.set_title(f"H$_2^{{{isotope}}}$O  {month}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summary_figure(velocities, isotope, month, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(np.arange(len(velocities)), velocities, s=4, c="steelblue")
    ax.axhline(np.median(velocities), c="k", lw=0.8,
               label=f"median {np.median(velocities):+.3f} km/s")
    ax.set_xlabel("Spectrum")
    ax.set_ylabel(r"$v_\mathrm{exp}$ [km/s]")
    ax.set_title(f"PCA template-shift velocities, H$_2^{{{isotope}}}$O {month}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
