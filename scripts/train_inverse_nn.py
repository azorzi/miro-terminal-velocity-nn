"""Retrieve gas terminal velocity from measured MIRO spectra (paper Sect. 3-4).

For each requested month this trains the inverse network on the synthetic
non-LTE training set and applies it to the measured nadir spectra of that
month. By default it repeats the whole train-and-predict cycle `--n-samples`
times, each with an independent 80/20 split and an independent noise
realization; the spread across those repetitions is what
``aggregate_samples.py`` turns into the per-spectrum uncertainty.

    python scripts/train_inverse_nn.py --isotope 16 --months 2015-Aug

Output: output_files/{year}_{month}_H2O{iso}_samples.txt, one row per
(sample, spectrum), in the same format the original scripts produced.

Note on --mode
--------------
`bootstrap` (default) retrains on every repetition, which is what makes the
sample spread meaningful. `single` trains one model and reuses it; because the
measured spectra are fixed and no noise is added to them, every repetition then
returns identical predictions and the derived sigma collapses to zero. The
original script shipped with its flag set to reuse a saved model, which cannot
be how the published error bars were produced -- see docs/CHANGES.md.
"""

import argparse
import glob
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn import ALL_MONTHS, TOLERANCE, preprocess  # noqa: E402
from miro_nn.backends import BACKEND_NAMES, DEFAULT_BACKEND  # noqa: E402
from miro_nn.miro_io import readNCavg  # noqa: E402
from miro_nn.models import (  # noqa: E402
    build_inverse_mlp, load_model, save_model, seed_everything,
)
from miro_nn.utils import fwhm_window, normalize_core, smooth_box  # noqa: E402


def load_synthetic_set(files, x_ref, isotope, fwhm_fraction, noise, rng):
    """Build (inputs, velocities) from forward-model spectra.

    The core window is measured on the noise-free profile and then reused for
    the noisy one, so that noise perturbs the values inside the window without
    moving the window itself.
    """
    inputs, velocities = [], []
    for path in files:
        x, y = np.loadtxt(path, unpack=True, skiprows=1)
        x, y = preprocess.split_transition(x, y, isotope)
        y = preprocess.regrid(x, y, x_ref)
        y = y - y[0]

        _, window = preprocess.prepare(y, fwhm_fraction=fwhm_fraction)
        vector, _ = preprocess.prepare(preprocess.add_noise(y, noise, rng), window=window)

        inputs.append(vector)
        velocities.append(preprocess.velocity_from_filename(path, field=2))

    return np.asarray(inputs), np.asarray(velocities)


def load_measured_set(obj, isotope, x_ref, fwhm_fraction):
    """Prepare the measured spectra of one month.

    Measured spectra are not baseline-subtracted here: unlike the synthetic
    files they are already differenced against the off-source reference, and the
    original pipeline fed them in directly.

    Returns
    -------
    vectors : ndarray, shape (n_spectra, n_channels)
        Network inputs.
    smoothed : ndarray, shape (n_spectra, n_channels)
        Boxcar-smoothed counterparts, used for the line-minimum cross-check.
    v_minimum : ndarray, shape (n_spectra,)
        Velocity of the smoothed intensity minimum -- the independent estimator
        the paper compares against.
    """
    y_all = obj.y16 if str(isotope) == "16" else obj.y18
    x_native = obj.x16 if str(isotope) == "16" else obj.x18
    width = preprocess.SMOOTH_WIDTH[str(isotope)]

    vectors, smoothed, v_minimum = [], [], []
    for row in y_all:
        y = preprocess.regrid(x_native, row, x_ref)
        lo, hi = fwhm_window(y, fwhm_fraction)

        vector = normalize_core(y, lo, hi)
        smooth = np.zeros_like(vector)
        smooth[lo : hi + 1] = smooth_box(normalize_core(y, lo, hi), width)[lo : hi + 1]

        vectors.append(vector)
        smoothed.append(smooth)
        v_minimum.append(x_ref[int(np.argmin(smooth))])

    return np.asarray(vectors), np.asarray(smoothed), np.asarray(v_minimum)


def diagnostic_figure(x_ref, vectors, v_reference, v_predicted, indices, width, path):
    """Grid of the worst-disagreeing spectra, for eyeballing failures."""
    indices = list(indices)[:100]
    if not indices:
        return
    fig = plt.figure(figsize=(15, 9.5))
    gs = gridspec.GridSpec(10, 10)
    for panel, j in enumerate(indices):
        ax = plt.subplot(gs[panel // 10, panel % 10])
        ax.set_title(str(j), fontsize=6)
        ax.plot(x_ref, vectors[j], c="k", lw=0.6)
        ax.plot(x_ref, smooth_box(vectors[j], width), c="c", lw=0.6)
        ax.axvline(x=v_reference[j], c="k", lw=0.8)
        ax.axvline(x=v_predicted[j], c="r", lw=0.8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def process_month(month, args, rng):
    year, month_name = month.split("-")
    print(f"\n=== {year} {month_name}, o-H2({args.isotope})O ===")

    nc_path = os.path.join(args.data_dir, f"{month}.nc")
    if not os.path.exists(nc_path):
        print(f"  skipped: {nc_path} not found")
        return

    x_ref = preprocess.reference_grid(args.reference_spectrum, args.isotope)
    synthetic_files = sorted(glob.glob(os.path.join(args.train_dir, "*.data")))
    if not synthetic_files:
        raise FileNotFoundError(
            f"no *.data training files under {args.train_dir}. See docs/DATA.md."
        )

    obj = readNCavg(nc_path)
    measured, measured_smooth, v_minimum = load_measured_set(
        obj, args.isotope, x_ref, args.fwhm_fraction
    )
    print(f"  {len(synthetic_files)} synthetic spectra, {len(measured)} measured")

    os.makedirs(args.outdir, exist_ok=True)
    samples_path = os.path.join(
        args.outdir, f"{year}_{month_name}_H2O{args.isotope}_samples.txt"
    )

    n_samples = 1 if args.mode == "single" else args.n_samples
    model = None

    for sample in range(n_samples):
        n_train = int(len(synthetic_files) * args.train_fraction)
        shuffled = list(synthetic_files)
        rng.shuffle(shuffled)
        train_files, test_files = shuffled[:n_train], shuffled[n_train:]

        x_train, y_train = load_synthetic_set(
            train_files, x_ref, args.isotope, args.fwhm_fraction, args.noise, rng
        )

        if args.mode == "bootstrap" or model is None:
            if args.model_path and os.path.exists(args.model_path) and args.mode == "single":
                print(f"  loading {args.model_path}")
                model = load_model(args.model_path, device=args.device)
            else:
                model = build_inverse_mlp(
                    n_input=x_train.shape[1],
                    backend=args.backend, device=args.device,
                )
                if sample == 0:
                    model.summary()
                model.fit(
                    x_train, y_train,
                    epochs=args.epochs, batch_size=args.batch_size, verbose=0,
                )
                if args.model_path and sample == 0:
                    save_model(model, args.model_path, overwrite=args.overwrite)

        # Held-out synthetic spectra: how well does this fit generalize?
        x_test, y_test = load_synthetic_set(
            test_files, x_ref, args.isotope, args.fwhm_fraction, args.noise, rng
        )
        y_pred = model.predict(x_test, verbose=0).ravel()
        held_out = np.mean(np.abs(y_pred - y_test) < TOLERANCE) * 100.0

        # Measured spectra: the actual retrieval. Predicting from the smoothed
        # spectra as well checks that the answer is not driven by channel noise.
        v_exp = model.predict(measured, verbose=0).ravel()
        v_exp_smooth = model.predict(measured_smooth, verbose=0).ravel()
        agreement = np.mean(np.abs(v_minimum - v_exp) < 0.06) * 100.0
        print(
            f"  sample {sample + 1:>3}/{n_samples}: "
            f"held-out {held_out:5.1f}% within {TOLERANCE * 1000:.0f} m/s, "
            f"line-minimum agreement {agreement:5.1f}%, "
            f"smoothing shift {np.mean(np.abs(v_exp - v_exp_smooth)) * 1000:4.0f} m/s, "
            f"mean v_exp {np.mean(v_exp):+.3f} km/s"
        )

        mode = "w" if sample == 0 else "a"
        with open(samples_path, mode) as fh:
            if sample == 0:
                fh.write("# SAMPLE\t INDEX\tVEXP\n")
            for index, value in enumerate(v_exp):
                fh.write("%.0f\t%.0f\t%.3f\n" % (sample, index, value))

        if args.plots and sample == 0:
            disagreeing = np.flatnonzero(np.abs(v_minimum - v_exp) >= 0.06)
            diagnostic_figure(
                x_ref, measured, v_minimum, v_exp, disagreeing,
                preprocess.SMOOTH_WIDTH[str(args.isotope)],
                os.path.join(args.outdir, f"{year}_{month_name}_H2O{args.isotope}_worst.png"),
            )

    print(f"  wrote {samples_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isotope", choices=["16", "18"], default="16")
    parser.add_argument("--months", nargs="+", default=ALL_MONTHS,
                        metavar="YYYY-Mon", help="default: all 25 months")
    parser.add_argument("--data-dir", default="data/miro",
                        help="directory holding the monthly .nc files")
    parser.add_argument("--train-dir", default=None,
                        help="forward-model spectra (default: data/fwd_olga_all_{isotope})")
    parser.add_argument("--reference-spectrum",
                        default="data/measured_2015-07-10T00_51_51.dat",
                        help="observation defining the common velocity grid")
    parser.add_argument("--outdir", default="output_files")
    parser.add_argument("--model-path", default=None,
                        help="save (or, with --mode single, reuse) a model here")
    parser.add_argument("--mode", choices=["bootstrap", "single"], default="bootstrap",
                        help="bootstrap retrains per sample; see module docstring")
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--noise", type=float, default=1.0,
                        help="Gaussian noise added to synthetic spectra [K]")
    parser.add_argument("--fwhm-fraction", type=float, default=0.5)
    parser.add_argument("--plots", action="store_true",
                        help="save diagnostic grids of the worst spectra")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow --model-path to replace an existing file")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--backend", choices=list(BACKEND_NAMES), default=None,
                        help=f"framework to train with (default: {DEFAULT_BACKEND})")
    parser.add_argument("--device", default="auto",
                        help="torch device: auto, cpu, cuda, mps (ignored by keras)")
    args = parser.parse_args()

    if args.train_dir is None:
        args.train_dir = f"data/fwd_olga_all_{args.isotope}"

    seed_everything(args.seed, args.backend)
    rng = np.random.default_rng(args.seed)
    start = time.time()
    for month in args.months:
        process_month(month, args, rng)
    print(f"\nTotal runtime: {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
