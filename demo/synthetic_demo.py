"""End-to-end demonstration on synthetic spectra -- no MIRO data required.

Trains the inverse network of Rezac et al. (2021) on toy saturated,
Doppler-shifted lines and compares it against the line-minimum estimator that
the paper uses as a sanity check. Runs in well under a minute on a laptop CPU.

    python demo/synthetic_demo.py

Writes figures/synthetic_demo.png and prints accuracy for both estimators.
"""

import argparse
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Allow running straight from a checkout, without `pip install -e .` first.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn import TOLERANCE, preprocess, synthetic  # noqa: E402
from miro_nn.backends import BACKEND_NAMES, DEFAULT_BACKEND  # noqa: E402
from miro_nn.models import build_inverse_mlp, seed_everything  # noqa: E402
from miro_nn.utils import smooth_box  # noqa: E402


def build_inputs(clean, noisy, fwhm_fraction):
    """Window and rescale every spectrum, as the real pipeline does.

    The core window is measured on the clean profile and then applied to the
    noisy one, so noise cannot shift the window itself.
    """
    vectors = np.empty_like(noisy)
    windows = []
    for i in range(len(noisy)):
        _, window = preprocess.prepare(clean[i], fwhm_fraction=fwhm_fraction)
        vectors[i], _ = preprocess.prepare(noisy[i], window=window)
        windows.append(window)
    return vectors, windows


def line_minimum_velocity(x, vectors, width):
    """Baseline estimator: velocity of the smoothed intensity minimum."""
    return np.array([x[np.argmin(smooth_box(v, width))] for v in vectors])


def report(name, v_true, v_pred):
    residual = v_true - v_pred
    rmse = float(np.sqrt(np.nanmean(residual**2)))
    within = float(np.mean(np.abs(residual) <= TOLERANCE) * 100.0)
    print(f"  {name:<22} RMSE = {rmse * 1000:6.1f} m/s   "
          f"within {TOLERANCE * 1000:.0f} m/s: {within:5.1f}%")
    return rmse, within


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=2200,
                        help="training-set size (default matches the paper)")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--noise", type=float, default=1.0,
                        help="Gaussian noise added to each channel [K]")
    parser.add_argument("--fwhm-fraction", type=float, default=0.5)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20210223)
    parser.add_argument("--outdir", default="figures")
    parser.add_argument("--backend", choices=list(BACKEND_NAMES), default=None,
                        help=f"framework to train with (default: {DEFAULT_BACKEND})")
    parser.add_argument("--device", default="auto",
                        help="torch device: auto, cpu, cuda, mps (ignored by keras)")
    args = parser.parse_args()

    start = time.time()
    seed_everything(args.seed, args.backend)
    rng = np.random.default_rng(args.seed)

    print(f"Generating {args.n_samples} synthetic spectra "
          f"(noise = {args.noise} K per channel)...")
    x, clean, noisy, v_true = synthetic.make_dataset(
        args.n_samples, rng, noise=args.noise
    )
    vectors, _ = build_inputs(clean, noisy, args.fwhm_fraction)

    n_test = int(round(args.n_samples * args.test_fraction))
    order = rng.permutation(args.n_samples)
    test_idx, train_idx = order[:n_test], order[n_test:]
    print(f"Split: {len(train_idx)} train / {len(test_idx)} test")

    model = build_inverse_mlp(n_input=vectors.shape[1],
                              backend=args.backend, device=args.device)
    model.summary()
    print(f"Training for {args.epochs} epochs...")
    history = model.fit(
        vectors[train_idx], v_true[train_idx],
        epochs=args.epochs, batch_size=args.batch_size, verbose=0,
    )
    print(f"  final training loss (MSE): {history.history['loss'][-1]:.3e}")

    v_nn = model.predict(vectors[test_idx], verbose=0).ravel()
    v_min = line_minimum_velocity(x, vectors[test_idx], synthetic.N_CHANNELS // 20)
    v_ref = v_true[test_idx]

    print("\nTest-set accuracy:")
    nn_stats = report("neural network", v_ref, v_nn)
    min_stats = report("line minimum", v_ref, v_min)

    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "synthetic_demo.png")
    make_figure(x, clean, noisy, vectors, v_true, v_ref, v_nn, v_min,
                nn_stats, min_stats, path)
    print(f"\nWrote {path}")
    print(f"Completed in {time.time() - start:.1f} s")


def make_figure(x, clean, noisy, vectors, v_true, v_ref, v_nn, v_min,
                nn_stats, min_stats, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    ax = axes[0]
    for i in range(3):
        ax.plot(x, noisy[i], color="0.7", lw=0.8)
        ax.plot(x, clean[i], lw=1.6, label=f"$v$ = {v_true[i]:+.2f} km/s")
        ax.axvline(v_true[i], ls=":", lw=1, color=ax.lines[-1].get_color())
    ax.set_xlabel("Doppler velocity [km/s]")
    ax.set_ylabel("Brightness temperature [K]")
    ax.set_title("Synthetic saturated lines")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    for i in range(3):
        ax.plot(x, vectors[i], lw=1.2)
    ax.set_xlabel("Doppler velocity [km/s]")
    ax.set_ylabel("Network input [-1, 0]")
    ax.set_title("After core windowing and rescaling")

    ax = axes[2]
    ax.scatter(v_ref, v_min, s=6, alpha=0.4, color="tab:orange",
               label=f"line minimum ({min_stats[0] * 1000:.0f} m/s)")
    ax.scatter(v_ref, v_nn, s=6, alpha=0.6, color="tab:blue",
               label=f"neural network ({nn_stats[0] * 1000:.0f} m/s)")
    lims = [min(v_ref.min(), v_min.min()) - 0.05, max(v_ref.max(), 0.0) + 0.05]
    ax.plot(lims, lims, "k-", lw=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$v_\mathrm{true}$ [km/s]")
    ax.set_ylabel(r"$v_\mathrm{exp}$ [km/s]")
    ax.set_title("Retrieved vs true (test set)")
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
