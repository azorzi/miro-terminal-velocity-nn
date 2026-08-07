"""Forward-model experiment in a PCA basis: profiles -> principal components.

Same surrogate-model task as ``forward_nn.py``, but instead of regressing all
~320 spectral channels the network predicts the coefficients of the leading
`--n-components` principal components of the training spectra. Spectra are then
reconstructed by projecting back. This shrinks the output layer by more than an
order of magnitude, which both trains faster and regularizes the problem, since
the PCA basis already encodes the smoothness of physical line shapes.

    python scripts/forward_nn_pca.py --isotope 16 --n-components 10
"""

import argparse
import glob
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn.backends import BACKEND_NAMES, DEFAULT_BACKEND  # noqa: E402
from miro_nn.forward import (  # noqa: E402
    load_atmospheres, load_spectra, panel_figure, score,
)
from miro_nn.models import (  # noqa: E402
    build_forward_mlp, load_model, save_model, seed_everything,
)


def principal_components(spectra, n_components):
    """Leading principal components of a set of spectra.

    Uses the SVD of the channel-by-channel scatter matrix without mean
    centring, matching the original implementation: the spectra already have a
    common zero baseline, so the mean profile is itself a meaningful component
    rather than an offset to remove.

    Returns
    -------
    basis : ndarray, shape (n_channels, n_components)
        Orthonormal component vectors.
    coefficients : ndarray, shape (n_spectra, n_components)
        Projection of each spectrum onto the basis -- the network's targets.
    explained : ndarray
        Fraction of the singular-value sum carried by each component.
    """
    scatter = np.dot(spectra.T, spectra)
    u, s, _ = np.linalg.svd(scatter / np.sqrt(scatter.shape[0] - 1))
    basis = u[:, :n_components]
    return basis, np.dot(spectra, basis), s / np.sum(s)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isotope", choices=["16", "18"], default="16")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--pattern", default="zinpALI*/*_Av*atmosphere.data")
    parser.add_argument("--n-components", type=int, default=10)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--load", default=None, help="skip training, use this model")
    parser.add_argument("--outdir", default="figures")
    parser.add_argument("--epochs", type=int, default=7000)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--backend", choices=list(BACKEND_NAMES), default=None,
                        help=f"framework to train with (default: {DEFAULT_BACKEND})")
    parser.add_argument("--device", default="auto",
                        help="torch device: auto, cpu, cuda, mps (ignored by keras)")
    args = parser.parse_args()

    start = time.time()
    seed_everything(args.seed, args.backend)
    rng = np.random.default_rng(args.seed)

    files = sorted(glob.glob(os.path.join(args.data_dir, args.pattern)))
    if not files:
        sys.exit(f"no files matching {args.pattern} under {args.data_dir}. "
                 "See docs/DATA.md.")

    n_train = int(len(files) * args.train_fraction)
    rng.shuffle(files)
    train_files, test_files = files[:n_train], files[n_train:]
    print(f"{len(files)} atmospheres: {len(train_files)} train / {len(test_files)} test")

    x, y_train, v_train = load_spectra(train_files, args.isotope, args.noise, rng)
    v_lo, v_hi = float(np.min(v_train)), float(np.max(v_train))
    x_train = load_atmospheres(train_files, v_lo, v_hi)

    basis, coefficients, explained = principal_components(y_train, args.n_components)
    print(f"{args.n_components} components carry "
          f"{np.sum(explained[:args.n_components]) * 100:.2f}% of the singular-value sum")
    print("  per component: " +
          ", ".join(f"{v * 100:.2f}%" for v in explained[:args.n_components]))

    # Reconstruction error of the truncated basis alone, before any learning:
    # this is the floor the network cannot beat.
    floor = np.sqrt(np.nanmean((y_train - np.dot(coefficients, basis.T)) ** 2))
    print(f"  truncation floor: RMS {floor:.4f} (network cannot do better)")

    os.makedirs(args.outdir, exist_ok=True)
    basis_figure(x, basis, explained, args.n_components,
                 os.path.join(args.outdir, f"fwd_pca_basis_{args.isotope}.png"))

    if args.load:
        model = load_model(args.load, device=args.device)
        model.summary()
    else:
        model = build_forward_mlp(
            n_input=x_train.shape[1], n_output=args.n_components,
            backend=args.backend, device=args.device,
        )
        model.summary()
        print(f"training for {args.epochs} epochs...")
        model.fit(x_train, coefficients, epochs=args.epochs,
                  batch_size=args.batch_size, verbose=0)
        if args.model_path:
            save_model(model, args.model_path, overwrite=args.overwrite)
            print(f"saved {args.model_path}")

    print("\nreconstruction quality:")
    reconstructed = np.dot(model.predict(x_train, verbose=0), basis.T)
    score(y_train, reconstructed, "training")
    panel_figure(x, y_train, reconstructed, v_train, "Training set (PCA)",
                 os.path.join(args.outdir, f"fwd_pca_train_{args.isotope}.png"))
    train_shift = velocity_shift(x, y_train, reconstructed)

    test_shift = np.array([])
    if test_files:
        _, y_test, v_test = load_spectra(test_files, args.isotope, args.noise, rng)
        x_test = load_atmospheres(test_files, v_lo, v_hi)
        reconstructed = np.dot(model.predict(x_test, verbose=0), basis.T)
        score(y_test, reconstructed, "test")
        panel_figure(x, y_test, reconstructed, v_test, "Test set (PCA)",
                     os.path.join(args.outdir, f"fwd_pca_test_{args.isotope}.png"))
        test_shift = velocity_shift(x, y_test, reconstructed)

    shift_figure(train_shift, test_shift,
                 os.path.join(args.outdir, f"fwd_pca_tev_{args.isotope}.png"))
    print(f"\nCompleted in {time.time() - start:.1f} s")


def velocity_shift(x, truth, reconstructed):
    """Line-centre velocity error of each reconstruction [km/s].

    The original script compared the reconstructed line centre against the
    velocity parsed from the filename, but indexed the two with mismatched
    counters once the test set was reached, so the reported test-set values were
    meaningless. Comparing target and reconstruction channel-for-channel
    measures the same thing without that hazard.
    """
    centre_truth = x[np.argmin(truth, axis=1)]
    centre_model = x[np.argmin(reconstructed, axis=1)]
    return centre_truth - centre_model


def basis_figure(x, basis, explained, n_components, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i in range(min(6, n_components)):
        ax.plot(x, basis[:, i], lw=1.0,
                label=f"PC{i + 1} ({explained[i] * 100:.1f}%)")
    ax.set_xlabel("Doppler velocity [km/s]")
    ax.set_ylabel("Component amplitude")
    ax.set_title("Leading principal components of the training spectra")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def shift_figure(train_shift, test_shift, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(np.arange(len(train_shift)), train_shift, c="indigo", s=2,
               label="training")
    ax.scatter(np.arange(len(train_shift), len(train_shift) + len(test_shift)),
               test_shift, c="orange", s=2, label="test")
    ax.axhline(0.0, c="k", lw=0.8)
    ax.set_xlabel("Spectrum")
    ax.set_ylabel(r"$\Delta$ line centre [km/s]")
    ax.set_title("Line-centre error of the PCA reconstruction")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
