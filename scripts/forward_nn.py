"""Forward-model experiment: atmospheric profiles -> full spectrum.

Trains a network to emulate the non-LTE radiative-transfer forward model,
mapping a cometary atmosphere (kinetic temperature, water density and radial
velocity profiles, plus the terminal velocity) onto the spectrum it produces.
This is the surrogate-model direction, complementary to the retrieval in
``train_inverse_nn.py``: a fast emulator of an expensive simulation.

    python scripts/forward_nn.py --isotope 16

Each atmosphere file ``*atmosphere.data`` is paired with the spectrum file that
shares its stem, ending ``150_.data``.
"""

import argparse
import glob
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn.backends import BACKEND_NAMES, DEFAULT_BACKEND  # noqa: E402
from miro_nn.forward import (  # noqa: E402
    load_atmospheres, load_spectra, panel_figure, score,
)
from miro_nn.models import (  # noqa: E402
    build_forward_mlp, load_model, save_model, seed_everything,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isotope", choices=["16", "18"], default="16")
    parser.add_argument("--data-dir", default="data",
                        help="contains the zinpALI* forward-model directories")
    parser.add_argument("--pattern", default="zinpALI*/*atmosphere.data")
    parser.add_argument("--model-path", default=None, help="save the trained model here")
    parser.add_argument("--load", default=None, help="skip training, use this model")
    parser.add_argument("--outdir", default="figures")
    parser.add_argument("--epochs", type=int, default=7000)
    parser.add_argument("--batch-size", type=int, default=400)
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
    print(f"inputs {x_train.shape}, targets {y_train.shape}")

    if args.load:
        model = load_model(args.load, device=args.device)
        model.summary()
    else:
        model = build_forward_mlp(
            n_input=x_train.shape[1], n_output=y_train.shape[1],
            backend=args.backend, device=args.device,
        )
        model.summary()
        print(f"training for {args.epochs} epochs...")
        model.fit(x_train, y_train, epochs=args.epochs,
                  batch_size=args.batch_size, verbose=0)
        if args.model_path:
            save_model(model, args.model_path, overwrite=args.overwrite)
            print(f"saved {args.model_path}")

    os.makedirs(args.outdir, exist_ok=True)
    print("\nreconstruction quality:")

    predicted = model.predict(x_train, verbose=0)
    score(y_train, predicted, "training")
    panel_figure(x, y_train, predicted, v_train, "Training set",
                 os.path.join(args.outdir, f"fwd_train_{args.isotope}.png"))

    if test_files:
        _, y_test, v_test = load_spectra(test_files, args.isotope, args.noise, rng)
        x_test = load_atmospheres(test_files, v_lo, v_hi)
        predicted = model.predict(x_test, verbose=0)
        score(y_test, predicted, "test")
        panel_figure(x, y_test, predicted, v_test, "Test set",
                     os.path.join(args.outdir, f"fwd_test_{args.isotope}.png"))

    print(f"\nCompleted in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
