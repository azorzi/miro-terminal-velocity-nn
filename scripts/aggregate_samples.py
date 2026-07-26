"""Collapse the bootstrap samples into a velocity and an uncertainty.

Reads the per-sample predictions written by ``train_inverse_nn.py`` and, for
each measured spectrum, reports the mean retrieved velocity and the standard
deviation across samples. That standard deviation is the retrieval uncertainty
quoted in the paper.

    python scripts/aggregate_samples.py --isotope 16

Input:  output_files/{year}_{month}_H2O{iso}_samples.txt
Output: output_files/{year}_{month}_H2O{iso}_vexp.txt
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn import ALL_MONTHS  # noqa: E402


def aggregate(path):
    """Return (index, mean, sigma) arrays for one month.

    The samples file has one row per (sample, spectrum). Rows are grouped by
    spectrum index rather than by position, so a run that was interrupted
    part-way through a sample still aggregates correctly -- only the number of
    contributing samples varies.
    """
    sample, index, vexp = np.loadtxt(path, unpack=True)
    spectra = np.unique(index).astype(int)

    means, sigmas, counts = [], [], []
    for spectrum in spectra:
        values = vexp[index == spectrum]
        means.append(np.nanmean(values))
        sigmas.append(np.nanstd(values))
        counts.append(len(values))

    n_samples = len(np.unique(sample))
    if min(counts) != max(counts):
        print(f"  warning: uneven sampling, {min(counts)}-{max(counts)} "
              f"values per spectrum across {n_samples} samples")
    if n_samples < 2:
        print("  warning: only one sample present, so every sigma is 0. "
              "Run train_inverse_nn.py in bootstrap mode to get real errors.")

    return spectra, np.asarray(means), np.asarray(sigmas), n_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--isotope", choices=["16", "18"], default="16")
    parser.add_argument("--months", nargs="+", default=ALL_MONTHS, metavar="YYYY-Mon")
    parser.add_argument("--outdir", default="output_files")
    args = parser.parse_args()

    for month in args.months:
        year, month_name = month.split("-")
        stem = f"{year}_{month_name}_H2O{args.isotope}"
        in_path = os.path.join(args.outdir, f"{stem}_samples.txt")
        if not os.path.exists(in_path):
            print(f"{month}: skipped, {in_path} not found")
            continue

        print(f"{month}:")
        spectra, means, sigmas, n_samples = aggregate(in_path)

        out_path = os.path.join(args.outdir, f"{stem}_vexp.txt")
        with open(out_path, "w") as fh:
            fh.write("# INDEX\tVEXP\tSIGMA\n")
            for spectrum, mean, sigma in zip(spectra, means, sigmas):
                fh.write("%.0f\t%.3f\t%.3f\n" % (spectrum, mean, sigma))

        print(f"  {len(spectra)} spectra from {n_samples} samples, "
              f"median sigma {np.median(sigmas) * 1000:.0f} m/s -> {out_path}")


if __name__ == "__main__":
    main()
