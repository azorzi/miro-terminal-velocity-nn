"""Merge the two transitions into the final terminal-velocity table.

For each measured spectrum this picks whichever transition is more trustworthy
and assigns a quality flag:

* The o-H2(18)O line is preferred when it is strong enough to be well measured
  (line area > 4.5 K km/s) and not noise-dominated. Being optically thinner, it
  traces the Doppler shift more directly. Flag 1 when the two transitions agree
  to within 50 m/s, flag 2 when they do not.
* Otherwise the o-H2(16)O line is used, flagged 1, 2 or 3 as its retrieval
  scatter is below 50, below 75, or above 75 m/s.

    python scripts/write_velocity_table.py

Input:  output_files/{year}_{month}_H2O{16,18}_vexp.txt  and the monthly .nc
Output: output_files/table_data_vexp.txt

This one script replaces three near-duplicate drafts in the original code
(``big_table_NN.py``, ``plot_samples_NN 2.py``, ``write_data_table_NN 2.py``);
see docs/CHANGES.md.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn import ALL_MONTHS  # noqa: E402
from miro_nn.miro_io import readNCavg  # noqa: E402
from miro_nn.utils import line_area, line_noise  # noqa: E402

# Minimum o-H2(18)O line area for that transition to be preferred [K km/s].
AREA_THRESHOLD = 4.5
# Maximum disagreement between transitions still counted as consistent [km/s].
CONSISTENCY = 0.05
# Retrieval-scatter thresholds for the o-H2(16)O quality flags [km/s].
SIGMA_GOOD, SIGMA_FAIR = 0.05, 0.075


def classify(v16, sig16, v18, sig18, area, noise):
    """Choose the transition to quote and assign its quality flag.

    Returns
    -------
    velocity, sigma : float
    flag : int
        1 good, 2 acceptable, 3 poor.
    line : str
        Which transition was used, '16' or '18'.
    """
    if area > AREA_THRESHOLD and noise < area / 2.0:
        flag = 1 if abs(v16 - v18) <= CONSISTENCY else 2
        return v18, sig18, flag, "18"

    if sig16 <= SIGMA_GOOD:
        flag = 1
    elif sig16 <= SIGMA_FAIR:
        flag = 2
    else:
        flag = 3
    return v16, sig16, flag, "16"


def process_month(month, args, rows):
    year, month_name = month.split("-")
    paths = {
        iso: os.path.join(args.outdir, f"{year}_{month_name}_H2O{iso}_vexp.txt")
        for iso in ("16", "18")
    }
    nc_path = os.path.join(args.data_dir, f"{month}.nc")

    missing = [p for p in list(paths.values()) + [nc_path] if not os.path.exists(p)]
    if missing:
        print(f"{month}: skipped, missing {', '.join(os.path.basename(m) for m in missing)}")
        return

    index16, vexp16, sigma16 = np.loadtxt(paths["16"], unpack=True)
    index18, vexp18, sigma18 = np.loadtxt(paths["18"], unpack=True)
    if len(index16) != len(index18):
        print(f"{month}: skipped, {len(index16)} spectra for the 16 line but "
              f"{len(index18)} for the 18 line")
        return

    obj = readNCavg(nc_path)
    counts = {"16": 0, "18": 0}

    for i in range(len(index16)):
        area = line_area(obj.y18[i], obj.x18)
        noise = line_noise(obj.y18[i])
        velocity, sigma, flag, line = classify(
            vexp16[i], sigma16[i], vexp18[i], sigma18[i], area, noise
        )
        counts[line] += 1
        rows.append(
            "%.0f\t%s\t%.3f\t%.3f\t%.3f\t%.0f\t%s"
            % (index16[i], obj.date_dt[i], obj.tdelta[i], velocity, sigma, flag, line)
        )

    print(f"{month}: {len(index16)} spectra "
          f"({counts['18']} from the 18 line, {counts['16']} from the 16 line)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--months", nargs="+", default=ALL_MONTHS, metavar="YYYY-Mon")
    parser.add_argument("--data-dir", default="data/miro")
    parser.add_argument("--outdir", default="output_files")
    parser.add_argument("--output", default=None,
                        help="default: {outdir}/table_data_vexp.txt")
    args = parser.parse_args()

    rows = []
    for month in args.months:
        process_month(month, args, rows)

    if not rows:
        sys.exit("no months could be processed; nothing written")

    os.makedirs(args.outdir, exist_ok=True)
    out_path = args.output or os.path.join(args.outdir, "table_data_vexp.txt")
    with open(out_path, "w") as fh:
        fh.write("# INDEX\tTIME\tDELTA_T\tVEXP\tSIGMA\tFLAG\tLINE\n")
        fh.write("\n".join(rows) + "\n")

    print(f"\nWrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
