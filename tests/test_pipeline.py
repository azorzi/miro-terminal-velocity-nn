"""End-to-end test of the retrieval pipeline on miniature synthetic fixtures.

Runs the three production stages in sequence -- retrieve, aggregate, merge --
against a generated stand-in for the MIRO dataset, and checks the intermediate
file formats along the way. This is also the only automated check on the
reconstructed `miro_nn.miro_io.readNCavg` reader, since no real ``.nc`` file
survived with the scripts.

    python -m unittest tests.test_pipeline

Takes about a minute: it trains six small networks.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests import fixtures  # noqa: E402


def run(script, *args):
    """Invoke a pipeline script in a subprocess, as a user would."""
    result = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts", script), *args],
        capture_output=True, text=True, cwd=ROOT,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"{script} failed with code {result.returncode}\n"
            f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
        )
    return result.stdout


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="miro_nn_test_")
        cls.data = os.path.join(cls.tmp, "data")
        cls.out = os.path.join(cls.tmp, "output_files")
        cls.paths = fixtures.build(cls.data, n_train=40, n_spectra=8, seed=0)

        # Retrieve and aggregate both transitions; the merge step needs both.
        for iso in ("16", "18"):
            run("train_inverse_nn.py",
                "--isotope", iso,
                "--months", "2015-Aug",
                "--data-dir", cls.paths["miro_dir"],
                "--train-dir", cls.paths[f"train_{iso}"],
                "--reference-spectrum", cls.paths["reference"],
                "--outdir", cls.out,
                "--n-samples", "3", "--epochs", "20", "--seed", "1")
            run("aggregate_samples.py",
                "--isotope", iso, "--months", "2015-Aug", "--outdir", cls.out)

        cls.table = os.path.join(cls.out, "table.txt")
        run("write_velocity_table.py",
            "--months", "2015-Aug",
            "--data-dir", cls.paths["miro_dir"],
            "--outdir", cls.out, "--output", cls.table)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_reader_reconstruction(self):
        """The netCDF reader exposes the interface the pipeline depends on."""
        from miro_nn.miro_io import readNCavg

        obj = readNCavg(os.path.join(self.paths["miro_dir"], "2015-Aug.nc"))
        self.assertEqual(len(obj), 8)
        self.assertEqual(obj.y16.shape, (8, len(obj.x16)))
        self.assertEqual(obj.y18.shape, (8, len(obj.x18)))
        self.assertEqual(len(obj.date_dt), 8)
        self.assertEqual(len(obj.tdelta), 8)
        # 2015-08-01 is 12 days before the 2015-08-13 perihelion.
        self.assertAlmostEqual(float(obj.tdelta[0]), -11.5, delta=0.6)
        self.assertTrue(np.all(np.diff(obj.tdelta) > 0))

    def test_samples_file_format(self):
        for iso in ("16", "18"):
            path = os.path.join(self.out, f"2015_Aug_H2O{iso}_samples.txt")
            self.assertTrue(os.path.exists(path), path)
            sample, index, vexp = np.loadtxt(path, unpack=True)
            # 3 bootstrap samples x 8 spectra.
            self.assertEqual(len(sample), 24)
            self.assertEqual(sorted(set(sample)), [0.0, 1.0, 2.0])
            self.assertEqual(sorted(set(index)), [float(i) for i in range(8)])
            self.assertTrue(np.all(np.isfinite(vexp)))

    def test_aggregation_produces_nonzero_spread(self):
        """Bootstrap resampling must yield a real uncertainty, not zeros."""
        for iso in ("16", "18"):
            path = os.path.join(self.out, f"2015_Aug_H2O{iso}_vexp.txt")
            index, vexp, sigma = np.loadtxt(path, unpack=True)
            self.assertEqual(len(index), 8)
            self.assertTrue(np.all(sigma >= 0.0))
            self.assertGreater(np.max(sigma), 0.0,
                               "every sigma is zero: the bootstrap is not resampling")

    def test_merged_table(self):
        with open(self.table) as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]

        self.assertTrue(lines[0].startswith("#"))
        self.assertEqual(lines[0].split("\t")[1:],
                         ["TIME", "DELTA_T", "VEXP", "SIGMA", "FLAG", "LINE"])
        self.assertEqual(len(lines) - 1, 8)

        for line in lines[1:]:
            fields = line.split("\t")
            self.assertEqual(len(fields), 7, f"wrong column count: {line!r}")
            # The date must be its own field -- a missing separator once ran the
            # timestamp into the following column.
            self.assertIn("T", fields[1])
            self.assertIn(int(fields[5]), (1, 2, 3))
            self.assertIn(fields[6], ("16", "18"))
            float(fields[2])
            float(fields[3])
            float(fields[4])

    def test_flag_classification(self):
        """Flags follow the documented decision tree."""
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from write_velocity_table import classify

        # Strong, low-noise 18 line, transitions agreeing -> prefer 18, flag 1.
        v, s, flag, line = classify(-0.50, 0.01, -0.52, 0.02, area=6.0, noise=0.5)
        self.assertEqual((v, s, flag, line), (-0.52, 0.02, 1, "18"))

        # Same, but the transitions disagree -> still 18, downgraded to flag 2.
        _, _, flag, line = classify(-0.50, 0.01, -0.70, 0.02, area=6.0, noise=0.5)
        self.assertEqual((flag, line), (2, "18"))

        # Weak 18 line -> fall back to 16, flagged on its own scatter.
        for sigma16, expected in ((0.01, 1), (0.06, 2), (0.20, 3)):
            v, s, flag, line = classify(-0.50, sigma16, -0.52, 0.02,
                                        area=1.0, noise=0.1)
            self.assertEqual((v, s, flag, line), (-0.50, sigma16, expected, "16"))

        # A strong but noise-dominated 18 line must also fall back to 16.
        _, _, _, line = classify(-0.50, 0.01, -0.52, 0.02, area=6.0, noise=5.0)
        self.assertEqual(line, "16")


if __name__ == "__main__":
    unittest.main()
