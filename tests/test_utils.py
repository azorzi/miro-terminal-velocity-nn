"""Unit tests for the numerical helpers.

    python -m unittest discover tests
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn import synthetic
from miro_nn.utils import (
    fwhm_window, line_area, line_noise, normalize_core, read_miro_2col, smooth_box,
)


class TestSmoothBox(unittest.TestCase):
    def test_preserves_length(self):
        y = np.random.default_rng(0).normal(size=57)
        for width in (1, 2, 3, 8, 20):
            self.assertEqual(len(smooth_box(y, width)), len(y))

    def test_constant_signal_is_unchanged(self):
        y = np.full(30, 4.2)
        np.testing.assert_allclose(smooth_box(y, 5), y)

    def test_edges_are_not_pulled_toward_zero(self):
        # A zero-padding implementation would drag the endpoints down; the
        # truncated window must keep them near the local level.
        y = np.full(30, 10.0)
        smoothed = smooth_box(y, 9)
        self.assertAlmostEqual(smoothed[0], 10.0)
        self.assertAlmostEqual(smoothed[-1], 10.0)

    def test_reduces_noise(self):
        rng = np.random.default_rng(1)
        y = np.zeros(500) + rng.normal(0, 1, 500)
        self.assertLess(np.std(smooth_box(y, 10)), np.std(y))

    def test_width_one_is_identity(self):
        y = np.arange(10.0)
        np.testing.assert_allclose(smooth_box(y, 1), y)


class TestFwhmWindow(unittest.TestCase):
    def test_brackets_a_gaussian_dip(self):
        x = np.linspace(-5, 5, 401)
        y = -np.exp(-0.5 * (x / 1.0) ** 2)
        lo, hi = fwhm_window(y, 0.5)
        # Half maximum of a unit-sigma Gaussian sits at |x| = 1.177.
        self.assertAlmostEqual(x[lo], -1.177, delta=0.1)
        self.assertAlmostEqual(x[hi], +1.177, delta=0.1)

    def test_window_contains_the_minimum(self):
        x = np.linspace(-3, 1, 171)
        rng = np.random.default_rng(2)
        for _ in range(20):
            _, y = synthetic.synthetic_spectrum(x, rng.uniform(-1.1, -0.2), rng)
            lo, hi = fwhm_window(y, 0.5)
            self.assertLessEqual(lo, int(np.argmin(y)))
            self.assertGreaterEqual(hi, int(np.argmin(y)))

    def test_falls_back_to_edges(self):
        # A monotonic ramp never rises by the required depth to the left of its
        # minimum, so the window must extend to the array edge rather than fail.
        y = np.linspace(0.0, 1.0, 50)
        lo, hi = fwhm_window(y, 0.5)
        self.assertEqual(lo, 0)
        self.assertGreater(hi, lo)

    def test_wider_fraction_gives_wider_window(self):
        x = np.linspace(-5, 5, 401)
        y = -np.exp(-0.5 * x**2)
        narrow = fwhm_window(y, 0.3)
        wide = fwhm_window(y, 0.8)
        self.assertLessEqual(wide[0], narrow[0])
        self.assertGreaterEqual(wide[1], narrow[1])


class TestNormalizeCore(unittest.TestCase):
    def test_range_and_masking(self):
        x = np.linspace(-3, 1, 171)
        y, _ = synthetic.synthetic_spectrum(x, -0.5, np.random.default_rng(3))
        lo, hi = fwhm_window(y, 0.5)
        out = normalize_core(y, lo, hi)

        self.assertEqual(len(out), len(y))
        self.assertGreaterEqual(out.min(), -1.0 - 1e-12)
        self.assertLessEqual(out.max(), 0.0 + 1e-12)
        np.testing.assert_array_equal(out[:lo], 0.0)
        np.testing.assert_array_equal(out[hi + 1:], 0.0)
        self.assertTrue(np.any(out[lo:hi + 1] != 0.0))

    def test_is_scale_invariant(self):
        # Doubling the line depth must not change the network input: absolute
        # intensity carries production rate, not velocity.
        x = np.linspace(-3, 1, 171)
        y, _ = synthetic.synthetic_spectrum(x, -0.5, np.random.default_rng(4))
        lo, hi = fwhm_window(y, 0.5)
        np.testing.assert_allclose(
            normalize_core(y, lo, hi), normalize_core(y * 2.0, lo, hi)
        )

    def test_rejects_flat_input(self):
        with self.assertRaises(ValueError):
            normalize_core(np.zeros(20), 0, 19)


class TestIntegration(unittest.TestCase):
    def test_line_area_of_a_triangle(self):
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 0.0])
        self.assertAlmostEqual(line_area(y, x), 4.0 / 3.0)  # Simpson is exact here

    def test_line_area_scales_with_depth(self):
        x = np.linspace(-5, 5, 201)
        y = np.exp(-0.5 * x**2)
        self.assertAlmostEqual(line_area(2 * y, x), 2 * line_area(y, x), places=6)

    def test_line_noise_recovers_sigma(self):
        rng = np.random.default_rng(5)
        y = rng.normal(0.0, 0.5, 4000)
        self.assertAlmostEqual(line_noise(y, 2000), 0.5, delta=0.05)


class TestReadMiro2Col(unittest.TestCase):
    def test_round_trip(self):
        import tempfile

        x16 = np.linspace(-3, 1, 40)
        x18 = np.linspace(-2, 1, 25)
        y16 = np.sin(x16) + 7.0   # nonzero first channel, to test baselining
        y18 = np.cos(x18) - 3.0

        with tempfile.NamedTemporaryFile("w", suffix=".data", delete=False) as fh:
            fh.write("# header\n")
            for a, b in zip(x16, y16):
                fh.write(f"{a} {b}\n")
            fh.write("\n")
            for a, b in zip(x18, y18):
                fh.write(f"{a} {b}\n")
            path = fh.name

        try:
            gx16, gy16, gx18, gy18 = read_miro_2col(path)
        finally:
            os.unlink(path)

        np.testing.assert_allclose(gx16, x16)
        np.testing.assert_allclose(gx18, x18)
        # Each block is returned baseline-subtracted.
        np.testing.assert_allclose(gy16, y16 - y16[0])
        np.testing.assert_allclose(gy18, y18 - y18[0])

    def test_rejects_single_block(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".data", delete=False) as fh:
            fh.write("# header\n1.0 2.0\n3.0 4.0\n")
            path = fh.name
        try:
            with self.assertRaises(ValueError):
                read_miro_2col(path)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
