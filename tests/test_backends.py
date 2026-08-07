"""Tests for the interchangeable PyTorch / Keras backends.

The point of the backend layer is that the framework is an implementation
detail. These tests pin that down: each backend must satisfy the interface, be
reproducible under a seed, survive a save/load round trip, and -- most
importantly -- reach statistically equivalent accuracy on the same problem.
Backends whose framework is not installed are skipped, not failed.

    python -m unittest tests.test_backends
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miro_nn import synthetic
from miro_nn.backends import EXTENSIONS, available_backends, backend_for_path
from miro_nn.models import (
    build_forward_mlp, build_inverse_mlp, load_model, save_model, seed_everything,
)
from miro_nn.utils import fwhm_window, normalize_core

AVAILABLE = available_backends()


def make_problem(n_samples=500, seed=0):
    """A small windowed-spectrum regression task shared by these tests."""
    rng = np.random.default_rng(seed)
    x, clean, noisy, v_true = synthetic.make_dataset(n_samples, rng, noise=1.0)

    vectors = np.empty_like(noisy)
    for i in range(n_samples):
        window = fwhm_window(clean[i], 0.5)
        vectors[i] = normalize_core(noisy[i], *window)

    split = int(n_samples * 0.8)
    return (vectors[:split], v_true[:split], vectors[split:], v_true[split:])


class TestBackendAvailability(unittest.TestCase):
    def test_at_least_one_backend(self):
        self.assertTrue(AVAILABLE, "neither torch nor keras is installed")

    def test_extension_inference(self):
        self.assertEqual(backend_for_path("m.pt"), "torch")
        self.assertEqual(backend_for_path("m.pth"), "torch")
        self.assertEqual(backend_for_path("m.keras"), "keras")
        self.assertEqual(backend_for_path("m.h5"), "keras")
        with self.assertRaises(ValueError):
            backend_for_path("model.bin")

    def test_unknown_backend_rejected(self):
        with self.assertRaises(ValueError):
            build_inverse_mlp(n_input=8, backend="jax-by-hand")


class BackendContractMixin:
    """Shared contract every backend must satisfy."""

    backend = None

    def setUp(self):
        if self.backend not in AVAILABLE:
            self.skipTest(f"{self.backend} is not installed")
        self.tmp = tempfile.mkdtemp(prefix=f"miro_nn_{self.backend}_")

    def tearDown(self):
        shutil.rmtree(getattr(self, "tmp", ""), ignore_errors=True)

    def build(self, n_input=32, **kwargs):
        return build_inverse_mlp(n_input=n_input, backend=self.backend, **kwargs)

    def test_interface(self):
        model = self.build()
        for method in ("fit", "predict", "summary"):
            self.assertTrue(callable(getattr(model, method, None)),
                            f"{self.backend} model has no {method}()")

    def test_predict_shape(self):
        model = self.build(n_input=16)
        out = model.predict(np.zeros((7, 16), dtype=np.float32), verbose=0)
        self.assertEqual(np.asarray(out).shape, (7, 1))

    def test_forward_model_output_width(self):
        model = build_forward_mlp(n_input=12, n_output=25, backend=self.backend)
        out = model.predict(np.zeros((4, 12), dtype=np.float32), verbose=0)
        self.assertEqual(np.asarray(out).shape, (4, 25))

    def test_fit_reduces_loss(self):
        x_train, y_train, _, _ = make_problem(n_samples=300, seed=1)
        seed_everything(11, self.backend)
        model = self.build(n_input=x_train.shape[1])
        history = model.fit(x_train, y_train, epochs=40, batch_size=64, verbose=0)

        losses = history.history["loss"]
        self.assertEqual(len(losses), 40)
        self.assertLess(losses[-1], losses[0],
                        f"{self.backend}: loss did not decrease")
        self.assertTrue(np.all(np.isfinite(losses)))

    def test_seeding_is_reproducible(self):
        x_train, y_train, x_test, _ = make_problem(n_samples=300, seed=2)

        predictions = []
        for _ in range(2):
            seed_everything(1234, self.backend)
            model = self.build(n_input=x_train.shape[1])
            model.fit(x_train, y_train, epochs=15, batch_size=64, verbose=0)
            predictions.append(model.predict(x_test, verbose=0).ravel())

        np.testing.assert_allclose(predictions[0], predictions[1], rtol=1e-5,
                                   atol=1e-6)

    def test_save_load_round_trip(self):
        x_train, y_train, x_test, _ = make_problem(n_samples=300, seed=3)
        seed_everything(7, self.backend)
        model = self.build(n_input=x_train.shape[1])
        model.fit(x_train, y_train, epochs=15, batch_size=64, verbose=0)
        before = model.predict(x_test, verbose=0).ravel()

        path = os.path.join(self.tmp, "model" + EXTENSIONS[self.backend])
        save_model(model, path)
        self.assertTrue(os.path.exists(path))

        after = load_model(path).predict(x_test, verbose=0).ravel()
        np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-6)

    def test_save_refuses_to_clobber(self):
        model = self.build(n_input=8)
        path = os.path.join(self.tmp, "model" + EXTENSIONS[self.backend])
        save_model(model, path)
        with self.assertRaises(FileExistsError):
            save_model(model, path)
        save_model(model, path, overwrite=True)  # explicit opt-in is allowed

    def test_wrong_extension_is_rejected(self):
        """Saving through the other backend's extension must fail loudly."""
        other = "keras" if self.backend == "torch" else "torch"
        if other not in AVAILABLE:
            self.skipTest(f"{other} is not installed")
        model = self.build(n_input=8)
        path = os.path.join(self.tmp, "mismatched" + EXTENSIONS[other])
        with self.assertRaises(TypeError):
            save_model(model, path)

    def test_load_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_model(os.path.join(self.tmp, "absent" + EXTENSIONS[self.backend]))


class TestTorchBackend(BackendContractMixin, unittest.TestCase):
    backend = "torch"

    def test_parameter_count(self):
        """171 -> 28 -> 28 -> 1, matching the paper's four-layer network."""
        if "torch" not in AVAILABLE:
            self.skipTest("torch is not installed")
        model = build_inverse_mlp(n_input=171, backend="torch")
        expected = (171 * 28 + 28) + (28 * 28 + 28) + (28 * 1 + 1)
        self.assertEqual(model.count_params(), expected)

    def test_explicit_cpu_device(self):
        if "torch" not in AVAILABLE:
            self.skipTest("torch is not installed")
        model = build_inverse_mlp(n_input=8, backend="torch", device="cpu")
        self.assertEqual(model.device.type, "cpu")


class TestKerasBackend(BackendContractMixin, unittest.TestCase):
    backend = "keras"


class TestBackendsAgree(unittest.TestCase):
    """The two backends must solve the same problem about equally well."""

    @classmethod
    def setUpClass(cls):
        if len(AVAILABLE) < 2:
            raise unittest.SkipTest(
                f"need both backends installed, found {AVAILABLE}"
            )
        cls.x_train, cls.y_train, cls.x_test, cls.y_test = make_problem(
            n_samples=800, seed=42
        )

        cls.results = {}
        for backend in ("torch", "keras"):
            seed_everything(2021, backend)
            model = build_inverse_mlp(n_input=cls.x_train.shape[1], backend=backend)
            history = model.fit(cls.x_train, cls.y_train, epochs=120,
                                batch_size=64, verbose=0)
            predicted = model.predict(cls.x_test, verbose=0).ravel()
            cls.results[backend] = {
                "rmse": float(np.sqrt(np.mean((predicted - cls.y_test) ** 2))),
                "final_loss": float(history.history["loss"][-1]),
            }

    def test_parameter_counts_match(self):
        torch_model = build_inverse_mlp(n_input=171, backend="torch")
        keras_model = build_inverse_mlp(n_input=171, backend="keras")
        self.assertEqual(torch_model.count_params(), keras_model.count_params())

    def test_both_beat_a_trivial_predictor(self):
        """Both must do better than predicting the mean velocity."""
        baseline = float(np.sqrt(np.mean(
            (np.mean(self.y_train) - self.y_test) ** 2
        )))
        for backend, result in self.results.items():
            self.assertLess(result["rmse"], baseline * 0.6,
                            f"{backend} RMSE {result['rmse']:.4f} vs trivial "
                            f"baseline {baseline:.4f}")

    def test_accuracy_is_comparable(self):
        """Neither backend may be much worse than the other.

        The tolerance is deliberately loose: the two frameworks draw their
        initial weights and shuffle their batches from different generators, so
        run-to-run scatter is expected. What would fail here is a real porting
        error -- a wrong activation, a missing bias, a mismatched learning rate.
        """
        rmse = {b: r["rmse"] for b, r in self.results.items()}
        ratio = max(rmse.values()) / min(rmse.values())
        self.assertLess(ratio, 2.0,
                        f"backends disagree on accuracy: {rmse} (ratio {ratio:.2f})")


if __name__ == "__main__":
    unittest.main()
