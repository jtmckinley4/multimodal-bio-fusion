"""Numerical invariants for the Stage 1 composition control."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from shared_code.analysis import residualize


class CompositionControlTests(unittest.TestCase):
    def test_redundant_frequencies_many_outputs(self):
        rng = np.random.default_rng(42)
        frequencies = rng.dirichlet(np.ones(64), size=201)
        # The last frequency is determined by the first 63 and the intercept.
        features = np.column_stack([frequencies, frequencies[:, :20], np.ones(201)])
        x = rng.normal(size=(201, 640)).astype(np.float32)
        design = np.column_stack([np.ones(201), frequencies[:, :-1]])
        q, _ = np.linalg.qr(design)
        expected = x - q @ (q.T @ x)
        for count in (1, 8):
            with self.subTest(threads=count), threadpool_limits(limits=count, user_api="blas"):
                actual = residualize(x, features)
                np.testing.assert_allclose(actual, expected, atol=1e-11)
                np.testing.assert_allclose(design.T @ actual, 0, atol=1e-10)
                np.testing.assert_allclose(residualize(actual, features), actual, atol=1e-11)

    def test_exact_fit_and_constant_columns(self):
        x = np.arange(12.0)
        f = np.column_stack([x, x * 3, np.ones_like(x)])
        np.testing.assert_allclose(residualize(x, f), np.zeros_like(x), atol=1e-12)
        np.testing.assert_allclose(residualize(x, f[:, 2:]), x - x.mean(), atol=1e-12)
        np.testing.assert_allclose(residualize(np.zeros((12, 3)), f), 0)

    def test_bad_inputs(self):
        for x, f in [([1, 2], [[0]]), ([1], [[np.inf]]), ([np.nan], [[0]])]:
            with self.assertRaises(ValueError):
                residualize(x, f)

    def test_rejects_incorrect_projection(self):
        # A corrupted non-unit basis leaves a fitted component behind.
        with patch("numpy.linalg.svd", return_value=(
                np.ones((3, 1)), np.ones(1), np.ones((1, 2)))):
            with self.assertRaisesRegex(FloatingPointError, "orthogonality"):
                residualize(np.ones(3), np.ones((3, 1)))
