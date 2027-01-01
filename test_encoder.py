import unittest
import numpy as np
from pclq import N, encode, polar
from check import decode
from projection import compress, verify, torch


class TestEncoder(unittest.TestCase):
    def test_involution(self):
        x = np.random.default_rng(6).integers(2, size=N, dtype="u1")
        np.testing.assert_array_equal(x, polar(polar(x)))

    def test_boundaries(self):
        for x in (
            np.zeros(N),
            np.ones(N),
            np.eye(128).flatten(),
            np.arange(N),
            np.arange(N) == 0,
            -1.0 * (np.arange(N) == 0),
        ):
            p, s, y = encode(x, 4)
            self.assertEqual(p.nbytes, 8192)
            np.testing.assert_array_equal(y, decode(p, s))
            self.assertLessEqual(np.linalg.norm(y - x), 0.2 * np.linalg.norm(x))

    def test_invalid(self):
        for x in (np.ones(1), np.full(N, np.nan), np.full(N, np.inf)):
            with self.assertRaises(ValueError):
                encode(x)
        for w in (0, 65):
            with self.assertRaises(ValueError):
                encode(np.zeros(N), w)

    def test_projection(self):
        w = torch.randn(256, 384, generator=torch.Generator().manual_seed(10))
        pd, y = compress(w, width=4)
        result = verify(pd, y, w)
        self.assertEqual(result["archive_rt_max_diff"], 0)
        self.assertLess(result["output_relative_rmse"], 0.09)
