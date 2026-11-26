"""Sanity tests: python -m unittest discover -s tests -v"""
import unittest

import numpy as np

from anc.paths import FS, primary_path, secondary_path
from anc.fxlms import identify_secondary_path, fxlms


class TestANC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.s = primary_path(), secondary_path()
        cls.s_hat, _ = identify_secondary_path(cls.s)

    def test_secondary_path_is_identified(self):
        err = np.sum((self.s_hat - self.s) ** 2) / np.sum(self.s ** 2)
        self.assertLess(10 * np.log10(err), -30)

    def test_secondary_path_is_faster_than_primary(self):
        # Feedforward ANC is only possible if the anti-noise can arrive in time.
        first = lambda h: int(np.argmax(np.abs(h) > 1e-3))
        self.assertLess(first(self.s), first(self.p))

    def test_pure_tone_is_cancelled(self):
        t = np.arange(4 * FS) / FS
        x = np.sin(2 * np.pi * 200 * t)
        r = fxlms(x, self.p, self.s, self.s_hat, mu=0.01, mic_noise=0.0, ref_noise=0.0)
        tail = slice(-FS, None)
        red = 10 * np.log10(np.mean(r["d"][tail] ** 2) / np.mean(r["e"][tail] ** 2))
        self.assertGreater(red, 30)

    def test_anc_off_means_ear_hears_passive_noise(self):
        x = np.random.default_rng(0).standard_normal(FS)
        r = fxlms(x, self.p, self.s, self.s_hat, enable_at=len(x), mic_noise=0.0, ref_noise=0.0)
        np.testing.assert_allclose(r["e"], r["d"], atol=1e-12)

    def test_wrong_polarity_model_diverges(self):
        # A sign-flipped secondary-path model (180 degree phase error) pushes the
        # filter the wrong way: the classic FxLMS failure.
        t = np.arange(3 * FS) / FS
        x = np.sin(2 * np.pi * 200 * t)
        r = fxlms(x, self.p, self.s, -self.s_hat, mu=0.05, mic_noise=0.0, ref_noise=0.0)
        self.assertTrue(r["diverged"])


if __name__ == "__main__":
    unittest.main()
