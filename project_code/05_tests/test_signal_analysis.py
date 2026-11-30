import unittest
import numpy as np
from scipy.signal import sosfilt, iirnotch, tf2sos
from signal_analysis import (
    FS, WINDOW, starts_for, safe_standardize, spd_distance, riemann_mean,
)


class SignalAnalysisTests(unittest.TestCase):
    def test_whole_window_boundaries(self):
        starts = starts_for(300 * FS, 2, end_sec=120)
        self.assertTrue(np.all(starts + WINDOW <= 120 * FS))
        self.assertEqual(len(starts), 53)
        evaluation = starts_for(300 * FS, 2, begin_sec=120)
        self.assertGreaterEqual(evaluation.min(), 120 * FS)
        self.assertEqual(len(starts_for(10 * FS, 2)), 0)

    def test_constant_coordinates_are_zero(self):
        result, mask = safe_standardize(np.array([[5., 7.]]), np.array([2., 3.]), np.array([0., 2.]))
        np.testing.assert_allclose(result, [[0., 2.]])
        self.assertEqual(mask.tolist(), [True, False])

    def test_riemann_mean_diagonal_analytic_solution(self):
        covs = np.array([np.diag([1., 4.]), np.diag([9., 16.])])
        np.testing.assert_allclose(riemann_mean(covs), np.diag([3., 8.]), atol=1e-7)
        self.assertAlmostEqual(spd_distance(covs[0], covs[0]), 0.)

    def test_notch_attenuates_50hz_preserves_10hz(self):
        t = np.arange(FS * 30) / FS
        sos = tf2sos(*iirnotch(50, 30, fs=FS))
        def ratio(hz):
            raw = np.sin(2*np.pi*hz*t)
            filtered = sosfilt(sos, raw)
            return np.std(filtered[FS*5:]) / np.std(raw[FS*5:])
        self.assertLess(ratio(50), .01)
        self.assertGreater(ratio(10), .99)

    def test_noncommuting_covariance_mean_residual(self):
        rng = np.random.default_rng(2026)
        covs = []
        for _ in range(12):
            rotation, _ = np.linalg.qr(rng.normal(size=(7, 7)))
            covs.append((rotation * np.geomspace(1, 1000, 7)) @ rotation.T)
        reference = riemann_mean(np.asarray(covs))
        d, v = np.linalg.eigh(reference)
        invroot = (v * (1/np.sqrt(d))) @ v.T
        residuals = []
        for cov in covs:
            e, u = np.linalg.eigh(invroot @ cov @ invroot)
            residuals.append((u * np.log(e)) @ u.T)
        self.assertLess(np.linalg.norm(np.mean(residuals, axis=0)), 1e-7)


if __name__ == '__main__':
    unittest.main()
