import unittest
import numpy as np
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch
from baseline_eda import tangent_coordinates
from baseline_eda import export_scaling


class TangentTests(unittest.TestCase):
    def test_descriptive_scaling_includes_fifth_participant(self):
        subjects = np.repeat(np.arange(1, 6), 2)
        covs = np.tile(np.eye(2), (10, 1, 1, 1))
        amps = np.ones((10, 1, 2))
        amps[subjects == 5, 0, 0] = 6
        with tempfile.TemporaryDirectory() as temp:
            with patch('baseline_eda.riemann_mean', return_value=np.eye(2)) as mean:
                export_scaling(covs, amps, subjects, Path(temp))
                self.assertEqual(len(mean.call_args.args[0]), 10)
            with (Path(temp) / 'scaling_by_participant_coordinate.csv').open() as f:
                rows = list(csv.DictReader(f))
            scaled = [r for r in rows if r['branch'] == 'amplitude' and r['stage'] == 'scaled']
            self.assertEqual({int(r['subject']) for r in scaled}, {1,2,3,4,5})
            self.assertTrue(all(r['nearzero_reference_std'] == 'True' and float(r['mean']) == 0 for r in scaled if r['coordinate'] == '1'))
            fifth = next(r for r in scaled if r['subject'] == '5' and r['coordinate'] == '0')
            self.assertAlmostEqual(float(fifth['mean']), 2.)

    def test_reference_maps_to_zero(self):
        ref = np.array([[3., .4], [.4, 2.]])
        np.testing.assert_allclose(tangent_coordinates(ref[None], ref), 0, atol=1e-12)

    def test_diagonal_log_map(self):
        result = tangent_coordinates(np.array([np.diag([np.e, np.e**2])]), np.eye(2))
        np.testing.assert_allclose(result, [[1, 0, 2]], atol=1e-12)

    def test_frobenius_norm_preserved(self):
        cov = np.array([[3., .5], [.5, 2.]])
        values = np.linalg.eigvalsh(cov)
        self.assertAlmostEqual(np.linalg.norm(tangent_coordinates(cov[None], np.eye(2))), np.linalg.norm(np.log(values)))

