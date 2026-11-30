"""Protocol regression tests; generated numeric fixtures are not experiment EEG."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import loso_training_pipeline as exp


class ProtocolTests(unittest.TestCase):
    def test_author_eeg_slots_convert_to_full_matrix_columns(self):
        # Author lists EEG slots 2,3,5,6,7,8,9,10,14 and excludes 5/10.
        # Data card places EEG slot 1 in MATLAB column 4 (three metadata fields).
        used_slots = [s for s in (2,3,5,6,7,8,9,10,14) if s not in (5,10)]
        self.assertEqual(exp.CHANNELS, tuple(s + 2 for s in used_slots))
        self.assertEqual(tuple(s + 1 for s in exp.CHANNELS), (5,6,9,10,11,12,17))
        self.assertNotIn(7, exp.CHANNELS)  # reference ED_T7
        self.assertNotIn(12, exp.CHANNELS)  # reference ED_T8

    def test_filter_is_causal_and_resets_between_records(self):
        samples = np.random.default_rng(22).normal(size=(1024,7))
        cfg = exp.Config()
        full, prefix = exp.filter_chain(samples, cfg), exp.filter_chain(samples[:512], cfg)
        for band in exp.BANDS:
            np.testing.assert_array_equal(full[band][:512], prefix[band])
            np.testing.assert_array_equal(full[band], exp.filter_chain(samples, cfg)[band])
        response = exp.filter_response(cfg)
        line = next(r for r in response if r['frequency_hz'] == 50.)
        self.assertLess(line['notch_gain'], 1e-10)

    def test_baseline_has_no_scored_raw_samples(self):
        cfg = exp.Config()
        starts = np.arange(0, 180*cfg.fs, 2*cfg.fs)
        baseline, scored = exp.window_roles(starts, cfg)
        self.assertEqual(starts[baseline][-1]/cfg.fs, 104)
        self.assertEqual((starts[baseline][-1]+1920)/cfg.fs, 119)
        self.assertEqual(starts[scored][0]/cfg.fs, 120)
        self.assertEqual((~baseline & ~scored).sum(), 7)
        self.assertLessEqual((starts[baseline]+1920).max(), starts[scored].min())

    def test_response_matches_configured_no_notch_filter(self):
        primary = exp.filter_response(exp.Config())
        without = exp.filter_response(exp.PROTOCOLS['no_notch'])
        self.assertTrue(all(row['notch_gain'] == 1. for row in without))
        np.testing.assert_array_equal([r['configured_gain'] for r in without],
                                      [r['broad_gain'] for r in without])
        a, b = [next(r for r in rows if r['frequency_hz'] == 50.) for rows in (primary, without)]
        self.assertLess(a['configured_gain'], 1e-10)
        self.assertAlmostEqual(b['configured_gain'], np.sqrt(.5), places=10)

    def test_exact_boundary_and_transition_semantics(self):
        cfg = exp.Config()
        baseline, scored = exp.window_roles(np.array([105, 106, 119, 120])*128, cfg)
        np.testing.assert_array_equal(baseline, [True, False, False, False])
        np.testing.assert_array_equal(scored, [False, False, False, True])
        np.testing.assert_array_equal(exp.protocol_labels([540, 541, 660, 1140, 1141, 1260]), [0, -1, 1, 1, -1, 2])

    def test_record_mapping_rejects_invalid_id(self):
        self.assertEqual(exp.record_subject_trial(28), (4, 7))
        self.assertEqual(exp.record_subject_trial(34), (5, 6))
        for rid in (0, -1, 35):
            with self.assertRaises(ValueError):
                exp.record_subject_trial(rid)

    def test_degenerate_amplitude_zero_and_denominator_safeguard(self):
        values = np.array([[8., 5., 1.]])
        result, bad = exp.safe_standardize(values, np.array([2., 1., 0.]), np.array([1e-9, 2., 1e-8]),
                                         denominator_addition=1e-8)
        np.testing.assert_array_equal(bad, [True, False, True])
        np.testing.assert_allclose(result, [[0., 4./(2.+1e-8), 0.]])
        with self.assertRaises(ValueError):
            exp.safe_standardize(np.array([np.nan]), np.zeros(1), np.ones(1))

    def test_smoothing_resets_at_transition_gap_and_record(self):
        predictions = np.array([0, 0, 1, 2, 2, 1])
        records = np.array([3, 3, 3, 3, 3, 4])
        starts = np.array([120, 122, 124, 660, 662, 664])*128
        causal = exp.smooth_predictions(predictions, records, starts, exp.Config())
        np.testing.assert_array_equal(causal, [0, 0, 0, 2, 2, 1])
        retro = exp.smooth_predictions(predictions, records, starts, exp.Config(), True)
        np.testing.assert_array_equal(retro, [0, 0, 0, 2, 2, 1])

    def test_past_only_smoothing_does_not_use_future(self):
        p = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0])
        times = (120+np.arange(9)*2)*128
        a = exp.smooth_predictions(p, np.ones(9), times, exp.Config())
        p[4:] = 2
        b = exp.smooth_predictions(p, np.ones(9), times, exp.Config())
        np.testing.assert_array_equal(a[:4], b[:4])

    def test_nonoverlap_uses_seconds_and_ties_lowest_class(self):
        cfg = exp.PROTOCOLS["nonoverlap"]
        metadata = exp.smoothing_metadata(cfg)
        self.assertEqual(metadata["causal_max_positions"], 2)
        self.assertEqual(metadata["retrospective_max_positions"], 1)
        p, r, t = np.array([2, 1, 2]), np.ones(3), np.array([120, 135, 150])*128
        np.testing.assert_array_equal(exp.smooth_predictions(p, r, t, cfg), [2, 1, 1])
        np.testing.assert_array_equal(exp.smooth_predictions(p, r, t, cfg, True), p)

    def test_declared_classes_and_undefined_kappa(self):
        result = exp.score([0, 0], [0, 0])
        self.assertEqual(result["macro_f1"], 1/3)
        self.assertIsNone(result["kappa"])
        self.assertEqual(result["class_counts"], [2, 0, 0])
        self.assertEqual(len(result["confusion_matrix"]), 3)
        self.assertIsNone(exp.seed_mean([.5, None, .6]))

    def test_early_stopping_and_earliest_minimum(self):
        cfg = replace(exp.Config(), patience=2)
        self.assertEqual(exp.epoch_selection([1., .9, .9, .9, .1], cfg), (2, 4))
        self.assertEqual(exp.epoch_selection([1., .9, .9-1e-6, .9-2e-6, .1], cfg), (4, 4))

    def test_stronger_branch_uses_only_all_seed_inner_results(self):
        seeds = [2026, 2027, 2028]
        cov = {s: {"selection": {"inner_validation_macro_f1": .5}, "outer_macro_f1": .99} for s in seeds}
        amp = {s: {"selection": {"inner_validation_macro_f1": .6}, "outer_macro_f1": .01} for s in seeds}
        self.assertEqual(exp.choose_stronger_branch(cov, amp, seeds)[0], "amplitude_only")
        self.assertEqual(exp.choose_stronger_branch(cov, cov, seeds)[0], "covariance_only")
        with self.assertRaises(ValueError):
            exp.choose_stronger_branch({2026: cov[2026]}, amp, seeds)


class GeometryAndLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        rng = np.random.default_rng(123)
        subjects = np.repeat(np.arange(1, 6), 9)
        matrices = rng.normal(size=(45, 4, 7, 7))
        covs = matrices @ matrices.swapaxes(-1, -2) + 5*np.eye(7)
        amps = rng.normal(size=(45, 4, 7))
        return exp.Descriptors(covs, amps, np.tile([0, 1, 2], 15), subjects, subjects*7-4, np.full(45, 120*128))

    def test_exact_parameter_counts_and_fused_initialisation(self):
        expected = {"amplitude_only": (5635, 1137), "covariance_only": (6147, 4833),
                    "fused_euclidean": (6659, 6659), "fused_poincare": (6659, 6659)}
        states = {}
        for name, (total, active) in expected.items():
            exp.set_seed(2026)
            model = exp.DualGeometricClassifier(**exp.MODELS[name])
            self.assertEqual(model.parameter_counts(), dict(registered=total, active=active))
            states[name] = exp.model_state_digest(model)
            self.assertAlmostEqual(float(torch.nn.functional.softplus(model.log_scale).detach()), 5., places=6)
        self.assertEqual(states["fused_euclidean"], states["fused_poincare"])

    def test_ball_distances_and_gradients(self):
        ball = exp.PoincareBall()
        x = torch.tensor([[0., 0.], [.2, .1]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[.3, 0.], [.1, .4]], dtype=torch.float64)
        np.testing.assert_allclose(ball.distance(x, y).detach(), ball.distance(y, x).detach(), atol=1e-10)
        self.assertAlmostEqual(float(ball.distance(x, y)[0].detach()), 2*np.arctanh(.3))
        ball.distance(x, y).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        projected = ball.expmap0(torch.full((2, 32), 100.))
        self.assertTrue(torch.all(projected.norm(dim=1) <= 1.-1e-5+1e-7))

    def test_heldout_values_cannot_change_training_transforms(self):
        data = self.fixture()
        train, val = np.flatnonzero(data.subjects <= 3), np.flatnonzero(data.subjects == 4)
        before = exp.fit_features(data, train, val, exp.Config())
        altered = replace(data, covs=data.covs.copy(), amps=data.amps.copy())
        altered.covs[data.subjects >= 4] *= 100
        altered.amps[data.subjects >= 4] += 1000
        after = exp.fit_features(altered, train, val, exp.Config())
        np.testing.assert_allclose(before[0], after[0], atol=1e-12)
        np.testing.assert_allclose(before[2], after[2], atol=1e-12)
        np.testing.assert_allclose(before[4]["tangent_references"], after[4]["tangent_references"], atol=1e-12)
        self.assertFalse(np.allclose(before[1], after[1]))
        with self.assertRaises(ValueError):
            exp.fit_features(data, train, train[:1], exp.Config())

    def test_inner_rotations_are_four_disjoint_partitions(self):
        data = self.fixture()
        rotations, final = exp.make_partitions(data, np.ones(45, bool), 5, exp.Config())
        self.assertEqual([r["validation_subject"] for r in rotations], [1, 2, 3, 4])
        for r in rotations:
            self.assertEqual(len(r["training_subjects"]), 3)
            self.assertNotIn(5, r["training_subjects"])
            self.assertNotIn(r["validation_subject"], r["training_subjects"])
        self.assertEqual(set(data.subjects[final[0]]), {1, 2, 3, 4})

    def test_calibration_never_uses_later_or_other_session_values(self):
        data = self.fixture()
        data.starts[:] = np.tile(np.array([0, 2, 4, 120, 122, 124, 660, 662, 1260])*128, 5)
        aligned, valid, audit, refs = exp.session_calibration(data, exp.Config())
        changed = replace(data, covs=data.covs.copy(), amps=data.amps.copy())
        changed.covs[data.starts >= 120*128] *= 20
        changed.amps[data.subjects == 5] += 99
        _, _, _, refs2 = exp.session_calibration(changed, exp.Config())
        np.testing.assert_allclose(refs["3"]["covariance"], refs2["3"]["covariance"])
        np.testing.assert_allclose(refs["3"]["amplitude_mean"], refs2["3"]["amplitude_mean"])
        self.assertTrue(valid.all())
        changed.starts[data.subjects == 5] = 120*128
        _, valid, audit, _ = exp.session_calibration(changed, exp.Config())
        self.assertFalse(valid[data.subjects == 5].any())
        self.assertTrue(valid[data.subjects != 5].all())

    def test_nonconverged_reference_is_not_silently_accepted(self):
        import warnings
        def unfinished(*args, **kwargs):
            warnings.warn('Convergence not reached', UserWarning)
            return np.eye(7)
        with patch.object(exp, 'gmean', side_effect=unfinished):
            with self.assertRaisesRegex(RuntimeError, 'did not converge'):
                exp.riemann_reference(np.eye(7)[None], exp.Config())

    def test_final_schedule_keeps_75_epoch_horizon(self):
        cfg = replace(exp.Config(), epochs=2)
        rng = np.random.default_rng(2)
        trainer = exp.Trainer(rng.normal(size=(96,112)).astype('float32'), rng.normal(size=(96,28)).astype('float32'),
                              np.tile([0,1,2], 32), 'fused_euclidean', 2026, cfg, torch.device('cpu'))
        first, second = trainer.train_epoch(), trainer.train_epoch()
        self.assertEqual(first['learning_rate'], cfg.lr)
        self.assertAlmostEqual(second['learning_rate'], cfg.min_lr + (cfg.lr-cfg.min_lr)*(1+np.cos(np.pi/75))/2)
        self.assertEqual(first['dropped_windows'], 32)

    def test_actual_selection_averages_four_participants_then_stops(self):
        cfg = replace(exp.Config(), epochs=10, patience=2)
        curves = [[.1,.2,.3,.4], [.1,.2,.3,.4], [.1,.2,.3,.4], [10.,1.,2.,3.]]
        rotations = [dict(validation_subject=i+1, training_subjects=[s for s in range(1,5) if s != i+1],
                          xs=None, xa=None, y=np.array([0,1,2]), xv=np.zeros((n,112)), av=np.zeros((n,28)), vy=np.zeros(n,dtype=int))
                     for i,n in enumerate([100,100,100,1])]
        constructed = []
        class FakeTrainer:
            def __init__(self, *args):
                self.index, self.epoch = len(constructed), -1
                self.model, self.initial_hash, self.weights = self, 'test', [1,1,1]
                constructed.append(self)
            def train_epoch(self):
                self.epoch += 1
                return {'learning_rate':cfg.lr}
        def predictions(model, xs, xa, cfg, device):
            return np.tile([curves[model.index][model.epoch],0,0], (len(xs),1)), None, None, None
        with patch.object(exp, 'Trainer', FakeTrainer), patch.object(exp, 'predict', side_effect=predictions), \
             patch.object(exp, 'unweighted_cross_entropy', side_effect=lambda logits, y: float(logits[0,0])):
            result = exp.select_epoch(rotations, 'fused_euclidean', 2026, 5, cfg, torch.device('cpu'))
        self.assertEqual(result['selected_epoch'], 2)
        self.assertEqual(result['stopping_epoch'], 4)
        np.testing.assert_allclose(result['aggregate_validation_losses'], [2.575,.4,.725,1.05])


class OutputTests(unittest.TestCase):
    def test_seed_averaging_keeps_five_independent_participants(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seeds = [2026, 2027, 2028]
            exp.write_json(root/'manifest.json', {'signature':'test', 'config':{'seeds':seeds, 'smoke':False}})
            for subject in range(1, 6):
                for j, seed in enumerate(seeds):
                    metrics = exp.score([0,1,2], [0,1,2])
                    metrics['macro_f1'] = subject/10 + (j-1)/100
                    run = dict(signature='test', condition='zero_calibration', model_name='amplitude_only',
                               held_out_subject=subject, seed=seed, evaluation_rows_sha256=str(subject),
                               metrics={p:metrics for p in exp.PREDICTION_TYPES}, sessions=[])
                    exp.write_json(root/'zero_calibration'/'amplitude_only'/f'seed_{seed}'/f'subject_{subject}'/'metrics.json', run)
            result = exp.aggregate_protocol(root)
            summary = result['participant_summaries']['zero_calibration/amplitude_only/raw']
            metric = summary['across_participant']['macro_f1']
            self.assertEqual(summary['n_participants'], 5)
            self.assertEqual(metric['n_defined'], 5)
            self.assertAlmostEqual(metric['mean'], .3)
            self.assertAlmostEqual(metric['sample_sd'], np.std([.1,.2,.3,.4,.5], ddof=1))
            self.assertFalse(result['complete'])
            # Change one seed's evaluated rows: this must not become a paired comparison.
            path = root/'zero_calibration'/'amplitude_only'/'seed_2028'/'subject_5'/'metrics.json'
            run = json.loads(path.read_text())
            run['evaluation_rows_sha256'] = 'different_windows'
            exp.write_json(path, run)
            with self.assertRaisesRegex(ValueError, 'Unpaired'):
                exp.aggregate_protocol(root)

    def test_json_never_emits_nan(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'metrics.json'
            exp.write_json(path, {'kappa': np.nan, 'x': np.array([1,2])})
            self.assertEqual(json.loads(path.read_text()), {'kappa': None, 'x': [1,2]})

    def test_empty_matrix_cannot_be_reported_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            exp.write_json(root/'manifest.json', {'signature':'test', 'config':{'seeds':[2026,2027,2028], 'smoke':False}})
            result = exp.aggregate_protocol(root)
            self.assertFalse(result['complete'])
            self.assertEqual(result['expected_final_fits'], 120)
            self.assertEqual(result['completed_final_fits'], 0)
            self.assertEqual(len(result['missing']), 120)


if __name__ == '__main__':
    unittest.main()
