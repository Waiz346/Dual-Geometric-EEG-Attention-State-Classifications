import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.io import savemat
import preprocessing_eda as eda
import eda_pipeline as regen


class CorrectedEDAIntegrityTests(unittest.TestCase):
    def test_channel_contract_matches_frozen_experiment(self):
        settings = regen.assert_experiment_alignment()
        self.assertEqual(settings['fs'], eda.FS)
        self.assertEqual(settings['window_sec'] * eda.FS, eda.WINDOW)
        self.assertEqual(settings['step_sec'] * eda.FS, eda.STEP)
        self.assertEqual(tuple(eda.CHANNELS), (4, 5, 8, 9, 10, 11, 16))
        self.assertTrue(all(n.startswith('ED_') for n in eda.CHANNEL_NAMES))

    def test_matlab_loader_preserves_exact_source_columns_both_orientations(self):
        raw = np.arange(2500, dtype=float).reshape(100, 25)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'eeg_record3.mat'
            for values in [raw, raw.T]:
                savemat(path, {'o': {'data': values}})
                np.testing.assert_array_equal(eda.load_record(path), raw[:, [4, 5, 8, 9, 10, 11, 16]])
            savemat(path, {'o': {'data': raw[:, :24]}})
            with self.assertRaisesRegex(ValueError, 'shape'):
                eda.load_record(path)

    def test_nonfinite_selected_fields_fail_instead_of_silent_imputation(self):
        raw = np.zeros((100, 25)); raw[20, 16] = np.nan
        with patch.object(eda, 'load_raw_matrix', return_value=raw):
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                eda.load_record('unused.mat')

    def test_primary_duration_rule_is_not_an_assumption_about_record_28(self):
        self.assertFalse(eda.included_primary(1, 4000 * eda.FS))
        self.assertFalse(eda.included_primary(3, 1799 * eda.FS))
        self.assertTrue(eda.included_primary(3, 1800 * eda.FS))
        self.assertTrue(eda.included_primary(28, 1800 * eda.FS))

    def test_legacy_and_wrong_signature_caches_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'descriptors.npz'
            with patch.object(eda, 'descriptor_signature', return_value='current'):
                for content in [{}, {'signature': np.asarray('old')}]:
                    np.savez(path, records=np.asarray(sorted(eda.EXPECTED_ANALYSIS_RECORD_IDS)), **content)
                    with self.assertRaisesRegex(ValueError, 'Legacy or mismatched'):
                        eda.extract_eda_descriptors(cache_path=path)

    def test_cache_signature_changes_with_raw_bytes_and_channels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'eeg_record3.mat'; path.write_bytes(b'first')
            with patch.object(eda, 'list_records', return_value=[path]):
                first = eda.descriptor_signature(temp)
                path.write_bytes(b'changed')
                second = eda.descriptor_signature(temp)
                with patch.object(eda, 'CHANNELS', (5, 14, 6, 3, 4, 13, 11)):
                    third = eda.descriptor_signature(temp)
                self.assertNotEqual(first, second)
                self.assertNotEqual(second, third)

    def test_existing_results_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            sentinel = Path(temp) / 'old.png'; sentinel.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                regen.fresh_directory(Path(temp))
            self.assertEqual(sentinel.read_bytes(), b'keep')

    def test_disagreeing_counts_cannot_be_published_as_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / 'baseline').mkdir(); (root / 'signal').mkdir()
            (root / 'baseline/summary.json').write_text(json.dumps({'class_counts': {'Focused': 2, 'Unfocused': 1, 'Drowsy': 1}}))
            (root / 'signal/report_summary.json').write_text('{}')
            (root / 'signal/window_counts.csv').write_text('policy,step_sec,focused,unfocused,drowsy\nprimary_30min_minimum,2,1,1,1\n')
            with self.assertRaisesRegex(ValueError, 'class counts disagree'):
                regen.collect_measurements(root)


if __name__ == '__main__':
    unittest.main()
