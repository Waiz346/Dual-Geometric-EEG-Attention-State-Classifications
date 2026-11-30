"""Unit fixtures for reporting semantics; no generated fixture is experiment evidence."""
import unittest
import numpy as np
import objective_evaluation as report


class ObjectiveReportingTests(unittest.TestCase):
    def test_each_objective_requires_its_own_complete_definitive_runs(self):
        manifest={'config':{'smoke':False,'seeds':[2026,2027,2028]}}
        runs={key:{} for key in report.required_runs('objective_1')}
        result=report.coverage(manifest,runs)
        self.assertTrue(result['objective_1']['evaluation_complete'])
        self.assertEqual(result['objective_1']['available_definitive_fits'],45)
        self.assertFalse(result['objective_2']['evaluation_complete'])
        self.assertEqual(result['objective_2']['available_definitive_fits'],15)
        self.assertFalse(result['objective_3']['evaluation_complete'])
        runs={key:{} for key in report.required_runs('objective_3')}
        self.assertTrue(all(v['evaluation_complete'] for v in report.coverage(manifest,runs).values()))

    def test_smoke_cannot_complete_any_objective_even_with_all_keys(self):
        runs={key:{} for key in report.required_runs('objective_3')}
        for cfg in ({'smoke':True,'seeds':[2026,2027,2028]}, {'smoke':False,'seeds':[2026]}):
            self.assertFalse(any(v['evaluation_complete'] for v in report.coverage({'config':cfg},runs).values()))

    def test_confusion_summary_gives_participants_equal_weight(self):
        runs={}
        first=np.eye(3)*10
        second=np.roll(np.eye(3),1,axis=1)*1000
        for subject,matrix in ((1,first),(2,second)):
            for seed in report.SEEDS:
                runs['zero_calibration','fused_poincare',subject,seed]={
                    'metrics':{p:{'confusion_matrix':matrix.tolist()} for p in report.REGIMES}}
        result,rows=report.confusion_tables(runs,report.SEEDS)
        key='zero_calibration/fused_poincare/raw'
        rates=result['equal_participant'][key]['mean_row_proportions']
        np.testing.assert_allclose(rates,np.eye(3)*.5+np.roll(np.eye(3),1,axis=1)*.5)
        self.assertEqual(result['equal_participant'][key]['n_participants'],2)
        self.assertEqual(len(rows),54)

    def test_undefined_confusion_rows_are_not_fabricated_zeros(self):
        matrix=[[2,1,0],[0,0,0],[0,0,0]]
        runs={('zero_calibration','fused_poincare',1,seed):
              {'metrics':{p:{'confusion_matrix':matrix} for p in report.REGIMES}} for seed in report.SEEDS}
        result,_=report.confusion_tables(runs,report.SEEDS)
        summary=result['equal_participant']['zero_calibration/fused_poincare/raw']
        self.assertTrue(np.isnan(summary['mean_row_proportions'][1:]).all())
        self.assertTrue((summary['n_defined_participants'][1:]==0).all())

    def test_confusions_retain_each_session_and_seed_pairing(self):
        first, second = np.eye(3)*2, np.roll(np.eye(3),1,axis=1)*5
        def metrics(matrix):
            return {p:{'confusion_matrix':matrix.tolist()} for p in report.REGIMES}
        runs={('zero_calibration','fused_poincare',1,seed):
              {'metrics':metrics(first+second),'sessions':[
                  {'record_id':3,'metrics':metrics(first)},
                  {'record_id':4,'metrics':metrics(second)}]} for seed in report.SEEDS}
        result,rows=report.confusion_tables(runs,report.SEEDS)
        key='zero_calibration/fused_poincare/raw'
        np.testing.assert_array_equal(result['sessions'][key]['1']['3']['seed_mean_counts'],first)
        np.testing.assert_array_equal(result['sessions'][key]['1']['4']['seed_mean_counts'],second)
        self.assertEqual({row['record_id'] for row in rows if row['scope']=='session'},{3,4})
        self.assertEqual(len(rows),81)
        seed_rows=report.confusion_seed_rows(runs)
        self.assertEqual(len(seed_rows),243)
        self.assertEqual({row['seed'] for row in seed_rows},set(report.SEEDS))
        self.assertEqual(sum(row['count'] for row in seed_rows if row['record_id']==3 and row['seed']==2026 and row['regime']=='raw'),6)
        runs['zero_calibration','fused_poincare',1,2028]['sessions'].pop()
        with self.assertRaisesRegex(ValueError,'different recording sets'):
            report.confusion_tables(runs,report.SEEDS)

    def test_different_seed_class_support_is_rejected(self):
        runs={('zero_calibration','fused_poincare',1,seed):
              {'metrics':{p:{'confusion_matrix':(np.eye(3)*(seed-2025)).tolist()} for p in report.REGIMES}}
              for seed in report.SEEDS}
        with self.assertRaisesRegex(ValueError,'different class support'):
            report.confusion_tables(runs,report.SEEDS)

    def test_direct_retrospective_minus_causal_and_undefined_kappa(self):
        summary={'participant_summaries':{
            'calibrated/fused_poincare/retrospective_smoothed':{'participant_seed_means':{'1':{'macro_f1':.7,'kappa':None},'2':{'macro_f1':.5,'kappa':.4}}},
            'calibrated/fused_poincare/causal_smoothed':{'participant_seed_means':{'1':{'macro_f1':.6,'kappa':.3},'2':{'macro_f1':.6,'kappa':.5}}}}}
        contrast=report.participant_contrast(summary,'calibrated','fused_poincare','retrospective_smoothed','causal_smoothed','macro_f1')
        self.assertAlmostEqual(contrast['across_participant']['mean'],0)
        kappa=report.participant_contrast(summary,'calibrated','fused_poincare','retrospective_smoothed','causal_smoothed','kappa')
        self.assertIsNone(kappa['participant_differences']['1'])
        self.assertEqual(kappa['across_participant']['n_defined'],1)

    def test_latent_norms_and_ball_saturation_stay_separate_by_geometry(self):
        runs={}
        for model,norm,saturation in [('fused_euclidean',3.,None),('fused_poincare',.97,.1)]:
            for seed in report.SEEDS:
                runs['zero_calibration',model,1,seed]={'latent_stability':{
                    'embedding_norm_mean':norm,'embedding_norm_std':.05,
                    'boundary_saturation_rate_ge_0_99':saturation,'top_two_logit_margin_mean':.2}}
        seed_rows,means=report.latent_tables(runs,report.SEEDS)
        self.assertEqual(len(seed_rows),6)
        self.assertEqual(len(means),2)
        euclidean=next(row for row in means if row['model']=='fused_euclidean')
        self.assertIsNone(euclidean['boundary_saturation_rate_ge_0_99'])
        self.assertEqual(euclidean['embedding_norm_mean'],3.)
        second={**euclidean,'subject':2,'embedding_norm_mean':5.}
        summary=report.latent_summaries(means+[second])
        row=next(row for row in summary if row['model']=='fused_euclidean' and row['metric']=='embedding_norm_mean')
        self.assertEqual(row['mean'],4.)
        self.assertAlmostEqual(row['sample_sd'],np.sqrt(2))
        self.assertEqual(row['n_participants'],2)


if __name__ == '__main__':
    unittest.main()
