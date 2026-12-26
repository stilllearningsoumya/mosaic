"""Checks that output isolation and cached-run verification cannot silently fail."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mosaic.analysis import summarize_seeds
from mosaic.features import transform
from mosaic.io import safe_output, sha256, implementation_fingerprint
from mosaic.suite import verify_completed, verify_arm_completed
from mosaic.probe import PROTOCOL


class ReproducibilityTests(unittest.TestCase):
    def test_output_cannot_be_under_repository_or_input(self):
        repository=Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):safe_output(repository/'outputs')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaises(ValueError):safe_output(root/'data/outputs',root/'data')
            with self.assertRaises(ValueError):safe_output(root,root/'data')
            self.assertEqual(safe_output(root/'outputs',root/'data'),(root/'outputs').resolve())

    def test_cached_run_rejects_changed_predictions_and_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);expected={'method':'grp','projection_seed':42}
            (root/'configuration.json').write_text(json.dumps(expected))
            prediction=root/'predictions.csv';prediction.write_text('prediction\n1\n')
            completion={'complete':True,'artifacts':{'predictions.csv':sha256(prediction)}}
            (root/'completion.json').write_text(json.dumps(completion))
            verify_completed(root,expected)
            with self.assertRaises(ValueError):verify_completed(root,{'method':'pca'})
            prediction.write_text('prediction\n0\n')
            with self.assertRaises(ValueError):verify_completed(root,expected)

    def test_seed_variability_uses_sample_standard_deviation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);runs=[]
            for seed,score in enumerate((.6,.7,.8)):
                run=root/f'run{seed}';run.mkdir();runs.append(run)
                (run/'summary.json').write_text(json.dumps(dict(projection_seed=seed,forest_seed=seed,
                    activities=2,mean_activity_micro_f1=score)))
            result=summarize_seeds(runs,root/'analysis')
            self.assertAlmostEqual(result['mean'],.7)
            self.assertAlmostEqual(result['sample_standard_deviation'],.1)

    def test_arm_cache_rejects_stale_protocol_code_and_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);run=root/'source';run.mkdir()
            (run/'completion.json').write_text('{"complete": true}')
            runs={'grp':run};output=root/'arm';output.mkdir()
            (output/'predictions.csv').write_text('truth,grp\n0,0\n')
            summary=dict(input_manifests={'grp':sha256(run/'completion.json')},
                         resamples=10000,bootstrap_seed=20261205,protocol=PROTOCOL,
                         implementation_sha256=implementation_fingerprint())
            def write_summary(value):
                (output/'summary.json').write_text(json.dumps(value))
                (output/'completion.json').write_text(json.dumps(dict(complete=True,files={
                    name:sha256(output/name) for name in ('summary.json','predictions.csv')})))
            write_summary(summary)
            verify_arm_completed(output,runs,10000,20261205)
            for changed in ({'protocol':'old'}, {'implementation_sha256':'old'},
                            {'bootstrap_seed':0}, {'input_manifests':{}}):
                write_summary(dict(summary,**changed))
                with self.assertRaises(ValueError):verify_arm_completed(output,runs,10000,20261205)
            write_summary(summary)
            (output/'completion.json').write_text('{"complete": true, "files": {}}')
            with self.assertRaises(ValueError):verify_arm_completed(output,runs,10000,20261205)

    def test_small_sample_fallback_does_not_hide_unknown_method(self):
        with self.assertRaises(ValueError):transform(np.ones((2,5)),'typo')


if __name__=='__main__':
    unittest.main()
