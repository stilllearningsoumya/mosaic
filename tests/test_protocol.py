"""Small independent checks of evaluation and windowing conventions."""
import unittest

import numpy as np
import pandas as pd

from mosaic.evaluation import evaluate, match_counts
from mosaic.features import training_windows, transform
from mosaic.io import ticks
from mosaic.settings import ATTRIBUTES


class ProtocolTests(unittest.TestCase):
    def test_boundary_matching_is_one_to_one(self):
        self.assertEqual(match_counts([1., 2.], [1.4], 1.), dict(tp=1, fp=0, fn=1))
        self.assertEqual(match_counts([], [1.], 1.), dict(tp=0, fp=1, fn=0))
        self.assertEqual(match_counts([1.], [2.], 1.), dict(tp=1, fp=0, fn=0))

    def test_reference_endpoint_contributes_to_both_intervals(self):
        time = ['2020-01-01 00:00:00.000000', '2020-01-01 00:00:01.000000',
                '2020-01-01 00:00:02.000000']
        reference = pd.DataFrame([[time[0],time[1],*([0]*11)],
                                  [time[1],time[2],*([1]*11)]],columns=['start','end',*ATTRIBUTES])
        predicted = pd.DataFrame([[time[0],time[2],*([0]*11)]],columns=reference.columns)
        result = evaluate(reference,predicted,ticks(pd.Series(time)),[3])
        self.assertEqual(result['evaluated_sample_reference_pairs'],4)
        self.assertEqual(result['semantic_f1'],.5)

    def test_label_change_flushes_window_and_trailing_buffer_is_omitted(self):
        frame = pd.DataFrame({'time':['2020-01-01 00:00:00.000000',
                                     '2020-01-01 00:00:00.250000',
                                     '2020-01-01 00:00:00.500000',
                                     '2020-01-01 00:00:00.750000'],
                              'Class':[1,1,2,2]})
        self.assertEqual(training_windows(frame),[(0,2)])

    def test_grp_coordinates_are_independent_of_sample_grouping(self):
        x = np.arange(30,dtype=float).reshape(6,5)
        np.testing.assert_allclose(transform(x),np.vstack([transform(x[:2]),transform(x[2:])]),
                                   rtol=0,atol=1e-12)

    def test_small_sample_fallback_is_method_specific(self):
        x = np.arange(15,dtype=float).reshape(3,5)
        np.testing.assert_array_equal(transform(x,'pca'),x[:,:2])
        np.testing.assert_array_equal(transform(x,'umap'),x[:,:2])
        self.assertFalse(np.array_equal(transform(x,'grp'),x[:,:2]))


if __name__=='__main__':
    unittest.main()
