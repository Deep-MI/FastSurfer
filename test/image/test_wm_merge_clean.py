import numpy as np

from CerebNet.datasets.wm_merge_clean import filling_unknown_labels


def test_filling_unknown_labels_takes_the_nearest_candidate():
    segmap = np.array([[[37, 37, 0, 0, 38, 38]]], dtype=np.int16)

    filled = filling_unknown_labels(segmap, segmap == 0, candidate_lbls=np.array([37, 38]))

    np.testing.assert_array_equal(filled, [[[37, 37, 37, 38, 38, 38]]])
