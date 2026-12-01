import unittest
from pathlib import Path

import numpy as np
from tdfe.data import load_corpora, make_folds


class DataTests(unittest.TestCase):
    def test_frozen_counts_and_collision_free_folds(self):
        corpora=load_corpora()
        self.assertEqual({k:(len(v.y),int(v.y.sum())) for k,v in corpora.items()},
                         {'SD':(36006,13824),'DS':(33530,1050),'TR':(13956,776)})
        folds=make_folds(corpora)
        self.assertEqual(len({f.id for f in folds}),108)
        self.assertEqual(sum(f.axis == 'random' for f in folds),30)
        split_dir = Path(__file__).resolve().parents[2] / 'splits'
        files = {}
        for path in split_dir.glob('*.npz'):
            with np.load(path) as split:
                fold_id = str(split['id'])
            self.assertNotIn(fold_id, files)
            files[fold_id] = path
        self.assertEqual(set(files), {fold.id for fold in folds})
        for fold in folds:
            path = files[fold.id]
            with np.load(path) as split:
                self.assertEqual(str(split['id']), fold.id)
                np.testing.assert_array_equal(split['source'], fold.source)
                np.testing.assert_array_equal(split['target'], fold.target)
            self.assertFalse(set(fold.target)&set(fold.source))
            self.assertEqual(len(fold.target)+len(fold.source),len(corpora[fold.corpus].y))
        self.assertEqual(len([f for f in folds if f.corpus=='TR' and f.axis=='experiment']),34)


if __name__=='__main__':
    unittest.main()
