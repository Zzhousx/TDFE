import gzip
import json
from pathlib import Path
import tempfile
import unittest

from tdfe.replay import Campaign, OfflineScheduler, count_metrics, replay, save_replay


class ReplayTests(unittest.TestCase):
    def campaign(self, labels):
        return Campaign([[i] for i in range(len(labels))], None,
                        [[0]], [0], None, ['a'], labels, None)

    def test_floor_ceiling_normalization_and_apfd(self):
        campaign = self.campaign([1, 1] + [0] * 18)
        result = count_metrics(campaign, list(range(20)))
        self.assertEqual(result['Recall@5'], 0.5)
        self.assertEqual(result['Ceiling@5'], 0.5)
        self.assertEqual(result['NormalizedRecall@5'], 1)
        self.assertEqual(result['Recall@10'], 1)
        self.assertAlmostEqual(result['APFD'], 0.95)
        self.assertEqual(result['TTFF'], 1)

    def test_no_failure_is_retained(self):
        result = count_metrics(self.campaign([0] * 20), list(range(20)))
        self.assertTrue(result['recall_excluded_zero_failures'])
        self.assertIsNone(result['Recall@10'])
        self.assertIsNone(result['APFD'])
        self.assertEqual(result['TTFF'], 21)

    def test_logging_and_no_overwrite(self):
        campaign = self.campaign([0, 1] * 10)
        result = replay(campaign, OfflineScheduler(range(20)), seed=7,
                        config={'method': 'synthetic'}, git_commit='unit-test', b=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'synthetic.json.gz'
            save_replay(result, path)
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                restored = json.load(stream)
            self.assertEqual(restored['order'], list(range(20)))
            self.assertEqual(restored['seed'], 7)
            self.assertEqual(len(restored['config_hash']), 64)
            self.assertEqual(len(restored['round_seconds']), 7)
            with self.assertRaises(FileExistsError):
                save_replay(result, path)

    def test_missing_commit_blocks_runs(self):
        with self.assertRaises(ValueError):
            replay(self.campaign([0, 1]), OfflineScheduler(range(2)), seed=0,
                   config={}, git_commit=None)


if __name__ == '__main__':
    unittest.main()
