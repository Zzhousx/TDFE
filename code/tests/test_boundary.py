import copy
from dataclasses import FrozenInstanceError, replace
import random
import unittest

from tdfe.replay import Campaign, OfflineScheduler, RandomScheduler, replay, snapshot


def fixture(n=173):
    return Campaign([[i, i % 7] for i in range(n)], [i + 1 for i in range(n)],
                    [[0, 1], [2, 3]], [0, 1], [2, 5], ['a', 'b'],
                    [int(i % 9 == 0) for i in range(n)], [i + 2 for i in range(n)])


class FeedbackProbe:
    """Feedback probe for unit tests."""
    def select(self, state, rng):
        done = set(state.executed)
        remaining = [i for i in range(len(state.X_T)) if i not in done]
        if sum(state.y) % 2:
            remaining.reverse()
        return remaining[:state.b]


class BoundaryTests(unittest.TestCase):
    def test_hidden_fields_raise(self):
        state = snapshot(fixture())
        for name in ('y_T', 'c_T', 'campaign', '_campaign', 'hidden', '__dict__'):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                getattr(state, name)

    def test_state_is_read_only_and_observations_align(self):
        campaign = fixture()
        state = snapshot(campaign, (8, 2, 0))
        self.assertEqual(state.y, tuple(campaign.y_T[i] for i in (8, 2, 0)))
        self.assertEqual(state.c, tuple(campaign.c_T[i] for i in (8, 2, 0)))
        with self.assertRaises(FrozenInstanceError):
            state.b = 9
        with self.assertRaises(TypeError):
            state.X_T[0][0] = 9

    def test_permuted_hidden_truth_at_20_random_rounds(self):
        campaign = fixture(503)
        rng = random.Random(123)
        path = rng.sample(range(503), 503)
        rounds = rng.sample(range(101), 20)
        factories = (RandomScheduler, FeedbackProbe,
                     lambda: OfflineScheduler(range(503)))
        for factory in factories:
            for round_number in rounds:
                executed = tuple(path[:round_number * 5])
                hidden = path[round_number * 5:]
                permuted = rng.sample(hidden, len(hidden))
                labels, costs = list(campaign.y_T), list(campaign.c_T)
                for i, j in zip(hidden, permuted):
                    labels[i], costs[i] = campaign.y_T[j], campaign.c_T[j]
                altered = replace(campaign, y_T=labels, c_T=costs)
                first = snapshot(campaign, executed, 5, round_number)
                second = snapshot(altered, executed, 5, round_number)
                self.assertEqual(first, second)
                scheduler = factory()
                self.assertEqual(copy.deepcopy(scheduler).select(first, random.Random(19)),
                                 copy.deepcopy(scheduler).select(second, random.Random(19)))

    def test_final_orders_are_permutations(self):
        for scheduler in (RandomScheduler(), FeedbackProbe(), OfflineScheduler(range(173))):
            result = replay(fixture(), scheduler, seed=3, config={'synthetic': True},
                            git_commit='unit-test')
            self.assertEqual(sorted(result.order), list(range(173)))
            self.assertEqual(len(result.round_seconds), 4)

    def test_rejects_bad_batches(self):
        for batch in ([], [0, 0], [-1], [999], [True], list(range(51)), (0,)):
            class BadScheduler:
                def select(self, state, rng):
                    return batch
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                replay(fixture(), BadScheduler(), seed=0, config={}, git_commit='unit-test')

    def test_rejects_previously_executed_index(self):
        class Repeats:
            def select(self, state, rng):
                return [0]
        with self.assertRaises(ValueError):
            replay(fixture(), Repeats(), seed=0, config={}, git_commit='unit-test')

    def test_no_duration(self):
        campaign = replace(fixture(), chat_T=None, c_T=None, c_S=None)
        self.assertIsNone(snapshot(campaign, (0,)).c)
        self.assertEqual(len(replay(campaign, RandomScheduler(), seed=0, config={},
                                    git_commit='unit-test').order), 173)


if __name__ == '__main__':
    unittest.main()
