"""Replay and immutable scheduler state."""
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import time


def matrix(value):
    return tuple(tuple(row) for row in value)


def vector(value):
    return None if value is None else tuple(value)


@dataclass(frozen=True, slots=True)
class Campaign:
    X_T: tuple
    chat_T: tuple | None
    X_S: tuple
    y_S: tuple
    c_S: tuple | None
    groups_S: tuple
    y_T: tuple
    c_T: tuple | None

    def __post_init__(self):
        for name in ('X_T', 'X_S'):
            object.__setattr__(self, name, matrix(getattr(self, name)))
        for name in ('chat_T', 'y_S', 'c_S', 'groups_S', 'y_T', 'c_T'):
            object.__setattr__(self, name, vector(getattr(self, name)))
        n, ns = len(self.X_T), len(self.X_S)
        if len(self.y_T) != n or len(self.y_S) != ns or len(self.groups_S) != ns:
            raise ValueError('Feature, label and group lengths must agree')
        widths = {len(row) for row in self.X_T + self.X_S}
        if len(widths) > 1:
            raise ValueError('Feature widths must agree')
        for labels in (self.y_T, self.y_S):
            if any(y not in (0, 1) for y in labels):
                raise ValueError('Labels must be binary')
        for costs, length, positive in ((self.chat_T, n, True), (self.c_T, n, False), (self.c_S, ns, False)):
            if costs is not None and (len(costs) != length or any(
                    not math.isfinite(c) or c < 0 or (positive and c == 0) for c in costs)):
                raise ValueError('Costs must be aligned and finite; predictions positive, realized costs nonnegative')


@dataclass(frozen=True, slots=True)
class SchedulerState:
    X_T: tuple
    chat_T: tuple | None
    X_S: tuple
    y_S: tuple
    c_S: tuple | None
    groups_S: tuple
    executed: tuple
    y: tuple
    c: tuple | None
    b: int
    round: int


def snapshot(campaign, executed=(), b=50, round_number=0):
    executed = tuple(executed)
    n = len(campaign.X_T)
    if b <= 0 or len(set(executed)) != len(executed) or any(
            type(i) is not int or not 0 <= i < n for i in executed):
        raise ValueError('Invalid batch size or executed indices')
    return SchedulerState(
        campaign.X_T, campaign.chat_T, campaign.X_S, campaign.y_S,
        campaign.c_S, campaign.groups_S, executed,
        tuple(campaign.y_T[i] for i in executed),
        None if campaign.c_T is None else tuple(campaign.c_T[i] for i in executed),
        b, round_number)


class OfflineScheduler:
    def __init__(self, order):
        self.order = tuple(order)
        if any(type(i) is not int for i in self.order) or sorted(self.order) != list(range(len(self.order))):
            raise ValueError('Offline order must be a permutation')

    def select(self, state, rng):
        if len(self.order) != len(state.X_T):
            raise ValueError('Offline order has wrong length')
        done = set(state.executed)
        return [i for i in self.order if i not in done][:state.b]


class RandomScheduler:
    """B0 random permutation, consumed in batches with a persistent run RNG."""
    def select(self, state, rng):
        done = set(state.executed)
        remaining = [i for i in range(len(state.X_T)) if i not in done]
        return rng.sample(remaining, min(state.b, len(remaining)))


@dataclass(frozen=True, slots=True)
class ReplayResult:
    order: tuple
    round_seconds: tuple
    config_hash: str
    seed: int
    git_commit: str


def replay(campaign, scheduler, *, seed, config, git_commit, b=50):
    if not git_commit:
        raise ValueError('A recorded source digest is required for experiment runs')
    if b <= 0:
        raise ValueError('Batch size must be positive')
    effective_config = dict(config, batch_size=b)
    encoded = json.dumps(effective_config, sort_keys=True, separators=(',', ':'), allow_nan=False)
    config_hash = hashlib.sha256(encoded.encode()).hexdigest()
    rng = random.Random(seed)
    order, timings = [], []
    n = len(campaign.X_T)
    while len(order) < n:
        state = snapshot(campaign, order, b, len(timings))
        start = time.perf_counter()
        batch = scheduler.select(state, rng)
        timings.append(time.perf_counter() - start)
        if not isinstance(batch, list) or not 1 <= len(batch) <= min(b, n - len(order)):
            raise ValueError('Scheduler returned an empty, oversized or non-list batch')
        if any(type(i) is not int or not 0 <= i < n for i in batch):
            raise ValueError('Scheduler returned an invalid index')
        if len(set(batch)) != len(batch) or set(batch).intersection(order):
            raise ValueError('Scheduler repeated an index')
        order.extend(batch)
    if sorted(order) != list(range(n)):
        raise ValueError('Final order is not a permutation')
    return ReplayResult(tuple(order), tuple(timings), config_hash, seed, git_commit)


def save_replay(result, output):
    """Save order and all per-round timings together; never overwrite a run."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: getattr(result, name) for name in result.__dataclass_fields__}
    with gzip.open(output, 'xt', encoding='utf-8') as stream:
        json.dump(payload, stream, allow_nan=False)


def count_metrics(campaign, order):
    n, failures = len(campaign.y_T), sum(campaign.y_T)
    if n == 0 or sorted(order) != list(range(n)):
        raise ValueError('Metrics require a non-empty complete permutation')
    positions = [rank for rank, i in enumerate(order, 1) if campaign.y_T[i]]
    result = {'n': n, 'F': failures,
              'recall_excluded_zero_failures': failures == 0,
              'APFD': None if failures == 0 else 1 - sum(positions) / (n * failures) + 1 / (2 * n),
              'TTFF': positions[0] if positions else n + 1}
    for budget in (0.05, 0.1, 0.2):
        suffix = str(round(100 * budget))
        k = math.floor(budget * n)
        ceiling = None if failures == 0 else min(1, k / failures)
        recall = None if failures == 0 else sum(campaign.y_T[i] for i in order[:k]) / failures
        result['Ceiling@' + suffix] = ceiling
        result['Recall@' + suffix] = recall
        result['NormalizedRecall@' + suffix] = None if not ceiling else recall / ceiling
    return result
