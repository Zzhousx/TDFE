"""Run and compare the released SDC-Prioritizer entry on paired cost inputs."""
import argparse
import contextlib
import csv
import hashlib
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from multiprocessing.pool import ThreadPool
from multiprocessing import Pool
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cost import artifact_csv
from runtime import final_path

FIELDS = ('seed', 'generations', 'relation', 'permutation_index', 'full_order_changed', 'top10_membership_changed')
RELEASE = '3781a0ce77a941f4de0e0ef871f410d8b3e05043'
CHECKOUT_HASHES = {
    'testPrioritization/run.py': '640c8afb96bf0b6dd24a59731bd65270b6a1741035f8d383705e8e90e36993f8',
    'testPrioritization/problem/TestPrioritizationMultiObjectiveProblem.py': 'c6633cff519f4a99df61895ea2346e56857a3474083476d3a9c7d0e74192409d',
    'testPrioritization/crossover/PMX.py': 'bdeac3214f526f398119e2cde8edc81a40c5ea666f138468b9b662c9dfbde6c3',
    'testPrioritization/mutation/HybridMut.py': '11458220a71375eac1bf14528c449a02a8674ca5e1f52a137f457ae6989c201a',
}


def record(seed, generations, relation, index, baseline, perturbed):
    k = len(baseline) // 10
    return dict(seed=seed, generations=generations, relation=relation, permutation_index=index,
                full_order_changed=not np.array_equal(baseline, perturbed),
                top10_membership_changed=set(baseline[:k]) != set(perturbed[:k]))


def text_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def run_seed(job):
    seed, generations, repeats = job
    path = artifact_csv()
    checkout = path.parents[4]
    for relative, digest in CHECKOUT_HASHES.items():
        file = checkout / relative
        if text_digest(file) != digest:
            raise ValueError(f'{file} differs from released commit {RELEASE}')
    script = checkout / 'testPrioritization' / 'run.py'
    sys.path.insert(0, str(script.parent))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if not hasattr(matplotlib.cm, 'get_cmap'):
            matplotlib.cm.get_cmap = plt.get_cmap
        spec = spec_from_file_location('sdc_prioritizer_entry', script)
        entry = module_from_spec(spec)
        spec.loader.exec_module(entry)
        # Preserve the released evaluator with a pool that shares its module state.
        problem = import_module('problem.TestPrioritizationMultiObjectiveProblem')
        problem.mp = SimpleNamespace(Pool=ThreadPool)

        with path.open(encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            header = next(reader)
            original = list(reader)
        if text_digest(path) != '137197d253166c606298cd1a85ea21e84249689a38188428709e887417efcbb0':
            raise ValueError('The released dataset SHA-256 does not match')
        if len(original) != 1178 or sum(row[19] == 'unsafe' for row in original) != 312:
            raise ValueError('Expected the released 1,178-test artifact with 312 unsafe tests')

        with TemporaryDirectory() as temporary, threadpool_limits(limits=1):
            work = Path(temporary)

            def order(name, *, unit_cost=False, permutation=None, fields=()):
                rows = [row.copy() for row in original]
                if permutation is not None:
                    for dst, src in enumerate(permutation):
                        for field in fields:
                            rows[dst][field] = original[src][field]
                if unit_cost:
                    for row in rows:
                        row[18] = '1.0'
                infile = work / f'{name}.csv'
                with infile.open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(rows)
                random.seed(seed)
                np.random.seed(seed)
                with (work / 'entry.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log):
                    entry.main([str(infile), name, str(work), '100', str(generations)])
                plt.close('all')
                solution = (work / name / 'solution.txt').read_text(encoding='utf-8')
                result = np.array([int(token) for token in solution.split(',') if token.strip()])
                if not np.array_equal(np.sort(result), np.arange(len(original))):
                    raise ValueError(f'{name}: invalid released-entry permutation')
                return result

            actual = order('actual_base')
            constant = order('constant_base', unit_cost=True)
            rows = [record(seed, generations, 'MR0', None, actual, order('actual_repeat'))]
            for i in range(repeats):
                permutation = np.random.default_rng(10000 + seed + 100 * i).permutation(len(original))
                if i == 0:
                    label = order('label_only', permutation=permutation, fields=(19,))
                    rows.append(record(seed, generations, 'label_only_control', i, actual, label))
                joint = order(f'joint_{i}', permutation=permutation, fields=(16, 17, 18, 19))
                control = order(f'unit_joint_{i}', unit_cost=True, permutation=permutation, fields=(16, 17, 18, 19))
                rows.append(record(seed, generations, 'MR1_actual', i, actual, joint))
                rows.append(record(seed, generations, 'MR1_unit_cost_control', i, constant, control))
            return rows
    finally:
        sys.path.remove(str(script.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    jobs = [(seed, 200, 10) for seed in range(5)] + [(0, 2000, 1)]
    with Pool(args.workers, maxtasksperchild=1) as pool:
        results = pool.map(run_seed, jobs)
    with final_path('rq1_boundary', 'released_entry_boundary.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator='\n')
        writer.writeheader()
        for rows in results:
            writer.writerows(rows)


if __name__ == '__main__':
    main()
