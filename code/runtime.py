"""Shared paths and replay helpers."""
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from tdfe.data import ROOT
from tdfe.replay import Campaign, count_metrics, replay

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@lru_cache(maxsize=1)
def provenance():
    """Identify the shipped implementation without requiring Git metadata."""
    paths = sorted(ROOT.glob('*.py')) + sorted((ROOT/'tdfe').glob('*.py'))
    return hashlib.sha256(''.join(digest(path) for path in paths).encode()).hexdigest()

def notna(value):
    return value is not None and value == value

def campaign(corpus, fold, predicted=None):
    return Campaign(corpus.X[fold.target], predicted, corpus.X[fold.source], corpus.y[fold.source],
                    None if corpus.costs is None else corpus.costs[fold.source],
                    np.zeros(len(fold.source)) if fold.axis == 'random' else corpus.axes[fold.axis][fold.source],
                    corpus.y[fold.target], None if corpus.costs is None else corpus.costs[fold.target])


def sha_config(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def final_path(question, name):
    directory = ROOT / 'results' / question
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name
