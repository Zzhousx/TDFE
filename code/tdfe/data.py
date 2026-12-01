from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Corpus:
    name: str
    X: np.ndarray
    y: np.ndarray
    costs: np.ndarray | None
    axes: dict


@dataclass
class Fold:
    id: str
    corpus: str
    axis: str
    group: str
    target: np.ndarray
    source: np.ndarray


def load_corpora():
    directory = ROOT / 'data/prepared'
    sd = np.load(directory / 'sensodat.npz')
    ds = np.load(directory / 'deepscenario.npz')
    tr = np.load(directory / 'travel.npz')
    group = ds['group'].astype(str)
    axes = {
        'road': np.array([re.search(r'road(\d)', g).group(1) for g in group]),
        'environment': np.array([re.search(r'road\d-([a-z_]+)-scenarios', g).group(1) for g in group]),
        'strategy': np.array([g.split('/')[0] for g in group]),
        'reward': np.array([g.split('/')[1] for g in group]),
        'execution_index': np.array([str(int(re.search(r'/(\d+)_scenario_', s).group(1)) // 5) for s in ds['scenario_id']])}
    return {
        'SD': Corpus('SD', sd['X_spec'].astype(float), sd['y'].astype(int), sd['duration_s'],
                     {'campaign': sd['group'], 'generator': np.array([{0:'ambiegen',1:'frenetic',2:'freneticV'}[int(g)] for g in sd['generator']])}),
        'DS': Corpus('DS', np.load(directory / 'deepscenario_features_clean.npz')['X'].astype(float), ds['y'].astype(int), None, axes),
        'TR': Corpus('TR', tr['X'], tr['y'].astype(int), np.load(directory / 'travel_duration_aligned.npz')['duration_s'],
                     {'generator':tr['gen'], 'configuration':tr['cfg'], 'experiment':tr['exp']})}



def make_folds(corpora):
    folds = []
    for name, corpus in corpora.items():
        for axis, groups in corpus.axes.items():
            for group in sorted(np.unique(groups)):
                target = np.flatnonzero(groups == group)
                if name == 'TR' and axis == 'experiment' and (len(target) < 50 or corpus.y[target].sum() < 5):
                    continue
                source = np.flatnonzero(groups != group)
                folds.append(Fold(f'{name}-{axis}-{group}', name, axis, str(group), target, source))
    for name, corpus in corpora.items():
        for seed in range(10):
            source, target = train_test_split(np.arange(len(corpus.y)), test_size=0.2,
                                              stratify=corpus.y, random_state=seed)
            folds.append(Fold(f'{name}-random-{seed}', name, 'random', str(seed),
                              np.sort(target), np.sort(source)))
    return folds
