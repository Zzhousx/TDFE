import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier


def make_gbdt(corpus, seed):
    params = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=seed)
    if corpus != 'TR':
        params.update(min_samples_leaf=40, l2_regularization=1.0,
                      early_stopping=True, validation_fraction=0.15)
    return HistGradientBoostingClassifier(**params)


def make_rf(seed):
    return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)


def probability(model, X):
    if len(model.classes_) == 1:
        return np.full(len(X), float(model.classes_[0] == 1))
    return model.predict_proba(X)[:, np.flatnonzero(model.classes_ == 1)[0]]
