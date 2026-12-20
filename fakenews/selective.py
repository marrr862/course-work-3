"""Selective prediction ("not sure" label) for the PolitiFact 2026 RoBERTa model.

Reproduces reports/politifact2026_uncertain/selective.csv (the thesis abstain results) from the saved
probabilities reports/politifact2026/politifact2026_rb_meta_{valid,test}.npy; no retraining.
Thresholds are chosen on the validation split as confidence quantiles for a target coverage, then applied
to the test split. Adds 95% Wilson intervals for the accuracy among answered test claims.

    .venv/bin/python -m fakenews.selective
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'reports/politifact2026'
OUT = ROOT / 'reports/politifact2026_uncertain'
FALSE_SIDE = ('pants-fire', 'false', 'barely-true')
COVERAGES = (1.0, .8, .6, .5, .4, .3)


def wilson(k: int, n: int, level: float = .95) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return float('nan'), float('nan')
    z = norm.ppf(.5 + level / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    classes = np.array(json.loads((SRC / 'politifact2026_rb_meta_history.json').read_text())['classes'])
    manifest = pd.read_csv(SRC / 'split_manifest.csv')
    y_valid = manifest[manifest.split == 'valid'].label.to_numpy()
    y_test = manifest[manifest.split == 'test'].label.to_numpy()
    p_valid = np.load(SRC / 'politifact2026_rb_meta_valid.npy')
    p_test = np.load(SRC / 'politifact2026_rb_meta_test.npy')
    if len(p_valid) != len(y_valid) or len(p_test) != len(y_test):
        raise ValueError('saved probabilities do not match split_manifest.csv; rerun fakenews.politifact2026')
    return classes, p_valid, y_valid, p_test, y_test


def confidence_and_correct(task: str, classes: np.ndarray, p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if task == '6-class':
        return p.max(1), classes[p.argmax(1)] == y
    p_false = p[:, np.isin(classes, FALSE_SIDE)].sum(1)
    return np.maximum(p_false, 1 - p_false), (p_false >= .5) == np.isin(y, FALSE_SIDE)


def run() -> pd.DataFrame:
    classes, p_valid, y_valid, p_test, y_test = load()
    rows = []
    for task in ('6-class', '2-class'):
        conf_v, ok_v = confidence_and_correct(task, classes, p_valid, y_valid)
        conf_t, ok_t = confidence_and_correct(task, classes, p_test, y_test)
        for cov in COVERAGES:
            thr = float(np.quantile(conf_v, 1 - cov)) if cov < 1 else -1.0
            keep_t, keep_v = conf_t > thr, conf_v > thr
            k, n = int(ok_t[keep_t].sum()), int(keep_t.sum())
            lo, hi = wilson(k, n)
            rows.append(dict(task=task, target_cov=cov, threshold=round(thr, 3),
                             test_coverage=round(keep_t.mean() * 100, 1),
                             test_acc_answered=round(ok_t[keep_t].mean() * 100, 1), n=n,
                             valid_acc_answered=round(ok_v[keep_v].mean() * 100, 1),
                             wilson95_low=round(lo * 100, 1), wilson95_high=round(hi * 100, 1)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    df = run()
    df.to_csv(OUT / 'selective.csv', index=False)
    print(df.to_string(index=False))
