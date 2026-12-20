"""'Model is not sure' zone for the deployed stage-4 FakeNewsNet stack.

A headline is marked uncertain when |P(fake) - threshold| < band. The band is chosen on VALIDATION only:
out-of-fold meta-learner probabilities (the deployed meta-learner was fitted on validation, so its in-sample
probabilities would look too confident), largest band that marks at most TARGET of validation as uncertain.
Test is read once, to report how much more accurate the confident answers are.

    python -m fakenews.uncertainty     # writes reports/reliability/uncertainty.json (read by the web app)
"""
import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from .improve_v2 import ROOT, M
from .stack_v4 import fnn_components, logit

OUT = ROOT / 'reports/reliability/uncertainty.json'
TARGET = .15
GRID = np.round(np.arange(.01, .31, .01), 2)


def choose_band(p, threshold, target=TARGET):
    """Largest band from GRID whose uncertain share on p stays <= target (0 if even the smallest exceeds it)."""
    ok = [w for w in GRID if (np.abs(p - threshold) < w).mean() <= target]
    return float(max(ok)) if ok else 0.


def split_report(y, p, threshold, band):
    unsure = np.abs(p - threshold) < band
    pred = np.where(p >= threshold, 'fake', 'real')
    part = lambda m: {'n': int(m.sum()), 'accuracy': round(float((pred[m] == y[m]).mean()), 4),
                      'macro_f1': round(M(y[m], pred[m])['macro_f1'], 4)} if m.any() else {'n': 0}
    return {'uncertain_share': round(float(unsure.mean()), 4), 'all': part(np.ones_like(unsure)),
            'confident': part(~unsure), 'uncertain': part(unsure)}


def main():
    yva, yte, comps = fnn_components()
    v4 = joblib.load(ROOT / 'models/fakenewsnet_v4.joblib')['models']
    res = {'target_uncertain_share_on_validation': TARGET,
           'rule': 'uncertain if |P(fake) - threshold| < band; band chosen on out-of-fold validation probabilities'}
    for kind, model in v4.items():
        Xva = np.column_stack([logit(comps[n][0]) for n in model.components])
        Xte = np.column_stack([logit(comps[n][1]) for n in model.components])
        oof = cross_val_predict(LogisticRegression(C=model.meta.C, max_iter=2000), Xva, yva, method='predict_proba',
                                cv=StratifiedKFold(5, shuffle=True, random_state=42))
        pva = oof[:, list(np.unique(yva)).index('fake')]
        pte = model.meta_proba(Xte)[:, 0]
        band = choose_band(pva, model.threshold)
        res[kind] = {'threshold': round(model.threshold, 4), 'band': band,
                     'validation_oof': split_report(yva, pva, model.threshold, band),
                     'test': split_report(yte, pte, model.threshold, band)}
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
