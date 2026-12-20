"""Stage 6 (FakeNewsNet): candidate improvements of the stage-4 meta-learner, judged against stage 4.

Every variant is a set of component probabilities fed to the same cross-validated logistic meta-learner as
stage 4 (stack_v4.cv_meta: C and threshold chosen by 5-fold CV on validation). The variant used for each mode
(text / text+url) is the one with the best validation score; test is only read for the final report.

Components:
  * stage-4 components (stack_v4.fnn_components, without NOT_DEPLOYABLE ones);
  * <tag>_avg: probabilities of a transformer averaged over the seeds 42, 7, 2026 (reports/v4 + reports/seeds);
  * any new component saved as reports/v6/fakenewsnet_<tag>_{valid,test}.npy (column 0 = P(fake)),
    e.g. DeBERTa-v3 trained with: python -m fakenews.train_transformer ... --tag deberta --report-dir reports/v6
    ('url' in the tag marks a component that uses the link).

    python -m fakenews.stage6            # writes reports/v6/stage6_results.csv and stage6_summary.json
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .improve_v2 import ROOT, M, paired_ci
from .stack_v4 import fnn_components, cv_meta, logit, NOT_DEPLOYABLE
from .seed_variance import component, SEEDS
from .significance import mcnemar

OUT = ROOT / 'reports/v6'
SEED_TAGS = ['electra', 'rb_url']


def components():
    yva, yte, comps = fnn_components()
    comps = {n: c for n, c in comps.items() if not n.startswith(NOT_DEPLOYABLE)}
    for tag in SEED_TAGS:
        runs = [component(tag, s) for s in SEEDS]
        if all(r is not None for r in runs):
            comps[f'{tag}_avg'] = (np.mean([r[0] for r in runs], 0), np.mean([r[1] for r in runs], 0), 'url' in tag)
    for f in sorted(OUT.glob('fakenewsnet_*_valid.npy')):
        tag = f.name[len('fakenewsnet_'):-len('_valid.npy')]
        te = OUT / f'fakenewsnet_{tag}_test.npy'
        if te.exists():
            comps[tag] = (np.load(f)[:, 0], np.load(te)[:, 0], 'url' in tag)
    return yva, yte, comps


def fit_meta(yva, comps, names):
    Xva = np.column_stack([logit(comps[n][0]) for n in names]); Xte = np.column_stack([logit(comps[n][1]) for n in names])
    f, C, t, _ = cv_meta(Xva, yva)
    m = LogisticRegression(C=C, max_iter=2000).fit(Xva, yva)
    p = m.predict_proba(Xte)[:, list(m.classes_).index('fake')]
    coef = dict(zip(names, np.round(m.coef_[0] * (1 if m.classes_[1] == 'fake' else -1), 3).tolist()))
    return f, np.where(p >= t, 'fake', 'real'), {'C': C, 'threshold': round(float(t), 2), 'coef_towards_fake': coef}


def variants(comps):
    """name -> (mode, component list). The stage-4 lists are taken from the deployed artifact."""
    v4 = joblib.load(ROOT / 'models/fakenewsnet_v4.joblib')['models']
    base = {'text': list(v4['text'].components), 'url': list(v4['domain'].components)}
    swap = lambda names: [f'{n}_avg' if f'{n}_avg' in comps else n for n in names]
    new = [n for n in comps if n not in base['url'] and not n.endswith('_avg')]
    out = {}
    for mode, names in base.items():
        out[f'{mode}: stage 4'] = (mode, names)
        out[f'{mode}: seed-averaged'] = (mode, swap(names))
        extra = [n for n in new if mode == 'url' or not comps[n][2]]
        if extra:
            out[f'{mode}: seed-averaged + new'] = (mode, swap(names) + extra)
            for n in extra:
                out[f'{mode}: seed-averaged + {n}'] = (mode, swap(names) + [n])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    yva, yte, comps = components()
    rows, preds = [], {}
    for name, (mode, names) in variants(comps).items():
        f, p, info = fit_meta(yva, comps, names)
        preds[name] = p
        rows.append({'variant': name, 'mode': mode, 'components': '+'.join(names), 'val_macro_f1_cv': round(f, 4), **M(yte, p, 'fake'), **info})
    for r in rows:
        ref = preds[f"{r['mode']}: stage 4"]
        n01, n10, pval = mcnemar(yte, ref, preds[r['variant']])
        r.update(delta_vs_stage4_pp=round(100 * (r['macro_f1'] - M(yte, ref)['macro_f1']), 2),
                 delta_95ci_pp=[round(100 * x, 2) for x in paired_ci(yte, ref, preds[r['variant']])],
                 mcnemar_p=round(pval, 4), only_stage4_wrong=n01, only_variant_wrong=n10)
    df = pd.DataFrame(rows)
    df.drop(columns=['coef_towards_fake']).to_csv(OUT / 'stage6_results.csv', index=False)
    chosen = {}
    for mode in ['text', 'url']:
        best = max((r for r in rows if r['mode'] == mode), key=lambda r: r['val_macro_f1_cv'])
        chosen[mode] = {k: best[k] for k in ['variant', 'components', 'val_macro_f1_cv', 'macro_f1', 'accuracy', 'fake_recall',
                                             'C', 'threshold', 'delta_vs_stage4_pp', 'delta_95ci_pp', 'mcnemar_p', 'coef_towards_fake']}
    json.dump({'selected_by_validation': chosen, 'runs': rows,
               'note': 'Variant chosen by 5-fold CV macro-F1 on validation; test read once. McNemar exact test vs the stage-4 stack of the same mode.'},
              open(OUT / 'stage6_summary.json', 'w'), indent=2, default=str)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(df[['variant', 'val_macro_f1_cv', 'macro_f1', 'delta_vs_stage4_pp', 'delta_95ci_pp', 'mcnemar_p']].to_string(index=False))
    print(json.dumps({m: {k: c[k] for k in ['variant', 'macro_f1', 'delta_vs_stage4_pp', 'mcnemar_p']} for m, c in chosen.items()}, indent=1))


if __name__ == '__main__':
    main()
