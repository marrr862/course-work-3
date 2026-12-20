"""Seed variance of the stage-4 transformer components and of the stage-4 stack on FakeNewsNet.

ELECTRA-base (headline) and RoBERTa-base (headline + URL words) were fine-tuned again with other seeds:

    for s in 7 2026; do
      python -m fakenews.train_transformer --dataset fakenewsnet --model google/electra-base-discriminator \
          --tag electra_s$s --seed $s --report-dir reports/seeds --model-dir models/seeds
      python -m fakenews.train_transformer --dataset fakenewsnet --model roberta-base --input url_title \
          --tag rb_url_s$s --seed $s --report-dir reports/seeds --model-dir models/seeds
    done
    python -m fakenews.seed_variance       # writes reports/seeds/seed_variance.csv and summary.json

For each seed the two components are swapped into the stage-4 meta-learner, which is re-selected on
validation exactly as in stack_v4 (5-fold CV over C, threshold); test is evaluated once per seed.
Other components (stage 1, stage-3 RoBERTa, TF-IDF LRs) are deterministic or kept fixed.
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .improve_v2 import ROOT, M, best_threshold
from .stack_v4 import fnn_components, cv_meta, logit, NOT_DEPLOYABLE, V4

OUT = ROOT / 'reports/seeds'
TAGS = ['electra', 'rb_url']
SEEDS = [42, 7, 2026]


def component(tag, seed):
    base = V4 / f'fakenewsnet_{tag}' if seed == 42 else OUT / f'fakenewsnet_{tag}_s{seed}'
    va, te = base.with_name(base.name + '_valid.npy'), base.with_name(base.name + '_test.npy')
    return (np.load(va)[:, 0], np.load(te)[:, 0]) if va.exists() and te.exists() else None


def meta(yva, yte, comps, names):
    Xva = np.column_stack([logit(comps[n][0]) for n in names]); Xte = np.column_stack([logit(comps[n][1]) for n in names])
    f, C, t, _ = cv_meta(Xva, yva)
    m = LogisticRegression(C=C, max_iter=2000).fit(Xva, yva)
    p = m.predict_proba(Xte)[:, list(m.classes_).index('fake')]
    return M(yte, np.where(p >= t, 'fake', 'real'), 'fake')


def summarise(df, by, metrics=('accuracy', 'macro_f1', 'fake_recall')):
    g = df.groupby(by)
    out = g[list(metrics)].agg(['mean', 'std', 'min', 'max']).round(4)
    out.columns = [f'{m}_{s}' for m, s in out.columns]
    return out.assign(n_seeds=g.size()).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    yva, yte, base = fnn_components()
    base = {n: c for n, c in base.items() if not n.startswith(NOT_DEPLOYABLE)}
    rows = []
    for seed in SEEDS:
        got = {t: component(t, seed) for t in TAGS}
        if any(v is None for v in got.values()):
            print('seed', seed, 'missing, skipped'); continue
        comps = dict(base)
        for t in TAGS:
            comps[t] = (*got[t], 'url' in t)
            th, _ = best_threshold(yva, got[t][0])
            rows.append({'model': f'{t} alone', 'seed': seed, **M(yte, np.where(got[t][1] >= th, 'fake', 'real'), 'fake')})
        text = [n for n, (_, _, u) in comps.items() if not u]
        rows.append({'model': 'stage4 text (stack)', 'seed': seed, **meta(yva, yte, comps, text)})
        rows.append({'model': 'stage4 text+url (stack)', 'seed': seed, **meta(yva, yte, comps, list(comps))})
    df = pd.DataFrame(rows); df.to_csv(OUT / 'seed_runs.csv', index=False)
    s = summarise(df, 'model'); s.to_csv(OUT / 'seed_variance.csv', index=False)
    hist = {}
    for t in TAGS:
        for seed in SEEDS:
            f = (V4 / f'fakenewsnet_{t}_history.json') if seed == 42 else (OUT / f'fakenewsnet_{t}_s{seed}_history.json')
            if f.exists():
                hist[f'{t} seed {seed}'] = [h['val_macro_f1'] for h in json.load(open(f))['history']]
    json.dump({'runs': rows, 'summary': s.to_dict('records'), 'validation_history': hist,
               'note': 'std is the sample standard deviation over seeds; seed 42 = the published run.'},
              open(OUT / 'summary.json', 'w'), indent=2)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(df.to_string(index=False)); print(s.to_string(index=False))


if __name__ == '__main__':
    main()
