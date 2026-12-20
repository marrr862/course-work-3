"""McNemar tests between the FakeNewsNet models of all stages on the same test split.

Test predictions are rebuilt from the saved validation-selected artefacts (weights/thresholds exactly as
reported) and checked against the published macro-F1 before testing. McNemar's exact test compares the
error sets of two classifiers on the same items (b = only A wrong, c = only B wrong); Holm correction is
applied over the planned comparisons. Macro-F1 differences come with the paired bootstrap CI used elsewhere.

    python -m fakenews.significance        # writes reports/significance/
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from .improve_v2 import ROOT, M, paired_ci

OUT = ROOT / 'reports/significance'


def mcnemar(y, a, b):
    """Exact McNemar test. Returns b (only A wrong), c (only B wrong) and the two-sided p-value."""
    y, a, b = map(np.asarray, (y, a, b))
    ea, eb = a != y, b != y
    n01, n10 = int((ea & ~eb).sum()), int((~ea & eb).sum())
    p = binomtest(n01, n01 + n10, .5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


def holm(pvals):
    """Holm–Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
    return adj


def lab(p, t):
    return np.where(np.asarray(p) >= t, 'fake', 'real')


def collect_predictions():
    """Test predictions of every stage, in split-manifest test order, with the published macro-F1 to check."""
    from .stack_v4 import fnn_components, NOT_DEPLOYABLE
    from .social import stack
    man = pd.read_csv(ROOT / 'reports/fakenewsnet/split_manifest.csv')
    te = man[man.split == 'test'].reset_index(drop=True)
    by_id = lambda path, col: pd.read_csv(path).set_index('id')[col].loc[te.id].values
    P, expect = {}, {}
    P['S1 TF-IDF LR'] = by_id(ROOT / 'reports/fakenewsnet/test_predictions.csv', 'prediction'); expect['S1 TF-IDF LR'] = .7679
    P['S1+ MiniLM ensemble'] = by_id(ROOT / 'reports/v2/fakenewsnet_v2_test_predictions.csv', 'stage1_neural_ensemble')
    P['S2 text'] = by_id(ROOT / 'reports/v2/fakenewsnet_v2_test_predictions.csv', 'stack_neural+word+char'); expect['S2 text'] = .7982
    P['S2 domain'] = by_id(ROOT / 'reports/v2/fakenewsnet_v2_test_predictions.csv', 'stack_neural+word+char+domain'); expect['S2 domain'] = .8177

    yva, yte, comps = fnn_components()
    assert (yte == te.label.values).all()
    large, s1 = comps['roberta'][1], comps['stage1'][1]
    P['S3 text'] = lab(.4 * large + .5 * s1 + .1 * comps['lr_text'][1], .45); expect['S3 text'] = .8077
    P['S3 domain'] = lab(.2 * large + .2 * s1 + .6 * comps['lr_domain'][1], .54); expect['S3 domain'] = .8265
    P['S4 text'] = lab(np.load(ROOT / 'reports/v4/fakenewsnet_v4_text_test_fake_proba.npy'), .33); expect['S4 text'] = .809
    P['S4 text+url'] = lab(np.load(ROOT / 'reports/v4/fakenewsnet_v4_domain_test_fake_proba.npy'), .47); expect['S4 text+url'] = .8354

    v5 = pd.read_csv(ROOT / 'reports/v5/fakenewsnet_v5_test_predictions.csv').set_index('id').loc[te.id]
    P['S5 text+url+social'] = v5.pred_v5.values; expect['S5 text+url+social'] = .9236
    comps = {n: c for n, c in comps.items() if not n.startswith(NOT_DEPLOYABLE)}
    allc = {**comps, 'social_24h': (np.load(ROOT / 'reports/v5/fakenewsnet_social_24h_valid.npy'),
                                    np.load(ROOT / 'reports/v5/fakenewsnet_social_24h_test.npy'), False)}
    _, P['S5 text+url+social 24h'], _, _ = stack(yva, yte, allc, list(comps) + ['social_24h']); expect['S5 text+url+social 24h'] = .8967

    llm = ROOT / 'reports/llm/fakenewsnet_few_shot_test_score.npy'
    if llm.exists():
        P['LLM qwen3:8b few-shot'] = lab(1 / (1 + np.exp(-np.load(llm))), .20); expect['LLM qwen3:8b few-shot'] = .6378
    check = {k: {'expected': v, 'rebuilt': round(M(yte, P[k])['macro_f1'], 4)} for k, v in expect.items()}
    bad = {k: v for k, v in check.items() if abs(v['expected'] - v['rebuilt']) > 6e-4}
    if bad:
        raise SystemExit(f'rebuilt predictions do not match published metrics: {bad}')
    return yte, P, check


PLANNED = [('S1 TF-IDF LR', 'S1+ MiniLM ensemble'), ('S1+ MiniLM ensemble', 'S2 text'), ('S2 text', 'S3 text'),
           ('S3 text', 'S4 text'), ('S1 TF-IDF LR', 'S4 text'), ('S4 text', 'S2 domain'),
           ('S2 domain', 'S3 domain'), ('S3 domain', 'S4 text+url'), ('S2 domain', 'S4 text+url'), ('S4 text', 'S4 text+url'),
           ('S4 text+url', 'S5 text+url+social 24h'), ('S5 text+url+social 24h', 'S5 text+url+social'),
           ('S4 text+url', 'S5 text+url+social'), ('LLM qwen3:8b few-shot', 'S4 text'), ('LLM qwen3:8b few-shot', 'S1 TF-IDF LR')]


def figure(names, pmat, path):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7.5))
    shown = -np.log10(np.clip(pmat, 1e-30, 1))
    im = ax.imshow(shown, cmap='Blues', vmin=0, vmax=10)
    ax.set_xticks(range(len(names)), names, rotation=50, ha='right', fontsize=8); ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                p = pmat[i, j]
                ax.text(j, i, '<1e-4' if p < 1e-4 else f'{p:.3f}', ha='center', va='center', fontsize=6.5,
                        color='white' if shown[i, j] > 6 else 'black')
    fig.colorbar(im, ax=ax, label='-log10(p), McNemar exact')
    ax.set_title('FakeNewsNet test: pairwise McNemar p-values (uncorrected)')
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    y, P, check = collect_predictions()
    names = list(P)
    rows = []
    planned = [(a, b) for a, b in PLANNED if a in P and b in P]
    for a, b in planned:
        n01, n10, p = mcnemar(y, P[a], P[b])
        fa, fb = M(y, P[a])['macro_f1'], M(y, P[b])['macro_f1']
        rows.append({'A': a, 'B': b, 'macro_f1_A': fa, 'macro_f1_B': fb, 'delta_pp': round(100 * (fb - fa), 2),
                     'delta_95ci_pp': [round(100 * x, 2) for x in paired_ci(y, P[a], P[b])],
                     'only_A_wrong': n01, 'only_B_wrong': n10, 'p_value': p})
    adj = holm([r['p_value'] for r in rows])
    for r, q in zip(rows, adj):
        r['p_holm'] = float(q); r['significant_0.05'] = bool(q < .05)
    res = pd.DataFrame(rows); res.to_csv(OUT / 'mcnemar_planned.csv', index=False)
    pmat = np.ones((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i < j:
                pmat[i, j] = pmat[j, i] = mcnemar(y, P[a], P[b])[2]
    pd.DataFrame(pmat, index=names, columns=names).to_csv(OUT / 'mcnemar_pairwise_p.csv')
    figure(names, pmat, OUT / 'fig_mcnemar.png')
    json.dump({'rebuild_check': check, 'planned': rows,
               'note': 'McNemar exact (binomial) test on test-set errors; Holm correction over the planned comparisons. '
                       'Stage-5 rows use propagation features (see reports/v5_audit for the collection-artefact caveat).'},
              open(OUT / 'summary.json', 'w'), indent=2, ensure_ascii=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(res.drop(columns=['delta_95ci_pp']).to_string(index=False))


if __name__ == '__main__':
    main()
