"""Extra FakeNewsNet experiments: learning curve, robustness, component importance, cross-domain.

    python -m fakenews.extra_experiments            # all four, writes reports/extra/
    python -m fakenews.extra_experiments --only curve robust

* curve      - test macro-F1 vs. share of the training split (TF-IDF LR on the headline, with URL, and frozen
               MiniLM embeddings + LR); threshold chosen on validation; 3 random subsamples per share.
* robust     - deployed stage-1 TF-IDF LR and stage-4 models on perturbed test headlines (typos, word drop,
               truncation, lower case, no punctuation) and on the stage-4 text+URL model without the link.
* importance - linear SHAP of the deployed stage-4 meta-learners (coef * (x - validation mean)) and drop-one
               ablation in which the meta-learner is re-selected on validation without one component.
* cross      - train on one source (GossipCop / PolitiFact), test on the other.
Test data are used only for the final numbers; every choice is made on validation.
"""
import argparse
import json
import re
import numpy as np
import pandas as pd
import joblib
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .improve_v2 import ROOT, M, best_threshold, paired_ci

OUT = ROOT / 'reports/extra'
SHARES = [.05, .1, .25, .5, 1.0]
REPEATS = 3


# ---------- data and simple models ----------

def frames():
    """Train / valid / test frames of the published split, with the news URL."""
    from .stacking import domain, url_words
    man = pd.read_csv(ROOT / 'reports/fakenewsnet/split_manifest.csv')
    urls = pd.concat([pd.read_csv(ROOT / f'data/raw/fakenewsnet/{s}_{l}.csv', usecols=['id', 'news_url'])
                      for s in ['politifact', 'gossipcop'] for l in ['fake', 'real']]).drop_duplicates('id')
    df = man.merge(urls, on='id', how='left')
    df['urltext'] = df.news_url.map(url_words)
    df['domain'] = df.news_url.map(domain)
    return [df[df.split == s].reset_index(drop=True) for s in ['train', 'valid', 'test']]


class TfidfLR:
    """Word (1-2) + char_wb (2-5) TF-IDF of the headline, optionally URL words; balanced LR."""

    def __init__(self, use_url=False, C=3.0):
        self.use_url, self.C = use_url, C

    def _X(self, d, fit=False):
        parts = [(self.word, d.text), (self.char, d.text)] + ([(self.url, d.urltext)] if self.use_url else [])
        return sp.hstack([v.fit_transform(x) if fit else v.transform(x) for v, x in parts]).tocsr()

    def fit(self, d):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)
        self.url = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.lr = LogisticRegression(C=self.C, max_iter=4000, class_weight='balanced').fit(self._X(d, True), d.label)
        return self

    def fake_proba(self, d):
        return self.lr.predict_proba(self._X(d))[:, list(self.lr.classes_).index('fake')]


class EmbLR:
    """Logistic regression on frozen, precomputed MiniLM sentence embeddings (column 'emb')."""

    def fit(self, d):
        self.lr = LogisticRegression(C=3.0, max_iter=4000, class_weight='balanced').fit(np.stack(d.emb), d.label)
        return self

    def fake_proba(self, d):
        return self.lr.predict_proba(np.stack(d.emb))[:, list(self.lr.classes_).index('fake')]


def embeddings(tr, va, te):
    cache = OUT / 'minilm_embeddings.npz'
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if len(z['ids']) == len(tr) + len(va) + len(te):
            e = dict(zip(z['ids'], z['emb']))
            for d in (tr, va, te):
                d['emb'] = [e[i] for i in d.id]
            return
    from .advanced_models import embed
    for d in (tr, va, te):
        d['emb'] = list(embed(d.text.tolist()))
    ids = np.concatenate([d.id.values for d in (tr, va, te)])
    np.savez(cache, ids=ids, emb=np.stack([x for d in (tr, va, te) for x in d.emb]))


def fit_eval(model, tr, va, tests):
    """Fit, choose the threshold on validation, return {name: metrics} on each test frame."""
    model.fit(tr)
    t, _ = best_threshold(va.label.values, model.fake_proba(va))
    return t, {n: M(d.label.values, np.where(model.fake_proba(d) >= t, 'fake', 'real'), 'fake') for n, d in tests.items()}


MAKERS = {'TF-IDF LR (headline)': lambda: TfidfLR(False), 'TF-IDF LR (headline + URL)': lambda: TfidfLR(True),
          'MiniLM embeddings + LR (headline)': EmbLR}


# ---------- 1. learning curve ----------

def learning_curve(tr, va, te):
    rows = []
    for share in SHARES:
        for rep in range(1 if share == 1 else REPEATS):
            sub = tr if share == 1 else pd.concat([g.sample(frac=share, random_state=100 * rep + 7) for _, g in tr.groupby('label')])
            for name, make in MAKERS.items():
                _, res = fit_eval(make(), sub, va, {'test': te})
                rows.append({'model': name, 'share': share, 'n_train': len(sub), 'repeat': rep, **res['test']})
                print('curve', name, share, rep, round(res['test']['macro_f1'], 4), flush=True)
    df = pd.DataFrame(rows)
    agg = df.groupby(['model', 'share']).macro_f1.agg(['mean', 'std', 'count']).reset_index()
    agg['n_train'] = (agg.share * len(tr)).round().astype(int)
    return df, agg


# ---------- 2. robustness ----------

def _typos(text, rng, rate=.2):
    words = text.split()
    for i, w in enumerate(words):
        if len(w) > 3 and rng.random() < rate:
            j = rng.integers(0, len(w) - 1); words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return ' '.join(words)


def _drop(text, rng, rate=.2):
    words = text.split(); keep = [w for w in words if rng.random() >= rate]
    return ' '.join(keep or words[:1])


PERTURB = {
    'clean': lambda t, r: t,
    'typos (20% of words)': _typos,
    'word drop (20%)': _drop,
    'first half of headline': lambda t, r: ' '.join(t.split()[:max(1, (len(t.split()) + 1) // 2)]),
    'lower case': lambda t, r: t.lower(),
    'no punctuation': lambda t, r: re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', ' ', t)).strip(),
}


def perturb(texts, name, seed=42):
    rng = np.random.default_rng(seed)
    return [PERTURB[name](t, rng) for t in texts]


def stage4_components(model, texts, urls, chunk=256):
    return np.vstack([model.component_proba(texts[i:i + chunk], urls[i:i + chunk]) for i in range(0, len(texts), chunk)])


def robustness(te):
    from .stack_v4 import logit
    y = te.label.values
    s1 = joblib.load(ROOT / 'models/fakenewsnet.joblib')['model']
    v4 = joblib.load(ROOT / 'models/fakenewsnet_v4.joblib')['models']
    base = joblib.load(ROOT / 'reports/optimization/fakenewsnet/selected.joblib')['model']
    text_m, url_m = v4['text'], v4['domain'].set_base(base)
    idx = [url_m.components.index(c) for c in text_m.components]
    urls = te.news_url.fillna('').tolist()
    preds = {}

    def stack(P, m):
        return m.decide(m.meta_proba(logit(P)))
    for name in PERTURB:
        texts = perturb(te.text.tolist(), name)
        P = stage4_components(url_m, texts, urls)
        preds[('S1 TF-IDF LR', name)] = s1.predict(texts)
        preds[('S4 text', name)] = stack(P[:, idx], text_m)
        preds[('S4 text+url', name)] = stack(P, url_m)
        if name == 'clean':
            Pn = stage4_components(url_m, texts, [''] * len(texts))
            preds[('S4 text+url', 'link removed')] = stack(Pn, url_m)
        print('robust', name, {k[0]: round(M(y, v)['macro_f1'], 4) for k, v in preds.items() if k[1] == name}, flush=True)
    rows = []
    for (model, name), p in preds.items():
        clean = preds[(model, 'clean')]
        lo, hi = paired_ci(y, clean, p) if name != 'clean' else (0.0, 0.0)
        rows.append({'model': model, 'perturbation': name, **M(y, p, 'fake'),
                     'delta_pp': round(100 * (M(y, p)['macro_f1'] - M(y, clean)['macro_f1']), 2),
                     'delta_95ci_pp': f'[{100 * lo:.2f}, {100 * hi:.2f}]',
                     'changed_predictions': int((p != clean).sum())})
    return pd.DataFrame(rows)


# ---------- 3. component importance ----------

def importance():
    from .stack_v4 import fnn_components, cv_meta, logit
    yva, yte, comps = fnn_components()
    v4 = joblib.load(ROOT / 'models/fakenewsnet_v4.joblib')['models']
    shap_rows, abl_rows, check = [], [], {}
    for kind, m in v4.items():
        names = m.components
        Xva = np.column_stack([logit(comps[n][0]) for n in names]); Xte = np.column_stack([logit(comps[n][1]) for n in names])
        full = m.decide(m.meta_proba(Xte)); check[kind] = round(M(yte, full)['macro_f1'], 4)
        coef = m.meta.coef_[0] * (1 if m.meta.classes_[1] == 'fake' else -1)   # towards P(fake)
        phi = coef * (Xte - Xva.mean(0))
        share = np.abs(phi).mean(0) / np.abs(phi).mean(0).sum()
        for j, n in enumerate(names):
            shap_rows.append({'model': f'S4 {kind}', 'component': n, 'coef_towards_fake': round(float(coef[j]), 4),
                              'mean_abs_shap': round(float(np.abs(phi[:, j]).mean()), 4), 'share_%': round(100 * float(share[j]), 1)})

        def reselect(cols):
            _, C, t, _ = cv_meta(Xva[:, cols], yva)
            lr = LogisticRegression(C=C, max_iter=2000).fit(Xva[:, cols], yva)
            return np.where(lr.predict_proba(Xte[:, cols])[:, list(lr.classes_).index('fake')] >= t, 'fake', 'real')
        ref = reselect(list(range(len(names))))
        for j, n in enumerate(names):
            p = reselect([k for k in range(len(names)) if k != j]); lo, hi = paired_ci(yte, ref, p)
            abl_rows.append({'model': f'S4 {kind}', 'dropped': n, 'macro_f1_full': round(M(yte, ref)['macro_f1'], 4),
                             'macro_f1_without': round(M(yte, p)['macro_f1'], 4),
                             'delta_pp': round(100 * (M(yte, p)['macro_f1'] - M(yte, ref)['macro_f1']), 2),
                             'delta_95ci_pp': f'[{100 * lo:.2f}, {100 * hi:.2f}]'})
    return pd.DataFrame(shap_rows), pd.DataFrame(abl_rows), check


# ---------- 4. cross-domain ----------

def cross_domain(tr, va, te):
    allf = pd.concat([tr, va, te])
    rows = []
    for name, make in MAKERS.items():
        if 'URL' in name:
            continue   # the domain identifies the source, so URL features are meaningless across sources
        for train_src in ['gossipcop', 'politifact', 'both']:
            pick = (lambda d: d) if train_src == 'both' else (lambda d, s=train_src: d[d.source == s])
            tests = {f'{s} test': te[te.source == s] for s in ['gossipcop', 'politifact']}
            if train_src != 'both':
                other = 'politifact' if train_src == 'gossipcop' else 'gossipcop'
                tests[f'{other} all splits'] = allf[allf.source == other]
            t, res = fit_eval(make(), pick(tr), pick(va), tests)
            for test_name, r in res.items():
                rows.append({'model': name, 'train_on': train_src, 'test_on': test_name, 'n_test': len(tests[test_name]),
                             'threshold': t, 'in_domain': train_src in (test_name.split()[0], 'both'), **r})
            print('cross', name, train_src, {k: round(v['macro_f1'], 4) for k, v in res.items()}, flush=True)
    return pd.DataFrame(rows)


# ---------- figures ----------

def figures(curve, robust, shap):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if curve is not None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, g in curve.groupby('model'):
            ax.errorbar(g.n_train, 100 * g['mean'], yerr=100 * g['std'].fillna(0), marker='o', capsize=3, label=name)
        ax.set_xscale('log'); ax.set_xlabel('training headlines (log scale)'); ax.set_ylabel('test macro-F1, %')
        ax.set_title('FakeNewsNet: learning curve'); ax.grid(alpha=.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / 'fig_learning_curve.png', dpi=160); plt.close(fig)
    if robust is not None:
        piv = robust.pivot(index='perturbation', columns='model', values='macro_f1') * 100
        order = [p for p in list(PERTURB) + ['link removed'] if p in piv.index]
        ax = piv.loc[order].plot.barh(figsize=(8, 5)); ax.set_xlabel('test macro-F1, %'); ax.set_xlim(50, 90)
        ax.invert_yaxis(); ax.set_title('Robustness to headline perturbations'); ax.grid(axis='x', alpha=.3)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8, title='model')
        plt.tight_layout(); plt.savefig(OUT / 'fig_robustness.png', dpi=160); plt.close()
    if shap is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, (name, g) in zip(axes, shap.groupby('model')):
            g = g.sort_values('share_%'); ax.barh(g.component, g['share_%']); ax.set_title(name); ax.set_xlabel('share of mean |SHAP|, %')
        fig.tight_layout(); fig.savefig(OUT / 'fig_importance.png', dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=['curve', 'robust', 'importance', 'cross'])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    tr, va, te = frames()
    curve = robust = shap = None
    if 'curve' in a.only or 'cross' in a.only:
        embeddings(tr, va, te)
    if 'curve' in a.only:
        runs, curve = learning_curve(tr, va, te)
        runs.to_csv(OUT / 'learning_curve_runs.csv', index=False); curve.to_csv(OUT / 'learning_curve.csv', index=False)
        summary['learning_curve'] = curve.round(4).to_dict('records')
    if 'robust' in a.only:
        robust = robustness(te); robust.to_csv(OUT / 'robustness.csv', index=False)
        summary['robustness'] = robust[['model', 'perturbation', 'macro_f1', 'delta_pp', 'delta_95ci_pp']].round(4).to_dict('records')
    if 'importance' in a.only:
        shap, abl, check = importance()
        shap.to_csv(OUT / 'importance_shap.csv', index=False); abl.to_csv(OUT / 'importance_ablation.csv', index=False)
        summary.update(importance_shap=shap.to_dict('records'), importance_ablation=abl.to_dict('records'), importance_rebuild_check=check)
    if 'cross' in a.only:
        cross = cross_domain(tr, va, te); cross.to_csv(OUT / 'cross_domain.csv', index=False)
        summary['cross_domain'] = cross[['model', 'train_on', 'test_on', 'n_test', 'macro_f1']].round(4).to_dict('records')
    figures(curve, robust, shap)
    json.dump(summary, open(summary_path, 'w'), indent=2, ensure_ascii=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    for x in (curve, robust, shap):
        if x is not None:
            print(x.to_string(index=False))


if __name__ == '__main__':
    main()
