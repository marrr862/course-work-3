"""Stage 5 audit: do the social-context gains reflect propagation or data-collection artefacts?

Checks (all thresholds/weights chosen on validation, test evaluated once per experiment):
  1. Descriptive statistics per source/label (zero-tweet share, span, absolute first/last tweet dates).
  2. Artefact probe: a model that sees ONLY absolute dates of the first/last tweet.
  3. Single-feature rules (tweet count, span, has-tweets, source) as trivial baselines.
  4. Observation-window ablation: propagation features cut at 1h / 6h / 24h / 7d / unlimited.
  5. Temporal split: train on the oldest items, test on the newest (by first tweet time),
     text-only vs social vs text + social, retrained from scratch on that split.

    python -m fakenews.social_audit        # writes reports/v5_audit/
"""
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .improve_v2 import ROOT, M, best_threshold, paired_ci
from .social import load_frame, feature_matrix, fit_social, proba_fake, EPOCH_MS, FIRST_SNOWFLAKE

OUT = ROOT / 'reports/v5_audit'
WINDOWS = [('1h', 1), ('6h', 6), ('24h', 24), ('7d', 24 * 7), ('unlimited', None)]


def abs_times(tweet_ids):
    """(first, last) tweet creation time in ms since epoch, or NaN if no timestamped tweet."""
    ids = [int(x) for x in str(tweet_ids).split()] if isinstance(tweet_ids, str) and tweet_ids.strip() else []
    t = [(i >> 22) + EPOCH_MS for i in ids if i > FIRST_SNOWFLAKE]
    return (min(t), max(t)) if t else (np.nan, np.nan)


def add_times(df):
    a = df.tweet_ids.map(abs_times)
    df = df.copy()
    df['first_ms'] = [x[0] for x in a]
    df['last_ms'] = [x[1] for x in a]
    df['n_tweets'] = df.tweet_ids.fillna('').str.split().str.len()
    df['span_days'] = (df.last_ms - df.first_ms) / 8.64e7
    return df


def describe(df):
    rows = []
    for (s, l), g in df.groupby(['source', 'label']):
        d = lambda q, c: str(pd.to_datetime(g[c].quantile(q), unit='ms').date()) if g[c].notna().any() else None
        rows.append({'source': s, 'label': l, 'rows': len(g),
                     'zero_tweet_share': round(float((g.n_tweets == 0).mean()), 3),
                     'median_tweets': float(g.n_tweets.median()),
                     'median_span_days': round(float(g.span_days.median()), 1),
                     'first_tweet_p10': d(.1, 'first_ms'), 'first_tweet_p50': d(.5, 'first_ms'),
                     'last_tweet_p50': d(.5, 'last_ms'), 'last_tweet_p90': d(.9, 'last_ms')})
    return pd.DataFrame(rows)


def gb_eval(Xtr, ytr, Xva, yva, Xte, yte):
    f, m, t = fit_social(Xtr, ytr, Xva, yva)
    pte = proba_fake(m, Xte)
    return f, np.where(pte >= t, 'fake', 'real'), proba_fake(m, Xva), pte


def date_probe(tr, va, te):
    """Absolute dates only (years as floats); NaN handled natively by gradient boosting."""
    cols = lambda d: pd.DataFrame({'first_year': d.first_ms / 3.15576e10 + 1970, 'last_year': d.last_ms / 3.15576e10 + 1970,
                                   'is_gossipcop': (d.source == 'gossipcop').astype(float)})
    f, pred, _, _ = gb_eval(cols(tr), tr.label.values, cols(va), va.label.values, cols(te), te.label.values)
    return {'model': 'absolute first/last tweet date + source (artefact probe)', 'val_macro_f1': round(f, 4), **M(te.label.values, pred, 'fake')}


def rule(name, tr_x, va_x, te_x, yva, yte):
    """One feature, one threshold, direction chosen on validation."""
    best = None
    for q in np.unique(np.quantile(va_x, np.linspace(0, 1, 101))):
        for sign in (1, -1):
            p = np.where(sign * va_x >= sign * q, 'fake', 'real')
            from sklearn.metrics import f1_score
            f = f1_score(yva, p, average='macro')
            if best is None or f > best[0]:
                best = (f, q, sign)
    f, q, sign = best
    pred = np.where(sign * te_x >= sign * q, 'fake', 'real')
    return {'model': f'rule: {name} {">=" if sign == 1 else "<="} {q:.3g} -> fake', 'val_macro_f1': round(f, 4), **M(yte, pred, 'fake')}


def text_model(tr, va, te):
    """Fast TF-IDF word+char logistic regression, trained only on the given train split."""
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)
    X = lambda d, fit=False: hstack([w.fit_transform(d.text) if fit else w.transform(d.text),
                                     c.fit_transform(d.text) if fit else c.transform(d.text)]).tocsr()
    Xtr = X(tr, True); Xva, Xte = X(va), X(te)
    best = None
    for C in [0.5, 1, 2, 4, 8]:
        m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Xtr, tr.label.values)
        pva = proba_fake(m, Xva)
        t, f = best_threshold(va.label.values, pva)
        if best is None or f > best[0]:
            best = (f, m, t, pva)
    f, m, t, pva = best
    return f, pva, proba_fake(m, Xte), t


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(yva, pva_list, pte_list):
    """Weighted logit average; weight and threshold chosen on validation."""
    best = None
    for a in np.linspace(0, 1, 21):
        z = a * logit(pva_list[0]) + (1 - a) * logit(pva_list[1])
        t, f = best_threshold(yva, 1 / (1 + np.exp(-z)))
        if best is None or f > best[0]:
            best = (f, a, t)
    f, a, t = best
    z = a * logit(pte_list[0]) + (1 - a) * logit(pte_list[1])
    return f, a, np.where(1 / (1 + np.exp(-z)) >= t, 'fake', 'real')


def temporal_split(df):
    """Items with a timestamped tweet, ordered by first tweet: oldest 70% train, next 15% valid, newest 15% test."""
    d = df.dropna(subset=['first_ms']).sort_values('first_ms').reset_index(drop=True)
    n = len(d); a, b = int(n * .70), int(n * .85)
    return d.iloc[:a].reset_index(drop=True), d.iloc[a:b].reset_index(drop=True), d.iloc[b:].reset_index(drop=True)


def split_info(name, d):
    return {'split': name, 'rows': len(d), 'fake_share': round(float((d.label == 'fake').mean()), 3),
            'gossipcop_share': round(float((d.source == 'gossipcop').mean()), 3),
            'from': str(pd.to_datetime(d.first_ms.min(), unit='ms').date()),
            'to': str(pd.to_datetime(d.first_ms.max(), unit='ms').date())}


def run_text_social(tr, va, te, tag, horizons=(('unlimited', None), ('24h', 24))):
    yva, yte = va.label.values, te.label.values
    rows, preds = [], {}
    ft, tva, tte, tt = text_model(tr, va, te)
    preds['text'] = np.where(tte >= tt, 'fake', 'real')
    rows.append({'setting': tag, 'model': 'text only (TF-IDF LR)', 'val_macro_f1': round(ft, 4), **M(yte, preds['text'], 'fake')})
    for hname, h in horizons:
        Xtr, Xva, Xte = (feature_matrix(d, h) for d in (tr, va, te))
        fs, ps, sva, ste = gb_eval(Xtr, tr.label.values, Xva, yva, Xte, yte)
        preds[f'social {hname}'] = ps
        rows.append({'setting': tag, 'model': f'social {hname} only', 'val_macro_f1': round(fs, 4), **M(yte, ps, 'fake')})
        fb, a, pb = blend(yva, [tva, sva], [tte, ste])
        preds[f'text + social {hname}'] = pb
        rows.append({'setting': tag, 'model': f'text + social {hname} (w_text={a:.2f})', 'val_macro_f1': round(fb, 4), **M(yte, pb, 'fake')})
    ci = {f'text + social {h} vs text': paired_ci(yte, preds['text'], preds[f'text + social {h}']) for h, _ in horizons}
    return rows, ci


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = add_times(load_frame())
    tr, va, te = [df[df.split == s].reset_index(drop=True) for s in ['train', 'valid', 'test']]
    yva, yte = va.label.values, te.label.values
    summary = {}

    # 1. descriptive
    desc = describe(df); desc.to_csv(OUT / 'descriptive_by_class.csv', index=False)

    # 2-3. artefact probe and trivial rules on the original random split
    base = [date_probe(tr, va, te)]
    for name, col in [('log tweets', lambda d: np.log1p(d.n_tweets.values)),
                      ('span days', lambda d: d.span_days.fillna(-1).values),
                      ('has tweets', lambda d: (d.n_tweets > 0).astype(float).values)]:
        base.append(rule(name, col(tr), col(va), col(te), yva, yte))
    # source + zero tweets: the per-source majority with a has-tweets flag, learned on train
    key = lambda d: d.source + '|' + (d.n_tweets > 0).astype(str)
    lut = tr.groupby(key(tr)).label.agg(lambda s: s.value_counts().idxmax())
    base.append({'model': 'lookup: majority label per (source, has tweets)', 'val_macro_f1': None,
                 **M(yte, key(te).map(lut).fillna('real').values, 'fake')})
    pd.DataFrame(base).to_csv(OUT / 'artefact_baselines.csv', index=False)

    # 4. observation window ablation (social only, random split)
    win = []
    for wname, h in WINDOWS:
        Xtr, Xva, Xte = (feature_matrix(d, h) for d in (tr, va, te))
        f, pred, _, _ = gb_eval(Xtr, tr.label.values, Xva, yva, Xte, yte)
        win.append({'window': wname, 'val_macro_f1': round(f, 4), **M(yte, pred, 'fake')})
    pd.DataFrame(win).to_csv(OUT / 'window_ablation.csv', index=False)

    # 5. random split vs temporal split, same simple models retrained on each
    rows, ci_r = run_text_social(tr, va, te, 'random split (original)')
    ttr, tva, tte = temporal_split(df)
    rows_t, ci_t = run_text_social(ttr, tva, tte, 'temporal split (oldest -> newest)')
    comp = pd.DataFrame(rows + rows_t); comp.to_csv(OUT / 'temporal_vs_random.csv', index=False)

    summary = {'descriptive': desc.to_dict('records'), 'artefact_baselines': base, 'window_ablation': win,
               'temporal_splits': [split_info(n, d) for n, d in [('train', ttr), ('valid', tva), ('test', tte)]],
               'temporal_vs_random': comp.to_dict('records'),
               'macro_f1_diff_95ci': {'random': ci_r, 'temporal': ci_t},
               'note': 'Text model here is a fast TF-IDF LR (not the stage-4 stack) so that it can be retrained on the '
                       'temporal split; compare rows within this file, not with stage-4/5 numbers.'}
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=2, ensure_ascii=False, default=str)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    for name, t in [('DESCRIPTIVE', desc), ('BASELINES', pd.DataFrame(base)), ('WINDOWS', pd.DataFrame(win)), ('TEXT vs SOCIAL', comp)]:
        print(f'\n== {name} ==\n{t.to_string(index=False)}')
    print(json.dumps(summary['temporal_splits'], indent=1)); print(json.dumps(summary['macro_f1_diff_95ci'], indent=1))


if __name__ == '__main__':
    main()
