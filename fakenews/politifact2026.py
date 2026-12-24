"""PolitiFact 2007-2026: a LIAR-style training set that reaches the present.

LIAR (2007-2016) stops ten years ago. LIAR2 (Xu & Kechadi, 2024; huggingface chengxuphd/liar2, Apache-2.0) extends it
to July 2023 with ~23k PolitiFact statements; the gap up to today is filled by PolitiFact's public list pages
(robots.txt crawl delay of 10 s respected, same parser as fakenews.fresh).

The split is by TIME, so the test measures what the deployed model would face: training up to 2024-12-31,
validation 2025-01-01 .. 2025-06-30, test 2025-07-01 .. today. Duplicated statements are kept once (newest label).

    python -m fakenews.politifact2026 collect   # data/raw/politifact2026/politifact_2023_2026.csv (~45 min)
    python -m fakenews.politifact2026 build     # reports/politifact2026/split_manifest.csv
    python -m fakenews.train_transformer --dataset politifact2026 --input liar_meta --model roberta-base --tag rb_meta ...
    python -m fakenews.politifact2026 evaluate  # old LIAR model vs new model on the 2026 test months

Inputs the models may use: statement, speaker, context (available in both sources and on the site). LIAR2's
`justification` (the fact-checker's article) and the speaker's past-rating counts are NOT used.
"""
import argparse
import json
import re
import numpy as np
import pandas as pd
from .data import LABELS
from .improve_v2 import ROOT, M

RAW = ROOT / 'data/raw/politifact2026'
CRAWL = RAW / 'politifact_2023_2026.csv'
OUT = ROOT / 'reports/politifact2026'
LIAR2_LABELS = dict(enumerate(['pants-fire', 'false', 'barely-true', 'half-true', 'mostly-true', 'true']))  # checked
# against LIAR: 9,635 statements present in both agree on this mapping (fakenews.politifact2026 docstring)
TRAIN_END, VALID_END = '2024-12-31', '2025-06-30'   # PolitiFact checks far fewer claims since 2025: a
# test of 2026 alone would be ~140 statements, so the test covers July 2025 .. today


def slug(name):
    return re.sub(r'[^a-z0-9]+', '-', str(name).lower()).strip('-')


def key(text):
    return re.sub(r'\W+', ' ', str(text).lower()).strip()


def collect(since='2023-07-30', max_pages=200):
    from .fresh import collect as crawl
    crawl(per_label=100000, since=since, max_pages=max_pages, out=CRAWL)


def liar2():
    from huggingface_hub import hf_hub_download
    d = pd.concat([pd.read_csv(hf_hub_download('chengxuphd/liar2', f'{s}.csv', repo_type='dataset')) for s in ['train', 'valid', 'test']])
    return pd.DataFrame({'id': 'liar2-' + d.id.astype(str), 'text': d.statement.astype(str), 'label': d.label.map(LIAR2_LABELS),
                         'date': pd.to_datetime(d.date, errors='coerce').dt.date.astype(str), 'speaker': d.speaker.map(slug),
                         'context': d.context.fillna('').astype(str), 'source': 'liar2'})


def build():
    a = liar2()
    c = pd.read_csv(CRAWL)
    b = pd.DataFrame({'id': 'pf-' + c.index.astype(str), 'text': c.text, 'label': c.label, 'date': c.date,
                      'speaker': c.speaker.map(slug), 'context': c.context.fillna(''), 'source': 'politifact_crawl'})
    df = pd.concat([a, b], ignore_index=True)
    df = df[df.label.isin(LABELS) & df.text.str.len().gt(10) & df.date.str.match(r'\d{4}-')]
    df['k'] = df.text.map(key)
    df = df.sort_values('date').drop_duplicates('k', keep='last').drop(columns='k')
    df['split'] = np.where(df.date <= TRAIN_END, 'train', np.where(df.date <= VALID_END, 'valid', 'test'))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'split_manifest.csv', index=False)
    summary = {'rows': len(df), 'by_split': df.split.value_counts().to_dict(), 'dates': [df.date.min(), df.date.max()],
               'by_source': df.source.value_counts().to_dict(), 'labels_test': df[df.split == 'test'].label.value_counts().to_dict(),
               'by_year': df.groupby(df.date.str[:4]).size().to_dict()}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


def ordinal_targets(classes, tau):
    """Soft labels: the further a class is from the true one on the PolitiFact scale, the less probability it gets."""
    position = np.array([LABELS.index(c) for c in classes])
    weights = np.exp(-tau * np.abs(position[:, None] - position[None]))
    return weights / weights.sum(1, keepdims=True)


def second_segment(frame):
    """Same metadata text as train_transformer's liar_meta input, restricted to what both sources and the site have."""
    return 'speaker: ' + frame.speaker.fillna('').astype(str).str.replace('-', ' ') + '; context: ' + frame.context.fillna('').astype(str)


MODEL_DIR = 'models/politifact2026/politifact2026_rb_meta'
MODEL_CLASSES = ['barely-true', 'false', 'half-true', 'mostly-true', 'pants-fire', 'true']   # history.json order


class PolitiFactModel:
    """Deployed LIAR model since 2026-11-29: RoBERTa-base trained on PolitiFact 2007-2024 (statement + "speaker: ..;
    context: .." pair). Same interface as the stage-4 stack in fakenews.app (classes_, threshold, decide, predict_proba)."""
    threshold = None

    def __init__(self, path=MODEL_DIR, classes=MODEL_CLASSES):
        self.path, self.classes_ = path, np.asarray(classes)

    def predict_proba(self, texts, metadata=None, device='cpu', **_):
        import torch
        from .advanced_models import encoder
        texts = list(texts)
        meta = [m or {} for m in (metadata or [None] * len(texts))]
        second = list(second_segment(pd.DataFrame({'speaker': [slug(m.get('speaker') or '') for m in meta],
                                                   'context': [(m.get('context') or '').strip() for m in meta]})))
        tok, model, lock = encoder(self.path, classification=True, device=device)
        rows = []
        with lock, torch.inference_mode():
            for i in range(0, len(texts), 48):
                x = tok(texts[i:i + 48], second[i:i + 48], padding=True, truncation='longest_first', max_length=128, return_tensors='pt')
                rows.append(model(**x).logits.softmax(-1).numpy())
        return np.concatenate(rows)

    def decide(self, scores):
        return self.classes_[np.asarray(scores).argmax(1)]


def old_liar_prediction(client, payload):
    """Prediction of the pre-2026 LIAR pipeline; refuses an answer from the PolitiFact-2026 model."""
    response = client.post('/analyze', json=payload).json()
    if response.get('model_version') == 'politifact2026':
        raise RuntimeError('old LIAR model expected, the route answered with the PolitiFact-2026 model')
    return response.get('model_prediction')


def evaluate():
    """Old deployed LIAR stage 4 (trained 2007-2016) vs models trained on PolitiFact 2007-2024, same test months (2025-07 .. today)."""
    import os
    os.environ.update(WARMUP='0', NEWS_SEARCH='0', FACTCHECK_SEARCH='0')
    from fastapi.testclient import TestClient
    from .app import app
    from .improve_v2 import paired_ci
    from .significance import mcnemar
    man = pd.read_csv(OUT / 'split_manifest.csv')
    te = man[man.split == 'test'].reset_index(drop=True)
    y = te.label.values
    cache = OUT / 'old_model_test_predictions.csv'
    if cache.exists():
        old = pd.read_csv(cache)
    else:
        from .app import legacy_liar_model
        c = TestClient(app)
        with legacy_liar_model():
            old = pd.DataFrame({'id': te.id, 'text_only': [old_liar_prediction(c, {'text': t, 'dataset': 'liar'}) for t in te.text],
                                'speaker': [old_liar_prediction(c, {'text': t, 'dataset': 'liar', 'metadata': {'speaker': s}})
                                            for t, s in zip(te.text, te.speaker)]})
        old.to_csv(cache, index=False)
    preds = {'LIAR stage 1 (2007-2016), text only': old.text_only.values, 'LIAR stage 4 (2007-2016), text + speaker': old.speaker.values}
    tfidf = OUT / 'tfidf_test_predictions.npy'
    preds['TF-IDF LR (2007-2024), text + speaker'] = np.load(tfidf, allow_pickle=True) if tfidf.exists() else tfidf_baseline(man)
    for f in sorted(OUT.glob('politifact2026_*_test.npy')):
        name = f.name[len('politifact2026_'):-len('_test.npy')]
        hist = json.loads((OUT / f'politifact2026_{name}_history.json').read_text())
        preds[f'RoBERTa {name} (2007-2024)'] = np.array(hist['classes'])[np.load(f).argmax(1)]
    to_b = lambda p: np.where(np.isin(p, ['pants-fire', 'false', 'barely-true']), 'false-ish', 'true-ish')
    ref = preds['LIAR stage 4 (2007-2016), text + speaker']
    rows = []
    boot = np.random.default_rng(0)
    for name, p in preds.items():
        p = np.asarray(p).astype(str)
        b = [M(y[i], p[i])['macro_f1'] for i in (boot.integers(0, len(y), len(y)) for _ in range(1000))]
        _, _, pval = mcnemar(y, ref, p)
        rows.append({'model': name, 'n': len(y), **{k: round(v, 4) for k, v in M(y, p).items()},
                     'macro_f1_95ci': [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])],
                     'binary_macro_f1': round(M(to_b(y), to_b(p))['macro_f1'], 4),
                     'delta_vs_old_pp': round(100 * (M(y, p)['macro_f1'] - M(y, ref)['macro_f1']), 2),
                     'delta_95ci_pp': [round(100 * x, 2) for x in paired_ci(y, ref, p)], 'mcnemar_p': round(pval, 4)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'results.csv', index=False)
    pd.set_option('display.width', 250)
    print(res[['model', 'n', 'accuracy', 'macro_f1', 'macro_f1_95ci', 'binary_macro_f1', 'delta_vs_old_pp', 'mcnemar_p']].to_string(index=False))


def tfidf_baseline(man):
    """Cheap reference trained on the same 2007-2024 data: word + char TF-IDF of statement and metadata, LR."""
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    tr, va, te = [man[man.split == s].reset_index(drop=True) for s in ['train', 'valid', 'test']]
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tr.text)
    m = TfidfVectorizer(min_df=2).fit(second_segment(tr))
    X = lambda f: hstack([w.transform(f.text), m.transform(second_segment(f))]).tocsr()
    best = max(((C, M(va.label.values, LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(X(tr), tr.label).predict(X(va)))['macro_f1'])
                for C in [.1, .3, 1, 3]), key=lambda x: x[1])
    pred = LogisticRegression(C=best[0], max_iter=3000, class_weight='balanced').fit(X(tr), tr.label).predict(X(te))
    np.save(OUT / 'tfidf_test_predictions.npy', pred)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['collect', 'build', 'evaluate'])
    a = ap.parse_args()
    {'collect': collect, 'build': build, 'evaluate': evaluate}[a.step]()


if __name__ == '__main__':
    main()
