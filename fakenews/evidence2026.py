"""Evidence for PolitiFact 2026 claims that existed BEFORE the claim (no answer leakage).

Two sources:
  history    verdicts of similar claims and of the same speaker, dated at least GAP_DAYS before the claim
  wikipedia  article revisions saved before the claim date (live search, old revision text)

PolitiFact's own articles are never used. Rules fixed in advance: reports/politifact2026_evidence/PLAN_RU.md

    python -m fakenews.evidence2026 history
    python -m fakenews.evidence2026 history_text   # input for train_transformer --input liar_history
    python -m fakenews.evidence2026 wikipedia --split valid
"""
import argparse
import json
import re
import time
import numpy as np
import pandas as pd
from .improve_v2 import ROOT
from .politifact2026 import MODEL_CLASSES

OUT = ROOT / 'reports/politifact2026_evidence'
CACHE = ROOT / 'data/raw/politifact2026/evidence'
GAP_DAYS = 14        # a verdict is published some days after the claim; the gap keeps out unpublished ones
NEIGHBOURS = (10, 50)
SMOOTHING = 5        # pseudo-counts of the overall verdict distribution
TEXT_CLAIMS, TEXT_WORDS, MIN_SIMILARITY = 3, 14, .45
WIKI = 'https://en.wikipedia.org/w/api.php'
HEADERS = {'User-Agent': 'claim-evidence-research/1.0'}
WIKI_PAUSE = 6.5   # Wikimedia allows 10 requests a minute to clients without contact details
NETWORK_PAUSE = 60
WIKI_PAGES, QUERY_WORDS = 1, 12


def manifest():
    return pd.read_csv(ROOT / 'reports/politifact2026/split_manifest.csv').fillna({'context': '', 'speaker': ''})


def smoothed(weights, onehot, prior):
    """Weighted verdict distribution, pulled towards the prior when there is little evidence."""
    return (weights @ onehot + SMOOTHING * prior) / (weights.sum() + SMOOTHING)


def history_features(df, vectors):
    """One row per claim, computed only from claims dated at least GAP_DAYS earlier."""
    days = pd.to_datetime(df.date).values.astype('datetime64[D]').astype(int)
    onehot = (df.label.to_numpy(dtype=object)[:, None] == np.array(MODEL_CLASSES)).astype(float)
    speakers = df.speaker.to_numpy(dtype=object)
    order = np.argsort(days, kind='stable')
    sorted_days, sorted_vectors, sorted_onehot, sorted_speakers = days[order], vectors[order], onehot[order], speakers[order]
    cumulative = np.cumsum(sorted_onehot, 0)
    rows = []
    for i in range(len(df)):
        n = np.searchsorted(sorted_days, days[i] - GAP_DAYS, side='right')
        prior = cumulative[n - 1] / n if n else np.full(len(MODEL_CLASSES), 1 / len(MODEL_CLASSES))
        same = sorted_onehot[:n][(sorted_speakers[:n] == speakers[i]) & (speakers[i] != '')]
        speaker = smoothed(np.ones(len(same)), same, prior)
        sims = sorted_vectors[:n] @ vectors[i]
        near = np.argsort(-sims)[:max(NEIGHBOURS)]
        parts = [smoothed(np.clip(sims[near[:k]], 0, None) ** 2, sorted_onehot[near[:k]], prior) for k in NEIGHBOURS]
        rows.append(np.r_[speaker, np.log1p(len(same)), np.concatenate(parts), sims[near[0]] if n else 0])
    return np.array(rows)


def history():
    from .advanced_models import embed
    df = manifest()
    vectors = embed(df.text.tolist(), device='mps', batch_size=128)
    features = history_features(df, vectors)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / 'history_features.npy', features.astype('float32'))
    print('history features', features.shape, flush=True)


def evidence_text(row, same_labels, near):
    """What a reader could have known before the claim, as plain text for the transformer."""
    counts = pd.Series(same_labels, dtype=object).value_counts()
    record = ', '.join(f'{label} {n}' for label, n in counts.items()) or 'none'
    similar = ' | '.join(f"{n.label}: {' '.join(n.text.split()[:TEXT_WORDS])}" for n in near.itertuples()) or 'none'
    return f'; speaker record: {record}; earlier similar claims: {similar}'


def history_text():
    """Text version of the history evidence for every claim -> history_text.csv (same time rule as the features)."""
    from .advanced_models import embed
    df = manifest()
    vectors = embed(df.text.tolist(), device='mps', batch_size=128)
    days = pd.to_datetime(df.date).values.astype('datetime64[D]').astype(int)
    order = np.argsort(days, kind='stable')
    ordered, ordered_days, ordered_vectors = df.iloc[order].reset_index(drop=True), days[order], vectors[order]
    speakers, labels = ordered.speaker.to_numpy(dtype=object), ordered.label.to_numpy(dtype=object)
    texts = []
    for i, row in enumerate(df.itertuples()):
        n = np.searchsorted(ordered_days, days[i] - GAP_DAYS, side='right')
        same = labels[:n][(speakers[:n] == row.speaker) & (row.speaker != '')]
        sims = ordered_vectors[:n] @ vectors[i]
        near = [j for j in np.argsort(-sims)[:TEXT_CLAIMS] if sims[j] >= MIN_SIMILARITY]
        texts.append(evidence_text(row, same, ordered.iloc[near]))
    pd.DataFrame({'id': df.id, 'evidence': texts}).to_csv(CACHE / 'history_text.csv', index=False)
    print('history text', len(texts), 'median words', int(np.median([len(t.split()) for t in texts])), flush=True)


def query(text):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]+|\d{4}", text) if w.lower() not in ENGLISH_STOP_WORDS and len(w) > 2]
    return ' OR '.join(list(dict.fromkeys(words))[:QUERY_WORDS])


def plain(wikitext):
    for _ in range(4):  # nested templates and tables
        wikitext = re.sub(r'\{\{[^{}]*\}\}|\{\|[^{}]*?\|\}', ' ', wikitext, flags=re.S)
    wikitext = re.sub(r'<ref[^>]*/>|<ref.*?</ref>|<!--.*?-->', ' ', wikitext, flags=re.S)
    wikitext = re.sub(r'\[\[(?:File|Image|Category):.*?\]\]', ' ', wikitext)
    wikitext = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]*)\]\]', r'\1', wikitext)
    wikitext = re.sub(r'\[https?://\S+ ?([^\]]*)\]|<[^>]+>', r'\1', wikitext)
    return re.sub(r'\s+', ' ', re.sub(r"'{2,}|={2,}", ' ', wikitext)).strip()


def get(session, **params):
    import requests  # only the live Wikipedia step needs it
    for attempt in range(6):
        try:
            response = session.get(WIKI, params={'format': 'json', 'formatversion': 2, **params}, timeout=60)
        except requests.ConnectionError as error:  # laptop asleep or network lost
            print('network error, retrying:', type(error).__name__, flush=True)
            time.sleep(NETWORK_PAUSE)
            continue
        body = response.json() if response.ok else {}
        if response.ok and 'error' not in body:
            time.sleep(WIKI_PAUSE)
            return body
        time.sleep(int(response.headers.get('Retry-After', 5 * (attempt + 1))))
    raise RuntimeError(f'Wikipedia did not answer after {attempt + 1} attempts: {params}')


def wiki_articles(session, text, date):
    """Search today's index, but return each article as it read the day before the claim."""
    hits = get(session, action='query', list='search', srsearch=query(text), srlimit=WIKI_PAGES)['query']['search']
    before = (pd.Timestamp(date) - pd.Timedelta(days=1)).strftime('%Y-%m-%dT23:59:59Z')
    articles = []
    for hit in hits:
        page = get(session, action='query', prop='revisions', titles=hit['title'], rvstart=before, rvlimit=1,
                   rvprop='timestamp|content', rvslots='main')['query']['pages'][0]
        for rev in page.get('revisions', []):
            articles.append({'title': hit['title'], 'revision': rev['timestamp'], 'text': plain(rev['slots']['main'].get('content', ''))})
    return articles


def wikipedia(split, limit=0):
    import requests  # only the live Wikipedia step needs it
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f'wikipedia_{split}.jsonl'
    done = {json.loads(line)['id'] for line in open(path)} if path.exists() else set()
    todo = manifest().query('split == @split and id not in @done')
    todo = todo.head(limit) if limit else todo
    session = requests.Session()
    session.headers.update(HEADERS)
    with open(path, 'a') as f:
        for n, row in enumerate(todo.itertuples(), 1):
            f.write(json.dumps({'id': row.id, 'articles': wiki_articles(session, row.text, row.date)}) + '\n')
            f.flush()
            if n % 50 == 0:
                print(split, n, '/', len(todo), flush=True)
    print('done', split, len(todo), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['history', 'history_text', 'wikipedia'])
    ap.add_argument('--split', choices=['valid', 'test'], default='valid')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'history': history, 'history_text': history_text}.get(a.step, lambda: wikipedia(a.split, a.limit))()


if __name__ == '__main__':
    main()
