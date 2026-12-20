"""Fresh test: do models trained on 2007-2018 data still work on claims fact-checked in 2025-2026?

LIAR is built from PolitiFact (2007-2016); FakeNewsNet from 2010-2018 news. Here the same PolitiFact scale is
collected for recent fact-checks (public list pages, robots.txt crawl delay of 10 s respected), and the deployed
models are run on them unchanged: nothing is trained or tuned on this set, it is read once.

    python -m fakenews.fresh collect    # data/raw/fresh/politifact_2025_2026.csv (network, ~10 min)
    python -m fakenews.fresh evaluate   # reports/fresh/: LIAR 6-class, true/false binary, Armenian, qwen3:8b

Mapping: PolitiFact "Mostly False" = LIAR "barely-true". Binary: false + pants-fire = fake, true + mostly-true = real
(half-true and mostly-false left out, as in the usual binary reading of LIAR). Caveats: PolitiFact chooses which
claims to check, so the class mix is not that of the news; FakeNewsNet models were trained on headlines, not claims.
"""
import argparse
import html
import json
import re
import time
from datetime import date, datetime
import numpy as np
import pandas as pd
from .data import LABELS
from .improve_v2 import ROOT, M

RAW = ROOT / 'data/raw/fresh/politifact_2025_2026.csv'
OUT = ROOT / 'reports/fresh'
LIST = 'https://politifact.com/factchecks/list/page/{page}/?ruling={ruling}'
RULINGS = {'true': 'true', 'mostly-true': 'mostly-true', 'half-true': 'half-true', 'mostly-false': 'barely-true',
           'false': 'false', 'pants-fire': 'pants-fire'}      # URL ruling -> LIAR label (?ruling=barely-true is not
                                                            # filtered by the site after page 1; mostly-false is)
CSS_TO_LIAR = {'mostly-false': 'barely-true'}               # statement CSS class on the page -> LIAR label
FAKE, REAL = {'false', 'pants-fire'}, {'true', 'mostly-true'}
DELAY = 10                                                  # politifact.com robots.txt: Crawl-delay: 10
ITEM = re.compile(r'pf-statement-person" href="[^"]*/personalities/([^/"]+)/?"[^>]*>(.*?)</a>.*?'
                  r'pf-statement-date">\s*stated on (.*?) in (.*?):?\s*</span>.*?'
                  r'<a href="([^"]+)" class="pf-statement-quote pf-statement-quote-([a-z-]+)[^"]*"[^>]*>\s*(.*?)\s*</a>', re.S)


def parse_list(page_html):
    """Fact-checks of one PolitiFact list page: speaker slug and name, date, context, url, LIAR label, claim."""
    rows = []
    for block in page_html.split('pf-post-list-item')[1:]:
        m = ITEM.search(block)
        if not m:
            continue
        slug, name, when, context, url, css, claim = m.groups()
        label = CSS_TO_LIAR.get(css, css)
        if label not in LABELS:      # flip-o-meter items etc.
            continue
        try:
            stated = datetime.strptime(' '.join(when.split()), '%B %d, %Y').date().isoformat()
        except ValueError:
            continue
        clean = lambda s: ' '.join(html.unescape(re.sub('<[^>]+>', '', s)).split())
        rows.append({'speaker': slug, 'speaker_name': clean(name), 'date': stated, 'context': clean(context),
                     'url': url, 'label': label, 'text': clean(claim).strip('“”"')})
    return rows


def collect(per_label=100, since='2025-01-01', max_pages=15, out=RAW):
    import httpx
    from .news_search import HEADERS
    client = httpx.Client(headers=HEADERS, timeout=30, follow_redirects=True)
    rows = []
    for ruling, label in RULINGS.items():
        got = []
        for page in range(1, max_pages + 1):
            r = client.get(LIST.format(page=page, ruling=ruling))
            time.sleep(DELAY)
            if r.status_code != 200:
                break
            items = [x for x in parse_list(r.text) if x['label'] == label]
            got += [x for x in items if x['date'] >= since]
            print(ruling, 'page', page, len(items), 'items, kept', len(got), flush=True)
            if len(got) >= per_label or not items or items[-1]['date'] < since:
                break
        rows += got[:per_label]
    df = pd.DataFrame(rows).drop_duplicates('url')
    df.insert(0, 'id', [f'pf2026-{i}' for i in range(len(df))])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby('label').size().to_dict(), df.date.min(), df.date.max(), 'collected', date.today().isoformat())


def binary(labels):
    return np.array(['fake' if l in FAKE else 'real' if l in REAL else None for l in labels], dtype=object)


def api_predictions(df):
    """Deployed system, unchanged, in-process: LIAR stage 4 with and without speaker, FakeNewsNet stage 4,
    and FakeNewsNet stage 4 on the claim machine-translated to Armenian (plain and Armenian mode)."""
    import os
    os.environ.update(WARMUP='0', NEWS_SEARCH='0', FACTCHECK_SEARCH='0')
    from fastapi.testclient import TestClient
    from .app import app
    from .news_search import from_english
    c = TestClient(app)
    out = {k: [] for k in ['liar_text', 'liar_speaker', 'fnn', 'fnn_score', 'hy_text', 'hy', 'hy_mode']}
    from .app import legacy_liar_model
    from .politifact2026 import old_liar_prediction
    for i, r in enumerate(df.itertuples()):
        with legacy_liar_model():   # the LIAR rows are the pre-2026 model, as in the published table
            a = {'model_prediction': old_liar_prediction(c, {'text': r.text, 'dataset': 'liar'})}
            b = {'model_prediction': old_liar_prediction(c, {'text': r.text, 'dataset': 'liar', 'metadata': {'speaker': r.speaker}})}
        f = c.post('/analyze', json={'text': r.text, 'dataset': 'fakenewsnet'}).json()
        hy = from_english(r.text, 'hy') or ''
        h = c.post('/analyze', json={'text': hy, 'dataset': 'fakenewsnet'}).json() if hy else {}
        hm = c.post('/analyze', json={'text': hy, 'dataset': 'fakenewsnet', 'armenian_mode': True}).json() if hy else {}
        for k, v in [('liar_text', a.get('model_prediction')), ('liar_speaker', b.get('model_prediction')),
                     ('fnn', f.get('model_prediction')), ('fnn_score', (f.get('model_scores') or {}).get('fake')),
                     ('hy_text', hy), ('hy', h.get('model_prediction')), ('hy_mode', hm.get('model_prediction'))]:
            out[k].append(v)
        if i % 50 == 0:
            print(i, len(df), flush=True)
    return pd.DataFrame(out)


def llm_predictions(df, workers=2):
    """qwen3:8b zero-shot (fakenews.llm_baseline prompts), first-token probabilities, no tuning on this set."""
    from concurrent.futures import ThreadPoolExecutor
    from .llm_baseline import ask, build_prompt, liar_probs, fnn_score
    with ThreadPoolExecutor(workers) as ex:
        liar = list(ex.map(lambda t: liar_probs(ask(build_prompt(t, 'liar'))), df.text))
        fnn = list(ex.map(lambda t: fnn_score(ask(build_prompt(t, 'fakenewsnet'))), df.text))
    return pd.DataFrame({'llm_liar': np.array(LABELS)[np.array(liar).argmax(1)], 'llm_fnn': np.where(np.array(fnn) > 0, 'fake', 'real')})


def evaluate(skip_llm=False):
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW)
    cache = OUT / 'predictions.csv'
    if cache.exists() and len(pd.read_csv(cache)) == len(df):
        pred = pd.read_csv(cache)
    else:
        pred = api_predictions(df)
        if not skip_llm:
            pred = pd.concat([pred, llm_predictions(df)], axis=1)
        pd.concat([df[['id', 'label']], pred], axis=1).to_csv(cache, index=False)
    y6, yb = df.label.values, binary(df.label.values)
    sel = yb != None   # noqa: E711  (object array)
    to_b = lambda p: np.where(np.isin(p, list(FAKE | {'barely-true'})), 'fake', 'real')  # LIAR 6-class -> binary
    rows = []
    boot = np.random.default_rng(0)

    def add(task, model, y, p, ref):
        y, p = np.asarray(y).astype(str), np.asarray(p).astype(str)
        b = [M(y[i], p[i])['macro_f1'] for i in (boot.integers(0, len(y), len(y)) for _ in range(1000))]
        rows.append({'task': task, 'model': model, 'n': len(y), **{k: round(v, 4) for k, v in M(y, p).items()},
                     'macro_f1_95ci': [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])], 'reference_old_test': ref})
    # references: the same models on the LIAR test split (2007-2016), reports/v4/liar_v4_results.csv
    add('6 classes', 'LIAR stage 1, text only', y6, pred.liar_text.values, 0.2638)
    add('6 classes', 'LIAR stage 4, text + speaker', y6, pred.liar_speaker.values, 0.2887)
    seen = df.speaker.isin(set(speakers_in_liar_train())).values
    add('6 classes', 'LIAR stage 4, text + speaker: speaker known from LIAR train', y6[seen], pred.liar_speaker.values[seen], None)
    add('6 classes', 'LIAR stage 4, text + speaker: new speaker', y6[~seen], pred.liar_speaker.values[~seen], None)
    if 'llm_liar' in pred:
        add('6 classes', 'qwen3:8b zero-shot', y6, pred.llm_liar.values, None)
    add('6 classes', 'majority class (half-true)', y6, np.full(len(y6), 'half-true'), None)
    for model, col, mapper in [('LIAR stage 1, text only (collapsed)', 'liar_text', to_b),
                               ('LIAR stage 4, text + speaker (collapsed)', 'liar_speaker', to_b),
                               ('FakeNewsNet stage 4 (English claim)', 'fnn', None),
                               ('FakeNewsNet stage 4 (claim translated to Armenian)', 'hy', None),
                               ('FakeNewsNet Armenian mode (translation + XLM-R)', 'hy_mode', None),
                               ('qwen3:8b zero-shot (fake/real)', 'llm_fnn', None)]:
        if col in pred:
            p = pred[col].values[sel]
            add('fake vs real', model, yb[sel].astype(str), (mapper(p) if mapper else p).astype(str), None)
    add('fake vs real', 'all "fake"', yb[sel].astype(str), np.full(sel.sum(), 'fake'), None)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'fresh_results.csv', index=False)
    summary = {'n_claims': len(df), 'dates': [df.date.min(), df.date.max()], 'labels': df.label.value_counts().to_dict(),
               'binary_n': int(sel.sum()), 'binary_fake_share': round(float((yb[sel] == 'fake').mean()), 3),
               'speakers_seen_in_liar_train': round(float(df.speaker.isin(set(speakers_in_liar_train())).mean()), 3)}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    pd.set_option('display.width', 220)
    print(json.dumps(summary, indent=1)); print(res[['task', 'model', 'n', 'accuracy', 'macro_f1']].to_string(index=False))


def speakers_in_liar_train():
    cols = ['id', 'label', 'statement', 'subject', 'speaker', 'job', 'state', 'party', 'bt', 'f', 'ht', 'mt', 'pof', 'context']
    tr = pd.read_csv(ROOT / 'data/raw/liar/train.tsv', sep='\t', header=None, names=cols, quoting=3, dtype=str)
    return tr.speaker.dropna().unique()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['collect', 'evaluate'])
    ap.add_argument('--per-label', type=int, default=100)
    ap.add_argument('--skip-llm', action='store_true')
    a = ap.parse_args()
    collect(a.per_label) if a.step == 'collect' else evaluate(a.skip_llm)


if __name__ == '__main__':
    main()
