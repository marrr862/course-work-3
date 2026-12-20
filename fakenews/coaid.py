"""Third topic: health / COVID-19 news from CoAID (Cui & Lee, 2020; github.com/cuilimeng/CoAID).

FakeNewsNet is 95% celebrity gossip (GossipCop) and 5% politics (PolitiFact); CoAID adds health news.

    python -m fakenews.coaid prepare     # reports/coaid/split_manifest.csv (70/15/15 stratified, deduplicated titles)
    python -m fakenews.coaid zero-shot   # deployed stage-4 text model on CoAID test, no CoAID training
    python -m fakenews.train_transformer --dataset fnn_coaid --model roberta-base --tag rb_fnn_coaid ...
    python -m fakenews.coaid by-topic    # macro-F1 per topic for every model in reports/coaid
    python -m fakenews.train_transformer --dataset fnn_coaid_plain ...   # same, titles without quotes / final . !
    python -m fakenews.coaid style-check # health test with and without the style cues, length-matched subset

Caveat: CoAID "fake news" titles are often the fact-checked claim itself (taken from fact-checking sites), while
"real" titles are ordinary headlines of health outlets, so part of the signal is writing style, not truth.
Only the News files are used (Claim files have 28 fake rows in total).
"""
import argparse
import glob
import json
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .improve_v2 import ROOT, M, best_threshold

RAW = ROOT / 'data/raw/coaid'
OUT = ROOT / 'reports/coaid'
MOJIBAKE = set('ÒÓÔÕÑÐÉ')  # curly quotes and dashes read as Latin-1 instead of Mac Roman


def fix(s):
    if MOJIBAKE & set(s):
        try:
            return s.encode('latin-1').decode('mac_roman')
        except UnicodeError:
            return s
    return s


def prepare(seed=42):
    rows = []
    for f in sorted(glob.glob(str(RAW / '*_News*COVID-19.csv'))):
        d = pd.read_csv(f)
        title = d['title'] if 'title' in d else d.get('newstitle')
        label = 'fake' if 'NewsFake' in f.rsplit('/', 1)[-1] else 'real'   # file name only: the folder is FakeNewsNet-master
        rows.append(pd.DataFrame({'text': title, 'news_url': d.get('news_url'), 'label': label}))
    df = pd.concat(rows).dropna(subset=['text'])
    df['text'] = df.text.astype(str).map(fix).str.strip()
    df = df[df.text.str.split().str.len() >= 3]
    df['key'] = df.text.str.lower().str.replace(r'\W+', ' ', regex=True).str.strip()
    conflict = df.groupby('key').label.nunique()
    df = df[~df.key.isin(conflict[conflict > 1].index)]           # same title labelled both fake and real: drop
    df = df.drop_duplicates('key').reset_index(drop=True)         # one copy per title, so no leak across splits
    df['id'] = [f'coaid-{i}' for i in range(len(df))]
    tr, rest = train_test_split(df, test_size=.3, stratify=df.label, random_state=seed)
    va, te = train_test_split(rest, test_size=.5, stratify=rest.label, random_state=seed)
    man = pd.concat([tr.assign(split='train'), va.assign(split='valid'), te.assign(split='test')])
    OUT.mkdir(parents=True, exist_ok=True)
    man[['id', 'text', 'label', 'split', 'news_url']].to_csv(OUT / 'split_manifest.csv', index=False)
    print(man.groupby(['split', 'label']).size().unstack())


def plain(s):
    """Headline without the CoAID style cues: quotation marks and a final full stop, exclamation mark or ellipsis.
    Apostrophes inside words (Trump's, don't) stay."""
    s = re.sub(r'["\u201c\u201d\u201e\u00ab\u00bb]|(?<!\w)[\'\u2018\u2019]|[\'\u2018\u2019](?!\w)', '', s)
    return re.sub(r'[\s.!\u2026]+$', '', s).strip()


def style_features(texts):
    t = pd.Series(texts)
    return np.column_stack([t.str.contains(r'[.!\u2026]\s*$'), t.str.contains('["\u201c\u201d]'), t.str.split().str.len()]).astype(float)


VIRUS = r'(?i)covid-19|covid19|covid|coronavirus|corona virus|sars-cov-2|2019-ncov'


def manifest(dataset):
    return pd.read_csv(ROOT / f'reports/{dataset}/split_manifest.csv')


def topic(ids):
    return pd.Series(ids).str.extract(r'^(gossipcop|politifact|coaid)')[0].map(
        {'gossipcop': 'celebrity (GossipCop)', 'politifact': 'politics (PolitiFact)', 'coaid': 'health (CoAID)'}).values


def zero_shot():
    """Deployed stage-4 text model, trained on FakeNewsNet only, applied to CoAID (its own threshold)."""
    from .armenian import stage4_text
    te = manifest('coaid').query("split == 'test'")
    s4 = stage4_text()
    p = s4.predict(te.text.tolist())
    res = {'n': len(te), 'fake_share': round(float((te.label == 'fake').mean()), 3), 'stage4_text': M(te.label.values, p, 'fake'),
           'all_real_baseline': M(te.label.values, np.full(len(te), 'real'), 'fake')}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'zero_shot.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


def by_topic():
    """Macro-F1 per topic on the combined test set for each transformer trained by train_transformer --report-dir reports/coaid.
    Threshold chosen on the combined validation set; models trained on FakeNewsNet only are scored on the same rows."""
    fnn, co = manifest('fakenewsnet'), manifest('coaid')
    both = pd.concat([fnn[['id', 'label', 'split']], co[['id', 'label', 'split']]])
    va, te = both[both.split == 'valid'].reset_index(drop=True), both[both.split == 'test'].reset_index(drop=True)
    rows = []
    for f in sorted(OUT.glob('*_valid.npy')):
        name = f.name[:-len('_valid.npy')]
        pva, pte = np.load(f)[:, 0], np.load(OUT / f'{name}_test.npy')[:, 0]
        if len(pva) != len(va):
            continue
        t, _ = best_threshold(va.label.values, pva)
        pred = np.where(pte >= t, 'fake', 'real')
        row = {'model': name, 'threshold': round(float(t), 2), 'all_topics': round(M(te.label.values, pred)['macro_f1'], 4)}
        for tp in pd.unique(topic(te.id)):
            m = topic(te.id) == tp
            row[tp] = round(M(te.label.values[m], pred[m])['macro_f1'], 4)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'by_topic.csv', index=False)
    print(df.to_string(index=False))


def style_check():
    """Does a model read the health news or only their style? Health (CoAID) test as is, with quotes and final
    punctuation removed (plain), and plain restricted to 6-12 words (fake and real titles of similar length).
    Thresholds: combined validation of the same text version the model was trained on."""
    from sklearn.linear_model import LogisticRegression
    from .armenian import transformer_probs
    co = manifest('coaid')
    tr, te = co[co.split == 'train'], co[co.split == 'test'].reset_index(drop=True)
    pl = te.text.map(plain)
    short = pl.str.split().str.len().between(6, 12).values
    neutral = pl.str.replace(VIRUS, 'the virus', regex=True)  # fake titles say "coronavirus", real ones "COVID-19"
    y = te.label.values
    va_all = pd.concat([manifest('fakenewsnet'), co]).query("split == 'valid'")
    rows = []
    for name, fit_text in [('style features only (LR)', lambda s: s), ('style features only (LR), trained on plain', plain)]:
        lr = LogisticRegression(max_iter=2000).fit(style_features(tr.text.map(fit_text)), tr.label)
        row = {'model': name}
        for col, texts, m in [('health as is', te.text, slice(None)), ('health plain', pl, slice(None)), ('health plain 6-12 words', pl, short)]:
            row[col] = round(M(y[m], lr.predict(style_features(texts))[m])['macro_f1'], 4)
        row['health plain 6-12 words, virus name neutral'] = row['health plain 6-12 words']  # the name is not a style feature
        rows.append(row)
    for d in sorted((ROOT / 'models/coaid').glob('fnn_coaid*')):
        pva = np.load(OUT / f'{d.name}_valid.npy')[:, 0]
        t, _ = best_threshold(va_all.label.values, pva)
        p_orig, p_plain, p_neutral = (transformer_probs(d, x.tolist()) for x in (te.text, pl, neutral))
        cut = lambda p: np.where(p >= t, 'fake', 'real')
        rows.append({'model': d.name, 'health as is': round(M(y, cut(p_orig))['macro_f1'], 4),
                     'health plain': round(M(y, cut(p_plain))['macro_f1'], 4),
                     'health plain 6-12 words': round(M(y[short], cut(p_plain)[short])['macro_f1'], 4),
                     'health plain 6-12 words, virus name neutral': round(M(y[short], cut(p_neutral)[short])['macro_f1'], 4)})
    df = pd.DataFrame(rows)
    df.attrs['n'] = f'{len(te)} test titles, {int(short.sum())} of 6-12 words after cleaning ({int((y[short] == "fake").sum())} fake)'
    df.to_csv(OUT / 'style_check.csv', index=False)
    print(df.attrs['n']); print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['prepare', 'zero-shot', 'by-topic', 'style-check'])
    a = ap.parse_args()
    {'prepare': prepare, 'zero-shot': zero_shot, 'by-topic': by_topic, 'style-check': style_check}[a.step]()


if __name__ == '__main__':
    main()
