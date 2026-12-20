"""Near-duplicate check between train and test: could the test scores be inflated by headlines that are almost
copies of training ones? (Exact duplicates are already removed by fakenews.data; this looks for near copies.)

For every test text the most similar training text is found (TF-IDF word 1-2-grams, cosine). Reported: how many
test texts have a training neighbour above 0.7 / 0.8 / 0.9, whether the neighbour has the same label, and the
stage-4 macro-F1 with those test texts removed (if it barely moves, near copies do not explain the result).

    python -m fakenews.leakage      # reports/leakage/leakage.json and leakage_examples.csv
"""
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from .improve_v2 import ROOT, M

OUT = ROOT / 'reports/leakage'
THRESHOLDS = (.7, .8, .9)
STAGE4_TEST = {'fakenewsnet': ('reports/v4/fakenewsnet_v4_text_test_fake_proba.npy', 'models/fakenewsnet_v4.joblib')}


def nearest_train(train_texts, test_texts):
    """(cosine similarity, index into train) of the most similar training text for every test text."""
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(train_texts)
    nn = NearestNeighbors(n_neighbors=1, metric='cosine').fit(vec.transform(train_texts))
    dist, idx = nn.kneighbors(vec.transform(test_texts))
    return 1 - dist[:, 0], idx[:, 0]


def stage4_predictions(dataset):
    if dataset not in STAGE4_TEST:
        return None
    import joblib
    proba, artifact = STAGE4_TEST[dataset]
    t = joblib.load(ROOT / artifact)['models']['text'].threshold
    return np.where(np.load(ROOT / proba) >= t, 'fake', 'real')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, examples = {}, []
    for dataset in ['fakenewsnet', 'liar']:
        man = pd.read_csv(ROOT / f'reports/{dataset}/split_manifest.csv')
        tr, te = man[man.split == 'train'].reset_index(drop=True), man[man.split == 'test'].reset_index(drop=True)
        sim, idx = nearest_train(tr.text, te.text)
        same = tr.label.values[idx] == te.label.values
        r = {'test_texts': len(te), 'median_nearest_similarity': round(float(np.median(sim)), 3)}
        for t in THRESHOLDS:
            m = sim >= t
            r[f'cos>={t}'] = {'n': int(m.sum()), 'share': round(float(m.mean()), 4),
                              'same_label_share': round(float(same[m].mean()), 3) if m.any() else None}
        pred = stage4_predictions(dataset)
        if pred is not None:
            keep = sim < .7
            r['stage4_text_macro_f1'] = {'all_test': round(M(te.label.values, pred)['macro_f1'], 4),
                                         'without_cos>=0.7': round(M(te.label.values[keep], pred[keep])['macro_f1'], 4)}
        res[dataset] = r
        for k in np.argsort(-sim)[:10]:
            examples.append({'dataset': dataset, 'cosine': round(float(sim[k]), 3), 'test': te.text[k], 'test_label': te.label[k],
                             'train': tr.text[idx[k]], 'train_label': tr.label[idx[k]]})
    (OUT / 'leakage.json').write_text(json.dumps(res, indent=2))
    pd.DataFrame(examples).to_csv(OUT / 'leakage_examples.csv', index=False)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
