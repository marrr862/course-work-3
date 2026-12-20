"""Are the word explanations faithful? Deletion test for fakenews.explain.occlusion on the deployed stage-4 model.

For each headline the words that occlusion ranks as pushing hardest toward the model's answer are removed together
(top 1, 2, 3), and the drop in P(answer) is compared with removing the same number of random words (5 draws) and the
least important words. If the explanation reflects what the model uses, removing its top words must hurt clearly more.
Sample: stratified headlines from the FakeNewsNet TEST split (read only, nothing is tuned).

    python -m fakenews.explain_check            # reports/explain_check/deletion.csv and summary.json
"""
import argparse
import json
import numpy as np
import pandas as pd
from .improve_v2 import ROOT

OUT = ROOT / 'reports/explain_check'
KS = (1, 2, 3)


def drop_words(words, remove):
    return ' '.join(w for i, w in enumerate(words) if i not in set(remove))


def answers(probabilities, fake_index=None, threshold=None):
    """Class index the model answers with: its decision threshold on P(fake) when given, else argmax."""
    probabilities = np.asarray(probabilities)
    if threshold is None:
        return probabilities.argmax(-1)
    return np.where(probabilities[..., fake_index] >= threshold, fake_index, 1 - fake_index)


def deletion(predict_proba, text, rng, ks=KS, draws=5, fake_index=None, threshold=None):
    """Drops in P(answer) after removing the k most important / k random / k least important words.
    The answer is the model's own decision (threshold on P(fake) when given, as the deployed stage-4 model does).
    Returns None for texts too short to remove max(ks) words and keep at least one."""
    words = text.split()
    if len(words) <= max(ks):
        return None
    base = np.asarray(predict_proba([text]))[0]
    cls = int(answers(base, fake_index, threshold))
    loo = np.asarray(predict_proba([drop_words(words, [i]) for i in range(len(words))]))[:, cls]
    effect = base[cls] - loo                      # positive: the word supports the answer
    order = np.argsort(-effect)
    variants, keys = [], []
    for k in ks:
        variants += [drop_words(words, order[:k]), drop_words(words, order[-k:])]; keys += [('top', k), ('least', k)]
        for _ in range(draws):
            variants.append(drop_words(words, rng.choice(len(words), k, replace=False))); keys.append(('random', k))
    p = np.asarray(predict_proba(variants))
    row = {'n_words': len(words), 'base': float(base[cls])}
    for k in ks:
        for kind in ('top', 'least', 'random'):
            sel = [j for j, key in enumerate(keys) if key == (kind, k)]
            row[f'{kind}{k}_drop'] = float(np.mean(base[cls] - p[sel, cls]))
            row[f'{kind}{k}_flip'] = float(np.mean(answers(p[sel], fake_index, threshold) != cls))
    return row


def stage4_text():
    """predict_proba of the deployed stage-4 text model, its fake column and decision threshold."""
    from .app import load_model, load_v4
    model = load_v4('fakenewsnet')['models']['text']
    model.set_base(load_model('fakenewsnet')['model'])
    return model.predict_proba, list(model.classes_).index(model.positive), model.threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    te = pd.read_csv(ROOT / 'reports/fakenewsnet/split_manifest.csv').query("split == 'test'")
    sample = pd.concat([g.sample(a.n // 2, random_state=42) for _, g in te.groupby('label')])
    (predict, fake_index, threshold), rng, rows = stage4_text(), np.random.default_rng(42), []
    for i, r in enumerate(sample.itertuples()):
        res = deletion(predict, r.text, rng, fake_index=fake_index, threshold=threshold)
        if res:
            rows.append({'id': r.id, 'label': r.label, **res})
        if i % 50 == 0:
            print(i, len(sample), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'deletion.csv', index=False)
    boot = np.random.default_rng(0)
    summary = {'headlines': len(df), 'model': 'stage 4 text (deployed)', 'answer': f'P(fake) >= {threshold}', 'random_draws': 5}
    for k in KS:
        diff = df[f'top{k}_drop'] - df[f'random{k}_drop']
        ci = np.percentile([diff.values[boot.integers(0, len(diff), len(diff))].mean() for _ in range(2000)], [2.5, 97.5])
        summary[f'k={k}'] = {f'{kind}_mean_drop': round(df[f'{kind}{k}_drop'].mean(), 4) for kind in ('top', 'random', 'least')} | \
                            {f'{kind}_flip_rate': round(df[f'{kind}{k}_flip'].mean(), 4) for kind in ('top', 'random', 'least')} | \
                            {'top_minus_random_95ci': [round(x, 4) for x in ci]}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
