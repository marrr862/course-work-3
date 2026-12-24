"""Choose one evidence model on validation, then score it ONCE on test (rules: reports/politifact2026_evidence/PLAN_RU.md).

    python -m fakenews.evidence_evaluate valid
    python -m fakenews.evidence_evaluate test --candidate A
    python -m fakenews.evidence_evaluate backtest      # with against without history, trained to 2020, scored on 2022-2024
"""
import argparse
import json
import numpy as np
from .evidence2026 import OUT, manifest
from .improve_v2 import ROOT, M, paired_ci
from .politifact2026 import MODEL_CLASSES
from .significance import mcnemar

CLASSES = np.array(MODEL_CLASSES)
FALSE_SIDE = ['pants-fire', 'false', 'barely-true']
LLM_WEIGHT, ORDINAL_WEIGHT = .3, .25
BASE = ['politifact2026/politifact2026_rb_meta', 'politifact2026_seeds/politifact2026_rb_meta_s7', 'politifact2026_seeds/politifact2026_rb_meta_s2026']
HISTORY = [f'politifact2026_evidence/politifact2026_rb_history{s}' for s in ('', '_s7', '_s2026')]


def load(stem, split):
    return np.load(ROOT / f'reports/{stem}_{split}.npy')


def mean(stems, split):
    return np.mean([load(s, split) for s in stems], axis=0)


def candidate(name, split):
    history = mean(HISTORY, split)
    if name == 'B':
        return (1 - ORDINAL_WEIGHT) * history + ORDINAL_WEIGHT * load('politifact2026_evidence/politifact2026_rb_ordinal', split)
    if name == 'C':
        llm = np.load(OUT / f'llm_evidence_{split}.npy')
        return np.exp((1 - LLM_WEIGHT) * np.log(history + 1e-9) + LLM_WEIGHT * np.log(llm + 1e-9))
    if name == 'D':
        return (history + mean(BASE, split)) / 2
    return history


def side(labels):
    return np.where(np.isin(labels, FALSE_SIDE), 'false-ish', 'true-ish')


def score(y, deployed, prediction):
    return {**{k: round(100 * v, 2) for k, v in M(y, prediction).items()},
            'binary_macro_f1': round(100 * M(side(y), side(prediction))['macro_f1'], 2),
            'delta_pp': round(100 * (M(y, prediction)['macro_f1'] - M(y, deployed)['macro_f1']), 2),
            'delta_95ci_pp': [round(100 * v, 2) for v in paired_ci(y, deployed, prediction)],
            'mcnemar_p': round(mcnemar(y, deployed, prediction)[2], 4)}


def labels(probabilities):
    return CLASSES[probabilities.argmax(1)]


def backtest_pair(y, year, without, history):
    return {'without_history': score(y, without, without), 'with_history': score(y, without, history),
            'years': {t: {'n': int((year == t).sum()), 'false_share': round(100 * float((y[year == t] == 'false').mean()), 1),
                          'without_history': score(y[year == t], without[year == t], without[year == t])['macro_f1'],
                          'with_history': score(y[year == t], without[year == t], history[year == t])} for t in sorted(set(year))},
            'recall': {c: [round(100 * float((p[y == c] == c).mean()), 1) for p in (without, history)] for c in CLASSES}}


def backtest():
    from .train_transformer import load as load_data
    test = load_data('politifact2026_backtest', 'liar_meta')[2]
    y = test.label.to_numpy(dtype=object).astype(str)
    year = test.date.astype(str).str[:4].to_numpy(dtype=object).astype(str)
    stems = {seed: [f'politifact2026_evidence/politifact2026_backtest_rb_{k}{s}' for k in ('meta', 'history')] for seed, s in (('42', ''), ('7', '_s7'))}
    result = {'n': len(y), 'seeds': {seed: backtest_pair(y, year, *(labels(load(s, 'test')) for s in pair)) for seed, pair in stems.items()},
              'mean_of_seeds': backtest_pair(y, year, *(labels(mean(pair, 'test')) for pair in zip(*stems.values())))}
    (OUT / 'results_backtest.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('split', choices=['valid', 'test', 'backtest'])
    ap.add_argument('--candidate', choices=list('ABCD'), help='required for test: the one chosen on validation')
    a = ap.parse_args()
    if a.split == 'backtest':
        return backtest()
    if a.split == 'test' and not a.candidate:
        ap.error('test needs --candidate')
    y = manifest().query('split == @a.split').label.to_numpy(dtype=object).astype(str)
    deployed = labels(load(BASE[0], a.split))
    models = {'deployed': load(BASE[0], a.split)}
    if a.split == 'valid':
        models.update({f'single {s.split("rb_")[1]}': load(s, 'valid') for s in BASE[1:] + HISTORY + ['politifact2026_evidence/politifact2026_rb_ordinal']})
        models['base 3 seeds'] = mean(BASE, 'valid')
        for variant in ('claim', 'evidence'):
            path = OUT / f'llm_{variant}_valid.npy'
            if path.exists():
                models[f'qwen3:8b {variant}'] = np.load(path)
        models.update({n: candidate(n, 'valid') for n in 'ABCD' if n != 'C' or (OUT / 'llm_evidence_valid.npy').exists()})
    else:
        models[a.candidate] = candidate(a.candidate, 'test')
        models.update({f'explanation only: {s.split("rb_")[1]}': load(s, 'test') for s in HISTORY})
    result = {name: score(y, deployed, labels(p)) for name, p in models.items()}
    (OUT / f'results_{a.split}.json').write_text(json.dumps({'n': len(y), 'candidate': a.candidate, 'models': result}, indent=1))
    for name, r in result.items():
        print(f'{name:28}', r)


if __name__ == '__main__':
    main()
