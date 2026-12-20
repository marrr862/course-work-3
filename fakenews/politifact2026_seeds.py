"""PolitiFact 2026 RoBERTa (text + speaker metadata) across three seeds: 42 (the deployed model), 7 and 2026.

Reads the saved test probabilities of each run and reports macro-F1 / accuracy per seed, their mean and sample
standard deviation, and the gain over the previous (LIAR 2007-2016) model on the same 423 test claims.
No retraining: the seed runs were made with
    python -m fakenews.train_transformer --dataset politifact2026 --input liar_meta --model roberta-base \
        --tag rb_meta_s<SEED> --seed <SEED> --max-len 128 --report-dir reports/politifact2026_seeds ...

    .venv/bin/python -m fakenews.politifact2026_seeds
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/politifact2026'
SEEDS = ROOT / 'reports/politifact2026_seeds'
RUNS = {42: BASE / 'politifact2026_rb_meta', 7: SEEDS / 'politifact2026_rb_meta_s7',
        2026: SEEDS / 'politifact2026_rb_meta_s2026'}
PREVIOUS_MODEL_MACRO_F1 = 27.58  # LIAR text + speaker model on the same test claims (reports/politifact2026/results.csv)


def test_split() -> pd.DataFrame:
    manifest = pd.read_csv(BASE / 'split_manifest.csv')
    return manifest[manifest.split == 'test'].reset_index(drop=True)


def previous_model_predictions(test: pd.DataFrame) -> np.ndarray:
    """Cached predictions of the previous LIAR model (text + speaker), checked to be row-aligned with the test split."""
    old = pd.read_csv(BASE / 'old_model_test_predictions.csv')
    if list(old.id) != list(test.id):
        raise ValueError('old_model_test_predictions.csv does not match the test split; rerun fakenews.politifact2026')
    return old.speaker.astype(str).to_numpy()


def score(prefix: Path, y: np.ndarray, reference: np.ndarray) -> dict:
    from .improve_v2 import paired_ci
    from .significance import mcnemar
    classes = np.array(json.loads(Path(f'{prefix}_history.json').read_text())['classes'])
    proba = np.load(f'{prefix}_test.npy')
    if len(proba) != len(y):
        raise ValueError(f'{prefix}_test.npy has {len(proba)} rows, the test split has {len(y)}')
    pred = classes[proba.argmax(1)].astype(str)
    macro = f1_score(y, pred, average='macro')
    _, _, p_value = mcnemar(y, reference, pred)
    return {'macro_f1': round(macro * 100, 2), 'accuracy': round(accuracy_score(y, pred) * 100, 2),
            'delta_vs_previous_pp': round((macro - f1_score(y, reference, average='macro')) * 100, 2),
            'delta_95ci_pp': [round(100 * x, 2) for x in paired_ci(y, reference, pred)],
            'mcnemar_p': round(p_value, 4)}


def run() -> dict:
    test = test_split()
    y = test.label.astype(str).to_numpy()
    reference = previous_model_predictions(test)
    per_seed = {seed: score(prefix, y, reference) for seed, prefix in RUNS.items()}
    f1 = np.array([r['macro_f1'] for r in per_seed.values()])
    acc = np.array([r['accuracy'] for r in per_seed.values()])
    return {'test_claims': int(len(y)), 'per_seed': per_seed,
            'macro_f1_mean': round(float(f1.mean()), 2), 'macro_f1_sd': round(float(f1.std(ddof=1)), 2),
            'accuracy_mean': round(float(acc.mean()), 2), 'accuracy_sd': round(float(acc.std(ddof=1)), 2),
            'gain_over_previous_model_pp': round(float(f1.mean()) - PREVIOUS_MODEL_MACRO_F1, 2),
            'min_gain_over_previous_model_pp': round(float(f1.min()) - PREVIOUS_MODEL_MACRO_F1, 2)}


def write_report(summary: dict) -> None:
    rows = '\n'.join(f"| {seed} | {r['macro_f1']:.2f} | {r['accuracy']:.2f} | +{r['delta_vs_previous_pp']:.2f} "
                     f"[{r['delta_95ci_pp'][0]:.2f}; {r['delta_95ci_pp'][1]:.2f}] | {r['mcnemar_p']:.3f} |"
                     for seed, r in summary['per_seed'].items())
    text = f"""# PolitiFact 2026: RoBERTa (текст + автор) на трёх seed

Тест: {summary['test_claims']} утверждений (июль 2025 – ноябрь 2026), те же данные и параметры, меняется только seed.

| Seed | Macro-F1, % | Accuracy, % | Прирост над прежней моделью, п.п. [95% bootstrap] | McNemar p |
|---|---|---|---|---|
{rows}
| **Среднее ± SD** | **{summary['macro_f1_mean']:.2f} ± {summary['macro_f1_sd']:.2f}** | **{summary['accuracy_mean']:.2f} ± {summary['accuracy_sd']:.2f}** | +{summary['gain_over_previous_model_pp']:.2f} | |

Прирост над прежней моделью (LIAR 2007–2016, {PREVIOUS_MODEL_MACRO_F1}%): в среднем +{summary['gain_over_previous_model_pp']:.2f} п.п.,
у худшего seed +{summary['min_gain_over_previous_model_pp']:.2f} п.п. На сайте и в боте работает seed 42.

Воспроизведение: `.venv/bin/python -m fakenews.politifact2026_seeds`.
"""
    (SEEDS / 'RESULTS_RU.md').write_text(text)
    (SEEDS / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    result = run()
    write_report(result)
    print(json.dumps(result, indent=2))
