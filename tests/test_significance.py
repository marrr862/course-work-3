import numpy as np
import pandas as pd
from fakenews.significance import holm, mcnemar
from fakenews.seed_variance import summarise


def test_mcnemar_counts_discordant_errors_only():
    y = np.array(['fake'] * 6 + ['real'] * 4)
    a = y.copy(); a[:3] = 'real'          # A wrong on items 0-2
    b = y.copy(); b[2:4] = 'real'         # B wrong on items 2-3 (item 2 wrong for both)
    n01, n10, p = mcnemar(y, a, b)
    assert (n01, n10) == (2, 1) and 0 < p <= 1


def test_mcnemar_identical_models_and_strong_difference():
    y = np.array(['fake', 'real'] * 50)
    assert mcnemar(y, y, y) == (0, 0, 1.0)
    bad = np.where(y == 'fake', 'real', 'fake')
    assert mcnemar(y, bad, y)[2] < 1e-20


def test_holm_is_monotone_and_bounded():
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5])
    assert (adj <= 1).all()


def test_seed_summary_mean_std():
    df = pd.DataFrame({'model': ['m'] * 3, 'accuracy': [.8, .82, .84], 'macro_f1': [.7, .72, .74], 'fake_recall': [.5, .5, .5]})
    s = summarise(df, 'model').iloc[0]
    assert np.isclose(s.macro_f1_mean, .72) and np.isclose(s.macro_f1_std, .02) and s.n_seeds == 3
