import numpy as np
import pandas as pd
from fakenews.extra_experiments import PERTURB, perturb, TfidfLR, fit_eval


def test_perturbations_are_deterministic_and_change_text():
    texts = ['Breaking: Senator says the economy grew faster than ever before!'] * 5
    for name in PERTURB:
        a, b = perturb(texts, name), perturb(texts, name)
        assert a == b and all(isinstance(t, str) and t for t in a)
    assert perturb(texts, 'clean') == texts
    assert perturb(texts, 'lower case')[0] == texts[0].lower()
    assert '!' not in perturb(texts, 'no punctuation')[0] and ':' not in perturb(texts, 'no punctuation')[0]
    assert len(perturb(texts, 'first half of headline')[0].split()) == 5
    assert perturb(texts, 'typos (20% of words)') != texts


def test_typos_keep_word_count_and_letters():
    t = 'Celebrity couple announces surprising divorce after twenty years'
    out = perturb([t] * 20, 'typos (20% of words)')
    for o in out:
        assert len(o.split()) == len(t.split()) and sorted(o) == sorted(t)


def test_tfidf_lr_learns_separable_toy_data():
    fake = ['shocking secret cure doctors hate', 'you will not believe this shocking trick'] * 20
    real = ['senate passes annual budget bill', 'city council approves new budget plan'] * 20
    d = pd.DataFrame({'text': fake + real, 'label': ['fake'] * 40 + ['real'] * 40, 'urltext': ['no link'] * 80})
    t, res = fit_eval(TfidfLR(), d, d, {'same': d})
    assert 0.2 <= t <= 0.8 and res['same']['macro_f1'] == 1.0
    assert np.isclose(res['same']['fake_recall'], 1.0)
