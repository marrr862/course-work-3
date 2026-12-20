import numpy as np
import pandas as pd
from fakenews.data import LABELS
from fakenews.llm_baseline import build_prompt, few_shot_examples, fnn_score, liar_probs, option_logprobs


def test_option_logprobs_merges_variants_and_floors_missing():
    top = {'fake': np.log(.6), ' Fake': np.log(.2), 'The': np.log(.1)}
    lp = option_logprobs(top, ['fake', 'real'])
    assert np.isclose(np.exp(lp['fake']), .8)
    assert lp['real'] == min(top.values()) - 1


def test_fnn_score_sign():
    assert fnn_score({'fake': -0.1, 'real': -3}) > 0 > fnn_score({'fake': -3, 'real': -0.1})


def test_liar_probs_sum_to_one_and_follow_letters():
    p = liar_probs({'D': -0.01, 'F': -5, 'A': -6})
    assert np.isclose(p.sum(), 1) and p.argmax() == 3


def test_few_shot_uses_train_only_and_is_balanced():
    train = pd.DataFrame({'text': [f't{i}' for i in range(60)], 'label': (LABELS * 10)})
    ex = few_shot_examples(train, 'liar')
    assert sorted(ex.label) == sorted(LABELS) and set(ex.text) <= set(train.text)
    fnn = pd.DataFrame({'text': [f'h{i}' for i in range(20)], 'label': ['fake', 'real'] * 10})
    assert (few_shot_examples(fnn, 'fakenewsnet').label.value_counts() == 4).all()


def test_prompt_contains_item_and_letter_answers():
    ex = pd.DataFrame({'text': ['x'], 'label': ['true']})
    p = build_prompt('Taxes doubled.', 'liar', ex)
    assert 'Statement: "Taxes doubled."' in p and 'Answer: F' in p and p.endswith('Answer:')
    assert 'fake or real' in build_prompt('Hello', 'fakenewsnet')
