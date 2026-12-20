"""Fresh PolitiFact test set, explanation deletion test, near-duplicate check (offline)."""
import numpy as np
from fakenews.fresh import parse_list, binary
from fakenews.explain_check import deletion
from fakenews.leakage import nearest_train

ITEM = '''<div class="pf-post-list-item my-4 py-3"><a class="pf-statement-person" href="https://politifact.com/personalities/{slug}/" alt="x">{name}</a>
<span class="pf-statement-date">
    stated on {when} in an X post:
</span><a href="https://politifact.com/factchecks/2026/nov/23/{slug}/a/" class="pf-statement-quote pf-statement-quote-{css} text-dark">
    “{claim}”
</a></div>'''


def test_parse_list_maps_politifact_scale_to_liar_labels():
    page = 'head' + ''.join(ITEM.format(**x) for x in [
        {'slug': 'angie-nixon', 'name': 'Angie Nixon', 'when': 'November 18, 2026', 'css': 'mostly-false', 'claim': 'DeSantis vetoed tons of projects'},
        {'slug': 'tiktok-posts', 'name': 'TikTok posts', 'when': 'March 2, 2025', 'css': 'pants-fire', 'claim': 'A blackout will happen &amp; last 90 days'},
        {'slug': 'joe-doe', 'name': 'Joe Doe', 'when': 'May 1, 2025', 'css': 'full-flop', 'claim': 'Changed his mind'}])
    rows = parse_list(page)
    assert [r['label'] for r in rows] == ['barely-true', 'pants-fire']            # flip-o-meter item dropped
    assert rows[0]['speaker'] == 'angie-nixon' and rows[0]['date'] == '2026-11-18' and rows[0]['context'] == 'an X post'
    assert rows[1]['text'] == 'A blackout will happen & last 90 days'
    assert list(binary(['false', 'pants-fire', 'true', 'mostly-true', 'half-true', 'barely-true'])) == \
        ['fake', 'fake', 'real', 'real', None, None]


def test_deletion_finds_the_word_the_model_uses():
    def predict(texts):  # toy model: "fake" iff the word "shocking" is present
        p = np.array([.9 if 'shocking' in t.split() else .2 for t in texts])
        return np.column_stack([p, 1 - p])
    r = deletion(predict, 'shocking secret about the famous singer', np.random.default_rng(0))
    assert r['top1_drop'] > .6 and r['top1_flip'] == 1.0
    assert r['least1_drop'] == 0 and r['random1_drop'] < r['top1_drop']
    assert deletion(predict, 'two words', np.random.default_rng(0)) is None


def test_nearest_train_finds_near_copies():
    sim, idx = nearest_train(['Senate passes budget bill', 'Singer secretly married in Vegas'],
                             ['Singer secretly married in Las Vegas', 'Completely unrelated text here'])
    assert idx[0] == 1 and sim[0] > .5 and sim[1] < .2
