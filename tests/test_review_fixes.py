"""Regression tests for the fixes from the pre-defense code review."""
import numpy as np
import pytest

from fakenews import sources, translate
from fakenews.selective import wilson
from fakenews.significance import mcnemar


def test_wilson_matches_reported_interval():
    low, high = wilson(216, 240)  # PolitiFact 2026, 2-class, threshold 0.852: 216 of 240 answered claims correct
    assert round(low * 100, 1) == 85.6 and round(high * 100, 1) == 93.2


def test_wilson_empty_sample_is_nan():
    assert all(np.isnan(x) for x in wilson(0, 0))


def test_mcnemar_counts_order():
    y = np.array(['fake', 'real', 'real'])
    reference = np.array(['real', 'real', 'real'])   # wrong on the first item only
    variant = np.array(['fake', 'fake', 'real'])     # wrong on the second item only
    only_reference_wrong, only_variant_wrong, _ = mcnemar(y, reference, variant)
    assert (only_reference_wrong, only_variant_wrong) == (1, 1)
    only_reference_wrong, only_variant_wrong, _ = mcnemar(y, reference, y)
    assert (only_reference_wrong, only_variant_wrong) == (1, 0)


def test_corrupt_source_cache_file_is_skipped(tmp_path, monkeypatch):
    (tmp_path / 'good.json').write_text('{"id": "a", "text": "Mars has two moons."}')
    (tmp_path / 'broken.json').write_text('{"id": "b", "text": "trunc')
    monkeypatch.setattr(sources, 'CACHE', tmp_path)
    documents = sources.cached_sources()
    assert [d['id'] for d in documents] == ['a']


def test_long_armenian_text_is_rejected_before_translation(monkeypatch):
    monkeypatch.setattr(translate, 'available', lambda lang: True)
    monkeypatch.setattr(translate, 'translate', lambda *a: pytest.fail('should not translate'))
    with pytest.raises(ValueError, match='limited'):
        translate.to_english('Բարև ' * 500)


def test_bot_commands_with_bot_name_and_exact_match():
    from fakenews.telegram_bot import HELP, reply_for

    class NoAnalyzer:
        def liar(self, claim):
            return 'liar:' + claim

    assert reply_for('/start@fakenews_check_am_bot', NoAnalyzer()) == HELP
    assert reply_for('/HELP', NoAnalyzer()) == HELP
    assert reply_for('/liar@fakenews_check_am_bot Says taxes doubled in 2020.', NoAnalyzer()) == 'liar:Says taxes doubled in 2020.'
    assert 'Անհայտ' in reply_for('/liarfoo Says taxes doubled.', NoAnalyzer())


def test_politifact2026_seeds_reproduces_published_seed42_and_rejects_misaligned_predictions(tmp_path):
    import numpy as np
    import pandas as pd
    import pytest
    from fakenews import politifact2026_seeds as ps
    summary = ps.run()
    assert summary['per_seed'][42]['macro_f1'] == 35.53  # matches reports/politifact2026/results.csv
    assert summary['per_seed'][42]['delta_vs_previous_pp'] == 7.95
    assert len(summary['per_seed']) == 3
    y = ps.test_split().label.astype(str).to_numpy()
    prefix = tmp_path / 'short'
    (tmp_path / 'short_history.json').write_text('{"classes": ["false", "true"]}')
    np.save(tmp_path / 'short_test.npy', np.zeros((5, 2)))
    with pytest.raises(ValueError):
        ps.score(prefix, y, y)
    with pytest.raises(ValueError):
        ps.previous_model_predictions(pd.DataFrame({'id': ['x']}))


def test_liar_command_without_claim_asks_for_the_claim():
    from fakenews.telegram_bot import LIAR_HINT, reply_for
    assert reply_for('/liar', None) == LIAR_HINT
    assert reply_for('/liar@fakenews_check_am_bot   ', None) == LIAR_HINT


def test_voice_note_just_over_the_limit_is_reported_as_too_long(monkeypatch):
    import numpy as np
    from fakenews import voice
    from fakenews.telegram_bot import voice_reply

    class Decoded:
        stdout = np.zeros(int(60.5 * voice.RATE), dtype=np.float32).tobytes()

    monkeypatch.setattr(voice.subprocess, 'run', lambda *a, **k: Decoded())

    class Response:
        def __init__(self, data=None, content=b''):
            self._data, self.content = data, content

        def json(self):
            return self._data

    class Http:
        def get(self, url, params=None):
            if url.endswith('/getFile'):
                return Response({'ok': True, 'result': {'file_path': 'voice/1.oga'}})
            return Response(content=b'ogg')

    message = {'voice': {'file_id': 'x', 'duration': 60, 'file_size': 100}}
    assert 'շատ երկար' in voice_reply(Http(), 'https://api.telegram.org/botTOKEN', message, None, transcribe=voice.decode)


def test_deletion_measures_the_answer_given_by_the_decision_threshold():
    import numpy as np
    import pytest
    from fakenews.explain_check import deletion

    def predict_proba(texts):  # columns as the deployed model: [fake, real]; P(fake) 0.40 >= 0.33 -> answer fake
        return np.array([[0.40, 0.60] if len(t.split()) == 5 else [0.20, 0.80] for t in texts])

    row = deletion(predict_proba, 'one two three four five', np.random.default_rng(0), fake_index=0, threshold=0.33)
    assert row['base'] == pytest.approx(0.40)
    assert row['top1_flip'] == 1.0  # P(fake) falls to 0.20 < 0.33: the answer flips to real
    plain = deletion(predict_proba, 'one two three four five', np.random.default_rng(0))
    assert plain['base'] == pytest.approx(0.60)  # without a threshold: argmax, as before


def test_legacy_liar_switch_serves_the_old_model_and_restores_the_deployed_one(monkeypatch):
    from types import SimpleNamespace
    from fakenews import app as app_module
    calls = []
    monkeypatch.setattr(app_module, 'load_v2', lambda name: {'models': {}})
    monkeypatch.setattr(app_module, 'load_v4', lambda name: None)
    monkeypatch.setattr(app_module, 'load_politifact2026', lambda: calls.append('new') or None)
    request = SimpleNamespace(dataset='liar', model='auto', decision_mode='standard', metadata=None, text='x')
    with app_module.legacy_liar_model():
        assert app_module.stage2(request, {}) is None
    assert calls == []  # the PolitiFact-2026 model is not consulted inside the block
    app_module.stage2(request, {})
    assert calls == ['new'] and app_module.LEGACY_LIAR['on'] is False


def test_old_liar_prediction_refuses_an_answer_from_the_new_model():
    import pytest
    from fakenews.politifact2026 import old_liar_prediction

    class Client:
        def __init__(self, version):
            self.version = version

        def post(self, url, json):
            return type('R', (), {'json': lambda s: {'model_version': self.version, 'model_prediction': 'false'}})()

    assert old_liar_prediction(Client('stage4_metadata'), {}) == 'false'
    with pytest.raises(RuntimeError):
        old_liar_prediction(Client('politifact2026'), {})
