"""Stage 6 (DeBERTa / seed averaging), Armenian input and CoAID health topic."""
import numpy as np
import pandas as pd
import pytest
from fakenews import coaid, armenian, stage6
from fakenews.improve_v2 import ROOT


def load(dataset, kind):
    """fakenews.train_transformer.load; skipped where torch is not installed (CI on a fresh clone)."""
    pytest.importorskip('torch')
    from fakenews.train_transformer import load as load_split
    return load_split(dataset, kind)


# ---------------- CoAID ----------------

def test_fix_repairs_mac_roman_quotes_and_keeps_clean_text():
    assert coaid.fix('Trump says Òwe will winÓ') == 'Trump says “we will win”'
    assert coaid.fix('Plain headline about masks') == 'Plain headline about masks'


def test_topic_maps_id_prefixes():
    assert list(coaid.topic(['gossipcop-1', 'politifact2', 'coaid-7'])) == \
        ['celebrity (GossipCop)', 'politics (PolitiFact)', 'health (CoAID)']


def test_prepare_labels_by_file_name_dedups_and_drops_conflicts(tmp_path, monkeypatch):
    raw = tmp_path / 'FakeNewsNet-master' / 'raw'   # folder name contains "Fake": label must come from the file name
    raw.mkdir(parents=True)
    fake = [f'Garlic cures the virus claim number {i}' for i in range(20)] + ['Same title in both files', 'Too short']
    real = [f'Health agency publishes weekly report {i}' for i in range(80)] + ['same title, in both files!',
                                                                                'Health agency publishes weekly report 0']
    pd.DataFrame({'title': fake, 'news_url': 'u'}).to_csv(raw / '05-01-2020_NewsFakeCOVID-19.csv', index=False)
    pd.DataFrame({'title': real, 'news_url': 'u'}).to_csv(raw / '05-01-2020_NewsRealCOVID-19.csv', index=False)
    monkeypatch.setattr(coaid, 'RAW', raw)
    monkeypatch.setattr(coaid, 'OUT', tmp_path / 'out')
    coaid.prepare()
    m = pd.read_csv(tmp_path / 'out/split_manifest.csv')
    assert (m.label == 'fake').sum() == 20 and (m.label == 'real').sum() == 80   # conflict dropped, duplicate kept once
    assert not m.text.str.lower().str.contains('both files').any() and 'Too short' not in set(m.text)
    assert m.id.is_unique and m.text.is_unique
    assert m.split.value_counts().to_dict() == {'train': 70, 'valid': 15, 'test': 15}
    assert set(m.query("split == 'test'").label) == {'fake', 'real'}


def test_plain_removes_style_cues_but_keeps_words_and_apostrophes():
    assert coaid.plain('\u201cGarlic cures COVID-19,\u201d says doctor.') == 'Garlic cures COVID-19, says doctor'
    assert coaid.plain("Trump's plan: don't panic!!") == "Trump's plan: don't panic"
    assert coaid.plain('Is it safe?') == 'Is it safe?'
    f = coaid.style_features(['A b c.', 'x "y" z', coaid.plain('x "y" z.')])
    assert f.tolist() == [[1, 0, 3], [0, 1, 3], [0, 0, 3]]


@pytest.mark.skipif(not (ROOT / 'reports/coaid/split_manifest.csv').exists(), reason='run fakenews.coaid prepare first')
def test_plain_dataset_has_same_rows_without_cues():
    tr, _, te = load('fnn_coaid', 'title')
    ptr, _, pte = load('fnn_coaid_plain', 'title')
    assert te.id.tolist() == pte.id.tolist() and len(tr) == len(ptr)
    h = pte[pte.id.str.startswith('coaid')].text
    assert not h.str.contains(r'[.!]\s*$|["\u201c\u201d]').any()


@pytest.mark.skipif(not (ROOT / 'reports/coaid/split_manifest.csv').exists(), reason='run fakenews.coaid prepare first')
def test_fnn_coaid_control_trains_without_health_but_tests_on_it():
    tr, va, te = load('fnn_coaid', 'title')
    ctr, cva, cte = load('fnn_coaid_fnntrain', 'title')
    assert tr.id.str.startswith('coaid').any() and not ctr.id.str.startswith('coaid').any()
    assert va.id.tolist() == cva.id.tolist() and te.id.tolist() == cte.id.tolist()  # same rows, same order for by_topic
    assert te.id.str.startswith('coaid').any() and not set(tr.id) & set(te.id)


# ---------------- Armenian ----------------

def test_armenian_letter_pattern():
    s = pd.Series(['Blake Shelton wins award', 'Բլեյք Շելտոն', 'mixed ա text'])
    assert s.str.contains(armenian.ARMENIAN).tolist() == [False, True, True]


def test_append_resumes_without_repeating_header(tmp_path):
    p = tmp_path / 'part.csv'
    armenian._append(p, pd.DataFrame({'id': [1], 'text_hy': ['ա']}))
    armenian._append(p, pd.DataFrame({'id': [2], 'text_hy': ['բ']}))
    assert pd.read_csv(p).id.tolist() == [1, 2]


@pytest.mark.skipif(not armenian.HY.exists(), reason='run fakenews.armenian translate first')
def test_mixed_input_trains_on_both_languages_and_tests_in_armenian():
    tr, va, te = load('fakenewsnet', 'title_mix')
    htr, hva, hte = load('fakenewsnet', 'title_hy')
    assert len(tr) == 2 * len(htr) and tr.text.notna().all()
    assert va.text.tolist() == hva.text.tolist() and te.text.tolist() == hte.text.tolist()
    assert te.text.str.contains(armenian.ARMENIAN).mean() > .95
    assert len(te) == (armenian.manifest().split == 'test').sum()


# ---------------- Stage 6 ----------------

def test_fit_meta_uses_informative_component():
    rng = np.random.default_rng(0)
    y = np.array(['fake'] * 100 + ['real'] * 300)
    good = np.clip(np.where(y == 'fake', .8, .2) + rng.normal(0, .1, len(y)), .01, .99)
    noise = rng.uniform(.01, .99, len(y))
    comps = {'good': (good, good, False), 'noise': (noise, noise, False)}
    f, pred, info = stage6.fit_meta(y, comps, ['good', 'noise'])
    assert f > .95 and (pred == y).mean() > .95
    assert info['coef_towards_fake']['good'] > 5 * abs(info['coef_towards_fake']['noise'])


def test_variants_keep_url_components_out_of_text_mode(monkeypatch):
    class Stack:
        def __init__(self, c): self.components = c
    monkeypatch.setattr(stage6.joblib, 'load', lambda p: {'models': {'text': Stack(['a', 'electra']),
                                                                      'domain': Stack(['a', 'electra', 'rb_url'])}})
    comps = {n: (None, None, 'url' in n) for n in ['a', 'electra', 'rb_url', 'electra_avg', 'rb_url_avg', 'deberta', 'deberta_url']}
    v = stage6.variants(comps)
    assert v['text: stage 4'] == ('text', ['a', 'electra'])
    assert v['text: seed-averaged'] == ('text', ['a', 'electra_avg'])
    assert v['text: seed-averaged + new'] == ('text', ['a', 'electra_avg', 'deberta'])
    assert 'text: seed-averaged + deberta_url' not in v
    assert v['url: seed-averaged + new'] == ('url', ['a', 'electra_avg', 'rb_url_avg', 'deberta', 'deberta_url'])


# ---------------- "model is not sure" ----------------

def test_choose_band_respects_target_share():
    from fakenews.uncertainty import choose_band, split_report
    p = np.linspace(0, 1, 1001)
    w = choose_band(p, .5, target=.15)
    assert (np.abs(p - .5) < w).mean() <= .15 and (np.abs(p - .5) < w + .01).mean() > .15
    y = np.where(p >= .5, 'fake', 'real')
    r = split_report(y, p, .5, w)
    assert r['confident']['accuracy'] == 1.0 and r['confident']['n'] + r['uncertain']['n'] == len(p)


def test_is_uncertain_only_for_stage4_near_threshold(monkeypatch):
    from fakenews import app as app_module
    monkeypatch.setattr(app_module, 'uncertainty_bands', lambda: {'text': {'band': .1}, 'domain': {'band': .2}})
    assert app_module.is_uncertain('stage4_text', np.array([.38, .62]), .33) is True
    assert app_module.is_uncertain('stage4_text', np.array([.50, .50]), .33) is False
    assert app_module.is_uncertain('stage4_domain', np.array([.60, .40]), .47) is True
    assert app_module.is_uncertain('stage1', np.array([.33, .67]), .5) is None
    assert app_module.is_uncertain('stage4_text', None, .33) is None
    monkeypatch.setattr(app_module, 'uncertainty_bands', lambda: {})
    assert app_module.is_uncertain('stage4_text', np.array([.33, .67]), .33) is None


# ---------------- warm-up ----------------

def test_warm_up_runs_requests_and_reports_in_health(monkeypatch):
    from fastapi.testclient import TestClient
    import fakenews.translate as tr
    from fakenews import app as app_module
    monkeypatch.setattr(app_module, 'WARMUP_REQUESTS', [('/verify', {'text': 'Mars has no moons.', 'live': False})])
    monkeypatch.setattr(tr, 'available', lambda lang: lang == 'en')
    monkeypatch.setattr(app_module, 'WARM', {'done': False, 'seconds': None, 'error': None})
    assert TestClient(app_module.app).get('/health').json()['warm']['done'] is False
    app_module.warm_up()
    warm = TestClient(app_module.app).get('/health').json()['warm']
    assert warm['done'] is True and warm['error'] is None and warm['seconds'] >= 0


def test_warm_up_can_be_switched_off(monkeypatch):
    from fastapi.testclient import TestClient
    from fakenews import app as app_module
    started = []
    monkeypatch.setenv('WARMUP', '0')
    monkeypatch.setattr(app_module, 'warm_up', lambda: started.append(1))
    with TestClient(app_module.app):
        pass
    assert started == []


# ---------------- experimental Armenian mode on the site ----------------

@pytest.fixture
def armenian_bundle(monkeypatch):
    from fakenews import app as app_module
    monkeypatch.setattr(app_module, 'load_armenian_combine', lambda: {'model_dirs': [], 'meta': None, 'threshold': .5})
    monkeypatch.setattr(app_module, 'armenian_combined', lambda bundle, s4, text: np.array([.9, .1]))
    return app_module


def test_armenian_mode_is_used_only_for_armenian_headlines(armenian_bundle):
    from fastapi.testclient import TestClient
    import fakenews.translate as tr
    c = TestClient(armenian_bundle.app)
    en = c.post('/analyze', json={'text': 'Celebrity couple announces surprise wedding', 'dataset': 'fakenewsnet',
                                  'armenian_mode': True, 'explain': True}).json()
    assert en['armenian_mode'] == 'not_applicable' and en['model_version'] == 'stage4_text'
    if not tr.available('hy'):
        pytest.skip('NLLB translation model not installed')
    hy = c.post('/analyze', json={'text': 'Աստղային զույգը հայտարարել է հարսանիքի մասին', 'dataset': 'fakenewsnet',
                                  'armenian_mode': True, 'explain': True}).json()
    assert hy['armenian_mode'] == 'used' and hy['model_version'] == 'stage4_text_hy_xlmr'
    assert hy['model_prediction'] == 'fake' and hy['model_scores']['fake'] == pytest.approx(.9)
    assert hy['explanation'] is None and hy['uncertain'] is None
    off = c.post('/analyze', json={'text': 'Աստղային զույգը հայտարարել է հարսանիքի մասին', 'dataset': 'fakenewsnet'}).json()
    assert off['armenian_mode'] is None and off['model_version'] == 'stage4_text'


def test_armenian_mode_reports_missing_models(monkeypatch):
    from fastapi.testclient import TestClient
    from fakenews import app as app_module
    monkeypatch.setattr(app_module, 'load_armenian_combine', lambda: None)
    c = TestClient(app_module.app)
    r = c.post('/analyze', json={'text': 'Celebrity couple announces surprise wedding', 'dataset': 'fakenewsnet', 'armenian_mode': True}).json()
    assert r['armenian_mode'] == 'unavailable' and r['model_version'] == 'stage4_text'
    assert c.get('/health').json()['armenian_mode_ready'] is False
