"""Regression tests for the QA hunt of 2026-11-26 (qa-bug-hunt/bug-report-20261126-054748-*.md), High + Medium."""
import html
import re
import httpx
import pytest
from fakenews import telegram_bot as tb
from fakenews.factcheck_search import rating_class
from fakenews.news_search import key_terms
from fakenews.translate import detect_language, pieces, MAX_PART


@pytest.mark.parametrize('rating,expected', [('Inaccurate', 'false'), ('Untrue', 'false'), ('Not correct', 'false'),
                                             ('Not legit', 'false'), ('Unverified', 'unknown'), ('False', 'false'),
                                             ('Mostly True', 'true'), ('Accurate', 'true'), ('Half true', 'mixed')])
def test_1_negated_ratings_are_not_true(rating, expected):
    assert rating_class(rating) == expected


@pytest.mark.parametrize('text,lang', [('Taylor Swift-ը և Travis Kelce-ն ամուսնանում են', 'hy'),
                                       ('Taylor Swift и Travis Kelce поженились', 'ru'),
                                       ('Mars has no moons.', 'en'), ('Putin met Trump in Alaska, says Песков', 'en'),
                                       ('Ελληνική κυβέρνηση ανακοίνωσε COVID μέτρα', 'other')])
def test_2_mixed_script_headlines(text, lang):
    assert detect_language(text) == lang


def test_3_long_text_is_split_not_truncated():
    text = ', '.join(['Կառավարությունը հայտարարել է, որ բյուջեն կավելանա'] * 25) + ', իսկ Ֆրանսիան մերժել է'
    parts = pieces(text)
    assert max(map(len, parts)) <= MAX_PART and parts[-1].endswith('մերժել է')
    assert ''.join(parts).replace(' ', '') == text.replace(' ', '')


def test_4_5_bot_splits_long_replies_and_resends_refused_ones_as_plain_text():
    long = '\n\n'.join(f'<b>Block {i}</b>\n' + 'ա' * 900 for i in range(8))
    chunks = tb.split_message(long)
    assert len(chunks) > 1 and all(tb.visible_length(c) <= tb.MESSAGE_LIMIT for c in chunks)
    assert all(c.count('<b>') == c.count('</b>') for c in chunks)
    sent = []

    def handler(request):
        import json
        body = json.loads(request.content)
        sent.append(body)
        return httpx.Response(200, json={'ok': 'parse_mode' not in body, 'description': 'can\'t parse entities'})
    tb.send_reply(httpx.Client(transport=httpx.MockTransport(handler)), 'https://api.example/botX', 1, '<b>hi</b> &amp; bye', 9)
    assert [('parse_mode' in b) for b in sent] == [True, False] and sent[1]['text'] == 'hi & bye'


def test_6_bot_waits_on_telegram_errors(monkeypatch):
    class Stop(Exception):
        pass
    sleeps, calls = [], []

    def handler(request):
        if request.url.path.endswith('/getMe'):
            return httpx.Response(200, json={'ok': True, 'result': {'username': 'b'}})
        if request.url.path.endswith('/getUpdates'):
            calls.append(1)
            if len(calls) > 3:
                raise Stop
            return httpx.Response(429, json={'ok': False, 'error_code': 429, 'parameters': {'retry_after': 30}})
        return httpx.Response(200, json={'ok': True})
    real_client = httpx.Client
    monkeypatch.setattr(tb.httpx, 'Client', lambda **kw: real_client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(tb, 'single_instance_lock', lambda: object())
    monkeypatch.setattr(tb, 'load_token', lambda: 'TEST')
    monkeypatch.setattr(tb, 'Analyzer', lambda: None)
    monkeypatch.setattr(tb.time, 'sleep', sleeps.append)
    with pytest.raises(Stop):
        tb.main()
    assert sleeps[:3] == [30, 30, 30]


def test_5_news_reply_fits_telegram_limit():
    class Resp:
        def __init__(self, code, data): self.status_code, self._d = code, data
        def json(self): return self._d
        def raise_for_status(self): pass

    class Client:
        def post(self, path, json):
            if path == '/analyze':
                return Resp(200, {'model_prediction': 'fake', 'model_scores': {'fake': .9}, 'model_version': 'stage4_text',
                                  'translated_text': 'T' * 900, 'detected_language': 'hy', 'analyzed_text': 'T' * 900})
            return Resp(200, {'status': 'correction_proposed', 'claims': [{'correction': 'C' * 250}] * 3})
    art = lambda lang: {'url': 'https://n.example/x', 'title': 'H' * 130, 'publisher': 'Outlet', 'published': '2026-11-25', 'language': lang}
    found = {'available': True, 'articles': [art(l) for l in ('en', 'hy', 'ru') for _ in range(3)],
             'wikipedia': [{'url': 'https://en.wikipedia.org/wiki/X', 'title': 'W' * 40, 'language': 'en'}] * 6}
    rev = {'url': 'https://fc.example/1', 'publisher': 'PolitiFact', 'rating': 'False', 'claim': 'c' * 300, 'date': '2026-01-01'}
    reply = tb.Analyzer(client=Client(), news_search=lambda *a: found,
                        factcheck=lambda t: {'available': True, 'reviews': [rev] * 3, 'summary': 'false'}).news('Headline')
    assert tb.visible_length(reply) <= tb.MESSAGE_LIMIT and 'H' * 130 in reply   # news kept, extras dropped


def test_7_possessive_keeps_the_name():
    assert key_terms("Trump's tariffs hit UK's economy")[:2] == ['trump', 'tariff']


def test_8_9_wikipedia_user_pages_rejected_and_links_canonical():
    from fakenews.sources import valid_url, canonical_url
    for bad in ['https://en.wikipedia.org/wiki/User:X/sandbox', 'https://en.wikipedia.org/wiki/Talk:Moon',
                'https://en.wikipedia.org/w/index.php?oldid=1', 'https://en.wikipedia.org/wiki/Draft:Thing']:
        with pytest.raises(ValueError):
            valid_url(bad)
    valid_url('https://en.wikipedia.org/wiki/Star_Wars:_Episode_IV')
    assert canonical_url('https://en.wikipedia.org/wiki/Moon?x=3#History') == 'https://en.wikipedia.org/wiki/Moon'


def test_10_online_lookup_reads_key_from_factcheck_api_key(monkeypatch):
    import fakenews.factcheck_search as fc
    from fakenews.evidence import EvidenceLookup
    monkeypatch.delenv('GOOGLE_FACT_CHECK_API_KEY', raising=False)
    monkeypatch.setattr(fc, 'api_key', lambda: 'from-dotenv')
    monkeypatch.setattr('fakenews.evidence.httpx.get', lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError('offline')))
    assert EvidenceLookup().search('A new unknown claim about budgets', online=True)['online_status'] != 'api_key_missing'


def test_12_encoder_cache_holds_all_site_models():
    from fakenews.advanced_models import encoder
    assert encoder.cache_info().maxsize >= 10


def test_13_validation_error_is_readable(monkeypatch):
    monkeypatch.setenv('WARMUP', '0')
    from fastapi.testclient import TestClient
    from fakenews.app import app
    r = TestClient(app).post('/analyze', json={'text': '   ', 'dataset': 'liar'})
    assert r.status_code == 422 and isinstance(r.json()['detail'], str) and 'English' in r.json()['detail']
