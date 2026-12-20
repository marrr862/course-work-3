"""Multilingual recent-news search (offline: httpx.MockTransport instead of Google News, outlet feeds, Wikipedia)."""
import httpx
import pytest
from fakenews import news_search as ns

RSS = '<rss><channel>{}</channel></rss>'
ITEM = '<item><title>{t}</title><link>https://{host}/{n}</link><pubDate>Mon, 23 Nov 2026 10:00:00 GMT</pubDate>{src}</item>'


def rss(host, titles, publisher=''):
    src = f'<source url="https://{host}">{publisher}</source>' if publisher else ''
    return RSS.format(''.join(ITEM.format(t=t, host=host, n=i, src=src) for i, t in enumerate(titles)))


@pytest.fixture
def web(monkeypatch):
    monkeypatch.setenv('NEWS_SEARCH', '1')
    monkeypatch.setattr(ns, '_feed_cache', {})
    seen = []

    def handler(request):
        url = request.url
        seen.append(url)
        if url.host == 'news.google.com':
            q = url.params['q']
            if 'пашинян' in q.lower():
                return httpx.Response(200, text=rss('ria.ru', ['Пашинян встретится с Путиным в Москве 3 декабря', 'Курс рубля вырос'], 'РИА'))
            if 'pashinyan' in q.lower():
                return httpx.Response(200, text=rss('reuters.com', ['Pashinyan to meet Putin in Moscow on Dec. 3'], 'Reuters'))
            return httpx.Response(200, text=rss('x.com', []))
        if url.host == 'news.am' and url.path == '/arm/rss/':
            return httpx.Response(200, text=rss('news.am', ['Փաշինյանը Մոսկվայում կհանդիպի Պուտինի հետ', 'Երևանում անձրև է']))
        if url.host.endswith('wikipedia.org'):
            lang = url.host.split('.')[0]
            return httpx.Response(200, json={'query': {'search': [{'title': {'en': 'Nikol Pashinyan', 'ru': 'Пашинян, Никол', 'hy': 'Նիկոլ Փաշինյան'}[lang]}]}})
        return httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_key_terms_handle_armenian_and_russian_inflection():
    assert ns.key_terms('Mars has no moons.') == ['mar', 'moon']                 # English unchanged
    ru = ns.key_terms('В США запретили вакцины')
    assert ru == ['сша', 'запре', 'вакци'] and 'вакци' in ns.key_terms('Вакцина от гриппа')
    assert ns.key_terms('Փաշինյանը կհանդիպի Պուտինի հետ') == ['փաշին', 'կհանդ', 'պուտի']
    assert ns.key_terms('Փաշինյանը կհանդիպի', stem=False) == ['փաշինյանը', 'կհանդիպի']   # full words for the query
    assert ns.relevance(ns.key_terms('Пашинян встретится с Путиным'), 'Встреча Пашиняна и Путина') == 1.0


def test_multilingual_search_uses_original_text_translations_outlets_and_wikipedia(web):
    client, seen = web
    translated = []

    def translate(text, lang):
        translated.append(lang)
        return {'ru': 'Пашинян встретится с Путиным в Москве'}[lang]
    r = ns.recent_news_multilingual('Pashinyan to meet Putin in Moscow', 'Փաշինյանը կհանդիպի Պուտինի հետ Մոսկվայում', 'hy',
                                    translate=translate, client=client)
    assert translated == ['ru']                                   # Armenian original is searched as typed
    by = {(a['language'], a['title']) for a in r['articles']}
    assert ('en', 'Pashinyan to meet Putin in Moscow on Dec. 3') in by
    assert ('ru', 'Пашинян встретится с Путиным в Москве 3 декабря') in by
    assert ('hy', 'Փաշինյանը Մոսկվայում կհանդիպի Պուտինի հետ') in by        # found in the news.am feed
    assert not any('рубля' in t or 'անձրև' in t for _, t in by)        # unrelated items filtered out
    assert {w['language'] for w in r['wikipedia']} == {'en', 'hy', 'ru'}
    assert r['available'] and all(v['available'] for v in r['by_language'].values())
    assert any(u.host == 'news.google.com' and u.params['ceid'] == 'RU:ru' for u in seen)


def test_missing_translation_keeps_other_languages(web):
    client, _ = web
    r = ns.recent_news_multilingual('Pashinyan to meet Putin in Moscow', translate=lambda t, lang: None, client=client)
    assert r['by_language']['ru']['error'] == 'translation_unavailable'
    assert r['by_language']['en']['n'] == 1 and r['available']


def test_switched_off_search_does_not_translate(monkeypatch):
    monkeypatch.setenv('NEWS_SEARCH', '0')
    def boom(*a):
        raise AssertionError('must not translate')
    assert ns.recent_news_multilingual('Pashinyan meets Putin', translate=boom)['error'] == 'disabled'


def test_repeated_claim_is_answered_from_cache(monkeypatch):
    import fakenews.translate as tr
    monkeypatch.setenv('NEWS_SEARCH', '1')
    monkeypatch.setattr(ns, '_result_cache', {})
    monkeypatch.setattr(tr, 'available', lambda lang: lang == 'en')        # no translator: only English is searched
    calls = []
    monkeypatch.setattr(ns, 'recent_news', lambda text, **kw: calls.append(text) or
                        {'available': True, 'articles': [{'title': 't', 'url': 'https://a'}], 'query': text, 'error': None})
    monkeypatch.setattr(ns, 'wikipedia_articles', lambda *a, **kw: [])
    first = ns.recent_news_multilingual('Pashinyan meets Putin in Moscow')
    second = ns.recent_news_multilingual('Pashinyan meets Putin in Moscow')
    assert calls == ['Pashinyan meets Putin in Moscow'] and first is second
    ns.recent_news_multilingual('Another claim about Moscow')
    assert len(calls) == 2
