"""Live internet search is off unless LIVE_SEARCH=1 (or NEWS_SEARCH / FACTCHECK_SEARCH=1 for one part)."""
from fastapi.testclient import TestClient
from fakenews import live
from fakenews.app import app
from fakenews.factcheck_search import factcheck_search
from fakenews.news_search import recent_news


def test_switch_defaults_and_overrides(monkeypatch):
    for name in ['LIVE_SEARCH', 'NEWS_SEARCH', 'FACTCHECK_SEARCH']:
        monkeypatch.delenv(name, raising=False)
    assert not live.enabled() and not live.enabled('NEWS_SEARCH')
    monkeypatch.setenv('NEWS_SEARCH', '1')
    assert live.enabled('NEWS_SEARCH') and not live.enabled('FACTCHECK_SEARCH')
    monkeypatch.setenv('LIVE_SEARCH', '1')
    monkeypatch.setenv('NEWS_SEARCH', '0')
    assert live.enabled() and live.enabled('FACTCHECK_SEARCH') and not live.enabled('NEWS_SEARCH')


def test_nothing_is_fetched_by_default(monkeypatch):
    for name in ['LIVE_SEARCH', 'NEWS_SEARCH', 'FACTCHECK_SEARCH']:
        monkeypatch.delenv(name, raising=False)

    class NoNetwork:
        def get(self, *a, **k):
            raise AssertionError('network used while live search is off')
    assert recent_news('Senate passes the new budget bill', client=NoNetwork())['error'] == 'disabled'
    assert factcheck_search('Senate passes the new budget bill', client=NoNetwork())['error'] == 'disabled'
    assert TestClient(app).get('/health').json()['live_search'] is False
