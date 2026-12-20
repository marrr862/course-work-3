"""Recent news search (Google News RSS and open RSS feeds of news outlets, no API key) with a strict relevance filter.

The classifiers were trained on 2010–2018 headlines and cannot know today's events.
This module only answers "do current news outlets report something with the same
key words?" It never turns a search result into a verdict: an article can repeat a
false story, and a true story can be missing from the feed.

    from fakenews.news_search import recent_news
    recent_news('NASA delays Artemis moon mission')
    recent_news_multilingual('NASA delays Artemis moon mission')   # English, Armenian and Russian Google News editions
"""
from contextlib import nullcontext
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree
import httpx
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from . import live

FEED = 'https://news.google.com/rss/search'
HEADERS = {'User-Agent': 'FakeNewsResearch/1.0 (local academic fact verification prototype)'}
MAX_BYTES = 2_000_000
EXTRA_STOP = {'says', 'said', 'claim', 'claims', 'breaking', 'report', 'reports', 'new', 'news', 'just', 'video', 'watch'}
# Google News editions searched by recent_news_multilingual; the claim is translated (NLLB) into each language.
EDITIONS = {'en': {'hl': 'en-US', 'gl': 'US', 'ceid': 'US:en'},
            'hy': {'hl': 'en-US', 'gl': 'US', 'ceid': 'US:en'},   # Google News has no Armenian edition; this one indexes some Armenian titles
            'ru': {'hl': 'ru', 'gl': 'RU', 'ceid': 'RU:ru'}}
WORD = r"[^\W\d_](?:[^\W\d_]|['\u2019-])*"   # a word in any script (Latin, Armenian, Cyrillic), letters only
LATIN = re.compile('[A-Za-z]')
# Open RSS feeds of news outlets, searched locally with the same relevance filter (they hold the last 10-100 items,
# i.e. the last days). Mostly Armenian outlets, because Google News covers Armenian-language news poorly.
OUTLET_FEEDS = {'hy': [('news.am', 'https://news.am/arm/rss/'), ('hetq.am', 'https://hetq.am/hy/rss'),
                       ('factor.am', 'https://factor.am/feed'), ('aravot.am', 'https://www.aravot.am/feed/')],
                'ru': [('news.am', 'https://news.am/rus/rss/')],
                'en': [('news.am', 'https://news.am/eng/rss/')]}
FEED_TTL = 600
_feed_cache = {}
RESULT_TTL = 900   # the same claim checked again within 15 minutes is answered from memory
_result_cache = {}
STOP_HY = {'այս', 'այդ', 'այն', 'որը', 'որոնք', 'համար', 'մասին', 'հետ', 'վրա', 'մեջ', 'կամ', 'բայց', 'նաև', 'ինչպես',
           'արդեն', 'շատ', 'ավելի', 'պետք', 'նրա', 'նրանք', 'մենք', 'դուք', 'իրենց', 'հայտնել', 'հայտարարել', 'ասել',
           'լուր', 'լուրեր', 'նոր', 'էին', 'եղել', 'լինել', 'կլինի', 'չէ', 'թե', 'երբ', 'որտեղ', 'ինչու'}
STOP_RU = {'что', 'как', 'все', 'она', 'так', 'его', 'только', 'было', 'вот', 'меня', 'еще', 'нет', 'ему', 'теперь', 'когда',
           'даже', 'если', 'уже', 'или', 'быть', 'был', 'него', 'вас', 'там', 'потом', 'себя', 'ничего', 'может', 'они',
           'тут', 'где', 'есть', 'надо', 'для', 'мы', 'тебя', 'их', 'чем', 'была', 'сам', 'чтоб', 'без', 'чего', 'тоже',
           'себе', 'под', 'будет', 'тогда', 'кто', 'этот', 'того', 'потому', 'этого', 'какой', 'ним', 'здесь', 'этом',
           'один', 'мой', 'тем', 'чтобы', 'нее', 'сейчас', 'были', 'всех', 'можно', 'при', 'два', 'другой', 'хоть',
           'после', 'над', 'больше', 'тот', 'через', 'эти', 'нас', 'про', 'всего', 'них', 'какая', 'много', 'эту',
           'свою', 'этой', 'перед', 'том', 'такой', 'более', 'всегда', 'между', 'заявил', 'заявила', 'сообщил',
           'сообщили', 'говорит', 'новости', 'новые', 'новый', 'стало', 'известно', 'также', 'это', 'эта', 'года', 'году'}
STOP_OTHER = STOP_HY | STOP_RU


def norm_other(low):
    """Armenian and Russian words are inflected: compare by their first five letters (вакцина / вакцины -> вакци)."""
    return low[:5]


# Common headline words that say little about the topic: kept for matching, skipped for the short query.
GENERIC = {'thousand', 'thousands', 'million', 'millions', 'hundred', 'hundreds', 'people', 'year', 'years', 'day', 'days',
           'week', 'today', 'first', 'last', 'secret', 'secretly', 'nationwide', 'operation', 'official', 'officials',
           'major', 'huge', 'big', 'latest', 'update', 'shocking', 'amazing', 'world', 'time', 'times', 'man', 'woman'}


def clean_headline(text):
    """Drop a cut-off first word after a leading ellipsis ('...ens of thousands' -> 'of thousands')."""
    return re.sub(r'^\s*(?:\.{2,}|…)\S*\s*', '', text or '')


def is_acronym(word):
    return 2 <= len(word) <= 5 and word.isupper() and word.lower() not in EXTRA_STOP


def key_terms(text, stem=True):
    """Content words, lower-cased. Acronyms such as UK, US, EU are kept although short.

    With stem=True a plural 's' is removed so 'moons' matches 'moon'.
    """
    words = re.findall(WORD, clean_headline(text))
    shouting = sum(w.isupper() for w in words) > len(words) / 2  # an all-caps headline has no real acronyms
    terms = []
    for word in words:
        word = re.sub(r"['\u2019]s$", '', word, flags=re.I).strip("'\u2019-")   # Trump's -> Trump
        low = word.lower()
        acronym = is_acronym(word) and not shouting
        if not LATIN.match(word):  # Armenian / Cyrillic
            if acronym or (len(low) >= 3 and low not in STOP_OTHER):
                terms.append(low if acronym or not stem else norm_other(low))
            continue
        if not acronym and (len(low) < 3 or low in ENGLISH_STOP_WORDS or low in EXTRA_STOP):
            continue
        if stem and not acronym and low.endswith('s') and len(low) > 3:
            low = low[:-1]
        terms.append(low)
    return list(dict.fromkeys(terms))


def distinctive_terms(text, n=4):
    """The n most specific words (names, acronyms, long words), kept in their original order."""
    found = re.findall(WORD, clean_headline(text))
    shouting = sum(w.isupper() for w in found) > len(found) / 2
    words = []
    for word in found:
        low = word.lower()
        if (is_acronym(word) and not shouting) or (len(low) >= 3 and low not in ENGLISH_STOP_WORDS and low not in EXTRA_STOP
                                                   and low not in GENERIC and low not in STOP_OTHER):
            score = 2 * (word[0].isupper() and not shouting) + len(word) / 10
            words.append((low, score))
    unique = list(dict.fromkeys(w for w, _ in words))
    best = set(sorted(unique, key=lambda w: -max(sc for x, sc in words if x == w))[:n])
    return [w for w in unique if w in best]


def relevance(query_terms, title):
    """Share of the query's key terms that appear in the article title."""
    if not query_terms:
        return 0.0
    found = set(key_terms(title))
    return sum(term in found for term in query_terms) / len(query_terms)


def parse_feed(xml_text):
    root = ElementTree.fromstring(xml_text)
    items = []
    for item in root.iter('item'):
        title = (item.findtext('title') or '').strip()
        source = item.find('source')
        publisher = (source.text or '').strip() if source is not None else ''
        if publisher and title.endswith(' - ' + publisher):
            title = title[: -len(' - ' + publisher)].strip()
        link = (item.findtext('link') or '').strip()
        try:
            published = parsedate_to_datetime(item.findtext('pubDate') or '').date().isoformat()
        except (TypeError, ValueError):
            published = None
        if title and link.startswith('https://'):
            items.append({'title': title, 'publisher': publisher, 'url': link, 'published': published})
    return items


def outlet_items(lang, http):
    """Items of the OUTLET_FEEDS of one language, cached for FEED_TTL seconds; unreachable feeds are skipped."""
    items = []
    for name, url in OUTLET_FEEDS.get(lang, []):
        cached = _feed_cache.get(url)
        if cached is None or time.monotonic() - cached[0] > FEED_TTL:
            try:
                r = http.get(url)
                r.raise_for_status()
                if len(r.content) > MAX_BYTES:
                    raise ValueError('feed too large')
                cached = (time.monotonic(), [{**i, 'publisher': i['publisher'] or name} for i in parse_feed(r.text)])
            except (httpx.HTTPError, ElementTree.ParseError, ValueError):
                cached = (time.monotonic(), [])
            _feed_cache[url] = cached
        items += cached[1]
    return items


def wikipedia_articles(text, lang, limit=2, client=None, timeout=8):
    """Background encyclopedia articles (en/hy/ru Wikipedia search on the most specific words). Not evidence for the
    claim itself: recent events are usually missing there, which is why news are searched too."""
    query = ' '.join(distinctive_terms(text))
    if not query or not live.enabled('NEWS_SEARCH'):
        return []
    try:
        with nullcontext(client) if client else httpx.Client(headers=HEADERS, timeout=timeout, follow_redirects=True) as http:
            r = http.get(f'https://{lang}.wikipedia.org/w/api.php',
                         params={'action': 'query', 'list': 'search', 'srsearch': query, 'srlimit': limit, 'format': 'json'})
            r.raise_for_status()
            hits = r.json().get('query', {}).get('search', [])
    except (httpx.HTTPError, ValueError, AttributeError):
        return []
    return [{'title': h['title'], 'url': f"https://{lang}.wikipedia.org/wiki/{h['title'].replace(' ', '_')}", 'language': lang}
            for h in hits if h.get('title')]


def recent_news(text, limit=3, min_relevance=0.4, client=None, timeout=8, lang='en'):
    """Return up to `limit` recent articles whose titles share key terms with `text`.

    Two searches are tried (the first six key words, then the four most specific ones) and
    their results merged. An article is kept when its title contains at least 40% of the
    claim's key terms, and never fewer than two. Result: {'available', 'articles', 'query',
    'error'}; `available` is False when the search could not run, and `error` says why.
    `lang` picks the Google News edition (EDITIONS); the text should be in that language.
    """
    terms = key_terms(text)[:8]
    raw = key_terms(text, stem=False)
    queries = list(dict.fromkeys(q for q in [' '.join(raw[:6]), ' '.join(distinctive_terms(text))] if q))
    result = {'available': False, 'articles': [], 'query': queries[0] if queries else '', 'error': None}
    if not live.enabled('NEWS_SEARCH'):
        return {**result, 'error': 'disabled'}
    if len(terms) < 2:
        return {**result, 'error': 'too_few_words'}
    items, errors = [], []
    with nullcontext(client) if client else httpx.Client(headers=HEADERS, timeout=timeout, follow_redirects=True) as http:
        for query in queries:
            try:
                response = http.get(FEED, params={'q': query, **EDITIONS[lang]})
                response.raise_for_status()
                if len(response.content) > MAX_BYTES:
                    raise ValueError('feed too large')
                items.extend(parse_feed(response.text))
            except (httpx.HTTPError, ElementTree.ParseError, ValueError) as error:
                errors.append(type(error).__name__)
        if errors and len(errors) == len(queries):
            return {**result, 'error': errors[0]}
        items.extend(outlet_items(lang, http))
    needed = max(2, math.ceil(min_relevance * len(terms))) if min_relevance > 0 else 0
    scored, seen = [], set()
    for item in items:
        key = item['title'].lower()
        if key in seen:
            continue
        seen.add(key)
        score = relevance(terms, item['title'])
        if score * len(terms) >= needed:
            scored.append({**item, 'relevance': round(score, 2)})
    scored.sort(key=lambda a: (a['relevance'], a['published'] or ''), reverse=True)
    return {**result, 'available': True, 'articles': scored[:limit]}


def from_english(text, lang):
    """English claim -> Armenian / Russian with the local NLLB model; None when the model is not installed."""
    from .translate import SUPPORTED, available, cached
    return cached(text, 'eng_Latn', SUPPORTED[lang]) if available(lang) else None


def recent_news_multilingual(english_text, original_text=None, original_lang='en', limit=3, translate=from_english, **kwargs):
    """Google News in English, Armenian and Russian. The claim is searched in its original wording in its own language
    and machine-translated into the other two. Articles carry a 'language' field; 'by_language' says per edition
    whether the search ran, its query and how many articles passed the relevance filter."""
    if not live.enabled('NEWS_SEARCH'):  # before translating: no model load when search is off
        return {'available': False, 'articles': [], 'query': '', 'error': 'disabled', 'by_language': {}, 'wikipedia': []}
    key = (english_text, original_text, original_lang, limit)
    hit = _result_cache.get(key)
    if hit and time.monotonic() - hit[0] < RESULT_TTL and translate is from_english and not kwargs:
        return hit[1]
    queries = {'en': english_text}
    if original_lang in EDITIONS and original_lang != 'en' and original_text:
        queries[original_lang] = original_text
    for lang in EDITIONS:
        if lang not in queries:
            try:
                queries[lang] = translate(english_text, lang)
            except Exception:  # translation is optional: the English search still runs
                queries[lang] = None

    def one(lang):
        if not queries[lang]:
            return {'available': False, 'articles': [], 'query': '', 'error': 'translation_unavailable'}
        return recent_news(queries[lang], limit=limit, lang=lang, **kwargs)
    with ThreadPoolExecutor(2 * len(EDITIONS)) as pool:
        news = pool.map(one, EDITIONS)
        wiki = pool.map(lambda lang: wikipedia_articles(queries[lang], lang, client=kwargs.get('client')) if queries[lang] else [], EDITIONS)
        found, wikipedia = dict(zip(EDITIONS, news)), [a for found_wiki in wiki for a in found_wiki]
    ok = [r for r in found.values() if r['available']]
    result = {'available': bool(ok), 'articles': [{**a, 'language': lang} for lang, r in found.items() for a in r['articles']],
            'query': found['en']['query'], 'error': None if ok else found['en']['error'], 'wikipedia': wikipedia,
            'by_language': {lang: {'available': r['available'], 'query': r['query'], 'error': r['error'], 'n': len(r['articles'])}
                            for lang, r in found.items()}}
    if ok and translate is from_english and not kwargs:  # only real searches that worked are remembered
        if len(_result_cache) > 500:
            _result_cache.clear()
        _result_cache[key] = (time.monotonic(), result)
    return result
