"""Telegram bot message handling (no network, stub API client)."""
import pytest
from fakenews.telegram_bot import Analyzer, HELP, parse_message, reply_for


@pytest.fixture(autouse=True)
def no_live_news_search(monkeypatch):
    """Analyzer() falls back to the real recent-news search; keep these tests offline."""
    monkeypatch.setenv('NEWS_SEARCH', '0')


class Resp:
    def __init__(self, code, data): self.status_code, self._data = code, data
    def json(self): return self._data
    def raise_for_status(self):
        if self.status_code >= 400: raise RuntimeError(self.status_code)


class StubClient:
    def __init__(self): self.calls = []
    def post(self, path, json):
        self.calls.append((path, json))
        if path == '/analyze':
            if json.get('source_url') == 'https://bad':
                return Resp(422, {})
            pred = 'fake' if json['dataset'] == 'fakenewsnet' else 'half-true'
            return Resp(200, {'model_prediction': pred, 'model_scores': {pred: .83}, 'evidence': {'status': 'insufficient_evidence'},
                              'model_version': 'stage2_domain' if json.get('source_url') else 'stage2_text', 'seen_in_training': False})
        return Resp(200, {'status': 'correction_proposed', 'claims': [{'status': 'refuted_by_sources', 'correction': 'Mars has two small moons, Phobos and Deimos.',
                          'evidence': [{'source': {'title': 'Mars: Facts', 'url': 'https://science.nasa.gov/mars/facts/'}}]}]})


@pytest.mark.parametrize('text,headline,url', [
    ('BREAKING: Couple married!!! https://hollywoodlife.com/a/b', 'BREAKING: Couple married!!!', 'https://hollywoodlife.com/a/b'),
    ('https://variety.com/x - Oscar list', 'Oscar list', 'https://variety.com/x'),
    ('Mars has no moons.', 'Mars has no moons.', None),
])
def test_parse_message(text, headline, url):
    assert parse_message(text) == (headline, url)


def test_news_reply_uses_url_and_shows_correction():
    client = StubClient()
    answer = reply_for('Mars has no moons. https://example.com/story', Analyzer(client))
    assert client.calls[0] == ('/analyze', {'text': 'Mars has no moons.', 'dataset': 'fakenewsnet', 'explain': True, 'armenian_mode': True, 'source_url': 'https://example.com/story'})
    assert 'Կեղծ' in answer and '83%' in answer and 'Մոդել՝' not in answer
    assert 'Phobos' in answer and 'science.nasa.gov' in answer
    assert answer.index('🔎') < answer.index('Կեղծ')  # a decisive source comes before the model's score


def test_bad_url_falls_back_to_text_only():
    client = StubClient()
    reply_for('Some headline here https://bad', Analyzer(client))
    assert client.calls[1] == ('/analyze', {'text': 'Some headline here', 'dataset': 'fakenewsnet', 'explain': True, 'armenian_mode': True})


@pytest.mark.parametrize('text', ['这是中文新闻标题', 'https://only-a-link.com', 'ok', 'x' * 1200])
def test_rejected_inputs_never_call_the_api(text):
    client = StubClient()
    answer = reply_for(text, Analyzer(client))
    assert client.calls == [] and answer


def test_commands():
    client = StubClient()
    assert reply_for('/start', Analyzer(client)) == HELP
    assert 'Մասամբ ճիշտ' in reply_for('/liar Says unemployment fell to 4 percent.', Analyzer(client))
    assert client.calls[-1][1]['dataset'] == 'liar'
    assert 'Անհայտ' in reply_for('/foo', Analyzer(client))


def test_html_is_escaped():
    class Evil(StubClient):
        def post(self, path, json):
            r = super().post(path, json)
            if path == '/verify':
                r._data['claims'][0]['correction'] = '<script>x</script>'
            return r
    assert '<script>' not in reply_for('Mars has no moons.', Analyzer(Evil()))


def test_armenian_input_is_sent_and_translation_shown():
    class Translating(StubClient):
        def post(self, path, json):
            r = super().post(path, json)
            if path == '/analyze':
                r._data.update(detected_language='hy', translated_text='Mars has no moons.', analyzed_text='Mars has no moons.')
            return r
    client = Translating()
    answer = reply_for('Մարսը արբանյակներ չունի', Analyzer(client))
    assert client.calls[0][1]['text'] == 'Մարսը արբանյակներ չունի'
    assert client.calls[1] == ('/verify', {'text': 'Mars has no moons.', 'live': False})   # live search off by default
    assert '🌐' in answer and 'Mars has no moons.' in answer


def test_influential_words_are_shown_and_escaped():
    class Explaining(StubClient):
        def post(self, path, json):
            r = super().post(path, json)
            if path == '/analyze':
                r._data['explanation'] = {'words': [{'word': 'BREAKING:', 'effect': .21}, {'word': '<b>', 'effect': .05}, {'word': 'Senate', 'effect': -.1}]}
            return r
    answer = reply_for('BREAKING: Senate passes <b> bill', Analyzer(Explaining()))
    assert 'BREAKING:' in answer and 'Բառեր՝' in answer and '&lt;b&gt;' in answer and 'Senate</code>' not in answer


def test_source_is_named_only_when_it_decides_the_claim():
    class Undecided(StubClient):
        def post(self, path, json):
            r = super().post(path, json)
            if path == '/verify':
                r._data['status'] = 'conflicting_evidence'
                r._data['claims'][0]['status'] = 'insufficient_evidence'
            return r
    answer = reply_for('Mars has no moons.', Analyzer(Undecided()))
    assert 'Phobos' in answer and 'science.nasa.gov' not in answer
    assert answer.index('Կեղծ') < answer.index('🔎')  # an undecided check stays below the model's score


def test_classification_mentions_uncertainty_only_when_flagged():
    from fakenews.telegram_bot import format_classification
    base = {'model_prediction': 'real', 'model_scores': {'fake': .33, 'real': .67}, 'model_version': 'stage4_text'}
    assert 'վստահ չէ' in format_classification({**base, 'uncertain': True})
    assert 'վստահ չէ' not in format_classification({**base, 'uncertain': False})
    assert 'վստահ չէ' not in format_classification(base)
    # near the threshold: the fake score and the threshold instead of a verdict
    fake = {'model_prediction': 'fake', 'model_scores': {'fake': .34, 'real': .66}, 'decision_threshold': .33}
    text = format_classification({**fake, 'uncertain': True})
    assert 'կեղծի գնահատականը՝ 34%, շեմը՝ 33%' in text and '❌' not in text and '<b>Կեղծ</b>' not in text
    # a confident 'fake' below 50% names the threshold, above 50% it does not
    assert '<b>Կեղծ</b> · 48% (շեմը՝ 33%)' in format_classification({**fake, 'model_scores': {'fake': .48, 'real': .52}})
    assert 'շեմը' not in format_classification({**fake, 'model_scores': {'fake': .9, 'real': .1}})


def test_news_asks_for_armenian_mode_and_names_it():
    from fakenews.telegram_bot import format_classification
    client = StubClient()
    Analyzer(client=client, factcheck=lambda t: {'available': False, 'error': 'disabled'}).news('Հայերեն վերնագիր փորձի համար')
    assert client.calls[0][1]['armenian_mode'] is True
    text = format_classification({'model_prediction': 'fake', 'model_scores': {'fake': .7}, 'model_version': 'stage4_text_hy_xlmr'})
    assert 'Կեղծ' in text and 'Մոդել՝' not in text


def test_voice_note_is_downloaded_recognised_and_answered():
    import httpx
    from fakenews.telegram_bot import voice_reply
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith('/getFile'):
            assert request.url.params['file_id'] == 'F1'
            return httpx.Response(200, json={'ok': True, 'result': {'file_path': 'voice/file_7.oga'}})
        return httpx.Response(200, content=b'OggS-audio-bytes')
    got = []
    answer = voice_reply(httpx.Client(transport=httpx.MockTransport(handler)), 'https://api.telegram.org/botTEST',
                         {'voice': {'file_id': 'F1', 'duration': 4, 'file_size': 9000}},
                         Analyzer(client=StubClient(), factcheck=lambda t: {'available': False, 'error': 'disabled'}),
                         transcribe=lambda audio: got.append(audio) or 'Mars has no moons.')
    assert got == [b'OggS-audio-bytes'] and seen == ['/botTEST/getFile', '/file/botTEST/voice/file_7.oga']
    assert 'Ճանաչված տեքստ' in answer and 'Mars has no moons.' in answer and 'Կեղծ' in answer


def test_long_or_broken_voice_notes_get_a_clear_answer():
    import httpx
    from fakenews.telegram_bot import voice_reply
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={'ok': False, 'description': 'file is too big'})))
    assert 'շատ երկար' in voice_reply(client, 'https://x/botT', {'voice': {'file_id': 'F', 'duration': 300}}, None)
    assert 'չհաջողվեց' in voice_reply(client, 'https://x/botT', {'voice': {'file_id': 'F', 'duration': 5}}, None)


def test_examples_command_lists_ready_examples():
    from fakenews.telegram_bot import reply_for
    text = reply_for('/examples', analyzer=None)
    assert '<code>Mars has no moons.</code>' in text and '/liar' in text
    assert '/examples' in reply_for('/help', analyzer=None)


def test_correction_is_shown_when_a_later_sentence_is_refuted():
    from fakenews.telegram_bot import format_verification
    nasa = {'title': 'Mars Facts', 'url': 'https://science.nasa.gov/mars/facts/'}
    result = {'status': 'correction_proposed', 'claims': [
        {'claim': 'Mars is red.', 'status': 'supported_by_sources', 'correction': None,
         'evidence': [{'text': 'Mars is red', 'source': {'title': 'Red planet', 'url': 'https://science.nasa.gov/red'}}]},
        {'claim': 'Mars has no moons.', 'status': 'refuted_by_sources', 'correction': 'Mars has two small moons.',
         'evidence': [{'text': 'Mars has two small moons', 'source': nasa}]}]}
    out = format_verification(result)
    assert 'Ուղղում՝ <i>Mars has two small moons.</i>' in out
    assert 'science.nasa.gov/mars/facts' in out and 'Red planet' not in out
    # web pages leave a space before punctuation where a link ended
    spaced = {'status': 'correction_proposed', 'claims': [{'status': 'refuted_by_sources', 'correction': 'Phobos and Deimos , that may be asteroids .'}]}
    assert 'Phobos and Deimos, that may be asteroids.' in format_verification(spaced)


def test_compound_headline_gets_no_resend_instruction():
    from fakenews.telegram_bot import format_verification
    assert format_verification({'status': 'needs_shorter_claims', 'claims': []}) == ''
