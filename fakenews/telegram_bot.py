"""Telegram bot: send a news headline (optionally with its link) and get the analysis back.

    1. Create a bot with @BotFather and put the token in practical/.env:
           TELEGRAM_BOT_TOKEN=123456789:AA...
    2. .venv/bin/python -m fakenews.telegram_bot

The bot uses long polling (no public server or webhook needed) and calls the same
FastAPI endpoints as the web interface, in-process. Messages are not stored.
"""
import fcntl
import html
import os
import re
import sys
import time
from pathlib import Path
import httpx
from . import live

ROOT = Path(__file__).resolve().parents[1]
URL_RE = re.compile(r'https?://\S+|www\.\S+', re.I)
MAX_CHARS = 1000

LABELS = {'fake': 'Կեղծ', 'real': 'Իրական', 'pants-fire': 'Ակնհայտ կեղծ', 'false': 'Սխալ', 'barely-true': 'Հիմնականում սխալ',
          'half-true': 'Մասամբ ճիշտ', 'mostly-true': 'Հիմնականում ճիշտ', 'true': 'Ճիշտ'}
MODELS = {'stage1': 'միայն տեքստ (փուլ 1)', 'stage2_text': 'տեքստ (փուլ 2)', 'stage2_domain': 'տեքստ + կայքի տիրույթ (փուլ 2)',
          'stage2_metadata': 'տեքստ + խոսնակի տվյալներ (փուլ 2)', 'stage3_text': 'RoBERTa + տեքստ (փուլ 3)',
          'stage3_domain': 'RoBERTa + տեքստ + կայքի տիրույթ (փուլ 3)',
          'stage4_text': '3 տրանսֆորմեր + տեքստ, մետա-մոդել (փուլ 4)',
          'stage4_domain': '4 տրանսֆորմեր + տեքստ + հղում, մետա-մոդել (փուլ 4)',
          'politifact2026': 'RoBERTa, PolitiFact 2007–2024 պնդումներ',
          'stage4_metadata': 'RoBERTa + խոսնակի տվյալներ, անսամբլ (փուլ 4)',
          'stage4_text_hy_xlmr': 'փուլ 4 թարգմանության վրա + 3 հայերեն XLM-R (հայերեն ռեժիմ)'}
LANGS = {'hy': 'հայերենից', 'ru': 'ռուսերենից'}
VERIFY = {'correction_proposed': 'Աղբյուրը հակասում է պնդմանը, առաջարկվում է ուղղում',
          'supported_by_sources': 'Աղբյուրները հաստատում են պնդումը',
          'refuted_by_sources': 'Աղբյուրները հակասում են պնդմանը',
          'insufficient_evidence': 'Բավարար ապացույց չի գտնվել',
          'conflicting_evidence': 'Աղբյուրները միմյանց հակասում են',
          'needs_review': 'Պահանջվում է լրացուցիչ ստուգում',
          'needs_shorter_claims': 'Ուղարկիր մինչև հինգ կարճ նախադասություն՝ յուրաքանչյուրում մեկ փաստ («և», «բայց» և «;» չօգտագործելով)',
          'model_unavailable': 'Ստուգման մոդելը տեղադրված չէ'}

HELP = ('<b>Կեղծ լուրերի ստուգման բոտ</b>\n\n'
        'Ուղարկիր լուրի վերնագիր կամ կարճ պնդում <b>անգլերեն, հայերեն կամ ռուսերեն</b> '
        '(հայերեն և ռուսերեն տեքստը ավտոմատ թարգմանվում է անգլերեն)։ Կարող ես ավելացնել նաև լուրի հղումը, '
        'այդ դեպքում հաշվի կառնվի կայքի տիրույթը (էջը չի բեռնվում)։\n\n'
        'Օրինակ՝\n<code>BREAKING: Celebrity couple secretly married in Las Vegas!!! https://hollywoodlife.com/...</code>\n'
        '<code>Mars has no moons.</code>\n\n'
        '🎙 Կարող ես ուղարկել նաև <b>ձայնային հաղորդագրություն</b> (մինչև 60 վայրկյան)՝ '
        'խոսքը կճանաչվի (Whisper) և կստուգվի ինչպես գրված տեքստը։\n\n'
        'Հրամաններ՝\n/examples՝ պատրաստի օրինակներ փորձելու համար\n/liar <i>պնդում</i>՝ քաղաքական պնդման գնահատում LIAR-ի 6 աստիճաններով\n'
        '/help՝ այս հաղորդագրությունը\n\n'
        'Արդյունքը մոդելի գնահատական է, ոչ թե վերջնական փաստ։')


EXAMPLES = ('<b>Օրինակներ</b> (սեղմիր՝ պատճենելու համար, հետո ուղարկիր)\n\n'
            '❌ Կեղծ լուր՝\n<code>BREAKING: Celebrity couple secretly married in Las Vegas!!!</code>\n'
            '<code>Jennifer Aniston SHOCKING secret finally revealed</code>\n\n'
            '✅ Իրական լուր՝\n<code>Senate passes bipartisan infrastructure bill</code>\n\n'
            '🔎 Ուղղում աղբյուրով (NASA)՝\n<code>Mars has no moons.</code>\n\n'
            '🌐 Հայերեն՝\n<code>Մարսը արբանյակներ չունի։</code>\n\n'
            '⚖️ Քաղաքական պնդում՝\n<code>/liar Says the unemployment rate doubled under Biden.</code>')
LIAR_HINT = ('Գրիր պնդումը /liar հրամանից հետո, օրինակ՝\n'
             '<code>/liar Says the unemployment rate doubled under Biden.</code>')

def parse_message(text):
    """Split a message into the headline text and an optional article URL."""
    text = (text or '').strip()
    match = URL_RE.search(text)
    url = match.group(0).rstrip('.,;)') if match else None
    headline = URL_RE.sub(' ', text).strip(' -–|:\n\t') if match else text
    return re.sub(r'\s+', ' ', headline).strip(), url


def check_input(headline):
    if not headline:
        return 'Ուղարկիր նաև լուրի վերնագիրը, ոչ միայն հղումը։'
    from .translate import detect_language
    if detect_language(headline) == 'other':
        return 'Աջակցվում են անգլերեն, հայերեն և ռուսերեն տեքստերը։'
    if len(re.findall(r'[A-Za-z\u0400-\u04ff\u0531-\u0587]', headline)) < 3:
        return 'Տեքստը չափազանց կարճ է։ Ուղարկիր ամբողջական վերնագիր կամ պնդում։'
    if len(headline) > MAX_CHARS:
        return f'Տեքստը շատ երկար է։ Ուղարկիր մինչև {MAX_CHARS} նիշ։'
    return None


def translation_line(result):
    if not result.get('translated_text'):
        return ''
    src = LANGS.get(result.get('detected_language'), '')
    return f"🌐 <i>{html.escape(result['translated_text'])}</i>"


ICONS = {'fake': '❌', 'pants-fire': '❌', 'false': '❌', 'real': '✅', 'true': '✅', 'mostly-true': '✅'}


def score_text(result):
    """' · 83%'; a 'fake' verdict below 50% also names the threshold, otherwise it reads like a mistake."""
    pred, scores = result['model_prediction'], result.get('model_scores') or {}
    if pred not in scores:
        return ''
    threshold = result.get('decision_threshold')
    limit = f' (շեմը՝ {threshold * 100:.0f}%)' if pred == 'fake' and threshold and scores[pred] < .5 else ''
    return f' · {scores[pred] * 100:.0f}%{limit}'


def uncertain_details(result):
    """The fake score next to the threshold it is compared with."""
    fake, threshold = (result.get('model_scores') or {}).get('fake'), result.get('decision_threshold')
    if fake is None or threshold is None:
        return ''
    return f' (կեղծի գնահատականը՝ {fake * 100:.0f}%, շեմը՝ {threshold * 100:.0f}%)'


def format_classification(result):
    """Short answer: verdict and score in one line, then at most two short lines."""
    scores = result.get('model_scores') or {}
    pred = result.get('model_prediction')
    head = translation_line(result)
    head = head + '\n' if head else ''
    if not pred:
        return head + 'Մոդելը չի կարող գնահատել այս տեքստը։'
    if result.get('uncertain'):  # stage-4 score near the threshold (fakenews.uncertainty): no verdict
        lines = [f'{head}⚠️ Տեքստային մոդելը վստահ չէ{uncertain_details(result)}']
    else:
        lines = [f"{head}{ICONS.get(pred, '⚖️')} <b>{LABELS.get(pred, pred)}</b>{score_text(result)}"]
    words = [w for w in ((result.get('explanation') or {}).get('words') or []) if w['effect'] > 0][:3]
    if words:
        lines.append('Բառեր՝ ' + ', '.join(f"<code>{html.escape(w['word'])}</code>" for w in words))
    if result.get('seen_in_training'):
        lines.append('Տեքստը եղել է ուսուցման տվյալներում։')
    return '\n'.join(lines)


DECISIVE = {'refuted_by_sources', 'supported_by_sources'}
SOURCE_FIRST = DECISIVE | {'correction_proposed'}  # a source settled the claim: show it above the model's score
# Statuses that say nothing useful about a news headline. 'needs_shorter_claims' is the verifier refusing a
# compound sentence ("and", "but", ";"): for a headline that is not the user's mistake, so stay quiet.
QUIET_VERIFY = {'insufficient_evidence', 'needs_review', 'model_unavailable', 'needs_shorter_claims'}


def claim_to_show(claims):
    """The sentence whose result explains the overall status: one with a correction, else the first."""
    return next((c for c in claims if c.get('correction')), claims[0]) if claims else None


def tidy_punctuation(text):
    """Web pages leave a space before punctuation where a link ended: 'Deimos , that' -> 'Deimos, that'."""
    return re.sub(r'\s+([,.;:!?])(?=\s|$)', r'\1', text)


def format_verification(result):
    if result.get('status') in QUIET_VERIFY:
        return ''
    lines = [f"🔎 {VERIFY.get(result.get('status'), result.get('status'))}"]
    shown = claim_to_show(result.get('claims', []))
    for claim in [shown] if shown else []:
        if claim.get('correction'):
            lines.append(f"Ուղղում՝ <i>{html.escape(tidy_punctuation(claim['correction']))}</i>")
        evidence = claim.get('evidence') or []
        # Name a source only when it actually confirmed or refuted the claim; otherwise the first
        # retrieved page is just a search hit and can be about something else.
        if evidence and claim.get('status') in DECISIVE:
            src = evidence[0].get('source', {})
            title, url = html.escape(src.get('title', 'աղբյուր')), src.get('url', '')
            if url.startswith('https://'):
                lines.append(f'Աղբյուր՝ <a href="{html.escape(url)}">{title}</a>')
    return '\n'.join(lines)


FACTCHECK_RATING = {'false': 'կեղծ', 'mixed': 'մասամբ ճիշտ կամ ապակողմնորոշիչ', 'true': 'ճիշտ'}
FACTCHECK_SUMMARY = {'false': 'Փաստաստուգողները նման պնդումը գնահատել են որպես <b>կեղծ</b>։',
                     'mixed': 'Փաստաստուգողները նման պնդումը գնահատել են որպես <b>մասամբ ճիշտ կամ ապակողմնորոշիչ</b>։',
                     'true': 'Փաստաստուգողները նման պնդումը գնահատել են որպես <b>ճիշտ</b>։',
                     'disagree': 'Փաստաստուգողների գնահատականները տարբեր են։'}


def format_factchecks(found):
    """Published fact-checks (Google Fact Check Tools); empty when the API key is not set."""
    if not found.get('available'):
        return ''
    reviews = found.get('reviews') or []
    if not reviews:
        return ''
    lines = ['<b>Փաստաստուգողներ</b>']
    if found.get('summary') in FACTCHECK_SUMMARY:
        lines.append(FACTCHECK_SUMMARY[found['summary']])
    for r in reviews[:2]:
        cls = FACTCHECK_RATING.get(r.get('rating_class'), '')
        rating = html.escape(r.get('rating') or '') + (f' ({cls})' if cls else '')
        date = f" · {html.escape(r['date'])}" if r.get('date') else ''
        lines.append(f"• <a href=\"{html.escape(r['url'])}\">{html.escape(r.get('publisher') or 'աղբյուր')}</a>՝ "
                     f"<b>{rating}</b>{date}")
    return '\n'.join(lines)


LANGUAGE_NAMES = {'en': 'անգլերեն', 'hy': 'հայերեն', 'ru': 'ռուսերեն'}


def format_news(found):
    if not found.get('available'):
        if found.get('error') in (None, 'disabled', 'too_few_words'):
            return ''
        return ''
    articles = found.get('articles') or []
    if not articles:
        return ''
    lines = ['<b>Լուրեր այս թեմայով</b>']
    for a in articles[:2]:
        date = f" · {a['published']}" if a.get('published') else ''
        date += f" · {LANGUAGE_NAMES[a['language']]}" if a.get('language') in LANGUAGE_NAMES else ''
        who = html.escape(a.get('publisher') or 'աղբյուր')
        lines.append(f"• <a href=\"{html.escape(a['url'])}\">{html.escape(a['title'])}</a> ({who}{date})")
    return '\n'.join(lines)


def format_wikipedia(found):
    wiki = found.get('wikipedia') or []
    if not wiki:
        return ''
    return '\n'.join(['<b>Վիքիպեդիա</b> (ընդհանուր տեղեկություն, ոչ թե ապացույց)'] +
                     [f"• <a href=\"{html.escape(w['url'])}\">{html.escape(w['title'])}</a> ({LANGUAGE_NAMES.get(w.get('language'), '')})" for w in wiki])


def archive_line(result):
    ev = result.get('evidence') or {}
    if ev.get('status') == 'archived_claim_match':
        return f"📁 Արխիվ՝ {LABELS.get(ev.get('verdict'), ev.get('verdict'))}"
    return ''


class Analyzer:
    """Calls the project API in-process (no running server needed)."""

    def __init__(self, client=None, news_search=None, factcheck=None):
        if client is None:
            from fastapi.testclient import TestClient
            from .app import app
            client = TestClient(app)
        if news_search is None:
            from .news_search import recent_news_multilingual as news_search
        if factcheck is None:
            from .factcheck_search import factcheck_search as factcheck
        self.client = client
        self.news_search = news_search
        self.factcheck = factcheck

    def news(self, headline, url=None):
        # armenian_mode: the API uses it only for an Armenian headline without a link (+1.3 pp on the test set)
        body = {'text': headline, 'dataset': 'fakenewsnet', 'explain': True, 'armenian_mode': True}
        if url:
            body['source_url'] = url
        r = self.client.post('/analyze', json=body)
        if r.status_code == 422 and url:  # unusable link: classify the text alone
            r = self.client.post('/analyze', json={'text': headline, 'dataset': 'fakenewsnet', 'explain': True, 'armenian_mode': True})
        if r.status_code == 422:
            return 'Տեքստը մշակել չհաջողվեց՝ ' + html.escape(str(r.json().get('detail', '')))[:300]
        r.raise_for_status()
        cls = r.json()
        v = self.client.post('/verify', json={'text': cls.get('analyzed_text', headline), 'live': live.enabled()})
        verified = v.json() if v.status_code == 200 else {'status': 'model_unavailable'}
        if verified.get('status') in SOURCE_FIRST:
            parts = [translation_line(cls), format_verification(verified), format_classification({**cls, 'translated_text': None})]
        else:
            parts = [format_classification(cls), format_verification(verified)]
        checks = self.factcheck(cls.get('analyzed_text', headline))
        if checks.get('error') not in (None, 'api_key_missing', 'too_few_words', 'disabled'):
            print('fact-check search:', checks.get('error'), flush=True)
        parts.append(format_factchecks(checks))
        found = self.news_search(cls.get('analyzed_text', headline), cls.get('original_text'), cls.get('detected_language', 'en'))
        if found.get('error') not in (None, 'disabled'):
            print('news search:', found.get('error'), '| query:', found.get('query'), flush=True)
        tail = [archive_line(cls), FOOTER]
        # Telegram allows 4096 characters: drop the least important extras until the reply fits
        for news_found, wiki in [(found, ''), (fewer_articles(found), '')]:
            reply = '\n\n'.join(p for p in parts + [format_news(news_found), wiki] + tail if p)
            if visible_length(reply) <= MESSAGE_LIMIT:
                break
        return reply  # still too long: send_reply splits it into several messages

    def liar(self, claim):
        r = self.client.post('/analyze', json={'text': claim, 'dataset': 'liar', 'explain': True})
        if r.status_code == 422:
            return 'Տեքստը մշակել չհաջողվեց՝ ' + html.escape(str(r.json().get('detail', '')))[:300]
        r.raise_for_status()
        res = r.json()
        checks = format_factchecks(self.factcheck(res.get('analyzed_text', claim)))
        return '\n\n'.join(p for p in [format_classification(res), checks, archive_line(res)] if p) + '\n\n<i>Քաղաքական մոդել, ճշգրտությունը ~38%։</i>'


FOOTER = '<i>Մոդելի գնահատական է, ոչ վերջնական փաստ։</i>'
MESSAGE_LIMIT = 4000   # Telegram's limit is 4096 visible characters; keep a margin


def visible_length(text):
    return len(html.unescape(re.sub(r'<[^>]+>', '', text)))


def fewer_articles(found, per_language=1):
    seen, kept = {}, []
    for a in found.get('articles') or []:
        if seen.get(a.get('language'), 0) < per_language:
            kept.append(a); seen[a.get('language')] = seen.get(a.get('language'), 0) + 1
    return {**found, 'articles': kept}


def split_message(text, limit=MESSAGE_LIMIT):
    """Pieces of at most `limit` visible characters, cut between blocks (blank lines) so HTML tags stay closed;
    a single block that is still too long is sent as plain text in pieces."""
    pieces, current = [], ''
    for block in text.split('\n\n'):
        if visible_length(block) > limit:
            if current:
                pieces.append(current); current = ''
            plain = html.escape(html.unescape(re.sub(r'<[^>]+>', '', block)), quote=False)
            pieces += [plain[i:i + limit] for i in range(0, len(plain), limit)]
        elif current and visible_length(current) + 2 + visible_length(block) > limit:
            pieces.append(current); current = block
        else:
            current = f'{current}\n\n{block}' if current else block
    return pieces + ([current] if current else [])


def send_reply(http, api, chat, text, reply_to):
    """Send `text` (in pieces if needed). If Telegram refuses a piece (bad HTML, length), log why and resend it
    as plain text, so the user always gets an answer."""
    for i, piece in enumerate(split_message(text)):
        body = {'chat_id': chat, 'text': piece, 'parse_mode': 'HTML', 'disable_web_page_preview': True}
        if i == 0:
            body['reply_to_message_id'] = reply_to
        try:
            answer = http.post(f'{api}/sendMessage', json=body).json()
            if not answer.get('ok'):
                print('send refused:', answer.get('description'), '- resending as plain text', flush=True)
                body.pop('parse_mode')
                body['text'] = html.unescape(re.sub(r'<[^>]+>', '', piece))[:4096]
                answer = http.post(f'{api}/sendMessage', json=body).json()
                if not answer.get('ok'):
                    print('send failed again:', answer.get('description'), flush=True)
        except (httpx.HTTPError, ValueError) as error:
            print('send failed:', type(error).__name__, flush=True)


def transcribe_voice(audio):
    from .voice import transcribe
    return transcribe(audio)


def voice_reply(http, api, msg, analyzer, transcribe=None):
    """Voice note -> recognised text (shown to the user) -> the same answer as for a typed message."""
    from .voice import MAX_BYTES, MAX_SECONDS, VoiceError, VoiceTooLong
    too_long = f'Ձայնային հաղորդագրությունը շատ երկար է։ Ուղարկիր մինչև {MAX_SECONDS} վայրկյան։'
    media = msg.get('voice') or msg.get('audio') or {}
    if media.get('duration', 0) > MAX_SECONDS or media.get('file_size', 0) > MAX_BYTES:
        return too_long
    try:
        info = http.get(f'{api}/getFile', params={'file_id': media['file_id']}).json()
        if not info.get('ok'):
            raise VoiceError(str(info.get('description')))
        audio = http.get(api.replace('/bot', '/file/bot', 1) + '/' + info['result']['file_path']).content
        text = (transcribe or transcribe_voice)(audio)
    except VoiceTooLong:
        return too_long
    except (VoiceError, KeyError, httpx.HTTPError, ValueError) as error:
        print('voice failed:', type(error).__name__, error, flush=True)
        return 'Ձայնը չհաջողվեց մշակել։ Փորձիր կրկին կամ ուղարկիր տեքստով։'
    if not text:
        return 'Խոսքը չհաջողվեց ճանաչել։ Խոսիր ավելի պարզ կամ ուղարկիր տեքստով։'
    heard = f'🎙 <b>Ճանաչված տեքստ</b>\n<i>{html.escape(text)}</i>'
    return heard + '\n\n' + reply_for(text, analyzer)


def reply_for(text, analyzer):
    text = (text or '').strip()
    if text.startswith('/'):
        parts = text.split(maxsplit=1)
        command = parts[0].split('@', 1)[0].lower()  # '/start@SomeBot' in group chats
        if command in ('/start', '/help'):
            return HELP
        if command == '/examples':
            return EXAMPLES
        if command == '/liar':
            claim = parts[1].strip() if len(parts) > 1 else ''
            if not claim:
                return LIAR_HINT
            problem = check_input(claim)
            return problem or analyzer.liar(claim)
        return 'Անհայտ հրաման։ Տե՛ս /help'
    headline, url = parse_message(text)
    problem = check_input(headline)
    return problem or analyzer.news(headline, url)


ALREADY_RUNNING = 3  # exit code: tools/bot_forever.command stops restarting on it


def single_instance_lock(path=None):
    """Hold an exclusive lock for the bot's lifetime; None if another copy already holds it.

    Two copies polling the same token both receive every message and both answer it.
    The operating system releases the lock when the process ends, even after a crash.
    """
    handle = open(path or ROOT / '.telegram_bot.lock', 'w')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def load_token():
    token = os.environ.get('TELEGRAM_BOT_TOKEN')
    env = ROOT / '.env'
    if not token and env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith('TELEGRAM_BOT_TOKEN='):
                token = line.split('=', 1)[1].strip().strip('"\'')
    if not token:
        raise SystemExit('TELEGRAM_BOT_TOKEN is missing: add it to practical/.env')
    return token


def main():
    lock = single_instance_lock()
    if lock is None:
        print('The bot is already running in another window. Close that copy first (Ctrl+C) '
              'or keep using it; a second copy would answer every message twice.', flush=True)
        sys.exit(ALREADY_RUNNING)
    token = load_token()
    api = f'https://api.telegram.org/bot{token}'
    http = httpx.Client(timeout=40)
    while True:  # wait for the network after login / wake-up instead of crashing
        try:
            me = http.get(f'{api}/getMe').json()
            break
        except (httpx.HTTPError, ValueError):  # ValueError: an HTML error page instead of JSON (e.g. 502)
            print('network unavailable, retrying in 15 s', flush=True)
            time.sleep(15)
    if not me.get('ok'):
        raise SystemExit('Telegram rejected the token: ' + str(me.get('description')))
    try:  # the command menu is cosmetic: a network blip here must not stop the bot
        http.post(f'{api}/setMyCommands', json={'commands': [{'command': 'help', 'description': 'Ինչպես օգտվել'},
                                                              {'command': 'liar', 'description': 'Քաղաքական պնդման գնահատում'}]})
    except httpx.HTTPError:
        print('could not set the command menu; continuing', flush=True)
    print('Bot @' + me['result']['username'] + ' is running. Loading models...', flush=True)
    analyzer = Analyzer()
    print('Ready. Press Ctrl+C to stop.', flush=True)
    offset = None
    while True:
        try:
            reply = http.get(f'{api}/getUpdates', params={'timeout': 30, 'offset': offset}).json()
        except (httpx.HTTPError, ValueError):
            time.sleep(3); continue
        if reply.get('error_code') == 409:  # the same token is polled elsewhere, e.g. on another computer
            print('Telegram reports another copy of this bot running (maybe on another computer). '
                  'Stop it, otherwise messages are split between the copies.', flush=True)
            time.sleep(10); continue
        if not reply.get('ok', True):  # 429 too many requests, 401 token revoked, 5xx ...: never spin
            code = reply.get('error_code')
            wait = (reply.get('parameters') or {}).get('retry_after') or (60 if code in (401, 403, 404) else 5)
            print(f'Telegram error {code}: {reply.get("description")}; retrying in {wait} s', flush=True)
            time.sleep(wait); continue
        updates = reply.get('result', [])
        for upd in updates:
            offset = upd['update_id'] + 1
            msg = upd.get('message') or upd.get('edited_message')
            if not msg or not ('text' in msg or msg.get('voice') or msg.get('audio')):
                continue
            chat = msg['chat']['id']
            try:
                http.post(f'{api}/sendChatAction', json={'chat_id': chat, 'action': 'typing'})
            except httpx.HTTPError:
                pass
            try:
                answer = reply_for(msg['text'], analyzer) if 'text' in msg else voice_reply(http, api, msg, analyzer)
            except Exception as error:  # keep the bot alive on unexpected input
                print('error:', type(error).__name__, error, flush=True)
                answer = 'Ներողություն, տեքստը մշակել չհաջողվեց։ Փորձիր կրկին։'
            send_reply(http, api, chat, answer, msg['message_id'])


if __name__ == '__main__':
    main()
