"""Armenian and Russian input: detect the language and translate it to English before analysis.

The classifiers were trained on English data, so non-English text is first translated offline with
Meta's NLLB-200 (distilled, 600M parameters) stored under models/mt_nllb. NLLB was chosen over the
smaller opus-mt-hy-en model, whose Armenian translations were often wrong (it hallucinated names
and places on simple headlines).
Download once:  python -m fakenews.translate --download
Translation errors propagate to the prediction, so the API returns the English text it analyzed.
"""
import argparse
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = 'facebook/nllb-200-distilled-600M'
MODEL_DIR = ROOT / 'models' / 'mt_nllb'
SUPPORTED = {'hy': 'hye_Armn', 'ru': 'rus_Cyrl'}
ARMENIAN = re.compile(r'[Ա-և]')
CYRILLIC = re.compile(r'[Ѐ-ӿ]')
LATIN = re.compile(r'[A-Za-z]')
OTHER_SCRIPT = re.compile(r'[\u0370-\u03ff\u0590-\u06ff\u0900-\u0dff\u0e00-\u0eff\u10a0-\u10ff\u1100-\u11ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]')  # Greek, Hebrew/Arabic, Indic, Thai/Lao, Georgian, CJK, Hangul
MIN_SHARE = .25   # an Armenian/Russian text often carries Latin names ("Taylor Swift-ը ..."): a quarter of its letters is enough


def detect_language(text):
    """'hy' or 'ru' when Armenian / Cyrillic letters make at least MIN_SHARE of the letters, otherwise 'en';
    'other' for scripts we cannot translate (Greek, Georgian, Arabic, CJK, ...)."""
    text = text or ''
    counts = {'hy': len(ARMENIAN.findall(text)), 'ru': len(CYRILLIC.findall(text)), 'en': len(LATIN.findall(text))}
    other = len(OTHER_SCRIPT.findall(text))
    total = sum(counts.values()) + other
    if not total:
        return 'other'
    if other >= MIN_SHARE * total and other >= max(counts['hy'], counts['ru']):
        return 'other'
    local = max(('hy', 'ru'), key=counts.get)
    if counts[local] >= MIN_SHARE * total:
        return local
    return 'en' if counts['en'] else 'other'


def available(lang):
    return lang == 'en' or (lang in SUPPORTED and (MODEL_DIR / 'config.json').exists())


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR), AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).eval(), Lock()


def generate(texts, src, tgt, batch_size=16):
    """Batched NLLB translation between NLLB language codes (e.g. 'hye_Armn' -> 'eng_Latn')."""
    import torch
    tok, model, lock = _load()
    out = []
    with lock, torch.inference_mode():
        tok.src_lang = src
        for i in range(0, len(texts), batch_size):
            batch = tok(list(texts[i:i + batch_size]), return_tensors='pt', padding=True, truncation=True, max_length=256)
            ids = model.generate(**batch, forced_bos_token_id=tok.convert_tokens_to_ids(tgt), num_beams=4, max_new_tokens=256)
            out += [t.strip() for t in tok.batch_decode(ids, skip_special_tokens=True)]
    return out


@lru_cache(maxsize=2048)
def cached(text, src, tgt):
    """One translation, remembered: the page sends the same text to /analyze, /current and /verify."""
    return generate([text], src, tgt)[0]


MAX_PART = 300   # characters per translated piece: well under NLLB's 256-token input limit for Armenian/Russian
MAX_TRANSLATE_CHARS = 2000   # beam search under one lock: longer hy/ru pastes would block every other translation for minutes


def pieces(text):
    """Sentences, and sentences longer than MAX_PART split further at commas/semicolons (then at spaces),
    so no piece is truncated by the tokenizer."""
    out = []
    for sentence in [p for p in re.split(r'(?<=[.!?։:])\s+|\n+', text.strip()) if p.strip()] or [text]:
        chunk = ''
        for part in re.split(r'(?<=[,;՝])\s+', sentence):
            while len(part) > MAX_PART:  # one comma-less run: cut at the last space before the limit
                cut = part.rfind(' ', 0, MAX_PART)
                cut = cut if cut > 0 else MAX_PART
                if chunk:
                    out.append(chunk); chunk = ''
                out.append(part[:cut].strip()); part = part[cut:].strip()
            if chunk and len(chunk) + 1 + len(part) > MAX_PART:
                out.append(chunk); chunk = part
            else:
                chunk = f'{chunk} {part}'.strip()
        if chunk:
            out.append(chunk)
    return out


def translate(text, lang):
    """Translate hy/ru text to English piece by piece (see pieces), so long inputs are not cut."""
    return ' '.join(cached(p, SUPPORTED[lang], 'eng_Latn') for p in pieces(text)).strip()


def to_english(text):
    """Returns (english_text, detected_language). Raises ValueError for unsupported input."""
    lang = detect_language(text)
    if lang == 'en':
        return text, 'en'
    if lang not in SUPPORTED:
        raise ValueError('Supported languages: English, Armenian, Russian.')
    if not available(lang):
        raise ValueError(f'Translation model for {lang} is not installed: run python -m fakenews.translate --download')
    if len(text) > MAX_TRANSLATE_CHARS:
        raise ValueError(f'Armenian and Russian texts are limited to {MAX_TRANSLATE_CHARS} characters: send a headline or a short claim.')
    return translate(text, lang), lang


def download():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_NAME).save_pretrained(MODEL_DIR)
    AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).save_pretrained(MODEL_DIR)
    print('saved', MODEL_DIR)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--download', action='store_true')
    ap.add_argument('text', nargs='?')
    a = ap.parse_args()
    if a.download:
        download()
    if a.text:
        print(to_english(a.text))
