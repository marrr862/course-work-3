from contextlib import asynccontextmanager, contextmanager
from functools import lru_cache
from pathlib import Path
import os
import threading
import time
from typing import Literal, Optional
import re
import json
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from . import live
from .data import text_key
from .evidence import EvidenceLookup
from .translate import available as translation_available

ROOT = Path(__file__).resolve().parents[1]
WARM = {'done': False, 'seconds': None, 'error': None}
# One request of every kind the page sends, so models, translator and caches are loaded before the first visitor.
WARMUP_REQUESTS = [('/analyze', {'text': 'Celebrity couple announces surprise wedding in Paris', 'dataset': 'fakenewsnet', 'explain': True}),
                   ('/analyze', {'text': 'Celebrity couple announces surprise wedding', 'dataset': 'fakenewsnet',
                                 'source_url': 'https://www.example.com/2018/01/01/wedding/', 'explain': True}),
                   ('/analyze', {'text': 'Աստղային զույգը հայտարարել է հարսանիքի մասին', 'dataset': 'fakenewsnet', 'explain': True}),
                   ('/analyze', {'text': 'Unemployment fell to a record low last year.', 'dataset': 'liar', 'explain': True}),
                   ('/verify', {'text': 'Mars has no moons.', 'live': False})]


def warm_up():
    """Runs WARMUP_REQUESTS in-process (no network: online sources are not called). Errors are recorded, never raised."""
    from fastapi.testclient import TestClient
    from .news_search import from_english
    start = time.monotonic()
    try:
        client = TestClient(app)
        for path, body in WARMUP_REQUESTS:
            client.post(path, json=body)
        for lang in ('hy', 'ru'):  # translator direction used by the multilingual news search
            from_english('Celebrity couple announces surprise wedding', lang)
    except Exception as error:  # a failed warm-up only means the first visitor waits longer
        WARM['error'] = f'{type(error).__name__}: {error}'[:300]
    WARM.update(done=True, seconds=round(time.monotonic() - start, 1))


@asynccontextmanager
async def lifespan(_):
    if os.environ.get('WARMUP', '1') != '0':
        threading.Thread(target=warm_up, daemon=True, name='warm-up').start()
    yield


app = FastAPI(title='Fake News Research Demo', version='4.0.0', lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def readable_validation_error(_, error):
    """422 with a short readable `detail` string (the page and the bot show it as is), the raw list in `errors`."""
    msgs = [str(e.get('msg', '')).removeprefix('Value error, ') for e in error.errors()]
    return JSONResponse(status_code=422, content={'detail': '; '.join(dict.fromkeys(m for m in msgs if m)) or 'Invalid request',
                                                  'errors': jsonable_errors(error.errors())})


def jsonable_errors(errors):
    return [{k: (list(v) if isinstance(v, tuple) else v if isinstance(v, (str, int, float, bool, type(None), list)) else str(v))
             for k, v in e.items() if k != 'ctx'} for e in errors]
evidence = EvidenceLookup()


class LiarMetadata(BaseModel):
    speaker: Optional[str] = Field(None, max_length=200)
    party: Optional[str] = Field(None, max_length=100)
    state: Optional[str] = Field(None, max_length=100)
    job: Optional[str] = Field(None, max_length=200)
    context: Optional[str] = Field(None, max_length=300)
    subject: Optional[str] = Field(None, max_length=300)

    def provided(self):
        return any((getattr(self, f) or '').strip() for f in type(self).model_fields)


class Request(BaseModel):
    text: str = Field(min_length=3, max_length=10000)
    dataset: Literal['liar', 'fakenewsnet'] = 'liar'
    online: bool = False
    decision_mode: Literal['standard', 'balanced', 'high_recall'] = 'standard'
    source_url: Optional[str] = Field(None, max_length=2000, description='FakeNewsNet: article URL; only its domain is used, nothing is fetched.')
    metadata: Optional[LiarMetadata] = Field(None, description='LIAR: optional speaker metadata.')
    model: Literal['auto', 'stage1'] = Field('auto', description='auto = best available model for the supplied inputs; stage1 = text-only stage-1 ensemble.')
    explain: bool = Field(False, description='Also return the words that most influenced the answer (leave-one-word-out).')
    armenian_mode: bool = Field(False, description='FakeNewsNet, Armenian text, no link: experimental stage 4 on the translation '
                                'combined with three XLM-R models that read the Armenian text (fakenews.armenian build-combine).')

    @field_validator('source_url')
    @classmethod
    def plausible_url(cls, value):
        if value is None or not value.strip():
            return None
        from .stacking import domain
        value = value.strip()
        if not re.match(r'^(https?://)?[a-z0-9.-]+\.[a-z]{2,}([/:?#].*)?$', value, re.I) or domain(value) == 'NONE':
            raise ValueError('Enter a valid news article URL, for example https://www.example.com/article.')
        return value

    @field_validator('text')
    @classmethod
    def meaningful(cls, value):
        from .translate import detect_language
        if detect_language(value) == 'other' or len(re.findall(r'[A-Za-z\u0400-\u04ff\u0531-\u0587]', value)) < 3:
            raise ValueError('Enter a claim or headline in English, Armenian or Russian.')
        return value.strip()


def english(request):
    """Translate Armenian/Russian input; returns (request with English text, info dict)."""
    from .translate import to_english
    try:
        text, lang = to_english(request.text)
    except ValueError as error:
        raise HTTPException(422, str(error))
    info = {'detected_language': lang}
    if lang != 'en':
        info.update(original_text=request.text, translated_text=text,
                    translation_note='The text was machine-translated to English before analysis; translation errors can change the result.')
        request = request.model_copy(update={'text': text})
    return request, info


@lru_cache(maxsize=2)
def load_model(dataset):
    registry_path = ROOT / 'models/active_models.json'
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    path = ROOT / registry.get(dataset, f'models/{dataset}.joblib')
    if not path.exists():
        raise HTTPException(503, 'Models are not trained. Run python -m fakenews.train')
    return joblib.load(path)


@lru_cache(maxsize=2)
def load_v2(dataset):
    """Stage-2 stacked models, or None when they have not been trained."""
    registry_path = ROOT / 'models/active_models.json'
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    path = ROOT / registry.get(f'{dataset}_v2', f'models/{dataset}_v2.joblib')
    return joblib.load(path) if path.exists() else None


@lru_cache(maxsize=2)
def load_v3(dataset):
    """Stage-3 models (larger fine-tuned transformer), or None when not trained."""
    registry_path = ROOT / 'models/active_models.json'
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    path = ROOT / registry.get(f'{dataset}_v3', f'models/{dataset}_v3.joblib')
    return joblib.load(path) if path.exists() and (ROOT / f'models/{dataset}_large').exists() else None


@lru_cache(maxsize=2)
def load_v4(dataset):
    """Stage-4 meta-learner over several fine-tuned transformers, or None when its models are missing."""
    registry_path = ROOT / 'models/active_models.json'
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    path = ROOT / registry.get(f'{dataset}_v4', f'models/{dataset}_v4.joblib')
    needed = {'fakenewsnet': ['fakenewsnet_large', 'fakenewsnet_electra', 'fakenewsnet_rb_url'], 'liar': ['liar_rb_meta']}[dataset]
    return joblib.load(path) if path.exists() and all((ROOT / 'models' / n).exists() for n in needed) else None


@lru_cache(maxsize=1)
def load_politifact2026():
    """LIAR model trained on PolitiFact 2007-2024 (fakenews.politifact2026), or None when its weights are missing."""
    from .politifact2026 import MODEL_DIR, PolitiFactModel
    return PolitiFactModel() if (ROOT / MODEL_DIR / 'model.safetensors').exists() else None


@lru_cache(maxsize=1)
def uncertainty_bands():
    """Stage-4 'not sure' bands chosen on validation by fakenews.uncertainty; {} when not computed."""
    path = ROOT / 'reports/reliability/uncertainty.json'
    return json.loads(path.read_text()) if path.exists() else {}


def is_uncertain(model_version, scores, threshold):
    """True/False for stage-4 FakeNewsNet answers near the decision threshold, None when no band applies."""
    band = uncertainty_bands().get(model_version.removeprefix('stage4_'), {}).get('band') if model_version.startswith('stage4_') else None
    return None if band is None or scores is None else bool(abs(float(scores[0]) - threshold) < band)


@lru_cache(maxsize=1)
def load_armenian_combine():
    """Experimental Armenian mode (models/armenian_combine.joblib + its XLM-R checkpoints), or None when missing."""
    path = ROOT / 'models/armenian_combine.joblib'
    if not path.exists():
        return None
    bundle = joblib.load(path)
    return bundle if all((ROOT / d / 'config.json').exists() for d in bundle['model_dirs']) else None


def armenian_combined(bundle, stage4_fake, armenian_text):
    """[P(fake), P(real)] of the Armenian mode for one text: meta-learner on stage 4 (translation) + mean XLM-R."""
    from .advanced_models import TransformerClassifier
    from .stack_v4 import logit
    xlmr = np.mean([TransformerClassifier(d, ['fake', 'real']).predict_proba([armenian_text])[0, 0] for d in bundle['model_dirs']])
    meta = bundle['meta']
    p = float(meta.predict_proba([[logit(np.array([stage4_fake]))[0], logit(np.array([xlmr]))[0]]])[0, list(meta.classes_).index('fake')])
    return np.array([p, 1 - p])


LEGACY_LIAR = {'on': False}  # set only by offline experiment scripts through legacy_liar_model()


@contextmanager
def legacy_liar_model():
    """Serve the pre-2026 LIAR pipeline (stage 1 / stage 4, trained 2007-2016) while the block runs.
    Experiment scripts use it to score the old model in-process; the deployed service never enters it."""
    previous = LEGACY_LIAR['on']
    LEGACY_LIAR['on'] = True
    try:
        yield
    finally:
        LEGACY_LIAR['on'] = previous


def stage2(request, artifact):
    """Pick the stage-2 model that fits the supplied inputs; None means use stage 1."""
    v2 = load_v2(request.dataset)
    if v2 is None or request.model == 'stage1' or request.decision_mode != 'standard':
        return None
    if request.dataset == 'fakenewsnet':
        kind = 'domain' if request.source_url else 'text'
        v4 = load_v4('fakenewsnet')
        if v4 is not None:
            model = v4['models'][kind]
            model.set_base(artifact['model'])
            return f'stage4_{kind}', model, model.predict_proba([request.text], urls=[request.source_url])[0]
        v3 = load_v3('fakenewsnet')
        if v3 is not None:
            model = v3['models'][kind]
            model.set_base(artifact['model'])
            return f'stage3_{kind}', model, model.predict_proba([request.text], urls=[request.source_url])[0]
        model = v2['models'][kind]
        model.set_base(artifact['model'])
        return f'stage2_{kind}', model, model.predict_proba([request.text], urls=[request.source_url])[0]
    meta = request.metadata.model_dump() if request.metadata is not None and request.metadata.provided() else None
    recent = None if LEGACY_LIAR['on'] else load_politifact2026()
    if recent is not None:   # beats stage 4 on 2025-2026 claims with and without speaker (reports/politifact2026)
        return 'politifact2026', recent, recent.predict_proba([request.text], metadata=[meta])[0]
    if meta is not None:
        v4 = load_v4('liar')
        if v4 is not None:
            model = v4['models']['metadata']
            model.set_base(artifact['model'])
            return 'stage4_metadata', model, model.predict_proba([request.text], metadata=[request.metadata.model_dump()])[0]
        model = v2['models']['metadata']
        model.set_base(artifact['model'])
        return 'stage2_metadata', model, model.predict_proba([request.text], metadata=[request.metadata.model_dump()])[0]
    return None


@app.get('/')
def home():
    return FileResponse(ROOT / 'fakenews' / 'index.html')


@app.get('/health')
def health():
    ready = {name: (ROOT / 'models' / f'{name}.joblib').exists() for name in ['liar', 'fakenewsnet']}
    stage2_ready = {name: load_v2(name) is not None for name in ['liar', 'fakenewsnet']}
    return {'ready': all(ready.values()), 'models': ready, 'stage2_models': stage2_ready, 'stage3_models': {'fakenewsnet': load_v3('fakenewsnet') is not None}, 'stage4_models': {name: load_v4(name) is not None for name in ['fakenewsnet', 'liar']}, 'language': 'en', 'translation': {lang: translation_available(lang) for lang in ['hy', 'ru']}, 'archive_records': len(evidence.archive.data['records']) if evidence.archive.data else 0, 'nli_model_ready': (ROOT / 'models/nli_deberta/model.safetensors').exists(), 'science_ready': (ROOT/'models/science_index.joblib').exists() and (ROOT/'reports/reliability/scifact/holdout_metrics.json').exists(), 'warm': dict(WARM), 'armenian_mode_ready': load_armenian_combine() is not None, 'liar_politifact2026_ready': load_politifact2026() is not None, 'live_search': live.enabled()}


@app.get('/metrics')
def get_metrics():
    result = {name: load_model(name)['metrics'] for name in ['liar', 'fakenewsnet']}
    for name in ['liar', 'fakenewsnet']:
        v2 = load_v2(name)
        if v2 is not None:
            result[f'{name}_stage2'] = v2['metrics']
    v3 = load_v3('fakenewsnet')
    if v3 is not None:
        result['fakenewsnet_stage3'] = v3['metrics']
    for name in ['fakenewsnet', 'liar']:
        v4 = load_v4(name)
        if v4 is not None:
            result[f'{name}_stage4'] = v4['metrics']
    return result


@app.post('/analyze')
def analyze(request: Request):
    request, language = english(request)
    artifact = load_model(request.dataset)
    model = artifact['model']
    vocabulary = artifact.get('vocabulary_gate')
    if vocabulary is None:
        vocabulary = model.named_steps['tfidf']
    vector = vocabulary.transform([request.text])
    seen = text_key(request.text) in artifact['training_keys']
    if request.dataset != 'fakenewsnet' and request.decision_mode != 'standard':
        raise HTTPException(422, 'Decision modes are supported for FakeNewsNet only.')
    scores = model.predict_proba([request.text])[0] if vector.nnz else None
    threshold = None
    prediction = str(model.classes_[scores.argmax()]) if scores is not None else None
    if scores is not None and request.dataset == 'fakenewsnet':
        mode_path = ROOT / 'reports/reliability/decision_modes.json'
        if request.decision_mode == 'standard':
            threshold = .5
        elif not mode_path.exists():
            raise HTTPException(503, 'Decision modes have not been evaluated.')
        else:
            threshold = json.loads(mode_path.read_text())[request.decision_mode]['threshold']
        fake_score = float(scores[list(model.classes_).index('fake')])
        prediction = 'fake' if fake_score >= threshold else 'real'
    model_version = 'stage1'
    classes = model.classes_
    chosen = None
    if scores is not None:
        chosen = stage2(request, artifact)
        if chosen is not None:
            model_version, stacked, scores = chosen
            classes = stacked.classes_
            prediction = str(stacked.decide(scores[None, :])[0])
            threshold = stacked.threshold
    uncertain = is_uncertain(model_version, scores, threshold) if chosen is not None and request.dataset == 'fakenewsnet' else None
    armenian = None
    if request.armenian_mode:
        bundle = load_armenian_combine()
        if bundle is None:
            armenian = 'unavailable'
        elif model_version != 'stage4_text' or language['detected_language'] != 'hy':
            armenian = 'not_applicable'  # Armenian headline without a link, FakeNewsNet, standard mode only
        else:
            scores = armenian_combined(bundle, float(scores[0]), language['original_text'])
            threshold, model_version, uncertain, armenian = bundle['threshold'], 'stage4_text_hy_xlmr', None, 'used'
            prediction = 'fake' if scores[0] >= threshold else 'real'
    explanation = None
    if request.explain and prediction and armenian != 'used':  # word effects would describe stage 4 alone
        from .explain import occlusion
        if chosen is not None:
            meta = request.metadata.model_dump() if request.metadata is not None else None
            predict = lambda texts: stacked.predict_proba(texts, urls=[request.source_url] * len(texts), metadata=[meta] * len(texts))
        else:
            predict = model.predict_proba
        explanation = occlusion(predict, request.text, list(map(str, classes)).index(prediction))
    fact_check = evidence.search(request.text, online=request.online and live.enabled())
    return {'explanation': explanation, 'model_version': model_version, 'source_domain_used': model_version.endswith('_domain'), 'verification_status': fact_check['status'], 'dataset': request.dataset, 'model_prediction': prediction, 'decision_mode': request.decision_mode, 'decision_threshold': threshold, 'uncertain': uncertain, 'armenian_mode': armenian, 'model_scores': dict(zip(map(str, classes), map(float, scores))) if scores is not None else {}, 'score_note': 'Model scores are not calibrated probabilities of truth.', 'prediction_status': 'statistical_prediction' if prediction else 'out_of_vocabulary', 'seen_in_training': seen, 'warning': 'A text classifier prediction is not a factual verdict. Trained on English data; Armenian and Russian input is machine-translated. LIAR uses six labels; FakeNewsNet uses headline-only fake/real labels.', 'evidence': fact_check, 'analyzed_text': request.text, **language}


class VerifyRequest(Request):
    live: bool = False
    source_urls: list[str] = Field(default_factory=list, max_length=3)

    @field_validator('source_urls')
    @classmethod
    def public_sources(cls, values):
        from .sources import valid_url
        for value in values:
            valid_url(value)
        return values


@app.post('/verify')
def verify(request: VerifyRequest):
    from .verify import verify_text
    request, language = english(request)
    return {**verify_text(request.text, live=request.live and live.enabled(), source_urls=request.source_urls), **language}


@app.post('/current')
def current(request: Request):
    """Published fact-checks (Google Fact Check Tools, needs a key) and recent news (Google News) for the text.

    Neither result is a verdict of this system: fact-checks carry each fact-checker's own rating,
    and news results only show whether outlets report something with the same key words.
    """
    from .factcheck_search import factcheck_search
    from .news_search import recent_news_multilingual
    request, language = english(request)
    news = recent_news_multilingual(request.text, language.get('original_text'), language['detected_language'])
    return {'factchecks': factcheck_search(request.text), 'news': news,
            'analyzed_text': request.text, **language}


@app.get('/verification-metrics')
def verification_metrics():
    import json
    path=ROOT / 'reports/verification/test_metrics.json'
    return json.loads(path.read_text()) if path.exists() else {'status':'evaluation_pending'}


@app.get("/reliability-metrics")
def reliability_metrics():
    names={"decision_modes":"decision_modes_test.json","coverage":"coverage_curves.json","science":"scifact/holdout_metrics.json"}
    return {name:json.loads((ROOT/"reports/reliability"/path).read_text()) if (ROOT/"reports/reliability"/path).exists() else {"status":"pending"} for name,path in names.items()}


@app.post('/verify-science')
def verify_science_route(request: Request):
    from .verify import split_claims
    request, _ = english(request)
    if len(split_claims(request.text)) != 1 or len(request.text.split()) > 100:
        raise HTTPException(422, 'Enter one scientific claim of at most 100 words.')
    if not (ROOT/'reports/reliability/scifact/holdout_metrics.json').exists():
        raise HTTPException(503, 'Scientific verifier evaluation is not complete.')
    from .science_service import verify_science
    return verify_science(request.text)


@app.get('/science-source/{doc_id}')
def science_source(doc_id: int):
    from .science import get_index
    from fastapi.responses import HTMLResponse
    from html import escape
    document = next((d for d in get_index().data['documents'] if d['doc_id'] == doc_id), None)
    if document is None:
        raise HTTPException(404, 'Source not found.')
    title = escape(document['title'])
    paragraphs = ''.join('<p>'+escape(s)+'</p>' for s in document['abstract'])
    return HTMLResponse('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><main style="max-width:800px;margin:40px auto;padding:20px;font:18px/1.6 system-ui"><h1>'+title+'</h1><p>SciFact corpus · document '+str(doc_id)+'. Publication date is not supplied in this dataset.</p>'+paragraphs+'<p><a href="https://github.com/allenai/scifact">Dataset provenance and documentation</a></p><p>This abstract is provided for research verification, not clinical advice.</p></main></html>')
