"""Armenian input for FakeNewsNet: classify Armenian headlines directly instead of translating them to English.

FakeNewsNet has no Armenian headlines, so all splits are machine-translated EN -> HY with NLLB-200 (the
Armenian test set is therefore translated text, not native Armenian; see the report for this caveat).

    python -m fakenews.armenian translate        # data/processed/fakenewsnet_hy.csv (all splits, resumable, ~3 h CPU)
    python -m fakenews.armenian back-translate   # test HY -> EN with NLLB = what the deployed API does today
    python -m fakenews.train_transformer --model Metric-AI/armenian-text-embeddings-2-base --input title_mix \
        --tag ate2_mix --report-dir reports/armenian --model-dir models/armenian
    python -m fakenews.armenian evaluate         # compares the pipelines on the same 3,239 test headlines
    python -m fakenews.armenian ayb-translate    # Ayb as HY -> EN translator on the 300-headline round-trip sample
    python -m fakenews.armenian ayb-classify     # Ayb zero-shot fake/real on Armenian headlines (threshold on validation)

Ayb (Metric-AI/Ayb-0.5-*) is gated on Hugging Face (accept the licence, CC-BY-NC-4.0, on the model page first).
"""
import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
from .improve_v2 import ROOT, M, best_threshold, paired_ci

HY = ROOT / 'data/processed/fakenewsnet_hy.csv'
BACK = ROOT / 'data/processed/fakenewsnet_hy_back_test.csv'
BACK_VALID = ROOT / 'data/processed/fakenewsnet_hy_back_valid.csv'
OUT = ROOT / 'reports/armenian'
AYB = 'Metric-AI/Ayb-0.5-0.8B'


def manifest():
    return pd.read_csv(ROOT / 'reports/fakenewsnet/split_manifest.csv')


def _append(path, frame):
    frame.to_csv(path, mode='a', header=not path.exists(), index=False)


def translate(chunk=128):
    """EN -> HY for every headline; appends to HY so an interrupted run resumes where it stopped."""
    from .translate import generate
    HY.parent.mkdir(parents=True, exist_ok=True)
    man = manifest()
    done = set(pd.read_csv(HY).id) if HY.exists() else set()
    todo = man[~man.id.isin(done)].reset_index(drop=True)
    start = time.monotonic()
    for i in range(0, len(todo), chunk):
        part = todo.iloc[i:i + chunk]
        _append(HY, pd.DataFrame({'id': part.id, 'text_hy': generate(part.text.tolist(), 'eng_Latn', 'hye_Armn')}))
        n = i + len(part); rate = (time.monotonic() - start) / n
        print(f'translated {len(done) + n}/{len(man)}  ~{rate * (len(todo) - n) / 60:.0f} min left', flush=True)


def back_translate(split='test', chunk=128):
    """Armenian headlines -> English with NLLB, i.e. the input the deployed stage-4 model sees today."""
    from .translate import generate
    out = BACK if split == 'test' else BACK_VALID
    te = manifest().query("split == @split").merge(pd.read_csv(HY), on='id')
    done = set(pd.read_csv(out).id) if out.exists() else set()
    todo = te[~te.id.isin(done)].reset_index(drop=True)
    for i in range(0, len(todo), chunk):
        part = todo.iloc[i:i + chunk]
        _append(out, pd.DataFrame({'id': part.id, 'text_back': generate(part.text_hy.tolist(), 'hye_Armn', 'eng_Latn')}))
        print(f'back-translated {split} {len(done) + i + len(part)}/{len(te)}', flush=True)


def stage4_text():
    model = joblib.load(ROOT / 'models/fakenewsnet_v4.joblib')['models']['text']
    return model.set_base(joblib.load(ROOT / 'reports/optimization/fakenewsnet/selected.joblib')['model'])


def transformer_probs(path, texts):
    from .advanced_models import TransformerClassifier
    clf = TransformerClassifier(str(path.relative_to(ROOT)), ['fake', 'real'])
    return clf.predict_proba(texts)[:, 0]


def evaluate():
    """Same 3,239 test headlines: English original, Armenian via translation + stage 4, Armenian directly (ATE-2)."""
    OUT.mkdir(parents=True, exist_ok=True)
    man = manifest()
    hy = pd.read_csv(HY)
    va = man.query("split == 'valid'").merge(hy, on='id').reset_index(drop=True)
    te = man.query("split == 'test'").merge(hy, on='id').merge(pd.read_csv(BACK), on='id').reset_index(drop=True)
    y = te.label.values
    s4 = stage4_text()
    preds = {'English original -> stage 4': s4.predict(te.text.tolist()),
             'Armenian -> NLLB -> stage 4 (deployed today)': s4.predict(te.text_back.tolist())}
    for d in sorted((ROOT / 'models/armenian').glob('fakenewsnet_*')):
        if d.name.endswith('_smoke'):
            continue
        t, _ = best_threshold(va.label.values, transformer_probs(d, va.text_hy.tolist()))   # threshold on Armenian validation
        p_hy = transformer_probs(d, te.text_hy.tolist())
        preds[f'Armenian -> {d.name[len("fakenewsnet_"):]} directly'] = np.where(p_hy >= t, 'fake', 'real')
        p_en = transformer_probs(d, te.text.tolist())
        preds[f'English original -> {d.name[len("fakenewsnet_"):]}'] = np.where(p_en >= t, 'fake', 'real')
    ref = preds['Armenian -> NLLB -> stage 4 (deployed today)']
    rows = []
    for name, p in preds.items():
        lo, hi = paired_ci(y, ref, p)
        rows.append({'pipeline': name, **{k: round(v, 4) for k, v in M(y, p, 'fake').items()},
                     'delta_vs_deployed_pp': round(100 * (M(y, p)['macro_f1'] - M(y, ref)['macro_f1']), 2),
                     'delta_95ci_pp': f'[{100 * lo:.2f}, {100 * hi:.2f}]'})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'armenian_test.csv', index=False)
    print(df.to_string(index=False))


def _combine_data():
    man, hy = manifest(), pd.read_csv(HY)
    va = man.query("split == 'valid'").merge(hy, on='id').merge(pd.read_csv(BACK_VALID), on='id').reset_index(drop=True)
    te = man.query("split == 'test'").merge(hy, on='id').merge(pd.read_csv(BACK), on='id').reset_index(drop=True)
    s4 = stage4_text()
    fake = list(s4.classes_).index('fake')
    s4_va, s4_te = s4.predict_proba(va.text_back.tolist())[:, fake], s4.predict_proba(te.text_back.tolist())[:, fake]
    ref = s4.predict(te.text_back.tolist())  # deployed today: stage 4 with its own threshold
    return va, te, s4_va, s4_te, ref


def _combine_row(name, yva, yte, s4_va, s4_te, ref, m_va, m_te):
    """Logistic meta-learner on [logit P_stage4(back-translation), logit P_model(Armenian)], compared with `ref`."""
    from sklearn.linear_model import LogisticRegression
    from .stack_v4 import cv_meta, logit
    from .significance import mcnemar
    Xva, Xte = np.column_stack([logit(s4_va), logit(m_va)]), np.column_stack([logit(s4_te), logit(m_te)])
    f_cv, C, t, _ = cv_meta(Xva, yva)
    lr = LogisticRegression(C=C, max_iter=2000).fit(Xva, yva)
    p = np.where(lr.predict_proba(Xte)[:, list(lr.classes_).index('fake')] >= t, 'fake', 'real')
    _, _, pval = mcnemar(yte, ref, p)
    lo, hi = paired_ci(yte, ref, p)
    return {'pipeline': name, 'val_macro_f1_cv': round(f_cv, 4),
            **{k: round(v, 4) for k, v in M(yte, p, 'fake').items()}, 'C': C, 'threshold': round(float(t), 2),
            'delta_vs_deployed_pp': round(100 * (M(yte, p)['macro_f1'] - M(yte, ref)['macro_f1']), 2),
            'delta_95ci_pp': f'[{100 * lo:.2f}, {100 * hi:.2f}]', 'mcnemar_p': round(pval, 4)}


def _show(df, ref, yte, path):
    df.to_csv(path, index=False)
    print('deployed today macro-F1', round(M(yte, ref)['macro_f1'], 4))
    print(df[['pipeline', 'val_macro_f1_cv', 'macro_f1', 'delta_vs_deployed_pp', 'delta_95ci_pp', 'mcnemar_p']].to_string(index=False))


def combine():
    """Translation pipeline + a direct Armenian model: logistic meta-learner on [logit P_stage4(back-translation),
    logit P_model(Armenian)], C and threshold by 5-fold CV on Armenian validation (stack_v4.cv_meta); test read once."""
    va, te, s4_va, s4_te, ref = _combine_data()
    rows = [_combine_row(f'NLLB -> stage 4 + {d.name[len("fakenewsnet_"):]} (Armenian)', va.label.values, te.label.values, s4_va, s4_te, ref,
                         transformer_probs(d, va.text_hy.tolist()), transformer_probs(d, te.text_hy.tolist()))
            for d in sorted((ROOT / 'models/armenian').glob('fakenewsnet_*'))]
    _show(pd.DataFrame(rows), ref, te.label.values, OUT / 'armenian_combine.csv')


SEED_DIRS = {42: 'models/armenian/fakenewsnet_xlmr_mix', 7: 'models/armenian_seeds/fakenewsnet_xlmr_mix_s7',
             2026: 'models/armenian_seeds/fakenewsnet_xlmr_mix_s2026'}


def combine_seeds():
    """Is the +1.3 pp of `combine` (XLM-R mix, seed 42) stable? Same combination for seeds 7 and 2026, and with the
    XLM-R probabilities averaged over the three seeds."""
    va, te, s4_va, s4_te, ref = _combine_data()
    yva, yte = va.label.values, te.label.values
    probs = {s: (transformer_probs(ROOT / d, va.text_hy.tolist()), transformer_probs(ROOT / d, te.text_hy.tolist()))
             for s, d in SEED_DIRS.items() if (ROOT / d).exists()}
    rows = []
    for s, (m_va, m_te) in probs.items():
        alone = np.where(m_te >= best_threshold(yva, m_va)[0], 'fake', 'real')
        rows.append({**_combine_row(f'NLLB -> stage 4 + xlmr_mix seed {s}', yva, yte, s4_va, s4_te, ref, m_va, m_te),
                     'xlmr_alone_macro_f1': round(M(yte, alone)['macro_f1'], 4)})
    if len(probs) > 1:
        m_va, m_te = (np.mean([p[i] for p in probs.values()], 0) for i in (0, 1))
        rows.append(_combine_row(f'NLLB -> stage 4 + xlmr_mix averaged over seeds {sorted(probs)}', yva, yte, s4_va, s4_te, ref, m_va, m_te))
    _show(pd.DataFrame(rows), ref, yte, OUT / 'armenian_combine_seeds.csv')


COMBINE_ARTIFACT = ROOT / 'models/armenian_combine.joblib'


def build_combine_artifact():
    """Deployable Armenian mode for the web app: stage 4 on the NLLB translation + XLM-R mix averaged over the seeds of
    SEED_DIRS on the Armenian text, logistic meta-learner and threshold from 5-fold CV on Armenian validation (the same
    fit as the last row of combine_seeds). Saves models/armenian_combine.joblib with its test score."""
    from sklearn.linear_model import LogisticRegression
    from .stack_v4 import cv_meta, logit
    va, te, s4_va, s4_te, ref = _combine_data()
    dirs = [d for d in SEED_DIRS.values() if (ROOT / d).exists()]
    m_va = np.mean([transformer_probs(ROOT / d, va.text_hy.tolist()) for d in dirs], 0)
    m_te = np.mean([transformer_probs(ROOT / d, te.text_hy.tolist()) for d in dirs], 0)
    Xva, Xte = np.column_stack([logit(s4_va), logit(m_va)]), np.column_stack([logit(s4_te), logit(m_te)])
    f_cv, C, t, _ = cv_meta(Xva, va.label.values)
    meta = LogisticRegression(C=C, max_iter=2000).fit(Xva, va.label.values)
    p = np.where(meta.predict_proba(Xte)[:, list(meta.classes_).index('fake')] >= t, 'fake', 'real')
    test = {k: round(v, 4) for k, v in M(te.label.values, p, 'fake').items()}
    joblib.dump({'model_dirs': dirs, 'meta': meta, 'threshold': float(t), 'val_macro_f1_cv': round(f_cv, 4), 'test': test,
                 'deployed_test_macro_f1': round(M(te.label.values, ref)['macro_f1'], 4),
                 'note': 'Inputs: [logit P_stage4_text(NLLB HY->EN), logit mean P_XLM-R(Armenian text)]. Armenian input only.'},
                COMBINE_ARTIFACT)
    print('saved', COMBINE_ARTIFACT, 'test', test, 'stage 4 on translation', round(M(te.label.values, ref)['macro_f1'], 4))


# ---------------- Ayb ----------------

def load_ayb(name=AYB):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    dtype = torch.float32 if '0.8B' in name else torch.bfloat16
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except Exception:  # the checkpoints ship with a vision encoder
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    return tok, model.to(device).eval(), device


def prompt_ids(tok, text, device, history=()):
    messages = [*history, {'role': 'user', 'content': text}]
    try:
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(s, return_tensors='pt').to(device)


def ayb_translate(name=AYB):
    """HY -> EN by Ayb on the round-trip sample (Armenian side made by NLLB), classified by stage 4."""
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    rt = pd.read_csv(ROOT / 'reports/translation/round_trip_examples.csv')
    tok, model, device = load_ayb(name)
    out, start = [], time.monotonic()
    for i, h in enumerate(rt.hy):
        ids = prompt_ids(tok, 'Translate this Armenian news headline into English. Reply with the translation only.\n\n' + h, device)
        with torch.inference_mode():
            gen = model.generate(**ids, max_new_tokens=64, do_sample=False)
        out.append(tok.decode(gen[0, ids['input_ids'].shape[1]:], skip_special_tokens=True).strip().split('\n')[0])
        if i % 50 == 0:
            print(i, f'{time.monotonic() - start:.0f}s', h[:40], '->', out[-1][:60], flush=True)
    rt['ayb_back'] = out
    s4 = stage4_text()
    rt['pred_ayb'] = s4.predict(out)
    y = rt.label.values
    res = {'model': name, 'n': len(rt), 'english': M(y, rt.pred_en.values, 'fake'),
           'nllb_back': M(y, rt.pred_hy.values, 'fake'), 'ayb_back': M(y, rt.pred_ayb.values, 'fake'),
           'agreement_with_english': {'nllb': round(float((rt.pred_hy == rt.pred_en).mean()), 4),
                                      'ayb': round(float((rt.pred_ayb == rt.pred_en).mean()), 4)},
           'seconds': round(time.monotonic() - start, 1)}
    tag = name.split('/')[-1]
    rt[['id', 'label', 'text', 'hy', 'hy_back', 'ayb_back', 'pred_en', 'pred_hy', 'pred_ayb']].to_csv(OUT / f'{tag}_round_trip.csv', index=False)
    (OUT / f'{tag}_round_trip.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: (v['macro_f1'] if isinstance(v, dict) and 'macro_f1' in v else v) for k, v in res.items()}, indent=1, ensure_ascii=False))


ARMENIAN = '[Ա-֏]'


def ayb_translate_fewshot(name=AYB, shots=4):
    """Fixes the zero-shot prompt, which left 26% of headlines in Armenian: system instruction + few-shot pairs from the
    TRAIN split (NLLB Armenian -> English original), one stricter retry when the answer still contains Armenian letters,
    and, separately, a hybrid that falls back to the NLLB translation if Ayb still did not translate."""
    import torch
    rt = pd.read_csv(ROOT / 'reports/translation/round_trip_examples.csv')
    tr = manifest().query("split == 'train'").merge(pd.read_csv(HY), on='id')
    tr = tr[tr.text.str.split().str.len().between(6, 12) & ~tr.id.isin(rt.id)].sample(shots, random_state=42)
    history = [{'role': 'system', 'content': 'You translate Armenian news headlines into English. '
                'Always answer in English only, with the translation and nothing else. Keep names and numbers.'}]
    for r in tr.itertuples():
        history += [{'role': 'user', 'content': r.text_hy}, {'role': 'assistant', 'content': r.text}]
    tok, model, device = load_ayb(name)

    def gen(text, hist):
        ids = prompt_ids(tok, text, device, hist)
        with torch.inference_mode():
            g = model.generate(**ids, max_new_tokens=64, do_sample=False)
        return tok.decode(g[0, ids['input_ids'].shape[1]:], skip_special_tokens=True).strip().split('\n')[0]
    out, retried, start = [], 0, time.monotonic()
    for i, h in enumerate(rt.hy):
        t = gen(h, history)
        if pd.Series([t]).str.contains(ARMENIAN).iloc[0]:
            retried += 1
            t = gen('Translate into English. Answer in English only:\n' + h, history)
        out.append(t)
        if i % 50 == 0:
            print(i, f'{time.monotonic() - start:.0f}s', h[:40], '->', t[:60], flush=True)
    rt['ayb_back'] = out
    still = rt.ayb_back.str.contains(ARMENIAN)
    rt['hybrid_back'] = np.where(still, rt.hy_back, rt.ayb_back)
    s4 = stage4_text()
    rt['pred_ayb'], rt['pred_hybrid'] = s4.predict(rt.ayb_back.tolist()), s4.predict(rt.hybrid_back.tolist())
    y = rt.label.values
    res = {'model': name, 'prompt': f'system + {shots} train examples + 1 retry', 'n': len(rt),
           'english': M(y, rt.pred_en.values, 'fake'), 'nllb_back': M(y, rt.pred_hy.values, 'fake'),
           'ayb_back': M(y, rt.pred_ayb.values, 'fake'), 'ayb_or_nllb_back': M(y, rt.pred_hybrid.values, 'fake'),
           'retried': retried, 'still_armenian': int(still.sum()),
           'agreement_with_english': {k: round(float((rt[c] == rt.pred_en).mean()), 4)
                                      for k, c in [('nllb', 'pred_hy'), ('ayb', 'pred_ayb'), ('ayb_or_nllb', 'pred_hybrid')]},
           'seconds': round(time.monotonic() - start, 1)}
    tag = name.split('/')[-1] + '_fewshot'
    rt.to_csv(OUT / f'{tag}_round_trip.csv', index=False)
    (OUT / f'{tag}_round_trip.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: (v['macro_f1'] if isinstance(v, dict) and 'macro_f1' in v else v) for k, v in res.items()}, indent=1, ensure_ascii=False))


def ayb_classify(name=AYB, valid_n=600):
    """Zero-shot: score = log P('fake') - log P('real') for the first answer token; threshold chosen on validation."""
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    man, hy = manifest(), pd.read_csv(HY)
    va = man.query("split == 'valid'").merge(hy, on='id')
    va = pd.concat([g.sample(round(valid_n * len(g) / len(va)), random_state=42) for _, g in va.groupby('label')]).reset_index(drop=True)
    te = man.query("split == 'test'").merge(hy, on='id').reset_index(drop=True)
    tok, model, device = load_ayb(name)
    fake_id, real_id = tok.encode('fake', add_special_tokens=False)[0], tok.encode('real', add_special_tokens=False)[0]
    question = ('Is this Armenian news headline from a fake news story or a real one? '
                'Answer with one English word: fake or real.\n\nHeadline: ')

    def scores(texts):
        out = []
        for i, t in enumerate(texts):
            ids = prompt_ids(tok, question + t, device)
            with torch.inference_mode():
                lp = model(**ids).logits[0, -1].float().log_softmax(-1)
            out.append(float(lp[fake_id] - lp[real_id]))
            if i % 500 == 0:
                print(i, '/', len(texts), flush=True)
        return np.array(out)
    s_va, s_te = scores(va.text_hy.tolist()), scores(te.text_hy.tolist())
    p = lambda s: 1 / (1 + np.exp(-s))
    t, f_va = best_threshold(va.label.values, p(s_va))
    res = {'model': name, 'valid_n': len(va), 'threshold': t, 'valid_macro_f1': round(f_va, 4),
           'test_argmax': M(te.label.values, np.where(s_te > 0, 'fake', 'real'), 'fake'),
           'test_calibrated': M(te.label.values, np.where(p(s_te) >= t, 'fake', 'real'), 'fake')}
    tag = name.split('/')[-1]
    np.save(OUT / f'{tag}_test_score.npy', s_te)
    (OUT / f'{tag}_classify.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['translate', 'back-translate', 'evaluate', 'combine', 'combine-seeds', 'build-combine', 'ayb-translate', 'ayb-translate-fewshot', 'ayb-classify'])
    ap.add_argument('--ayb', default=AYB, help='e.g. Metric-AI/Ayb-0.5-4B')
    ap.add_argument('--split', default='test', choices=['test', 'valid'], help='back-translate: which split')
    a = ap.parse_args()
    {'translate': translate, 'back-translate': lambda: back_translate(a.split), 'evaluate': evaluate, 'combine': combine, 'combine-seeds': combine_seeds, 'build-combine': build_combine_artifact,
     'ayb-translate': lambda: ayb_translate(a.ayb), 'ayb-translate-fewshot': lambda: ayb_translate_fewshot(a.ayb), 'ayb-classify': lambda: ayb_classify(a.ayb)}[a.step]()


if __name__ == '__main__':
    main()
