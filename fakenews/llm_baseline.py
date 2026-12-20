"""LLM baselines: zero-shot / few-shot local LLM (Ollama, qwen3:8b) and zero-shot NLI, on the same test splits.

The LLM sees only the headline / statement (no URL, no metadata, no tweets), so the fair reference is
the text-only stage-1 and stage-4 models. Instead of parsing generated text, the score is read from the
log-probabilities of the first answer token (fake vs real; A..F for the six LIAR classes), so a decision
threshold can be chosen on a validation sample exactly like for the trained models. Test is evaluated once.
Responses are cached in reports/llm/cache_*.jsonl, so an interrupted run resumes where it stopped.

    ollama serve                                  # qwen3:8b must be pulled: ollama pull qwen3:8b
    python -m fakenews.llm_baseline               # writes reports/llm/
    python -m fakenews.llm_baseline --limit 50    # quick smoke run
"""
import argparse
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from .data import LABELS
from .improve_v2 import ROOT, M, best_threshold, paired_ci

OUT = ROOT / 'reports/llm'
MODEL = 'qwen3:8b'
URL = 'http://localhost:11434/api/chat'
LETTERS = 'ABCDEF'
TRUEISH = set(LABELS[3:])

FNN_TASK = ('You are a fact-checking assistant. Decide whether the following news headline comes from a '
            'fake (fabricated or misleading) news story or a real one. Answer with one word: fake or real.')
LIAR_TASK = ('You are a fact-checking assistant. Rate the truthfulness of the following political statement on the '
             'PolitiFact scale. Answer with one letter only.\n'
             + '\n'.join(f'{l}) {name}' for l, name in zip(LETTERS, LABELS)))


def few_shot_examples(train, dataset, seed=42):
    """Balanced examples drawn from train only: 4 fake + 4 real, or one per LIAR class."""
    if dataset == 'fakenewsnet':
        ex = pd.concat([train[train.label == l].sample(4, random_state=seed) for l in ['fake', 'real']])
    else:
        ex = pd.concat([train[train.label == l].sample(1, random_state=seed) for l in LABELS])
    return ex.sample(frac=1, random_state=seed)


def build_prompt(text, dataset, examples=None):
    task = FNN_TASK if dataset == 'fakenewsnet' else LIAR_TASK
    item = 'Headline' if dataset == 'fakenewsnet' else 'Statement'
    shots = ''
    if examples is not None and len(examples):
        ans = (lambda l: l) if dataset == 'fakenewsnet' else (lambda l: LETTERS[LABELS.index(l)])
        shots = 'Examples:\n' + '\n'.join(f'{item}: "{r.text}"\nAnswer: {ans(r.label)}' for r in examples.itertuples()) + '\n\n'
    return f'{task}\n\n{shots}{item}: "{text}"\nAnswer:'


def ask(prompt, top=20):
    body = {'model': MODEL, 'think': False, 'stream': False, 'logprobs': True, 'top_logprobs': top,
            'options': {'temperature': 0, 'num_predict': 1, 'seed': 42},
            'messages': [{'role': 'user', 'content': prompt}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.load(r)
    return {t['token']: t['logprob'] for t in out['logprobs'][0]['top_logprobs']}


def option_logprobs(top, options):
    """Log-probability of each option from the first-token distribution (case/space variants merged).
    Options absent from the top-k list get the smallest observed log-prob minus 1."""
    floor = min(top.values()) - 1 if top else -50.0
    res = {}
    for o in options:
        vals = [lp for tok, lp in top.items() if tok.strip().strip('(.:').lower() == o.lower()]
        res[o] = math.log(sum(math.exp(v) for v in vals)) if vals else floor
    return res


def fnn_score(top):
    lp = option_logprobs(top, ['fake', 'real'])
    return lp['fake'] - lp['real']  # log-odds of "fake"


def liar_probs(top):
    lp = option_logprobs(top, list(LETTERS))
    z = np.array([lp[l] for l in LETTERS]); z = np.exp(z - z.max())
    return z / z.sum()


def run_cached(df, dataset, variant, examples, workers):
    path = OUT / f'cache_{dataset}_{variant}.jsonl'
    done = {}
    if path.exists():
        for line in open(path):
            r = json.loads(line); done[r['id']] = r['top']
    todo = df[~df.id.isin(done)]
    if len(todo):
        print(f'{dataset}/{variant}: {len(done)} cached, {len(todo)} to query', flush=True)
        with open(path, 'a') as f, ThreadPoolExecutor(workers) as ex:
            prompts = [build_prompt(t, dataset, examples) for t in todo.text]
            for i, (rid, top) in enumerate(zip(todo.id, ex.map(ask, prompts))):
                done[rid] = top
                f.write(json.dumps({'id': rid, 'top': top}) + '\n')
                if i % 200 == 0:
                    f.flush(); print(f'  {i}/{len(todo)}', flush=True)
    return [done[i] for i in df.id]


def load(dataset):
    man = pd.read_csv(ROOT / f'reports/{dataset}/split_manifest.csv')
    return [man[man.split == s].reset_index(drop=True) for s in ['train', 'valid', 'test']]


def valid_sample(va, n, seed=42):
    parts = [g.sample(min(len(g), max(1, round(n * len(g) / len(va)))), random_state=seed) for _, g in va.groupby('label')]
    return pd.concat(parts).reset_index(drop=True)


def nli_zero_shot(va, te):
    """Zero-shot NLI with the local MiniLM NLI model: P(entail 'fake news') vs P(entail 'real news')."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / 'models/nli'); m = AutoModelForSequenceClassification.from_pretrained(ROOT / 'models/nli').eval()
    ent = m.config.label2id.get('entailment', 1)

    def score(texts):
        out = []
        for i in range(0, len(texts), 64):
            b = list(texts[i:i + 64]); s = []
            for hyp in ['This is fake news.', 'This is real news.']:
                enc = tok(b, [hyp] * len(b), truncation=True, padding=True, return_tensors='pt')
                with torch.no_grad():
                    s.append(torch.log_softmax(m(**enc).logits, -1)[:, ent].numpy())
            out.append(s[0] - s[1])
        return np.concatenate(out)
    return score(va.text.values), score(te.text.values)


def evaluate_fnn(args, rows, preds):
    tr, va, te = load('fakenewsnet')
    va = valid_sample(va, args.valid_n)
    if args.limit:
        te = pd.concat([g.head(args.limit // 2) for _, g in te.groupby('label')]).reset_index(drop=True)
    yva, yte = va.label.values, te.label.values
    ref = pd.read_csv(ROOT / 'reports/fakenewsnet/test_predictions.csv')
    s4 = np.load(ROOT / 'reports/v4/fakenewsnet_v4_text_test_fake_proba.npy')
    full_te = load('fakenewsnet')[2]
    s4_pred = pd.Series(np.where(s4 >= 0.33, 'fake', 'real'), index=full_te.id)
    s1_pred = ref.set_index('id').prediction
    preds['stage1 text (TF-IDF LR)'] = s1_pred.loc[te.id].values
    preds['stage4 text (stack)'] = s4_pred.loc[te.id].values
    for label in ['stage1 text (TF-IDF LR)', 'stage4 text (stack)']:
        rows.append({'dataset': 'fakenewsnet', 'model': label, 'threshold': 'trained', **M(yte, preds[label], 'fake')})

    if not args.skip_nli:
        sva, ste = nli_zero_shot(va, te)
        t, _ = best_threshold(yva, 1 / (1 + np.exp(-sva)))
        preds['zero-shot NLI (MiniLM)'] = np.where(1 / (1 + np.exp(-ste)) >= t, 'fake', 'real')
        rows.append({'dataset': 'fakenewsnet', 'model': 'zero-shot NLI (MiniLM)', 'threshold': f'valid {t:.2f}', **M(yte, preds['zero-shot NLI (MiniLM)'], 'fake')})

    for variant, k in [('zero_shot', False), ('few_shot', True)]:
        ex = few_shot_examples(tr, 'fakenewsnet') if k else None
        sva = np.array([fnn_score(t) for t in run_cached(va, 'fakenewsnet', variant, ex, args.workers)])
        ste = np.array([fnn_score(t) for t in run_cached(te, 'fakenewsnet', variant, ex, args.workers)])
        name = f'{MODEL} {variant.replace("_", "-")}'
        p_raw = np.where(ste > 0, 'fake', 'real')
        rows.append({'dataset': 'fakenewsnet', 'model': name, 'threshold': 'argmax (no tuning)', **M(yte, p_raw, 'fake')})
        t, _ = best_threshold(yva, 1 / (1 + np.exp(-sva)))
        preds[name] = np.where(1 / (1 + np.exp(-ste)) >= t, 'fake', 'real')
        rows.append({'dataset': 'fakenewsnet', 'model': name, 'threshold': f'valid {t:.2f}', **M(yte, preds[name], 'fake')})
        np.save(OUT / f'fakenewsnet_{variant}_test_score.npy', ste)
    return {f'{n} vs stage4 text': paired_ci(yte, preds['stage4 text (stack)'], preds[n])
            for n in preds if n.startswith(MODEL) or n.startswith('zero-shot')}, te


def evaluate_liar(args, rows):
    tr, va, te = load('liar')
    va = valid_sample(va, args.valid_n)
    if args.limit:
        te = te.head(args.limit)
    ref = pd.read_csv(ROOT / 'reports/liar/test_predictions.csv').set_index('id').prediction.loc[te.id].values
    bin_ = lambda a: np.where(np.isin(a, list(TRUEISH)), 'true-ish', 'false-ish')
    rows.append({'dataset': 'liar 6-class', 'model': 'stage1 text (TF-IDF LR)', 'threshold': 'trained', **M(te.label.values, ref)})
    rows.append({'dataset': 'liar binary', 'model': 'stage1 text (6-class collapsed)', 'threshold': 'trained', **M(bin_(te.label.values), bin_(ref))})
    cms = {}
    for variant, k in [('zero_shot', False), ('few_shot', True)]:
        ex = few_shot_examples(tr, 'liar') if k else None
        pva = np.array([liar_probs(t) for t in run_cached(va, 'liar', variant, ex, args.workers)])
        pte = np.array([liar_probs(t) for t in run_cached(te, 'liar', variant, ex, args.workers)])
        name = f'{MODEL} {variant.replace("_", "-")}'
        pred = np.array(LABELS)[pte.argmax(1)]
        rows.append({'dataset': 'liar 6-class', 'model': name, 'threshold': 'argmax', **M(te.label.values, pred)})
        cms[name] = confusion_matrix(te.label.values, pred, labels=LABELS).tolist()
        # LLMs collapse to the middle class, so a calibrated variant is also reported: a logistic
        # regression on the six first-token log-probabilities, fitted on the validation sample only.
        from sklearn.linear_model import LogisticRegression
        lva, lte = np.log(pva + 1e-12), np.log(pte + 1e-12)
        cal = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(lva, va.label.values)
        pred_c = cal.predict(lte)
        rows.append({'dataset': 'liar 6-class', 'model': name + ' + calibration', 'threshold': 'valid LR', **M(te.label.values, pred_c)})
        cms[name + ' + calibration'] = confusion_matrix(te.label.values, pred_c, labels=LABELS).tolist()
        yb_va, yb_te = bin_(va.label.values), bin_(te.label.values)
        calb = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(lva, yb_va)
        rows.append({'dataset': 'liar binary', 'model': name + ' + calibration', 'threshold': 'valid LR', **M(yb_te, calb.predict(lte))})
        rows.append({'dataset': 'liar binary', 'model': name, 'threshold': 'argmax collapsed', **M(yb_te, bin_(pred))})
    return cms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='evaluate only the first N test rows (smoke run)')
    ap.add_argument('--valid-n', type=int, default=600, help='stratified validation sample for threshold tuning')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--skip-nli', action='store_true')
    ap.add_argument('--only', choices=['fakenewsnet', 'liar'])
    args = ap.parse_args()
    global OUT
    if args.limit:
        OUT = OUT / 'smoke'
    OUT.mkdir(parents=True, exist_ok=True)
    rows, preds, summary = [], {}, {'model': MODEL, 'note': 'Text-only input; first-token log-probabilities; '
                                    'thresholds tuned on a stratified validation sample; test evaluated once. '
                                    'LIAR/PolitiFact claims may appear in LLM pretraining data (possible contamination).'}
    if args.only != 'liar':
        summary['fakenewsnet_macro_f1_diff_95ci'], te = evaluate_fnn(args, rows, preds)
        summary['fakenewsnet_test_rows'] = len(te)
    if args.only != 'fakenewsnet':
        summary['liar_confusion_matrices'] = evaluate_liar(args, rows)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'llm_results.csv', index=False)
    summary['results'] = rows
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=2, ensure_ascii=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
    print(res.to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if 'diff' in k}, indent=1))


if __name__ == '__main__':
    main()
