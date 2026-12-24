"""Fine-tune one transformer on the fixed splits and save validation/test probabilities.

    python -m fakenews.train_transformer --dataset fakenewsnet --model roberta-base --input url_title --tag rb_url

--input:
  title       headline / statement only
  url_title   FakeNewsNet: headline + "domain + URL path words" as a second segment
  liar_meta   LIAR: statement + speaker/party/state/job/context/subject as a second segment
  liar_plus   LIAR: as liar_meta plus the LIAR-PLUS justification (stage 6, research only;
              use --max-len 256). Evaluate with: python -m fakenews.liar_plus_stage6 --transformer <tag>
  liar_history  politifact2026: as liar_meta plus verdicts known before the claim (fakenews.evidence2026)
Outputs: models/<dataset>_<tag>/ (best checkpoint by validation macro-F1),
         reports/v4/<dataset>_<tag>_{valid,test}.npy and _history.json
"""
import argparse
import gc
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from .improve_v2 import ROOT
from .stacking import url_words

DEVICE = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
OUT = ROOT / 'reports/v4'


def load(dataset, kind):
    if dataset.startswith('politifact2026'):  # PolitiFact 2007-2026, time split (fakenews.politifact2026 build)
        from .politifact2026 import second_segment
        df = pd.read_csv(ROOT / 'reports/politifact2026/split_manifest.csv').fillna({'context': '', 'speaker': ''})
        df['second'] = second_segment(df) if kind in ('liar_meta', 'liar_history') else None
        if dataset == 'politifact2026_backtest':  # does the history help on a large later period? (train to 2020, test 2022-2024)
            df = df[df.date <= '2024-12-31']
            df['split'] = np.where(df.date <= '2020-12-31', 'train', np.where(df.date <= '2021-12-31', 'valid', 'test'))
        if kind == 'liar_history':  # verdicts known before the claim (fakenews.evidence2026 history_text)
            history = pd.read_csv(ROOT / 'data/raw/politifact2026/evidence/history_text.csv').set_index('id').evidence
            df['second'] = df.second + df.id.map(history)
        return [df[df.split == s].reset_index(drop=True) for s in ['train', 'valid', 'test']]
    if dataset.startswith('fnn_coaid'):  # FakeNewsNet + CoAID health news (fakenews.coaid prepare), headline only, same order as coaid.by_topic
        df = pd.concat([pd.read_csv(ROOT / f'reports/{d}/split_manifest.csv')[['id', 'text', 'label', 'split']] for d in ['fakenewsnet', 'coaid']])
        df['second'] = None
        if dataset == 'fnn_coaid_fnntrain':  # control: train on FakeNewsNet only, validate/test on both
            df = df[(df.split != 'train') | ~df.id.str.startswith('coaid')]
        if dataset == 'fnn_coaid_plain':  # same rows without quotes and final punctuation (CoAID style cues)
            from .coaid import plain
            df['text'] = df.text.map(plain)
        return [df[df.split == s].reset_index(drop=True) for s in ['train', 'valid', 'test']]
    df = pd.read_csv(ROOT / f'reports/{dataset}/split_manifest.csv')
    if dataset == 'fakenewsnet':
        urls = pd.concat([pd.read_csv(ROOT / f'data/raw/fakenewsnet/{s}_{l}.csv', usecols=['id', 'news_url'])
                          for s in ['politifact', 'gossipcop'] for l in ['fake', 'real']]).drop_duplicates('id')
        df = df.merge(urls, on='id', how='left')
        df['second'] = df.news_url.map(url_words) if kind == 'url_title' else None
    else:
        cols = ['id', 'label', 'statement', 'subject', 'speaker', 'job', 'state', 'party', 'bt', 'f', 'ht', 'mt', 'pof', 'context']
        raw = pd.concat([pd.read_csv(ROOT / f'data/raw/liar/{s}.tsv', sep='\t', header=None, names=cols, quoting=3, dtype=str)
                         for s in ['train', 'valid', 'test']]).fillna('')
        df = df.merge(raw[['id', 'subject', 'speaker', 'job', 'state', 'party', 'context']].drop_duplicates('id'), on='id', how='left').fillna('')
        meta = ('speaker: ' + df.speaker.str.replace('-', ' ') + '; party: ' + df.party + '; state: ' + df.state + '; job: ' + df.job +
                '; context: ' + df.context + '; subject: ' + df.subject.str.replace(',', ', '))
        df['second'] = meta if kind == 'liar_meta' else None
        if kind == 'liar_plus':
            from .liar_plus_stage6 import load as load_plus
            justification = load_plus().set_index('id').justification
            df['second'] = meta + ' || justification: ' + df.id.map(justification).fillna('')
    if kind in ('title_hy', 'title_mix'):  # Armenian headlines machine-translated by fakenews.armenian translate
        hy = pd.read_csv(ROOT / 'data/processed/fakenewsnet_hy.csv')
        df = df.merge(hy, on='id', how='inner')
        en, df = df.copy(), df.assign(text=df.text_hy.fillna(df.text))  # NLLB left one train headline empty
        if kind == 'title_mix':  # train on English + Armenian; validation and test stay Armenian
            df = pd.concat([en[en.split == 'train'], df])
    return [df[df.split == s].reset_index(drop=True) for s in ['train', 'valid', 'test']]


def encode(tok, frame, idx, max_len):
    first = frame.text.iloc[idx].tolist()
    second = frame.second.iloc[idx].tolist() if frame.second.notna().all() else None
    return tok(first, second, padding=True, truncation='longest_first' if second else True, max_length=max_len, return_tensors='pt')


def ordinal_targets(classes, tau):
    """Soft labels: the further a class is from the true one on the PolitiFact scale, the less probability it gets."""
    from .data import LABELS
    position = np.array([LABELS.index(c) for c in classes])
    weights = np.exp(-tau * np.abs(position[:, None] - position[None]))
    return weights / weights.sum(1, keepdims=True)


def predict(model, tok, frame, max_len, bs=64):
    model.eval(); out = []
    with torch.inference_mode():
        for i in range(0, len(frame), bs):
            batch = encode(tok, frame, np.arange(i, min(i + bs, len(frame))), max_len).to(DEVICE)
            out.append(model(**batch).logits.float().softmax(-1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['fakenewsnet', 'liar', 'fnn_coaid', 'fnn_coaid_fnntrain', 'fnn_coaid_plain', 'politifact2026', 'politifact2026_backtest'], default='fakenewsnet')
    ap.add_argument('--model', default='roberta-base')
    ap.add_argument('--input', choices=['title', 'url_title', 'liar_meta', 'liar_plus', 'liar_history', 'title_hy', 'title_mix'], default='title')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--max-len', type=int, default=96)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: use only the first N rows of each split')
    ap.add_argument('--report-dir', default=None, help='where to write *_valid/test.npy (default reports/v4; '
                    'use another folder for seed-variance runs so stack_v4 does not pick them up)')
    ap.add_argument('--model-dir', default=None, help='parent folder for the checkpoint (default models/)')
    ap.add_argument('--freeze-embeddings', action='store_true', help='keep the word embeddings fixed; XLM-R (250k vocab) '
                    'otherwise needs ~2.3 GB more for their gradients and Adam state and runs out of MPS memory')
    ap.add_argument('--ordinal', type=float, default=0, help='LIAR scale only: soft labels exp(-tau * distance); 0 = off')
    a = ap.parse_args()
    global OUT
    if a.report_dir:
        OUT = ROOT / a.report_dir
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    OUT.mkdir(parents=True, exist_ok=True)
    name = f'{a.dataset}_{a.tag}'
    model_root = ROOT / (a.model_dir or 'models')
    out_dir = model_root / name
    tr, va, te = load(a.dataset, a.input)
    if a.limit:
        tr, va, te = tr.head(a.limit), va.head(a.limit), te.head(a.limit)
        name += '_smoke'; out_dir = model_root / name
    classes = np.sort(tr.label.unique())
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    # dtype: transformers 5 keeps the checkpoint dtype; deberta-v3 is stored in float16, which overflows (NaN) when trained
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(classes), dtype=torch.float32).to(DEVICE)
    y = torch.tensor([list(classes).index(v) for v in tr.label])
    counts = np.bincount(y.numpy(), minlength=len(classes))
    weights = torch.tensor(np.sqrt(len(y) / (len(classes) * counts)), dtype=torch.float32, device=DEVICE)
    soft = torch.tensor(ordinal_targets(classes, a.ordinal), dtype=torch.float32, device=DEVICE) if a.ordinal else None
    if a.freeze_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=.01)
    steps = (len(y) + a.batch - 1) // a.batch
    sched = get_linear_schedule_with_warmup(opt, int(steps * .1), steps * a.epochs)
    print(name, 'device', DEVICE, 'model', a.model, 'input', a.input, 'train', len(tr), flush=True)
    best, stale, history = -1, 0, []
    for epoch in range(1, a.epochs + 1):
        model.train(); perm = torch.randperm(len(y)).numpy(); total = 0; start = time.monotonic()
        for k, off in enumerate(range(0, len(y), a.batch)):
            idx = perm[off:off + a.batch]
            batch = encode(tok, tr, idx, a.max_len).to(DEVICE)
            target = y[idx].to(DEVICE)
            logits = model(**batch).logits.float()
            if soft is None:
                loss = torch.nn.functional.cross_entropy(logits, target, weight=weights)
            else:
                loss = -(weights[target] * (soft[target] * logits.log_softmax(-1)).sum(-1)).sum() / weights[target].sum()
            if not torch.isfinite(loss):
                raise SystemExit(f'non-finite loss at epoch {epoch} step {k}')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); total += loss.item()
            if k % 100 == 0:
                print(name, 'epoch', epoch, 'step', k, '/', steps, 'loss', round(loss.item(), 4), flush=True)
        prob = predict(model, tok, va, a.max_len)
        f = float(f1_score(va.label, classes[prob.argmax(1)], average='macro'))
        history.append({'epoch': epoch, 'val_macro_f1': round(f, 4), 'mean_loss': round(total / steps, 4), 'seconds': round(time.monotonic() - start, 1)})
        print(name, 'EPOCH', json.dumps(history[-1]), flush=True)
        if DEVICE == 'mps':
            torch.mps.empty_cache()  # padded batches of varying length fragment the MPS pool over epochs
        if f > best:
            best, stale = f, 0
            model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
            np.save(OUT / f'{name}_valid.npy', prob)
            np.save(OUT / f'{name}_test.npy', predict(model, tok, te, a.max_len))  # stored only; selection never looks at it
        else:
            stale += 1
        (OUT / f'{name}_history.json').write_text(json.dumps({'model': a.model, 'input': a.input, 'seed': a.seed, 'classes': classes.tolist(), 'history': history}, indent=2))
        if stale >= 2:
            break
    print(name, 'BEST val macro-F1', round(best, 4), flush=True)
    del model, opt; gc.collect()
    if DEVICE == 'mps':
        torch.mps.empty_cache()


if __name__ == '__main__':
    main()
