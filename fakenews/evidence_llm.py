"""Local LLM (Ollama qwen3:8b) rating PolitiFact 2026 claims with and without pre-claim evidence.

The score is read from the first answer token (A..F), as in fakenews.llm_baseline. Answers are cached, so an
interrupted run resumes.

    python -m fakenews.evidence_llm --split valid --variant claim       # claim, speaker, context
    python -m fakenews.evidence_llm --split valid --variant evidence    # + earlier verdicts and Wikipedia passages
"""
import argparse
import json
import re
import numpy as np
import pandas as pd
from .data import LABELS
from .evidence2026 import CACHE, OUT, manifest
from .llm_baseline import LIAR_TASK, ask, liar_probs
from .politifact2026 import MODEL_CLASSES, second_segment

PASSAGES, MIN_PASSAGE_SIMILARITY = 3, .35


def best_sentences(claim, article):
    """Sentences of one old article revision that are closest in meaning to the claim."""
    from .advanced_models import embed
    sentences = [s for s in re.split(r'(?<=[.!?])\s+', article) if 40 <= len(s) <= 400]
    if not sentences:
        return []
    similarity = embed(sentences) @ embed([claim])[0]
    return [sentences[i] for i in np.argsort(-similarity)[:PASSAGES] if similarity[i] >= MIN_PASSAGE_SIMILARITY]


def wikipedia_passages(split, frame):
    """{claim id: passages}, computed once and stored next to the articles."""
    path = CACHE / f'passages_{split}.json'
    known = json.loads(path.read_text()) if path.exists() else {}
    text = frame.set_index('id').text
    for line in open(CACHE / f'wikipedia_{split}.jsonl'):
        record = json.loads(line)
        if record['id'] not in known:
            known[record['id']] = [f"{a['title']}: {s}" for a in record['articles'][:1] for s in best_sentences(text[record['id']], a['text'])]
    path.write_text(json.dumps(known))
    missing = set(frame.id) - set(known)
    if missing:
        raise SystemExit(f'{len(missing)} claims have no Wikipedia lookup yet; run fakenews.evidence2026 wikipedia --split {split}')
    return known


def prompt(row, second, evidence=''):
    return f'{LIAR_TASK}\n\nStatement: "{row.text}"\n{second}\nDate: {row.date}\n{evidence}Answer:'


def evidence_block(history, passages):
    wiki = '\n'.join(f'- {p}' for p in passages) or '- nothing relevant found'
    return f'Known before the statement{history}\nWikipedia before the statement:\n{wiki}\nThe evidence may be irrelevant; use it only if it helps.\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['valid', 'test'], default='valid')
    ap.add_argument('--variant', choices=['claim', 'evidence'], required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    frame = manifest().query('split == @a.split').reset_index(drop=True)
    frame = frame.head(a.limit) if a.limit else frame
    blocks = [''] * len(frame)
    if a.variant == 'evidence':
        history = pd.read_csv(CACHE / 'history_text.csv').set_index('id').evidence
        passages = wikipedia_passages(a.split, frame)
        blocks = [evidence_block(history[i], passages[i]) for i in frame.id]
    path = CACHE / f'llm_{a.split}_{a.variant}.jsonl'
    done = {r['id']: r['top'] for r in map(json.loads, open(path))} if path.exists() else {}
    with open(path, 'a') as f:
        for n, (row, second, block) in enumerate(zip(frame.itertuples(), second_segment(frame), blocks), 1):
            if row.id not in done:
                done[row.id] = ask(prompt(row, second, block))
                f.write(json.dumps({'id': row.id, 'top': done[row.id]}) + '\n')
                f.flush()
            if n % 100 == 0:
                print(a.split, a.variant, n, '/', len(frame), flush=True)
    order = [LABELS.index(c) for c in MODEL_CLASSES]  # A..F follow LABELS; saved in the RoBERTa class order
    if not a.limit:
        np.save(OUT / f'llm_{a.variant}_{a.split}.npy', np.array([liar_probs(done[i])[order] for i in frame.id]))


if __name__ == '__main__':
    main()
