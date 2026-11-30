"""Load DocVQA and split it by document so no page appears in both train and eval.

The public ``lmms-lab-encoder/DocVQA`` release (formerly ``lmms-lab/DocVQA``) ships labeled answers for the
validation split only, so we carve our own train/eval split out of it,
grouped by ``docId``. Splitting by question instead would leak the same page
image into both sets and inflate the scores.
"""

from __future__ import annotations

import hashlib

PROMPT = "Answer the question using only the document. Reply with the answer text only.\nQuestion: {question}"


def doc_bucket(doc_id: str | int, eval_fraction: float) -> str:
    """Deterministically assign a document to 'train' or 'eval' by hashing its id."""
    h = int(hashlib.sha1(str(doc_id).encode()).hexdigest(), 16) % 10_000
    return "eval" if h < eval_fraction * 10_000 else "train"


def load_splits(
    dataset: str = "lmms-lab-encoder/DocVQA",
    config: str = "DocVQA",
    split: str = "validation",
    eval_fraction: float = 0.2,
    max_train: int | None = None,
    max_eval: int | None = None,
):
    """Return (train, eval) Hugging Face datasets split by document id."""
    from datasets import load_dataset  # imported lazily so metrics/tests stay light

    ds = load_dataset(dataset, config, split=split)
    ds = ds.map(lambda ex: {"bucket": doc_bucket(ex["docId"], eval_fraction)})
    train = ds.filter(lambda ex: ex["bucket"] == "train")
    evals = ds.filter(lambda ex: ex["bucket"] == "eval")
    if max_train:
        train = train.shuffle(seed=0).select(range(min(max_train, len(train))))
    if max_eval:
        evals = evals.shuffle(seed=0).select(range(min(max_eval, len(evals))))
    return train, evals


def build_messages(question: str, answer: str | None = None) -> list[dict]:
    msgs = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(question=question)}],
        }
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs
