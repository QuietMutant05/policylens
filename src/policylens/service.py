"""Load the trained models once and answer the two questions the website asks:
"what does this policy say?" (a privacy label) and "does it answer my question?" (sentences)."""
from __future__ import annotations

import pickle
from dataclasses import asdict
from pathlib import Path

from .data import CATEGORIES
from .label import build_label, split_paragraphs, split_sentences

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "artifacts" / "policylens.pkl"


class _CategoryView:
    """The ranker reads only the 9 category probabilities from the full tagger."""

    def __init__(self, tagger):
        self.tagger, self.cols = tagger, [tagger.labels.index(c) for c in CATEGORIES]

    def proba(self, texts):
        return self.tagger.proba(texts)[:, self.cols]


class PolicyLens:
    def __init__(self, path: str | Path = DEFAULT_MODEL):
        with open(path, "rb") as f:   # our own trained file, built by experiments/run_eval.py
            obj = pickle.load(f)
        self.tagger, self.ranker = obj["tagger"], obj["ranker"]
        self.ranker.tagger = _CategoryView(self.tagger)
        self.ranker._seg_cache = {}

    def label(self, text: str) -> dict:
        paras = split_paragraphs(text)
        if not paras:
            raise ValueError("No paragraphs found. Paste a longer policy.")
        lab = build_label(paras, self.tagger)
        tags = [sorted(t) for t in lab.paragraph_tags]
        counts = {c: sum(c in t for t in lab.paragraph_tags) for c in CATEGORIES}
        return {"verdict": lab.verdict, "risks": [asdict(i) for i in lab.risks], "good": [asdict(i) for i in lab.good],
                "sections": {k: [asdict(i) for i in v] for k, v in lab.sections.items()},
                "paragraphs": [{"text": p, "tags": t} for p, t in zip(paras, tags)], "category_counts": counts,
                "words": len(text.split()), "minutes_to_read": max(1, round(len(text.split()) / 230))}

    def ask(self, question: str, text: str) -> dict:
        sents = split_sentences(text)
        if not sents:
            raise ValueError("No sentences found in the policy.")
        self.ranker._seg_cache = {}
        top = self.ranker.answer(question, sents)
        p = self.ranker.model.predict_proba(self.ranker.features(question, sents))[:, 1]
        best = sorted(range(len(sents)), key=lambda i: -p[i])[:3]
        return {"answer": [{"sentence": sents[i], "index": i, "confidence": round(s, 3)} for i, s in top],
                "closest": [{"sentence": sents[i], "index": i, "confidence": round(float(p[i]), 3)} for i in best],
                "answered": bool(top), "sentences": len(sents)}
