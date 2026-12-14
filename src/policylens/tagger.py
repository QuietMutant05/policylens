"""Multi-label tagger: which data practices does this paragraph describe?

TF-IDF word and character n-grams, one logistic regression per label, and a
per-label decision threshold tuned on the dev policies (rare labels need a
lower bar than common ones).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


class Tagger:
    def __init__(self, labels: list[str], C: float = 4.0):
        self.labels = list(labels)
        self.C = C
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words="english")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3)
        self.models: list[LogisticRegression | None] = []
        self.thresholds = np.full(len(labels), 0.5)

    def _X(self, texts, fit=False):
        if fit:
            return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    @staticmethod
    def _Y(label_sets, labels):
        return np.array([[l in s for l in labels] for s in label_sets], dtype=int)

    def fit(self, texts, label_sets, dev_texts=None, dev_label_sets=None) -> "Tagger":
        X = self._X(texts, fit=True)
        Y = self._Y(label_sets, self.labels)
        self.models = []
        for j in range(len(self.labels)):
            if Y[:, j].sum() < 3:
                self.models.append(None)
                continue
            self.models.append(LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced").fit(X, Y[:, j]))
        if dev_texts is not None:
            P = self.proba(dev_texts)
            Yd = self._Y(dev_label_sets, self.labels)
            for j in range(len(self.labels)):
                best = (f1_score(Yd[:, j], P[:, j] >= 0.5, zero_division=0), 0.5)
                for t in np.arange(0.2, 0.91, 0.05):
                    best = max(best, (f1_score(Yd[:, j], P[:, j] >= t, zero_division=0), round(float(t), 2)))
                self.thresholds[j] = best[1]
        return self

    def proba(self, texts) -> np.ndarray:
        X = self._X(texts)
        cols = [m.predict_proba(X)[:, 1] if m is not None else np.zeros(X.shape[0]) for m in self.models]
        return np.stack(cols, axis=1)

    def predict(self, texts) -> list[set[str]]:
        P = self.proba(texts) >= self.thresholds
        return [{self.labels[j] for j in np.flatnonzero(row)} for row in P]

    def evaluate(self, texts, label_sets) -> dict:
        Y = self._Y(label_sets, self.labels)
        Yp = self.proba(texts) >= self.thresholds
        per = {l: round(float(f1_score(Y[:, j], Yp[:, j], zero_division=0)), 3)
               for j, l in enumerate(self.labels) if Y[:, j].sum() > 0}
        return {
            "micro_f1": round(float(f1_score(Y, Yp, average="micro", zero_division=0)), 3),
            "macro_f1": round(float(np.mean(list(per.values()))), 3),
            "per_label": per,
        }
