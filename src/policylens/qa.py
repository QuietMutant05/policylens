"""Answer a question about a policy by finding the sentences that answer it.

A sentence ranker scores every (question, sentence) pair with a LightGBM model
over features that each capture a different reason a sentence might answer:
  - lexical match: BM25 within the policy, rank and score relative to the best
    sentence, TF-IDF word and character cosine, share of question words covered
  - topic agreement: the question's data-practice category (a classifier
    trained on PolicyQA questions) against the sentence's categories (the
    paragraph tagger), so "who do you share my data with?" prefers sentences
    about third-party sharing even when the words differ
  - learned word pairs: a logistic model over hashed (question word, sentence
    word) pairs learned from expert labels, so "delete" can match "erase" and
    "who sees" can match "third parties" without pretrained embeddings
  - answerability: how well the best sentence in the whole policy matches,
    so the model can say "the policy doesn't say" instead of forcing an answer
Sentences above a tuned probability threshold are returned (at most k).
"""
from __future__ import annotations

import math
import re
from collections import Counter

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_TOK = re.compile(r"[a-z0-9]+")
STOP = set("""a an the and or of to in on for with by is are was were be been do does did you your yours
i me my we our us they them their it its this that these those what which who whom how when where why can
could would should will shall may might about from as at if not no any all some there here have has had
app application company service services""".split())


def toks(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.n = len(docs)
        self.avg = sum(map(len, docs)) / max(self.n, 1)
        self.df = Counter(t for d in docs for t in set(d))
        self.tf = [Counter(d) for d in docs]

    def scores(self, q: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        for t in set(q):
            if t not in self.df:
                continue
            idf = math.log(1 + (self.n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    dl = len(self.docs[i])
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return out


class CrossTerms:
    """Logistic regression over hashed question-word x sentence-word pairs."""

    def __init__(self, n_features: int = 2 ** 20, C: float = 0.5):
        self.hasher = FeatureHasher(n_features, input_type="string", alternate_sign=False)
        self.C = C
        self.model: LogisticRegression | None = None

    def _pairs(self, question: str, sents: list[str]):
        q = set(toks(question))
        rows = []
        for s in sents:
            st = set(toks(s))
            rows.append([f"{a}|{b}" for a in q for b in st] + [f"s:{b}" for b in st])
        return self.hasher.transform(rows)

    def fit_pairs(self, rows, y) -> "CrossTerms":
        self.model = LogisticRegression(C=self.C, max_iter=300, class_weight="balanced").fit(rows, y)
        return self

    def score(self, question: str, sents: list[str]) -> np.ndarray:
        return self.model.decision_function(self._pairs(question, sents))


FEATURES = ["bm25", "bm25_rel", "bm25_rank", "cos_word", "cos_char", "coverage", "overlap",
            "topic_dot", "topic_max", "sent_len", "position", "policy_best_bm25", "policy_best_cos", "cross_terms"]


class Ranker:
    def __init__(self, tagger, question_tagger, categories: list[str]):
        self.tagger, self.qtagger, self.cats = tagger, question_tagger, categories
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        self.model: lgb.LGBMClassifier | None = None
        self.cross: CrossTerms | None = None
        self.threshold = 0.5
        self.k = 3
        self._seg_cache: dict[str, np.ndarray] = {}

    def fit_text(self, corpus: list[str]) -> "Ranker":
        self.word.fit(corpus)
        self.char.fit(corpus)
        return self

    def _seg_topics(self, sents: list[str]) -> np.ndarray:
        missing = [s for s in sents if s not in self._seg_cache]
        if missing:
            P = self.tagger.proba(missing)
            for s, p in zip(missing, P):
                self._seg_cache[s] = p
        return np.stack([self._seg_cache[s] for s in sents])

    def features(self, question: str, sents: list[str]) -> np.ndarray:
        base = self.base_features(question, sents)
        cross = self.cross.score(question, sents) if self.cross is not None else np.zeros(len(sents))
        return np.column_stack([base, cross])

    def base_features(self, question: str, sents: list[str]) -> np.ndarray:
        qt = toks(question)
        st = [toks(s) for s in sents]
        bm = BM25(st).scores(qt)
        order = (-bm).argsort().argsort()
        best = bm.max() if len(bm) else 0.0
        Wq, Ws = self.word.transform([question]), self.word.transform(sents)
        Cq, Cs = self.char.transform([question]), self.char.transform(sents)
        cw = (Ws @ Wq.T).toarray().ravel()
        cc = (Cs @ Cq.T).toarray().ravel()
        qset = set(qt)
        cov = np.array([len(qset & set(s)) / max(len(qset), 1) for s in st])
        ovl = np.array([len(qset & set(s)) for s in st], dtype=float)
        qtop = self.qtagger.proba([question])[0]
        stop_ = self._seg_topics(sents)
        dot = stop_ @ qtop
        mx = (stop_ * qtop).max(axis=1)
        n = len(sents)
        return np.column_stack([
            bm, bm / (best + 1e-9), order, cw, cc, cov, ovl, dot, mx,
            [len(s) for s in st], np.arange(n) / max(n - 1, 1),
            np.full(n, best), np.full(n, cw.max() if n else 0.0),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ranker":
        self.model = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                        min_child_samples=40, subsample=0.8, subsample_freq=1,
                                        colsample_bytree=0.8, verbose=-1, random_state=0).fit(X, y)
        return self

    def answer(self, question: str, sents: list[str]) -> list[tuple[int, float]]:
        p = self.model.predict_proba(self.features(question, sents))[:, 1]
        top = [(int(i), float(p[i])) for i in np.argsort(-p)[: self.k] if p[i] >= self.threshold]
        return top


def f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def best_annotator_f1(pred: set, annotations: list[set]) -> float:
    """SQuAD-style: score against each expert's answer and keep the best match."""
    return max(f1(pred, g) for g in annotations) if annotations else f1(pred, set())
