"""Train and evaluate both PolicyLens models on the public splits.

1. Paragraph tagger on PolicyQA (train 75 policies, threshold tuning on 20 dev
   policies, report on 20 unseen test policies).
2. Sentence ranker on PrivacyQA (train 27 app policies, report on the 8 test
   policies, 400 questions), scored against each expert annotator, SQuAD-style.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import vstack
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from policylens.data import ATTR_KEYS, CATEGORIES, load_policyqa, load_privacyqa  # noqa: E402
from policylens.qa import FEATURES, CrossTerms, Ranker, best_annotator_f1, f1  # noqa: E402
from policylens.tagger import Tagger  # noqa: E402

OUT = Path("results")


def tagger_stage():
    tr, dv, te = (load_policyqa(s) for s in ("train", "dev", "test"))
    labels = CATEGORIES + ATTR_KEYS
    tag = Tagger(labels).fit([p.text for p in tr], [p.categories | p.attributes for p in tr],
                             [p.text for p in dv], [p.categories | p.attributes for p in dv])
    ev_all = tag.evaluate([p.text for p in te], [p.categories | p.attributes for p in te])
    cats_only = {l: ev_all["per_label"][l] for l in CATEGORIES if l in ev_all["per_label"]}
    attrs_only = {l: ev_all["per_label"][l] for l in ATTR_KEYS if l in ev_all["per_label"]}
    # majority-style baseline: keyword rules are a common first attempt; compare with a 1-word lexicon
    res = {
        "test_paragraphs": len(te), "test_policies": len({p.policy for p in te}),
        "category_macro_f1": round(float(np.mean(list(cats_only.values()))), 3),
        "attribute_macro_f1": round(float(np.mean(list(attrs_only.values()))), 3),
        "micro_f1_all_labels": ev_all["micro_f1"],
        "per_category": cats_only, "per_attribute": attrs_only,
    }
    # question classifier (question text -> category), trained on PolicyQA questions
    import json as _j
    qs, qc = [], []
    for split in ("train", "dev"):
        for doc in _j.load(open(f"data/raw/policyqa_{split}.json"))["data"]:
            for p in doc["paragraphs"]:
                for q in p["qas"]:
                    qs.append(q["question"])
                    qc.append({q["type"].split("|||")[0]})
    qtag = Tagger(CATEGORIES, C=2.0).fit(qs, qc)
    return tag, qtag, res


def build_pairs(df, ranker, label_col, base_only=False):
    X, y, groups, meta = [], [], [], []
    for (doc, qid), g in df.groupby(["DocID", "QueryID"], sort=False):
        sents = g["Segment"].tolist()
        f = ranker.base_features if base_only else ranker.features
        X.append(f(g["Query"].iloc[0], sents))
        if label_col:
            y.append((g[label_col] == "Relevant").astype(int).to_numpy())
        groups += [doc] * len(sents)
        meta.append((qid, g))
    return np.vstack(X), (np.concatenate(y) if y else None), np.array(groups), meta


def select(p_rows, t, k):
    idx = np.argsort(-p_rows)[:k]
    return {int(i) for i in idx if p_rows[i] >= t}


def qa_stage(tag, qtag):
    tr, te = load_privacyqa("train"), load_privacyqa("test")
    sub = tag.labels.index  # tagger includes attributes; ranker uses category columns only
    cat_cols = [tag.labels.index(c) for c in CATEGORIES]

    class CatView:  # expose only the 9 category probabilities to the ranker
        def proba(self, texts):
            return tag.proba(texts)[:, cat_cols]

    rk = Ranker(CatView(), qtag, CATEGORIES)
    rk.fit_text(list(tr["Segment"].unique()) + list(tr["Query"].unique()))
    Xtr, ytr, gtr, mtr = build_pairs(tr, rk, "Label", base_only=True)
    print("train pairs", Xtr.shape, "relevant", int(ytr.sum()), flush=True)
    # learned word-pair score: out-of-fold on train so LightGBM never sees a leaked score
    ct = CrossTerms()
    Htr = vstack([ct._pairs(g["Query"].iloc[0], g["Segment"].tolist()) for _, g in mtr]).tocsr()
    oof_ct = np.zeros(len(ytr))
    for a, b in GroupKFold(5).split(Htr, ytr, gtr):
        oof_ct[b] = CrossTerms().fit_pairs(Htr[a], ytr[a]).model.decision_function(Htr[b])
    Xtr = np.column_stack([Xtr, oof_ct])
    rk.cross = ct.fit_pairs(Htr, ytr)

    # choose threshold and k with grouped CV on the training policies (no test peeking)
    oof = np.zeros(len(ytr))
    for a, b in GroupKFold(5).split(Xtr, ytr, gtr):
        oof[b] = Ranker(None, None, CATEGORIES).fit(Xtr[a], ytr[a]).model.predict_proba(Xtr[b])[:, 1]
    starts = np.cumsum([0] + [len(g) for _, g in mtr])
    best = (-1, 0.5, 3)
    for t in np.arange(0.1, 0.9, 0.05):
        for k in (1, 2, 3, 5):
            s = []
            for i, (_, g) in enumerate(mtr):
                gold = set(np.flatnonzero((g["Label"] == "Relevant").to_numpy()))
                s.append(f1(select(oof[starts[i]:starts[i + 1]], t, k), gold))
            best = max(best, (float(np.mean(s)), round(float(t), 2), k))
    rk.fit(Xtr, ytr)
    rk.threshold, rk.k = best[1], best[2]
    print("cv f1", best, flush=True)

    Xte, _, _, mte = build_pairs(te, rk, None)
    pte = rk.model.predict_proba(Xte)[:, 1]
    st = np.cumsum([0] + [len(g) for _, g in mte])
    ann_cols = [f"Ann{i}" for i in range(1, 7)]
    scores = {"model": [], "bm25_top1": [], "bm25_top3": [], "always_no_answer": []}
    hits = {"model": {1: [], 3: []}, "bm25": {1: [], 3: []}}
    any_rel = {"model": []}
    for i, (_, g) in enumerate(mte):
        anns = []
        for c in ann_cols:
            col = g[c]
            if col.notna().any():
                anns.append(set(np.flatnonzero((col == "Relevant").to_numpy())))
        pred = select(pte[st[i]:st[i + 1]], rk.threshold, rk.k)
        bm = Xte[st[i]:st[i + 1], FEATURES.index("bm25")]
        order = list(np.argsort(-bm))
        scores["model"].append(best_annotator_f1(pred, anns))
        scores["bm25_top1"].append(best_annotator_f1({int(order[0])} if bm.max() > 0 else set(), anns))
        scores["bm25_top3"].append(best_annotator_f1({int(j) for j in order[:3] if bm[j] > 0}, anns))
        scores["always_no_answer"].append(best_annotator_f1(set(), anns))
        gold_any = set(np.flatnonzero((g["Any_Relevant"] == "Relevant").to_numpy()))
        any_rel["model"].append(f1(pred, gold_any))
        if gold_any:
            pm = list(np.argsort(-pte[st[i]:st[i + 1]]))
            for k in (1, 3):
                hits["model"][k].append(bool(set(int(j) for j in pm[:k]) & gold_any))
                hits["bm25"][k].append(bool(set(int(j) for j in order[:k]) & gold_any))
    imp = dict(zip(FEATURES, rk.model.booster_.feature_importance("gain").round(0).tolist()))
    res = {
        "test_questions": len(mte), "test_policies": int(te["DocID"].nunique()),
        "threshold": rk.threshold, "max_sentences": rk.k, "cv_f1_on_train": round(best[0], 3),
        "f1_best_annotator": {k: round(float(np.mean(v)), 3) for k, v in scores.items()},
        "f1_vs_any_relevant": round(float(np.mean(any_rel["model"])), 3),
        "answerable_questions": len(hits["model"][1]),
        "top1_correct": {m: round(float(np.mean(h[1])), 3) for m, h in hits.items()},
        "top3_contains_answer": {m: round(float(np.mean(h[3])), 3) for m, h in hits.items()},
        "feature_gain": imp,
    }
    return rk, res


def main():
    OUT.mkdir(exist_ok=True)
    tag, qtag, tres = tagger_stage()
    print(json.dumps({k: v for k, v in tres.items() if not k.startswith("per_")}, indent=1), flush=True)
    rk, qres = qa_stage(tag, qtag)
    print(json.dumps(qres, indent=1), flush=True)
    Path(OUT, "eval.json").write_text(json.dumps({"tagger": tres, "qa": qres}, indent=2))
    Path("artifacts").mkdir(exist_ok=True)
    rk.tagger = None  # rebuilt from the full tagger at load time
    rk._seg_cache = {}
    with open("artifacts/policylens.pkl", "wb") as f:
        pickle.dump({"tagger": tag, "question_tagger": qtag, "ranker": rk}, f)


if __name__ == "__main__":
    main()
