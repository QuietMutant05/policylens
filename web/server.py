"""PolicyLens website. Stateless: the policy you paste is analysed in memory and never stored.

Run:  uvicorn web.server:app --port 7860
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from policylens.service import PolicyLens  # noqa: E402

STATIC = Path(__file__).parent / "static"
SAMPLES = {"notely": "Notely (notes app)", "shopkart": "ShopKart (shopping)", "pulse": "Pulse Fitness (fitness app)"}
LENS = PolicyLens()
EVAL = json.loads((ROOT / "results" / "eval.json").read_text())

app = FastAPI(title="PolicyLens", docs_url=None, redoc_url=None)


class LabelIn(BaseModel):
    text: str = Field(..., min_length=80, max_length=60_000)


class AskIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=300)
    text: str = Field(..., min_length=80, max_length=60_000)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/status")
def status():
    t, q = EVAL["tagger"], EVAL["qa"]
    return {
        "samples": [{"key": k, "name": v, "text": (ROOT / "samples" / f"{k}.txt").read_text()} for k, v in SAMPLES.items()],
        "questions": ["Do they sell or share my data with advertisers?", "Can I delete my account?",
                      "How long do they keep my data?", "Do they track my location?",
                      "Who do they share my data with?"],
        "metrics": {
            "tagger": {k: t[k] for k in ("test_paragraphs", "test_policies", "category_macro_f1", "attribute_macro_f1",
                                         "micro_f1_all_labels")} | {"per_category": t["per_category"]},
            "qa": {"test_questions": q["test_questions"], "test_policies": q["test_policies"],
                   "answerable_questions": q["answerable_questions"], "top1_correct": q["top1_correct"],
                   "top3_contains_answer": q["top3_contains_answer"], "f1": q["f1_best_annotator"]},
        },
    }


@app.post("/api/label")
def label(req: LabelIn):
    try:
        return LENS.label(req.text)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/ask")
def ask(req: AskIn):
    try:
        return LENS.ask(req.question, req.text)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
