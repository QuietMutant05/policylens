"""Turn tagged paragraphs into a one-screen privacy label with evidence.

Every line on the label points at the paragraph that supports it, so a user
can check the claim instead of trusting the model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def split_paragraphs(text: str, sentences_per_chunk: int = 3) -> list[str]:
    """Blank lines if the policy has them, otherwise groups of a few sentences."""
    text = text.replace("\r", "")
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 30]
    if len(paras) >= 3:
        return paras
    sents = split_sentences(text)
    return [" ".join(sents[i:i + sentences_per_chunk]) for i in range(0, len(sents), sentences_per_chunk)]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(re.sub(r"\s+", " ", text)) if len(s.strip()) > 15]


@dataclass
class Item:
    text: str
    evidence: str
    confidence: float
    negated: bool = False  # the supporting paragraph says they do NOT do this


@dataclass
class Label:
    sections: dict[str, list[Item]] = field(default_factory=dict)
    risks: list[Item] = field(default_factory=list)
    good: list[Item] = field(default_factory=list)
    paragraph_tags: list[set[str]] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        n = len(self.risks)
        return "Mostly privacy-friendly" if n <= 1 else "Mixed: read the flagged parts" if n <= 3 else "Privacy-risky"


PIT = "Personal Information Type: "
NICE = {
    "Contact": "contact details (email, phone, address)", "Location": "your location",
    "Financial": "payment and financial details", "Cookies and tracking elements": "cookies and trackers",
    "IP address and device IDs": "IP address and device IDs", "User online activities": "what you do online",
    "Demographic": "age, gender and similar", "Computer information": "device and browser details",
    "Advertising": "advertising", "Marketing": "marketing", "Analytics/Research": "analytics and research",
    "Personalization/Customization": "personalising what you see", "Legal requirement": "legal reasons",
    "Named third party": "named companies", "Unnamed third party": "unnamed third parties",
    "Other part of company/affiliate": "other companies in their group",
    "Opt-in": "you must opt in", "Opt-out link": "an opt-out link", "Opt-out via contacting company": "opting out by contacting them",
    "Browser/device privacy controls": "browser or phone settings",
}


def _nice(key: str) -> str:
    return NICE.get(key.split(": ", 1)[1], key.split(": ", 1)[1].lower())


def build_label(paragraphs: list[str], tagger, max_quote: int = 260) -> Label:
    probs = tagger.proba(paragraphs)
    tags = tagger.predict(paragraphs)
    col = {l: j for j, l in enumerate(tagger.labels)}
    lab = Label(paragraph_tags=tags)

    def best(label: str, within: set[str] | None = None) -> tuple[int, float] | None:
        j = col[label]
        cands = [i for i, t in enumerate(tags) if label in t and (within is None or within & t)]
        if not cands:
            return None
        i = max(cands, key=lambda i: probs[i, j])
        return i, float(probs[i, j])

    def quote(i: int) -> str:
        p = paragraphs[i]
        return p if len(p) <= max_quote else p[:max_quote].rsplit(" ", 1)[0] + "…"

    def add(section: str, text: str, hit):
        if hit:
            neg = "Does/Does Not: Does Not" in tags[hit[0]]
            lab.sections.setdefault(section, []).append(Item(text, quote(hit[0]), round(hit[1], 2), neg))

    collect = {"First Party Collection/Use"}
    share = {"Third Party Sharing/Collection"}
    for key in [k for k in tagger.labels if k.startswith(PIT)]:
        add("What they collect", _nice(key), best(key, collect))
        add("What they share with others", _nice(key), best(key, share))
    for key in [k for k in tagger.labels if k.startswith("Third Party Entity: ")]:
        add("Who they share with", _nice(key), best(key, share))
    for key in [k for k in tagger.labels if k.startswith("Purpose: ")]:
        add("Why they use it", _nice(key), best(key))
    for key in [k for k in tagger.labels if k.startswith("Choice Type: ")]:
        add("Your choices", _nice(key), best(key))
    simple = {
        "User Access, Edit and Deletion": ("Your rights", "see, edit or delete your data"),
        "Data Retention": ("How long they keep it", "says how long data is kept"),
        "Data Security": ("Security", "describes how data is protected"),
        "Policy Change": ("Policy changes", "says how you'll hear about changes"),
        "Do Not Track": ("Do Not Track", "mentions browser Do Not Track signals"),
        "International and Specific Audiences": ("Special groups", "rules for children or other regions"),
    }
    for cat, (section, text) in simple.items():
        add(section, text, best(cat))

    # risk flags: each one needs a paragraph that supports it
    def flag(text, hit, good=False):
        if hit:
            (lab.good if good else lab.risks).append(Item(text, quote(hit[0]), round(hit[1], 2)))

    for purpose in ("Purpose: Advertising", "Purpose: Marketing"):
        i = best(purpose, share)
        if i and "Does/Does Not: Does Not" not in tags[i[0]]:
            flag(f"Shares data with other companies for {_nice(purpose)}", i)
            break
    flag("Collects your location", best(PIT + "Location"))
    flag("Collects payment or financial details", best(PIT + "Financial"))
    i = best(PIT + "Cookies and tracking elements", share)
    flag("Lets other companies track you with cookies", i)
    if best("User Access, Edit and Deletion") is None:
        lab.risks.append(Item("Doesn't say how to see or delete your data", "", 0.0))
    if best("Data Retention") is None:
        lab.risks.append(Item("Doesn't say how long your data is kept", "", 0.0))
    flag("Lets you see, edit or delete your data", best("User Access, Edit and Deletion"), good=True)
    flag("Says how long data is kept", best("Data Retention"), good=True)
    flag("Offers an opt-out", best("Choice Type: Opt-out link") or best("Choice Type: Opt-out via contacting company"), good=True)
    return lab
