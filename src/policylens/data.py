"""Public data, both from the authors' own GitHub repositories (MIT licensed):

- PolicyQA (Ahmad et al., 2020): paragraphs of 115 real website privacy
  policies from the OPP-115 corpus, with questions whose type records the
  expert's annotation, e.g. "Third Party Sharing/Collection|||Purpose|||Advertising".
  We turn those into paragraph-level labels. Splits are by policy.
- PrivacyQA (Ravichander et al., 2019): 1,750 questions about 35 mobile-app
  privacy policies, with every sentence marked relevant or not by legal experts
  (up to 6 annotators per test question).
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field

import pandas as pd

POLICYQA = "https://raw.githubusercontent.com/wasiahmad/PolicyQA/main/data/{split}.json"
PRIVACYQA = "https://raw.githubusercontent.com/AbhilashaRavichander/PrivacyQA_EMNLP/master/data/policy_{split}_data.csv"

CATEGORIES = [
    "First Party Collection/Use", "Third Party Sharing/Collection", "User Choice/Control",
    "International and Specific Audiences", "Data Security", "User Access, Edit and Deletion",
    "Policy Change", "Data Retention", "Do Not Track",
]

# Attribute values that feed the privacy label (each has 60+ training examples)
ATTRIBUTES = [
    ("Personal Information Type", "Contact"), ("Personal Information Type", "Location"),
    ("Personal Information Type", "Financial"), ("Personal Information Type", "Cookies and tracking elements"),
    ("Personal Information Type", "IP address and device IDs"), ("Personal Information Type", "User online activities"),
    ("Personal Information Type", "Demographic"), ("Personal Information Type", "Computer information"),
    ("Purpose", "Advertising"), ("Purpose", "Marketing"), ("Purpose", "Analytics/Research"),
    ("Purpose", "Personalization/Customization"), ("Purpose", "Legal requirement"),
    ("Third Party Entity", "Named third party"), ("Third Party Entity", "Unnamed third party"),
    ("Third Party Entity", "Other part of company/affiliate"),
    ("Choice Type", "Opt-in"), ("Choice Type", "Opt-out link"), ("Choice Type", "Opt-out via contacting company"),
    ("Choice Type", "Browser/device privacy controls"),
    ("Audience Type", "Children"), ("Identifiability", "Aggregated or anonymized"),
    ("Access Type", "Edit information"), ("Does/Does Not", "Does Not"),
]
ATTR_KEYS = [f"{a}: {v}" for a, v in ATTRIBUTES]


@dataclass
class Paragraph:
    policy: str
    text: str
    categories: set[str] = field(default_factory=set)
    attributes: set[str] = field(default_factory=set)


def _get(url: str, path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_policyqa(split: str, data_dir: str = "data/raw") -> list[Paragraph]:
    path = _get(POLICYQA.format(split=split), os.path.join(data_dir, f"policyqa_{split}.json"))
    out: dict[tuple[str, str], Paragraph] = {}
    for doc in json.load(open(path))["data"]:
        for p in doc["paragraphs"]:
            key = (doc["title"], p["context"])
            para = out.setdefault(key, Paragraph(doc["title"], p["context"]))
            for q in p["qas"]:
                cat, attr, val = (q["type"].split("|||") + ["", ""])[:3]
                para.categories.add(cat)
                if f"{attr}: {val}" in ATTR_KEYS:
                    para.attributes.add(f"{attr}: {val}")
    return list(out.values())


def load_privacyqa(split: str, data_dir: str = "data/raw") -> pd.DataFrame:
    path = _get(PRIVACYQA.format(split=split), os.path.join(data_dir, f"policy_{split}_data.csv"))
    df = pd.read_csv(path, sep="\t")
    df["Segment"] = df["Segment"].fillna("").str.strip()
    return df
