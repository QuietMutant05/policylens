import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policylens.label import split_paragraphs, split_sentences  # noqa: E402
from policylens.qa import BM25, f1, toks  # noqa: E402
from policylens.service import PolicyLens  # noqa: E402

LENS = PolicyLens()
SAMPLE = {k: (ROOT / "samples" / f"{k}.txt").read_text() for k in ("notely", "shopkart", "pulse")}


def test_splitting():
    assert len(split_paragraphs("First para has enough words here.\n\nSecond para has enough words too.\n\nThird one "
                                "also has enough words.")) == 3
    one_block = " ".join(f"Sentence number {i} is right here." for i in range(7))
    assert len(split_paragraphs(one_block)) == 3          # no blank lines: groups of three sentences
    assert len(split_sentences(one_block)) == 7


def test_bm25_and_f1():
    s = BM25([toks("we share your location with advertisers"), toks("you can delete your account")])
    assert s.scores(toks("delete account")).argmax() == 1
    assert f1({1, 2}, {2}) == 2 / 3 and f1(set(), set()) == 1.0


def test_risky_policy_gets_flags_with_evidence():
    lab = LENS.label(SAMPLE["pulse"])
    risks = {r["text"]: r for r in lab["risks"]}
    assert lab["verdict"] == "Privacy-risky"
    assert "Collects your location" in risks and "GPS" in risks["Collects your location"]["evidence"]
    assert "Doesn't say how to see or delete your data" in risks


def test_friendly_policy_and_negation():
    lab = LENS.label(SAMPLE["notely"])
    assert lab["verdict"] == "Mostly privacy-friendly" and not lab["risks"]
    ads = [i for i in lab["sections"]["Why they use it"] if i["text"] == "advertising"]
    assert ads and ads[0]["negated"]   # "We do not sell ... for advertising" is shown as a "no"


def test_questions_point_at_sentences():
    r = LENS.ask("How can I delete my account?", SAMPLE["notely"])
    assert "delete your notes and your account" in r["closest"][0]["sentence"]
    r = LENS.ask("Who do you share my address with?", SAMPLE["shopkart"])
    assert "courier partners" in r["closest"][0]["sentence"]
