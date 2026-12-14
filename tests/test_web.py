import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.server import app  # noqa: E402

c = TestClient(app)


def test_page_status_and_label():
    assert "PolicyLens" in c.get("/").text
    st = c.get("/api/status").json()
    assert len(st["samples"]) == 3 and st["metrics"]["tagger"]["test_policies"] == 20
    lab = c.post("/api/label", json={"text": st["samples"][2]["text"]}).json()
    assert lab["risks"] and lab["paragraphs"] and lab["minutes_to_read"] >= 1


def test_ask_and_input_limits():
    text = c.get("/api/status").json()["samples"][0]["text"]
    r = c.post("/api/ask", json={"question": "Can I delete my account?", "text": text}).json()
    assert r["closest"] and r["sentences"] > 5
    assert c.post("/api/label", json={"text": "too short"}).status_code == 422
