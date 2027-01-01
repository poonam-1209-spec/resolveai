import os, tempfile
os.environ.update(DATABASE_URL=f"sqlite:///{tempfile.mkdtemp()}/t.db", EMBEDDINGS="hash", GROQ_API_KEY="")
from fastapi.testclient import TestClient
from app.main import api

client = TestClient(api)
QUERY = "I was charged twice for my subscription and have no refund."

def test_empty_knowledge_base_escalates():
    t = client.post("/api/tickets", json={"query": QUERY}).json()
    assert t["category"] == "Refund" and t["status"] == "escalated"
    assert "sufficient information" in t["analysis"]["draft"]

def test_upload_retrieve_review():
    doc = ("refund.txt", b"Duplicate charge: a refund for being charged twice is reviewed by billing.")
    assert client.post("/api/documents", files={"file": doc}).status_code == 201
    t = client.post("/api/tickets", json={"query": QUERY}).json()
    assert t["analysis"]["sources"][0]["document"] == "refund.txt"
    assert t["final_response"] is None
    url = f"/api/tickets/{t['id']}/review"
    assert client.post(url, json={"decision": "approve"}).json()["status"] == "approved"
    assert client.post(url, json={"decision": "edit"}).status_code == 422
    assert client.get("/api/tickets", params={"status": "approved"}).json()[0]["id"] == t["id"]

def test_errors():
    assert client.post("/api/tickets", json={"query": "a"}).status_code == 422
    assert client.post("/api/tickets/999/review", json={"decision": "approve"}).status_code == 404
    assert client.post("/api/documents", files={"file": ("x.exe", b"x")}).status_code == 415
    assert client.post("/api/documents", files={"file": ("e.txt", b"")}).status_code == 422
