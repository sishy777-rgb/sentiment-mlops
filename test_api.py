from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "running" in response.json()["status"]

def test_predict_positive():
    response = client.post("/predict", json={"text": "I love this product!"})
    assert response.status_code == 200
    assert response.json()["sentiment"] == "POSITIVE"
    assert response.json()["confidence"] > 90

def test_predict_negative():
    response = client.post("/predict", json={"text": "This is terrible!"})
    assert response.status_code == 200
    assert response.json()["sentiment"] == "NEGATIVE"

def test_batch_predict():
    response = client.post("/predict/batch", json={
        "texts": ["Great product!", "Awful experience!"]
    })
    assert response.status_code == 200
    assert len(response.json()["results"]) == 2

print("All tests passed! ✅")