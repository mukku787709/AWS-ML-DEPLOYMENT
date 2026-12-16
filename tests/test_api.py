from fastapi.testclient import TestClient


def test_root(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["health"] == "/health"
    assert body["docs"] == "/docs"


def test_health_ready(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_name"] == "mock/distilbert-sst2"
    assert body["device"] == "cpu"


def test_health_unloaded_returns_503(unloaded_client: TestClient) -> None:
    response = unloaded_client.get("/health")
    assert response.status_code == 503


def test_predict_positive(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "FastAPI on AWS EC2 works great!"})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "mock/distilbert-sst2"
    assert body["prediction"]["label"] == "POSITIVE"
    assert body["prediction"]["confidence"] == 0.98
    assert body["latency_ms"] >= 0


def test_predict_rejects_blank_text(client: TestClient) -> None:
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422


def test_predict_batch(client: TestClient) -> None:
    payload = {
        "texts": [
            "Amazing deployment workflow!",
            "This outage was terrible.",
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["predictions"][0]["label"] == "POSITIVE"
    assert body["predictions"][1]["label"] == "NEGATIVE"


def test_predict_batch_rejects_empty_list(client: TestClient) -> None:
    response = client.post("/predict/batch", json={"texts": []})
    assert response.status_code == 422
