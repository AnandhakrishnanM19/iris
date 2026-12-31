import json
import os
from fastapi.testclient import TestClient
from src.app import app, load_model
from src.train import train_and_evaluate


def test_train_and_quality_gate():
    metrics = train_and_evaluate()
    assert os.path.exists('artifacts/model.joblib')
    assert os.path.exists('artifacts/metrics.json')

    with open('artifacts/metrics.json') as f:
        saved = json.load(f)

    assert saved["accuracy"] >= 0.90, f"Accuracy too low: {saved['accuracy']}"
    assert metrics["accuracy"] == saved["accuracy"]


def test_api_endpoint():
    load_model()
    client = TestClient(app)
    res = client.get("/healthcheck")
    assert res.status_code == 200
    assert res.json()['model_loaded'] is True

    payload = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }
    pred_res = client.post("/predict", json=payload)
    assert pred_res.status_code == 200
    assert pred_res.json()["species"] == "setosa"
