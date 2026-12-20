import pytest
from fastapi.testclient import TestClient

from app import app


def test_predict_loads_model_and_returns_price(
    fitted_pipeline, prediction_rows, model_path, monkeypatch,
):
    listing = prediction_rows.iloc[[0]]
    payload = listing.iloc[0].to_dict()
    payload["bedrooms"] = None
    expected = float(fitted_pipeline.predict(listing)[0])
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": pytest.approx(expected)}
