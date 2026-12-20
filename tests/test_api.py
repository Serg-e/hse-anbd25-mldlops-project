import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture
def prediction_client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        yield client


@pytest.fixture
def listing_payload(prediction_rows):
    payload = prediction_rows.iloc[0].to_dict()
    payload["bedrooms"] = None
    return payload


def test_predict_loads_model_and_returns_price(
    fitted_pipeline, prediction_rows, prediction_client, listing_payload,
):
    expected = float(fitted_pipeline.predict(prediction_rows.iloc[[0]])[0])

    response = prediction_client.post("/predict", json=listing_payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": pytest.approx(expected)}


def test_predict_requires_latitude(prediction_client, listing_payload):
    del listing_payload["latitude"]

    response = prediction_client.post("/predict", json=listing_payload)

    assert response.status_code == 422
    error, = response.json()["detail"]
    assert error["loc"] == ["body", "latitude"]
    assert error["type"] == "missing"


def test_predict_rejects_price_as_input(prediction_client, listing_payload):
    listing_payload["price"] = 150.0

    response = prediction_client.post("/predict", json=listing_payload)

    assert response.status_code == 422
    error, = response.json()["detail"]
    assert error["loc"] == ["body", "price"]
    assert error["type"] == "extra_forbidden"


def test_api_startup_reports_missing_model(tmp_path, monkeypatch):
    missing_model = tmp_path / "model.pkl"
    monkeypatch.setenv("MODEL_PATH", str(missing_model))

    with pytest.raises(FileNotFoundError) as failure:
        with TestClient(app):
            pass

    assert failure.value.filename == str(missing_model)
