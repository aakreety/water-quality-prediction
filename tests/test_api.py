import numpy as np
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from src.api import create_app


def tiny_models(n_locations=3):
    rng = np.random.default_rng(0)
    X = rng.random((50, 11))
    y = 7 + X[:, 5]  # pH goes up with DO (Max)
    scaler = StandardScaler().fit(X)
    rf = RandomForestRegressor(n_estimators=10, random_state=0).fit(scaler.transform(X), y)
    return [rf] * n_locations, [scaler] * n_locations


def client():
    models, scalers = tiny_models()
    return TestClient(create_app(models, scalers))


def test_question_only_goes_straight_to_rag():
    body = client().post("/ask", json={"question": "What pH is safe for drinking water?"}).json()
    assert "prediction" not in body
    assert "ph.md" in body["sources"]


def test_question_with_sensor_values_runs_prediction_first():
    body = client().post(
        "/ask", json={"question": "Is this pH normal for a river?", "location": 1, "features": [0.5] * 11}
    ).json()
    assert body["prediction"].startswith("predicted median pH at location 1 = 7.")
    assert body["answer"].startswith("Model output:")


def test_bad_input_is_rejected():
    c = client()
    assert c.post("/ask", json={"question": "pH?", "location": 1, "features": [0.5] * 3}).status_code == 422
    assert c.post("/ask", json={"question": "pH?", "location": 99, "features": [0.5] * 11}).status_code == 422
