def test_health_and_summary(client):
    assert client.get("/health").json()["models_trained"] == 0
    s = client.get("/data/summary").json()
    assert s["rows"] > 0 and "BEVERAGES" in s["families"]


def test_forecast_without_model_409(client):
    assert client.post("/forecast", json={"store_nbr": 1, "family": "BEVERAGES"}).status_code == 409


def test_full_flow(client):
    r = client.post("/train", json={"store_nbr": 1, "family": "BEVERAGES", "test_days": 28})
    assert r.status_code == 200 and "hybrid" in r.json()["metrics"]
    r = client.post("/forecast", json={"store_nbr": 1, "family": "BEVERAGES", "horizon": 10})
    assert r.status_code == 200 and len(r.json()["forecast"]) == 10
    assert client.get("/health").json()["model_loaded"] is True
    info = client.get("/model/info").json()
    assert len(info["models"]) == 1 and len(info["history"]) == 1
    assert client.get("/data/series", params={"store_nbr": 1, "freq": "W"}).status_code == 200
    assert "weekday" in client.get("/data/seasonality").json()


def test_errors(client):
    assert client.post("/train", json={"test_days": 3}).status_code == 422
    assert client.post("/forecast", json={"horizon": 500}).status_code == 422
    assert client.get("/data/series", params={"store_nbr": 999}).status_code == 404
    assert client.get("/data/series", params={"freq": "X"}).status_code == 422
