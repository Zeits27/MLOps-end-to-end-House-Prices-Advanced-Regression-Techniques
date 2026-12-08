def test_health(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info(api_client):
    r = api_client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "ridge"
    assert "Neighborhood" in body["input_features"]


def test_predict_with_raw_features(api_client):
    house = {"Neighborhood": "NAmes", "GrLivArea": 1500, "OverallQual": 6, "YearBuilt": 1995, "YrSold": 2008}
    r = api_client.post("/predict", json={"features": house})
    assert r.status_code == 200
    body = r.json()
    assert 50_000 < body["predicted_price"] < 600_000
    assert body["features_provided"] == 5


def test_better_house_is_predicted_more_expensive(api_client):
    small = {"Neighborhood": "NAmes", "GrLivArea": 900, "OverallQual": 4}
    big = {"Neighborhood": "NAmes", "GrLivArea": 2500, "OverallQual": 9}
    p_small = api_client.post("/predict", json={"features": small}).json()["predicted_price"]
    p_big = api_client.post("/predict", json={"features": big}).json()["predicted_price"]
    assert p_big > p_small


def test_unknown_feature_name_is_rejected(api_client):
    r = api_client.post("/predict", json={"features": {"Neighbourhood": "NAmes"}})  # British spelling
    assert r.status_code == 422
    assert "Neighbourhood" in r.json()["detail"]["unknown"]


def test_non_numeric_value_is_rejected(api_client):
    r = api_client.post("/predict", json={"features": {"GrLivArea": "big"}})
    assert r.status_code == 422


def test_batch_prediction(api_client):
    houses = [{"GrLivArea": 1200}, {"GrLivArea": 2400, "OverallQual": 8}]
    r = api_client.post("/predict/batch", json={"houses": houses})
    assert r.status_code == 200
    assert len(r.json()["predicted_prices"]) == 2
