from sklearn.ensemble import RandomForestRegressor

def get_model(model_type: str = "RandomForestRegressor", params: dict = None):
    if params is None:
        params = {}
    if model_type == "RandomForestRegressor":
        return RandomForestRegressor(**params)
    raise ValueError(f"Model type {model_type} not supported")
