import numpy as np
import pandas as pd

from src.data.data_preprocessor import (
    ENGINEERED_FEATURES,
    add_engineered_features,
    build_preprocessor,
    split_features_target,
)


def test_split_removes_target_and_id(train_df):
    X, y = split_features_target(train_df)
    assert "SalePrice" not in X.columns
    assert "Id" not in X.columns
    assert len(X) == len(y) == len(train_df)


def test_engineered_features_are_added_and_correct():
    df = pd.DataFrame({
        "TotalBsmtSF": [800], "1stFlrSF": [1000], "2ndFlrSF": [500],
        "FullBath": [2], "HalfBath": [1], "BsmtFullBath": [1], "BsmtHalfBath": [0],
        "YrSold": [2010], "YearBuilt": [2000], "YearRemodAdd": [2005],
        "MSSubClass": [60],
    })
    out = add_engineered_features(df)
    for col in ENGINEERED_FEATURES:
        assert col in out.columns
    assert out.loc[0, "TotalSF"] == 2300
    assert out.loc[0, "TotalBathrooms"] == 3.5
    assert out.loc[0, "HouseAge"] == 10
    assert out.loc[0, "YearsSinceRemodel"] == 5
    assert out.loc[0, "MSSubClass"] == "60"  # treated as a category, not a number


def test_preprocessor_output_has_no_missing_values(train_df):
    X, _ = split_features_target(train_df)
    pre = build_preprocessor(X)
    Xt = pre.fit_transform(X)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    assert Xt.shape[0] == len(X)
    assert not np.isnan(Xt).any()


def test_preprocessor_handles_unseen_category_and_missing_columns(train_df):
    X, _ = split_features_target(train_df)
    pre = build_preprocessor(X).fit(X)
    new = X.iloc[[0]].copy()
    new["Neighborhood"] = "NotARealPlace"   # never seen in training
    new["LotFrontage"] = np.nan             # missing value
    Xt = pre.transform(new)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
    assert not np.isnan(Xt).any()
