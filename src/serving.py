"""MLflow pyfunc wrapper for the final forecaster (used on Databricks).

Input: one row per item-store-day with the model features plus `ma28_at_origin`
(the item's average daily sales over the 28 days before the forecast origin).
Output: calibrated units forecast = calibration * (w * LightGBM + (1 - w) * MA28).
"""
from __future__ import annotations

import json

import mlflow.pyfunc
import numpy as np
import pandas as pd


class DemandForecaster(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import lightgbm as lgb

        self.booster = lgb.Booster(model_file=context.artifacts["booster"])
        cfg = json.loads(open(context.artifacts["config"]).read())
        self.features = cfg["features"]
        self.categories = cfg["categories"]
        self.blend_weight = cfg["blend_weight"]
        self.calibration = cfg["calibration"]

    def predict(self, context, model_input: pd.DataFrame, params=None):
        X = model_input[self.features].copy()
        for col, cats in self.categories.items():
            X[col] = pd.Categorical(X[col].astype(str), categories=cats)
        lgb_pred = np.clip(self.booster.predict(X), 0, None)
        ma = np.nan_to_num(model_input["ma28_at_origin"].to_numpy(dtype="float64"))
        return self.calibration * (self.blend_weight * lgb_pred + (1 - self.blend_weight) * ma)


def prepare_input(frame: pd.DataFrame, features: list[str], ma28) -> pd.DataFrame:
    """Format model input consistently: text for categorical columns, float64 for numbers."""
    X = frame[[c for c in features if c != "ma28_at_origin"]].copy()
    for col in X.columns:
        if isinstance(X[col].dtype, pd.CategoricalDtype) or X[col].dtype == object:
            X[col] = X[col].astype(str)
        else:
            X[col] = X[col].astype("float64")
    X["ma28_at_origin"] = np.asarray(ma28, dtype="float64")
    return X
