# Databricks notebook source
# MAGIC %md
# MAGIC # Retail Demand Forecasting — Databricks 2: Train, track with MLflow, register in Unity Catalog
# MAGIC
# MAGIC 1. Builds the leakage-safe features from the Delta table (same code as the local project: `src/features.py`)
# MAGIC 2. Trains the final LightGBM model with the settings selected in the local backtests
# MAGIC 3. Scores the final model and the baselines on the untouched test month (25 Apr – 22 May 2016)
# MAGIC 4. Logs every run to **MLflow** (parameters, metrics, charts) and registers the forecaster in **Unity Catalog** with the alias `champion`

# COMMAND ----------

# MAGIC %pip install -q lightgbm==4.6.0
# MAGIC %restart_python

# COMMAND ----------

import json
import os
import sys

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

REPO = os.path.abspath("..")
sys.path.append(os.path.join(REPO, "src"))
from evaluation import baselines, evaluate, scale_and_weights  # noqa: E402
from features import _to_wide, build_features  # noqa: E402

CATALOG, SCHEMA = "workspace", "retail_forecasting"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
MODEL_NAME = T("foods_demand_forecaster")
TEST_START = pd.Timestamp("2016-04-25")

sel = json.load(open(os.path.join(REPO, "reports/backtest/model_selection.json")))
head = json.load(open(os.path.join(REPO, "reports/business/headline_numbers.json")))
FEATURES = sel["features"]
CATS = [c for c in ["dept_id", "store_id", "state_id", "event_type_1"] if c in FEATURES]
PARAMS = sel["lgb_params"]
BLEND_W = sel["blend"]["LightGBM"]
CALIB = head["calibration_factor"]

user = spark.sql("select current_user()").first()[0]
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Users/{user}/retail-demand-forecasting")
print(f"{len(FEATURES)} features | blend weight {BLEND_W} | calibration {CALIB}")

# COMMAND ----------

# MAGIC %md ## Load the Delta tables and build features (one store at a time, as in the local project)

# COMMAND ----------

cols = ["id", "item_id", "dept_id", "store_id", "state_id", "date", "sales", "sell_price", "is_test"]
long_pd = spark.table(T("foods_sales_long")).select(*cols).toPandas()
long_pd["date"] = pd.to_datetime(long_pd["date"])
for c in ["id", "item_id", "dept_id", "store_id", "state_id"]:
    long_pd[c] = long_pd[c].astype("category")
calendar_pd = spark.table(T("bronze_calendar")).toPandas()
print(f"{len(long_pd):,} rows loaded")

rng = np.random.default_rng(sel["lgb_params"]["random_state"])
parts = []
for store in sorted(long_pd["store_id"].unique()):
    f = build_features(long_pd[long_pd["store_id"] == store], calendar_pd, start_date="2015-01-01")
    keep = (rng.random(len(f)) < sel["train_sample"]) | (f["date"] >= TEST_START).to_numpy()
    parts.append(f.loc[keep, ["id", "date", "sales"] + FEATURES])
    print(store, f"{keep.sum():,} rows kept")
for c in ["id"] + CATS:
    cats = sorted(set().union(*[set(p[c].astype(str)) for p in parts]))
    for p in parts:
        p[c] = pd.Categorical(p[c].astype(str), categories=cats)
data = pd.concat(parts, ignore_index=True); del parts
train = data[data["date"] < TEST_START]
test = data[data["date"] >= TEST_START].reset_index(drop=True)
print(f"Train rows: {len(train):,} | Test rows: {len(test):,}")

# COMMAND ----------

# MAGIC %md ## Train the final LightGBM model

# COMMAND ----------

import lightgbm as lgb  # noqa: E402

model = lgb.LGBMRegressor(**PARAMS).fit(train[FEATURES], train["sales"], categorical_feature=CATS)
lgb_pred = np.clip(model.predict(test[FEATURES]), 0, None)

sales_w, price_w = (lambda m: (m["sales"], m["sell_price"]))(_to_wide(long_pd, ["sales", "sell_price"]))
va = test[["id", "date", "sales"]].copy(); va["id"] = va["id"].astype(str)
scale, weights = scale_and_weights(sales_w, price_w, TEST_START)
base = baselines(sales_w, TEST_START, va)
ma28 = base["Moving average (28 days)"]
preds = {
    "Final forecaster (calibrated blend)": CALIB * (BLEND_W * lgb_pred + (1 - BLEND_W) * ma28),
    "LightGBM": lgb_pred,
    "Moving average (28 days)": ma28,
    "Seasonal naive (last week)": base["Seasonal naive (last week)"],
}
results = pd.DataFrame({m: evaluate(va, p, scale, weights) for m, p in preds.items()}).T.sort_values("WRMSSE")
display(results.reset_index().rename(columns={"index": "model"}))

# COMMAND ----------

# MAGIC %md ## Log to MLflow and register the champion forecaster

# COMMAND ----------

def clean(d):
    return {k.replace("%", "pct").replace(" ", "_"): float(v) for k, v in d.items()}

# Baselines and LightGBM-only: metrics-only runs so they appear side by side in the MLflow UI
for name in ["Moving average (28 days)", "Seasonal naive (last week)", "LightGBM"]:
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"stage": "final_test", "model_family": "baseline" if name != "LightGBM" else "gbm"})
        mlflow.log_metrics(clean(results.loc[name]))

# Final forecaster: full run with model, parameters, charts and registration
os.makedirs("/tmp/artifacts", exist_ok=True)
booster_path, config_path = "/tmp/artifacts/booster.txt", "/tmp/artifacts/config.json"
model.booster_.save_model(booster_path)
json.dump({"features": FEATURES, "categories": {c: list(train[c].cat.categories) for c in CATS},
           "blend_weight": BLEND_W, "calibration": CALIB}, open(config_path, "w"))

imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
imp.to_csv("/tmp/artifacts/feature_importance.csv", header=["gain"])
daily = va.assign(forecast=preds["Final forecaster (calibrated blend)"]).groupby("date")[["sales", "forecast"]].sum()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(daily.index, daily["sales"], color="#222222", label="Actual")
ax.plot(daily.index, daily["forecast"], color="#257de0", label="Final forecaster")
ax.set_title("Test month: total daily FOODS units"); ax.legend(); fig.tight_layout()

from serving import DemandForecaster  # noqa: E402

from serving import prepare_input  # noqa: E402

example = prepare_input(test.head(50), FEATURES, ma28[:50])
with mlflow.start_run(run_name="Final forecaster (calibrated blend)") as run:
    mlflow.set_tags({"stage": "final_test", "model_family": "gbm_blend", "data": "M5 FOODS, 10 stores"})
    mlflow.log_params({**{f"lgb_{k}": v for k, v in PARAMS.items()}, "blend_weight": BLEND_W,
                       "calibration": CALIB, "feature_version": sel["feature_version"],
                       "n_features": len(FEATURES), "train_rows": len(train), "train_sample": sel["train_sample"]})
    mlflow.log_metrics(clean(results.loc["Final forecaster (calibrated blend)"]))
    mlflow.log_metric("backtest_WRMSSE_uncalibrated_blend", sel["wrmsse_mean"])
    mlflow.log_figure(fig, "test_month_forecast.png")
    mlflow.log_artifact("/tmp/artifacts/feature_importance.csv")
    signature = infer_signature(example, np.zeros(len(example)))
    info = mlflow.pyfunc.log_model(
        name="forecaster", python_model=DemandForecaster(),
        artifacts={"booster": booster_path, "config": config_path},
        code_paths=[os.path.join(REPO, "src", "serving.py")],
        pip_requirements=["lightgbm==4.6.0", "pandas", "numpy"],
        signature=signature, input_example=example,
        registered_model_name=MODEL_NAME)

client = MlflowClient()
version = info.registered_model_version
client.set_registered_model_alias(MODEL_NAME, "champion", version)
client.update_registered_model(MODEL_NAME, description=(
    "28-day daily unit forecast for Walmart M5 FOODS item-stores: calibrated 50/50 blend of LightGBM (Tweedie) "
    "and the 28-day moving average. Input: model features + ma28_at_origin."))
print(f"Registered {MODEL_NAME} version {version} with alias 'champion' (run {run.info.run_id})")

# COMMAND ----------

# MAGIC %md ## Check: load the registered champion and reproduce the test score

# COMMAND ----------

champion = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
inp = prepare_input(test, FEATURES, ma28)
reloaded = champion.predict(inp)
print("Registered model reproduces the logged forecasts:",
      np.allclose(reloaded, preds["Final forecaster (calibrated blend)"], rtol=1e-6))
print("WRMSSE from registered model:", round(evaluate(va, reloaded, scale, weights)["WRMSSE"], 4))
