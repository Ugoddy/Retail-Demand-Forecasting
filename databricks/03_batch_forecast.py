# Databricks notebook source
# MAGIC %md
# MAGIC # Retail Demand Forecasting — Databricks 3: Batch forecast with the champion model
# MAGIC
# MAGIC Production-style scoring job:
# MAGIC 1. Loads the **champion** forecaster from the Unity Catalog model registry
# MAGIC 2. Builds features for the next 28 days after the latest data (23 May – 19 Jun 2016), using planned prices and the event calendar
# MAGIC 3. Writes item-level forecasts and store × department totals to **Delta** tables
# MAGIC
# MAGIC This notebook is what the weekly Databricks Job runs.

# COMMAND ----------

# MAGIC %pip install -q lightgbm==4.6.0
# MAGIC %restart_python

# COMMAND ----------

import os
import sys
from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd

REPO = os.path.abspath("..")
sys.path.append(os.path.join(REPO, "src"))
from features import build_features  # noqa: E402
from serving import prepare_input  # noqa: E402

CATALOG, SCHEMA = "workspace", "retail_forecasting"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
MODEL_NAME = T("foods_demand_forecaster")
mlflow.set_registry_uri("databricks-uc")

champion = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
features = champion.metadata.get_input_schema().input_names()
print(f"Loaded {MODEL_NAME} version {version}")

# COMMAND ----------

# MAGIC %md ## Combine history with the forecast period

# COMMAND ----------

cols = ["id", "item_id", "dept_id", "store_id", "state_id", "date", "sales", "sell_price", "is_test"]
hist = spark.table(T("foods_sales_long")).select(*cols).toPandas()
fut = spark.table(T("foods_future_prices")).select("id", "item_id", "dept_id", "store_id", "state_id",
                                                     "date", "sell_price").toPandas()
hist["date"], fut["date"] = pd.to_datetime(hist["date"]), pd.to_datetime(fut["date"])
origin = hist["date"].max() + pd.Timedelta(days=1)
# Future sales are unknown. A placeholder is safe: every sales-based feature for these rows
# only looks 28+ days back, i.e. at days before the origin.
fut["sales"], fut["is_test"] = 0, 0
both = pd.concat([hist, fut], ignore_index=True)
for c in ["id", "item_id", "dept_id", "store_id", "state_id"]:
    both[c] = both[c].astype("category")
calendar_pd = spark.table(T("bronze_calendar")).toPandas()
ma28 = hist[hist["date"] >= origin - pd.Timedelta(days=28)].groupby("id")["sales"].mean()
print(f"Forecast origin: {origin.date()} | history rows {len(hist):,} | future rows {len(fut):,}")

# COMMAND ----------

# MAGIC %md ## Score

# COMMAND ----------

out = []
for store in sorted(both["store_id"].unique()):
    f = build_features(both[both["store_id"] == store], calendar_pd, start_date=str(origin.date()))
    f = f[f["date"] >= origin].reset_index(drop=True)
    inp = prepare_input(f, features, f["id"].astype(str).map(ma28).fillna(0).to_numpy())
    out.append(pd.DataFrame({"id": f["id"].astype(str), "store_id": f["store_id"].astype(str),
                             "dept_id": f["dept_id"].astype(str), "state_id": f["state_id"].astype(str),
                             "date": f["date"], "forecast_units": champion.predict(inp)}))
fc = pd.concat(out, ignore_index=True)
fc["horizon_day"] = (fc["date"] - origin).dt.days + 1
fc["model_version"] = int(version)
fc["run_ts"] = datetime.now(timezone.utc)
print(f"{len(fc):,} forecasts | {fc['id'].nunique():,} item-stores | "
      f"{fc['date'].min().date()} to {fc['date'].max().date()} | total {fc['forecast_units'].sum():,.0f} units")

# COMMAND ----------

# MAGIC %md ## Write Delta tables

# COMMAND ----------

sdf = spark.createDataFrame(fc)
sdf.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("foods_forecast_item_daily"))
agg = (sdf.groupBy("date", "state_id", "store_id", "dept_id", "model_version", "run_ts")
       .sum("forecast_units").withColumnRenamed("sum(forecast_units)", "forecast_units"))
agg.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("foods_forecast_store_dept"))
display(spark.table(T("foods_forecast_store_dept")).groupBy("date").sum("forecast_units").orderBy("date"))
