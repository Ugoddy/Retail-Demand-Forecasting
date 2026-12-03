# Databricks notebook source
# MAGIC %md
# MAGIC # Retail Demand Forecasting — Databricks 1: Ingest with Spark → Delta
# MAGIC
# MAGIC Rebuilds the Phase 2 data preparation in **PySpark** and stores the results as **Delta tables** in Unity Catalog.
# MAGIC
# MAGIC | Layer | Table | Contents |
# MAGIC |---|---|---|
# MAGIC | Bronze | `bronze_calendar`, `bronze_sell_prices` | Raw M5 files as Delta |
# MAGIC | Silver | `foods_sales_long` | FOODS, one row per item × store × day from 2014, with calendar, SNAP and prices |
# MAGIC | Silver | `foods_future_prices` | Planned prices for the 28 days after the data ends (used for the live forecast) |
# MAGIC | Gold | `foods_daily_store_dept` | Daily units by store and department |
# MAGIC
# MAGIC **Before running:** upload `m5-forecasting-accuracy.zip` (from Kaggle) to the volume `workspace.retail_forecasting.raw`.
# MAGIC The first cell creates the schema and volume if they don't exist.

# COMMAND ----------

CATALOG, SCHEMA = "workspace", "retail_forecasting"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.raw")
VOL = f"/Volumes/{CATALOG}/{SCHEMA}/raw"
T = lambda name: f"{CATALOG}.{SCHEMA}.{name}"
print("Volume ready:", VOL)

# COMMAND ----------

import glob
import hashlib
import os
import shutil
import tarfile
import zipfile

NEEDED = ["calendar.csv", "sales_train_evaluation.csv", "sell_prices.csv"]
zip_path = f"{VOL}/m5-forecasting-accuracy.zip"
parts = sorted(glob.glob(f"{VOL}/m5_needed.tar.xz.part-*"))
ARCHIVE_SHA256 = "73524fd1955b947463e41831346eacd4353c6915df95d453f1224aca89f9a3ed"

if not all(os.path.exists(f"{VOL}/{f}") for f in NEEDED):
    if os.path.exists(zip_path):                       # option A: the Kaggle zip
        with zipfile.ZipFile(zip_path) as z:
            for f in NEEDED:
                z.extract(f, VOL)
    elif parts:                                        # option B: compressed archive uploaded in parts
        local = "/tmp/m5_needed.tar.xz"
        with open(local, "wb") as out:
            for p in parts:
                with open(p, "rb") as src:
                    shutil.copyfileobj(src, out)
        digest = hashlib.sha256(open(local, "rb").read()).hexdigest()
        assert digest == ARCHIVE_SHA256, f"Archive checksum mismatch ({len(parts)} parts) - re-upload the parts"
        with tarfile.open(local, "r:xz") as t:
            for f in NEEDED:
                t.extract(f, "/tmp/m5")
                shutil.copy(f"/tmp/m5/{f}", f"{VOL}/{f}")
        print(f"Rebuilt archive from {len(parts)} parts (checksum OK)")
    else:
        raise FileNotFoundError(f"Upload m5-forecasting-accuracy.zip to {VOL} (Catalog > workspace > retail_forecasting > raw > Upload).")
    print("Extracted:", ", ".join(NEEDED))
display(dbutils.fs.ls(VOL))

# COMMAND ----------

# MAGIC %md ## Bronze: raw files as Delta

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

calendar = (spark.read.csv(f"{VOL}/calendar.csv", header=True, inferSchema=True)
            .withColumn("date", F.to_date("date")))
prices = spark.read.csv(f"{VOL}/sell_prices.csv", header=True, inferSchema=True)
calendar.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("bronze_calendar"))
prices.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("bronze_sell_prices"))
print(f"bronze_calendar: {calendar.count():,} rows | bronze_sell_prices: {prices.count():,} rows")

# COMMAND ----------

# MAGIC %md ## Silver: FOODS sales in long format (Spark `unpivot`)

# COMMAND ----------

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
DAYS = [f"d_{i}" for i in range(1, 1942)]
schema = StructType([StructField(c, StringType()) for c in ID_COLS] +
                    [StructField(d, IntegerType()) for d in DAYS])
sales_wide = spark.read.csv(f"{VOL}/sales_train_evaluation.csv", header=True, schema=schema)

cal = spark.table(T("bronze_calendar"))
keep_days = [r["d"] for r in cal.filter((F.col("date") >= "2014-01-01") &
                                        (F.expr("cast(substring(d, 3) as int)") <= 1941)).select("d").collect()]

long = (sales_wide.filter(F.col("cat_id") == "FOODS")
        .unpivot(ID_COLS, keep_days, "d", "sales"))

cal_cols = cal.select("d", "date", "wm_yr_wk", "weekday", "wday", "month", "year",
                      "event_name_1", "event_type_1", "event_name_2", "event_type_2",
                      "snap_CA", "snap_TX", "snap_WI")
long = (long.join(cal_cols, "d", "left")
        .withColumn("snap", F.when(F.col("state_id") == "CA", F.col("snap_CA"))
                             .when(F.col("state_id") == "TX", F.col("snap_TX"))
                             .otherwise(F.col("snap_WI")).cast("tinyint"))
        .drop("snap_CA", "snap_TX", "snap_WI")
        .join(prices, ["store_id", "item_id", "wm_yr_wk"], "left")
        .filter(F.col("sell_price").isNotNull())                      # drop days before an item was stocked
        .withColumn("is_test", (F.col("date") >= F.lit("2016-04-25")).cast("tinyint")))

long.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("foods_sales_long"))
silver = spark.table(T("foods_sales_long"))
print(f"foods_sales_long: {silver.count():,} rows")

# COMMAND ----------

# MAGIC %md ## Data-quality checks (same checks as the local pipeline)

# COMMAND ----------

checks = {
    "Row count matches local pipeline (12,005,815)": silver.count() == 12_005_815,
    "No negative sales": silver.filter("sales < 0").count() == 0,
    "No missing prices": silver.filter("sell_price is null").count() == 0,
    "One row per series per day": silver.groupBy("id", "date").count().filter("count > 1").count() == 0,
    "14,370 series": silver.select("id").distinct().count() == 14_370,
    "10 stores": silver.select("store_id").distinct().count() == 10,
}
for name, ok in checks.items():
    print(("PASS" if ok else "FAIL"), "-", name)
assert all(checks.values()), "A data-quality check failed"

# COMMAND ----------

# MAGIC %md ## Silver: planned prices for the next 28 days (forecast period)

# COMMAND ----------

last_date = silver.agg(F.max("date")).first()[0]
future_cal = cal.filter((F.col("date") > F.lit(last_date)) & (F.col("date") <= F.date_add(F.lit(last_date), 28)))
series = silver.select(*ID_COLS).distinct()
future = (series.crossJoin(future_cal.select("d", "date", "wm_yr_wk"))
          .join(prices, ["store_id", "item_id", "wm_yr_wk"], "inner"))
future.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("foods_future_prices"))
print(f"Forecast period: {future_cal.agg(F.min('date')).first()[0]} to {future_cal.agg(F.max('date')).first()[0]}"
      f" | {future.count():,} item-store-days with prices")

# COMMAND ----------

# MAGIC %md ## Gold: daily units by store and department

# COMMAND ----------

gold = silver.groupBy("date", "state_id", "store_id", "dept_id").agg(F.sum("sales").alias("units"),
                                                                     F.max("snap").alias("snap"))
gold.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(T("foods_daily_store_dept"))
display(gold.groupBy("state_id").agg(F.sum("units").alias("units")).orderBy("state_id"))
