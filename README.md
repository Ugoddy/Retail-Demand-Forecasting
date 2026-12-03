# Retail Sales & Demand Forecasting Using Machine Learning

[![CI](https://github.com/Ugoddy/Retail-Demand-Forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Ugoddy/Retail-Demand-Forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-2ea44f)
![Streamlit](https://img.shields.io/badge/App-Streamlit-ff4b4b)
![Docker](https://img.shields.io/badge/Docker-ready-2496ed)
![AWS](https://img.shields.io/badge/Deployed-AWS%20EC2-ff9900)
![Databricks](https://img.shields.io/badge/Databricks-Spark%20%7C%20Delta%20%7C%20MLflow-ff3621)

**Live dashboard:** http://51.20.31.235

Forecasting 28 days of daily sales for **14,370 Walmart item-store combinations** (FOODS category, 10 stores in California, Texas and Wisconsin) to improve inventory planning, then measuring the impact in stock terms: fewer stockouts, less overstock.

![Dashboard overview](reports/figures/app_overview.png)

---

## Results at a glance

Scored **once** on an untouched 28-day test window (25 April – 22 May 2016):

| | Final model | 28-day moving average (baseline) |
|---|---|---|
| Forecast accuracy (WRMSSE, lower is better) | **0.855** | 0.890 |
| Error on total daily sales | **8.3%** (6.6% after bias calibration) | 11.6% |
| Fill rate in inventory simulation (95% target) | **94.6%** | 93.7% |
| Lost sales over 4 weeks (10 stores, simulated) | **$127.6k (−11%)** | $144.0k |
| Stock needed to match the baseline's service | **−6%** | — |

- Beat the baseline in **every store, state, department and forecast week**.
- Twice-weekly deliveries keep the same service level with **~39% less stock on hand**.
- Backtest score (0.883) closely predicted the final test score (0.855): the validation set-up was reliable.
- The full pipeline also runs on **Databricks**: Spark builds Delta tables, MLflow tracks the runs, the model is registered in Unity Catalog, and a weekly Job writes fresh forecasts.

---

## 1. Business problem

A multi-store grocery retailer replenishes stock weekly using simple rules such as "order last month's average". Shelves run empty when demand rises (weekends, SNAP benefit days, holidays) and slow or perishable stock piles up when demand falls.

**Objective:** forecast daily unit sales per item per store 28 days ahead, and show how better forecasts change stockouts and stock held compared with the current rule.

**Users:** inventory planners (order quantities), store operations (peak-day staffing), category managers (pricing and event planning).

## 2. Data

[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart, via Kaggle): daily unit sales, weekly shelf prices, calendar events and SNAP days.

| Scope | Value |
|---|---|
| Category | FOODS (3 departments, 1,437 items) |
| Stores | 10 (CA ×4, TX ×3, WI ×3) |
| Series | 14,370 item-store combinations |
| History used | 1 Jan 2014 – 22 May 2016 |
| Forecast horizon | 28 days |

FOODS was chosen because it is the highest-volume, most perishable category and the one most affected by SNAP benefit days.

> The data is used under the competition's non-commercial terms. **No raw data is included in this repository**; the dashboard shows only aggregated results.

## 3. Approach

| Phase | What was done | Notebook |
|---|---|---|
| Data preparation | Reshaped 12M rows to long format, joined calendar, SNAP and prices, removed pre-launch days, 8 quality checks | `02_data_preparation` |
| Exploratory analysis | Trends, weekly and yearly patterns, SNAP and event effects, price response, intermittent demand | `03_eda` |
| Time-series analysis | STL decomposition, ACF/PACF, stationarity tests, which lags carry signal at a 28-day horizon | `04_time_series_analysis` |
| Feature engineering | 33 features; every sales-based feature uses data ≥ 28 days old; 3 automated leakage tests | `05_feature_engineering` |
| Model development | Baselines vs LightGBM vs XGBoost vs blend, three rolling 28-day backtests | `06_model_development` |
| Final evaluation | Retrained on all history, scored once on the untouched month, broken down by store, state, department, week and volume tier | `07_final_evaluation` |
| Business impact | Inventory replenishment simulation, service-level trade-off, delivery cadence | `08_business_insights` |
| App and deployment | Streamlit dashboard, Docker, GitHub Actions CI, AWS EC2 | `app/`, `Dockerfile` |

### Key analysis findings

| Driver | Finding |
|---|---|
| Weekly pattern | Weekends sell **~30% more** than weekdays; weekly seasonal strength 0.80 |
| SNAP benefit days | **+29% WI, +14% TX, +9% CA**, creating a monthly cycle (lag-28 autocorrelation 0.75) |
| Holidays | Labor Day **+22%**, Thanksgiving **−21%**; stores closed on Christmas Day |
| Demand shape | Only ~10% of series sell smoothly; **87% are intermittent or lumpy** |
| Concentration | FOODS_3 = 71% of units; top 20% of series = 66% of units |

<p align="center">
  <img src="reports/figures/03_day_of_week.png" width="48%">
  <img src="reports/figures/05_snap_effect.png" width="48%">
</p>

### Modelling

- **Problem framing:** time-series forecasting as supervised regression on count data, one direct model for all 28 days.
- **No leakage:** lags and rolling statistics only use data from at least 28 days before each row's date, verified by automated tests.
- **Loss:** Tweedie, which suits zero-heavy sales counts (53% of item-days are zero).
- **Validation:** three rolling 28-day backtests (Feb – Apr 2016) before the final test window.
- **Metric of record:** WRMSSE, the M5 competition metric (dollar-weighted, scaled by a naive forecast).

| Model (backtest average) | WRMSSE | Error on daily totals | Bias |
|---|---|---|---|
| **Blend: LightGBM + 28-day average** | **0.883** | **7.9%** | −5.3% |
| LightGBM | 0.895 | 8.1% | −8.0% |
| XGBoost | 0.899 | 8.3% | −8.1% |
| Moving average (28 days) | 0.915 | 12.9% | −2.6% |
| Seasonal naive (last week) | 1.136 | 10.3% | −7.7% |
| Naive (last day) | 1.231 | 21.8% | +15.9% |

<p align="center">
  <img src="reports/figures/13_model_comparison.png" width="60%">
</p>

**Diagnosing and fixing under-forecasting.** The first version only tied the moving average and under-forecast by ~9%, with the bias growing across the horizon (−5% in week 1 to −12% in week 4). With ~1 year of training history, `item_id`, `week_of_year` and `lag_364` let the trees memorise 2015 sales levels and miss 2016 growth. Removing them improved WRMSSE from 0.915 to 0.895. Blending with the 28-day average, which carries the most recent sales level, brought it to 0.883. Both versions are kept in the notebook for transparency.

### Final test results

![Final test forecast](reports/figures/16_final_test_forecast.png)

| Breakdown | Final model WRMSSE | 28-day average WRMSSE |
|---|---|---|
| California | 0.830 | 0.862 |
| Texas | 0.836 | 0.861 |
| Wisconsin | 0.900 | 0.947 |
| Top 20% series by $ sales | 0.885 | 0.933 |

## 4. Business impact: inventory simulation

Each method was used to replenish every item in every store for the test month. Policy: order up to (forecast until the next delivery + safety stock), with safety stock sized from each method's **backtest** errors at a 95% service target.

![Service vs stock](reports/figures/18_service_vs_stock.png)

| Weekly ordering, 95% target | Final model (calibrated) | 28-day average |
|---|---|---|
| Fill rate | **94.6%** | 93.7% |
| Stockout item-days | **2.4%** | 3.0% |
| Lost sales (4 weeks) | **$127.6k** | $144.0k |
| Average stock held | $580k | $573k |

**Recommendations**
1. **Replace the 28-day-average rule with the calibrated forecast:** ~11% fewer lost sales at the same stock.
2. **Deliver FOODS twice a week (e.g. Mon + Thu):** same service with ~39% less stock on hand.
3. **Weekend-aware safety stock:** lost demand climbs from 0.5% on Monday to 13.4% on Sunday under weekly deliveries.
4. **SNAP-calendar stocking** in Wisconsin and Texas.
5. **Event playbook:** build stock before Labor Day and Memorial Day; cut orders before Thanksgiving and Christmas.
6. **Segment the policy:** forecast-driven ordering for the top 20% of items, min/max rules for slow sellers; review FOODS_1 (highest lost demand, 10.7%).
7. **Monitor monthly** and recalibrate when bias drifts beyond ±3%.

## 5. Interactive dashboard

**Live:** http://51.20.31.235

| Tab | What you can do |
|---|---|
| Overview | Headline results and 16 weeks of history with the 28-day forecast |
| Forecast explorer | Filter by state, store and department; compare forecasts with actual sales |
| Model comparison | Backtest ranking, feature importance, test accuracy by store/state/department/week/volume |
| Inventory simulator | Choose a service target (50–99%) and weekly or twice-weekly delivery; see fill rate, stockouts, lost sales and stock |
| Insights | Demand drivers and recommendations |

![Inventory simulator](reports/figures/app_inventory_simulator.png)

## 6. Databricks pipeline

The same model runs as a production-style pipeline on Databricks (Free Edition, serverless), using the shared code in `src/`. The notebooks are in `databricks/` and run from a Git folder linked to this repo.

| Notebook | What it does | Output |
|---|---|---|
| `01_ingest_spark` | Loads the raw M5 CSVs into a Unity Catalog volume; Spark reshapes 30k wide sales columns to long format, joins the calendar and prices, and runs data-quality checks | Bronze, silver and gold **Delta tables** in `workspace.retail_forecasting`; row count matches the local pipeline exactly (12,005,815) |
| `02_train_mlflow` | Builds the leakage-safe features, trains LightGBM, scores the final model and baselines on the test month, logs everything to **MLflow** | 4 MLflow runs; model registered in **Unity Catalog** as `foods_demand_forecaster` with alias `champion` |
| `03_batch_forecast` | Loads the `champion` model and forecasts the next 28 days (23 May – 19 Jun 2016) from planned prices and the event calendar | `foods_forecast_item_daily` (402,360 rows = 14,370 item-stores × 28 days) and `foods_forecast_store_dept` |
| `04_create_weekly_job` | Creates a Databricks **Job** with the Python SDK | `retail-demand-weekly-forecast` runs `03_batch_forecast` every Monday at 07:00 UK time |

**Checks:**
- Test WRMSSE on Databricks is **0.858**, against 0.855 locally and 0.890 for the moving average. The total-daily error is 6.6% and the bias is −1.8%.
- The model reloaded from the registry reproduces the logged forecasts exactly.
- A manual run of the scheduled Job succeeded in under 2 minutes.

The model is wrapped as an MLflow `pyfunc` (`src/serving.py`), so the blend with the moving average and the bias calibration are stored with the model. Every consumer gets the same forecast.

| MLflow runs | Unity Catalog model | Weekly Job |
|---|---|---|
| ![MLflow runs](reports/figures/databricks_mlflow_runs.jpg) | ![Model registry](reports/figures/databricks_model_registry.jpg) | ![Weekly job](reports/figures/databricks_weekly_job.jpg) |

## 7. Project structure

```
Retail-Demand-Forecasting/
├── app/                    Streamlit dashboard, aggregated data and chart assets
├── notebooks/              02–08: preparation → EDA → time series → features → models → evaluation → business
├── databricks/             01–04: Spark ingest → MLflow training → batch forecast → weekly Job
├── src/
│   ├── features.py         Leakage-safe feature engineering (direct 28-day setup)
│   ├── evaluation.py       Backtesting, baselines and WRMSSE
│   ├── inventory.py        Replenishment simulation
│   ├── serving.py          MLflow pyfunc wrapper (blend + calibration)
│   └── build_app_data.py   Builds the aggregated files the app uses
├── models/                 Final LightGBM model
├── reports/                Figures, backtest results, final test results, business tables
├── tests/                  App and data smoke tests (pytest)
├── deploy/ec2_deploy.sh    One-command deployment on an EC2 server
├── Dockerfile
└── .github/workflows/ci.yml
```

## 8. Reproduce

```bash
# 1. Install
python3 -m pip install -r requirements.txt

# 2. Data: accept the competition rules on Kaggle, download the files,
#    and unzip calendar.csv, sales_train_evaluation.csv and sell_prices.csv into data/raw/

# 3. Run notebooks 02 → 08 in order (each saves what the next one needs)

# 4. Build the dashboard data and run the app
python3 src/build_app_data.py
python3 -m streamlit run app/streamlit_app.py

# 5. Tests
python3 -m pytest -q tests
```

**Docker**
```bash
docker build -t retail-forecast-app .
docker run -p 8501:8501 retail-forecast-app      # open http://localhost:8501
```

**AWS EC2 (Ubuntu)**
```bash
git clone https://github.com/Ugoddy/Retail-Demand-Forecasting.git
bash Retail-Demand-Forecasting/deploy/ec2_deploy.sh 80
```

**Databricks:** create a Git folder from this repo, upload `calendar.csv`, `sales_train_evaluation.csv` and `sell_prices.csv` (or the zip) to the volume `/Volumes/workspace/retail_forecasting/raw`, then run `databricks/01` → `04` in order.

**CI:** every push runs the tests, builds the Docker image and checks the app's health endpoint.

## 9. Limitations and next steps

- **Sales ≠ demand.** Recorded sales are zero when an item is out of stock, so true demand is understated.
- **Remaining under-forecast on peaks.** Bias calibration (learned on backtests only) reduced test bias from −7.0% to −1.8%, but weekend peaks are still slightly low.
- **Simulation simplifications:** no delivery lead time, case packs or spoilage. The comparison between methods is the reliable part; dollar values are illustrative.
- **Training sample:** models train on a fixed 25% sample of historical rows to fit laptop memory.
- **Next:** horizon-aware features that use the latest days for short horizons; quantile forecasts to set safety stock directly; extending to HOBBIES and HOUSEHOLD.

## Tech stack

Python · pandas · NumPy · statsmodels · scikit-learn · LightGBM · XGBoost · Matplotlib · Plotly · Streamlit · pytest · Docker · GitHub Actions · AWS EC2 · Databricks (PySpark, Delta Lake, MLflow, Unity Catalog, Jobs)

## Author

**Godknows Unula** — Data Scientist | Data Analyst · [GitHub](https://github.com/Ugoddy)
