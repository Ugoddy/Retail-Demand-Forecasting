"""Build the small, aggregated data files used by the Streamlit app.

Run from the project root:  python src/build_app_data.py

Only aggregated results and model outputs are written to app/data/ (daily totals by
store and department, accuracy tables, simulation summaries). No raw item-level
competition data is copied, so the app can be shared publicly.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from evaluation import load_history, fold_origins, HORIZON  # noqa: E402
from features import _to_wide  # noqa: E402
from inventory import CADENCES, Z_LEVELS, ma28, seasonal_naive, simulate_series  # noqa: E402

PROC, BT, FIN, BUS = (ROOT / p for p in ["data/processed", "reports/backtest", "reports/final", "reports/business"])
APP = ROOT / "app"; DATA = APP / "data"; ASSETS = APP / "assets"
DATA.mkdir(parents=True, exist_ok=True); ASSETS.mkdir(parents=True, exist_ok=True)


def main():
    sel = json.loads((BT / "model_selection.json").read_text())
    cfg = json.loads((PROC / "feature_config.json").read_text())
    head = json.loads((BUS / "headline_numbers.json").read_text())
    test_start = pd.Timestamp(cfg["test_start"])
    w_lgb = sel["blend"]["LightGBM"] if sel["blend"] else 1.0

    sales_w, price_w = load_history(PROC)
    test = pd.read_parquet(FIN / "test_forecasts.parquet")
    tw = _to_wide(test, ["sales", "forecast"])
    ids, tdates = tw["sales"].columns, tw["sales"].index
    D = tw["sales"].to_numpy()
    P = price_w.reindex(index=tdates, columns=ids).to_numpy()

    meta = pd.DataFrame({"id": ids})
    meta["store"] = meta["id"].str.extract(r"_((?:CA|TX|WI)_\d)_")[0]
    meta["state"] = meta["store"].str[:2]
    meta["dept"] = meta["id"].str.extract(r"^(FOODS_\d)")[0]

    F = {
        "Final model (calibrated)": tw["forecast"].to_numpy() * head["calibration_factor"],
        "Final model": tw["forecast"].to_numpy(),
        "Moving average (28 days)": ma28(sales_w, test_start, ids),
        "Seasonal naive (last week)": seasonal_naive(sales_w, test_start, ids),
    }

    # Backtest error size per series and method (used for safety stock)
    resid = {m: [] for m in F}
    for k, origin in enumerate(fold_origins(test_start), 1):
        p = pd.read_parquet(BT / f"pred_LightGBM_{sel['feature_version']}_fold{k}.parquet")
        lw = np.clip(_to_wide(p, ["pred"])["pred"].reindex(columns=ids).to_numpy(), 0, None)
        actual = sales_w.reindex(index=pd.date_range(origin, periods=HORIZON), columns=ids).to_numpy()
        ma, sn = ma28(sales_w, origin, ids), seasonal_naive(sales_w, origin, ids)
        blend = w_lgb * lw + (1 - w_lgb) * ma
        for m, f in [("Final model", blend), ("Final model (calibrated)", blend * head["calibration_factor"]),
                     ("Moving average (28 days)", ma), ("Seasonal naive (last week)", sn)]:
            resid[m].append(actual - f)
    sigma = {}
    for m, r in resid.items():
        s = np.nanstd(np.vstack(r), axis=0)
        sigma[m] = np.where(np.isnan(s), np.nanmedian(s), s)
    sigma["Final model (calibrated)"] = sigma["Final model"]   # same error size as Phase 8

    # 1) Daily totals by store x department: 112 days of history + the 28-day test window
    groups = meta.groupby(["store", "state", "dept"]).indices
    hist_dates = pd.date_range(test_start - pd.Timedelta(days=112), test_start - pd.Timedelta(days=1))
    H = sales_w.reindex(index=hist_dates, columns=ids).to_numpy()
    rows = []
    for (store, state, dept), idx in groups.items():
        for i, d in enumerate(hist_dates):
            rows.append({"date": d, "store": store, "state": state, "dept": dept, "period": "History",
                         "actual": np.nansum(H[i, idx])})
        for i, d in enumerate(tdates):
            r = {"date": d, "store": store, "state": state, "dept": dept, "period": "Test window",
                 "actual": np.nansum(D[i, idx])}
            for m, f in F.items():
                r[m] = float(np.nansum(f[i, idx]))
            rows.append(r)
    pd.DataFrame(rows).to_parquet(DATA / "daily_by_store_dept.parquet", index=False)

    # 2) Inventory simulation grid: method x cadence x service level, summed by store x dept
    sim_rows = []
    for m in ["Final model (calibrated)", "Moving average (28 days)", "Seasonal naive (last week)"]:
        for cad, cycles in CADENCES.items():
            for z, label in Z_LEVELS.items():
                r = simulate_series(D, F[m], sigma[m], P, z, cycles)
                tbl = pd.DataFrame(r).assign(store=meta["store"], state=meta["state"], dept=meta["dept"])
                agg = tbl.groupby(["store", "state", "dept"], as_index=False).sum(numeric_only=True)
                agg["method"], agg["cadence"], agg["z"], agg["service_target"] = m, cad, z, label
                sim_rows.append(agg)
        print(f"Simulated {m}", flush=True)
    pd.concat(sim_rows, ignore_index=True).to_parquet(DATA / "inventory_sim.parquet", index=False)

    # 3) Accuracy tables, importance, headline numbers, selected charts
    for f in ["backtest_summary.csv", "backtest_by_fold.csv"]:
        shutil.copy(BT / f, DATA / f)
    for f in ["overall.csv", "by_state.csv", "by_store.csv", "by_dept.csv", "by_forecast_week.csv",
              "by_volume_tier.csv", "final_metrics.json"]:
        shutil.copy(FIN / f, DATA / f)
    shutil.copy(BUS / "headline_numbers.json", DATA / "headline_numbers.json")
    shutil.copy(BUS / "delivery_cadence.csv", DATA / "delivery_cadence.csv")
    imp = pd.concat([pd.read_csv(BT / f"importance_LightGBM_{sel['feature_version']}_fold{k}.csv", index_col=0).iloc[:, 0]
                     for k in (1, 2, 3)], axis=1).mean(axis=1)
    (imp / imp.sum()).rename("share").to_csv(DATA / "feature_importance.csv")
    (DATA / "model_info.json").write_text(json.dumps(
        {k: sel[k] for k in ["selected_model", "wrmsse_mean", "best_baseline", "baseline_wrmsse_mean",
                             "feature_version", "dropped_features", "train_sample"]} | {"n_features": len(sel["features"])},
        indent=2))
    for f in ["02_sales_by_state.png", "03_day_of_week.png", "05_snap_effect.png", "06_events.png",
              "08_demand_patterns.png", "10_stl_decomposition.png", "12_feature_memory.png"]:
        src = ROOT / "reports/figures" / f
        if src.exists():
            shutil.copy(src, ASSETS / f)
    print("App data written to", DATA)


if __name__ == "__main__":
    main()
