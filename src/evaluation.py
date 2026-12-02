"""Backtesting utilities: data loading, baselines and forecast metrics.

Metric of record is WRMSSE (weighted root mean squared scaled error), the M5
competition metric, computed at item-store level:
  RMSSE_i = sqrt( mean_val (y - f)^2 / mean_train (y_t - y_{t-1})^2 )
  weight_i = dollar sales of series i over the 28 days before the forecast origin
Values below 1 mean the forecast beats a naive one-step forecast on average.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from features import _to_wide

HORIZON = 28
CATEGORICAL = ["id", "item_id", "dept_id", "store_id", "state_id", "event_type_1"]


def load_model_table(proc: Path) -> pd.DataFrame:
    """Combine the per-store feature files once into a single cached table."""
    cache = proc / "model_table.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frames = [pd.read_parquet(p) for p in sorted(glob.glob(str(proc / "features" / "*.parquet")))]
    for c in CATEGORICAL:
        cats = sorted(set().union(*[set(f[c].cat.categories) for f in frames]))
        for f in frames:
            f[c] = f[c].cat.set_categories(cats)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(cache, index=False)
    return df


def load_training_table(proc: Path, test_start: pd.Timestamp, sample: float = 0.25,
                        n_folds: int = 3, seed: int = 42) -> pd.DataFrame:
    """Laptop-friendly table: a fixed random share of historical rows (flag `in_sample`,
    used for training) plus every row from the backtest and test windows (used for scoring).
    Built once from the full model table and cached."""
    cache = proc / f"model_table_sample{int(sample * 100)}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = load_model_table(proc)
    rng = np.random.default_rng(seed)
    in_sample = rng.random(len(df)) < sample
    eval_start = test_start - pd.Timedelta(days=HORIZON * n_folds)
    keep = in_sample | (df["date"] >= eval_start).to_numpy()
    out = df.loc[keep].reset_index(drop=True)
    out["in_sample"] = in_sample[keep]
    out.to_parquet(cache, index=False)
    return out


def load_history(proc: Path):
    """Wide (days x series) sales and price matrices for the full history."""
    long = pd.read_parquet(proc / "foods_sales_long.parquet",
                           columns=["id", "date", "sales", "sell_price"])
    mats = _to_wide(long, ["sales", "sell_price"])
    return mats["sales"], mats["sell_price"]


def fold_origins(test_start: pd.Timestamp, n_folds: int = 3) -> list[pd.Timestamp]:
    return [test_start - pd.Timedelta(days=HORIZON * k) for k in range(n_folds, 0, -1)]


def scale_and_weights(sales_w: pd.DataFrame, price_w: pd.DataFrame, origin: pd.Timestamp):
    hist = sales_w.loc[: origin - pd.Timedelta(days=1)].to_numpy()
    started = np.maximum.accumulate(np.nan_to_num(hist) > 0, axis=0)
    d2 = np.diff(hist, axis=0) ** 2
    d2[~started[:-1]] = np.nan                      # ignore the period before first sale
    with np.errstate(all="ignore"):
        scale = np.nanmean(d2, axis=0)
    last28 = slice(origin - pd.Timedelta(days=HORIZON), origin - pd.Timedelta(days=1))
    dollars = np.nansum((sales_w.loc[last28] * price_w.loc[last28]).to_numpy(), axis=0)
    return (pd.Series(scale, index=sales_w.columns),
            pd.Series(dollars, index=sales_w.columns))


def baselines(sales_w: pd.DataFrame, origin: pd.Timestamp, rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Simple benchmark forecasts for the validation rows (id, date)."""
    hist = sales_w.loc[: origin - pd.Timedelta(days=1)]
    col = sales_w.columns.get_indexer(rows["id"].astype(str))
    h = (rows["date"] - origin).dt.days.to_numpy()          # 0..27
    last_day = hist.iloc[-1].to_numpy()
    last_week = hist.iloc[-7:].to_numpy()                   # 7 x series
    ma28 = hist.iloc[-28:].mean().to_numpy()
    return {
        "Naive (last day)": np.nan_to_num(last_day[col]),
        "Seasonal naive (last week)": np.nan_to_num(last_week[h % 7, col]),
        "Moving average (28 days)": np.nan_to_num(ma28[col]),
    }


def evaluate(rows: pd.DataFrame, pred: np.ndarray, scale: pd.Series, weights: pd.Series) -> dict:
    """Forecast metrics for one model on one validation window."""
    y = rows["sales"].to_numpy("float64")
    f = np.clip(np.asarray(pred, dtype="float64"), 0, None)
    ids = rows["id"].astype(str).to_numpy()
    err = pd.DataFrame({"id": ids, "se": (y - f) ** 2})
    mse = err.groupby("id")["se"].mean()
    s, w = scale.reindex(mse.index), weights.reindex(mse.index)
    ok = s.notna() & (s > 0) & w.notna()
    rmsse = np.sqrt(mse[ok] / s[ok])
    wn = w[ok] / w[ok].sum()
    daily = pd.DataFrame({"date": rows["date"].to_numpy(), "y": y, "f": f}).groupby("date").sum()
    return {
        "WRMSSE": float((wn * rmsse).sum()),
        "RMSE": float(np.sqrt(np.mean((y - f) ** 2))),
        "MAE": float(np.mean(np.abs(y - f))),
        "Bias_%": float((f.sum() - y.sum()) / y.sum() * 100),
        "Total_daily_MAPE_%": float((np.abs(daily["f"] - daily["y"]) / daily["y"]).mean() * 100),
    }
