"""Feature engineering for the Retail Sales & Demand Forecasting project.

Direct multi-horizon setup: one model forecasts all 28 days ahead, so every
sales-based feature only uses information from at least HORIZON (28) days
before the row's date. Calendar and price features use values that are known
in advance (event calendar, SNAP schedule, planned shelf prices).

Features are computed on wide matrices (rows = days, columns = item-store
series), which is fast and memory-friendly, then gathered into a long table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 28
LAGS = [28, 35, 42, 49, 364]
ROLL_WINDOWS = [7, 14, 28, 56, 112]
ID_COLS = ["item_id", "dept_id", "store_id", "state_id"]

FEATURES = (
    ID_COLS
    + ["wday", "month", "day_of_month", "week_of_year", "is_weekend", "snap",
       "event_type_1", "is_event", "days_to_event", "days_since_event"]
    + [f"lag_{l}" for l in LAGS]
    + ["same_weekday_mean_4w"]
    + [f"rmean_{w}" for w in ROLL_WINDOWS]
    + ["rstd_28", "zero_share_28", "days_since_sale", "series_mean"]
    + ["sell_price", "price_norm", "price_change_1w", "price_rel_dept"]
)
TARGET = "sales"


def _calendar_features(calendar: pd.DataFrame) -> pd.DataFrame:
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal.set_index("date").sort_index()
    out = pd.DataFrame(index=cal.index)
    out["wday"] = cal["wday"].astype("int8")
    out["month"] = cal["month"].astype("int8")
    out["day_of_month"] = cal.index.day.astype("int8")
    out["week_of_year"] = cal.index.isocalendar().week.astype("int8").to_numpy()
    out["is_weekend"] = (cal.index.dayofweek >= 5).astype("int8")
    out["event_type_1"] = cal["event_type_1"].fillna("None")
    is_event = cal["event_name_1"].notna().to_numpy()
    out["is_event"] = is_event.astype("int8")

    # Days to the next event / since the last event (events are known in advance)
    pos = np.arange(len(cal), dtype=float)
    ev_pos = np.where(is_event, pos, np.nan)
    last_ev = pd.Series(ev_pos).ffill().to_numpy()
    next_ev = pd.Series(ev_pos).bfill().to_numpy()
    out["days_since_event"] = np.clip(np.nan_to_num(pos - last_ev, nan=30), 0, 30).astype("int8")
    out["days_to_event"] = np.clip(np.nan_to_num(next_ev - pos, nan=30), 0, 30).astype("int8")
    for s in ["CA", "TX", "WI"]:
        out[f"snap_{s}"] = cal[f"snap_{s}"].astype("int8")
    return out


def _to_wide(df: pd.DataFrame, cols: list[str]):
    """Fast pivot to (days x series) matrices using integer codes instead of pandas.pivot."""
    ids = df["id"].astype("category").cat.remove_unused_categories()
    id_codes = ids.cat.codes.to_numpy()
    id_index = pd.Index(ids.cat.categories.astype(str))
    dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    day_codes = ((df["date"] - dates[0]).dt.days).to_numpy()
    mats = {}
    for c in cols:
        arr = np.full((len(dates), len(id_index)), np.nan, dtype="float32")
        arr[day_codes, id_codes] = df[c].to_numpy(dtype="float32")
        mats[c] = pd.DataFrame(arr, index=dates, columns=id_index)
    return mats


def build_features(long_df: pd.DataFrame, calendar: pd.DataFrame,
                   start_date: str = "2015-01-01") -> pd.DataFrame:
    """Return a modelling table with one row per series per day from start_date.

    long_df: output of Phase 2 (id, item/dept/store/state ids, date, sales,
             sell_price, is_test). Rows before an item was stocked are absent.
    """
    df = long_df[["id", "date", "sales", "sell_price", "is_test"] + ID_COLS]
    test_start = df.loc[df["is_test"] == 1, "date"].min()

    wide = _to_wide(df, ["sales", "sell_price"])
    sales_w, price_w = wide["sales"], wide["sell_price"]
    dates, ids = sales_w.index, sales_w.columns

    observed = sales_w.notna().to_numpy()            # item stocked that day
    xmas = (dates.month == 12) & (dates.day == 25)    # stores closed

    # History used for features: Christmas treated as missing, not as zero demand
    hist = sales_w.copy()
    hist.loc[xmas] = np.nan
    lagged = hist.shift(HORIZON)                      # nothing newer than t-28

    # Rows to output
    keep = observed & (dates >= pd.Timestamp(start_date))[:, None] & ~xmas[:, None]
    ti, ni = np.nonzero(keep)
    out = pd.DataFrame({
        "id": pd.Categorical.from_codes(ni, categories=ids),
        "date": dates[ti],
        TARGET: sales_w.to_numpy()[ti, ni].astype("int16"),
    })
    out["is_test"] = (out["date"] >= test_start).astype("int8") if pd.notna(test_start) else np.int8(0)

    def take(wide) -> np.ndarray:
        arr = wide.to_numpy() if hasattr(wide, "to_numpy") else wide
        return arr[ti, ni].astype("float32")

    # Static IDs
    meta = df.drop_duplicates("id").assign(id=lambda d: d["id"].astype(str)).set_index("id")[ID_COLS].reindex(ids)
    for c in ID_COLS:
        cat = pd.Categorical(meta[c].astype(str))
        out[c] = pd.Categorical.from_codes(cat.codes[ni], categories=cat.categories)

    # Calendar
    cal = _calendar_features(calendar).reindex(dates)
    for c in ["wday", "month", "day_of_month", "week_of_year", "is_weekend",
              "is_event", "days_to_event", "days_since_event"]:
        out[c] = cal[c].to_numpy()[ti]
    ev = pd.Categorical(cal["event_type_1"].fillna("None"))
    out["event_type_1"] = pd.Categorical.from_codes(ev.codes[ti], categories=ev.categories)
    snap = np.zeros(len(out), dtype="int8")
    state_codes = out["state_id"].cat.codes.to_numpy()
    for k, st in enumerate(out["state_id"].cat.categories):
        m = state_codes == k
        snap[m] = cal[f"snap_{st}"].to_numpy()[ti[m]]
    out["snap"] = snap

    # Lags (all >= 28 days)
    for l in LAGS:
        out[f"lag_{l}"] = take(hist.shift(l))
    out["same_weekday_mean_4w"] = np.nanmean(
        np.stack([out[f"lag_{l}"].to_numpy() for l in [28, 35, 42, 49]]), axis=0).astype("float32")

    # Rolling statistics on the window that ends 28 days before the row's date
    for w in ROLL_WINDOWS:
        out[f"rmean_{w}"] = take(lagged.rolling(w, min_periods=max(1, w // 2)).mean())
    out["rstd_28"] = take(lagged.rolling(28, min_periods=14).std())
    is_zero = (lagged == 0).astype("float32").where(lagged.notna())
    out["zero_share_28"] = take(is_zero.rolling(28, min_periods=14).mean())
    out["series_mean"] = take(lagged.expanding(min_periods=14).mean())

    # Days since the last sale, as known 28 days before the row's date
    pos = np.arange(len(dates), dtype="float32")[:, None]
    sale_pos = np.where(hist.to_numpy() > 0, pos, np.nan)
    last_sale = pd.DataFrame(sale_pos).ffill().to_numpy()
    days_since = pd.DataFrame(pos - last_sale).shift(HORIZON).to_numpy() + HORIZON
    out["days_since_sale"] = days_since[ti, ni].astype("float32")

    # Prices (shelf prices are planned in advance, so the current week is allowed)
    out["sell_price"] = take(price_w)
    out["price_norm"] = take(price_w / price_w.expanding().max())
    out["price_change_1w"] = take(price_w / price_w.shift(7) - 1)
    dept_mean = out.groupby(["date", "store_id", "dept_id"], observed=True)["sell_price"].transform("mean")
    out["price_rel_dept"] = (out["sell_price"] / dept_mean).astype("float32")

    return out[["id", "date", "is_test", TARGET] + FEATURES]
