"""Inventory replenishment simulation shared by Phase 8 and the app data builder.

Policy: order-up-to on fixed delivery days. At each delivery, stock is topped up to
(forecast demand until the next delivery) + z * daily_error * sqrt(days covered).
Unsold stock carries over; unmet demand is lost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 28
CADENCES = {
    "Weekly (Mon)": [(w * 7, 7) for w in range(4)],
    "Twice weekly (Mon + Thu)": [(w * 7 + o, l) for w in range(4) for o, l in [(0, 3), (3, 4)]],
}
Z_LEVELS = {0.0: "50%", 0.5: "69%", 1.0: "84%", 1.28: "90%", 1.65: "95%", 2.05: "98%", 2.33: "99%"}


def ma28(sales_w: pd.DataFrame, origin: pd.Timestamp, cols, n=HORIZON) -> np.ndarray:
    m = sales_w.loc[origin - pd.Timedelta(days=28): origin - pd.Timedelta(days=1), cols].mean().to_numpy()
    return np.tile(np.nan_to_num(m), (n, 1))


def seasonal_naive(sales_w: pd.DataFrame, origin: pd.Timestamp, cols, n=HORIZON) -> np.ndarray:
    last7 = sales_w.loc[origin - pd.Timedelta(days=7): origin - pd.Timedelta(days=1), cols].to_numpy()
    return np.nan_to_num(last7[np.arange(n) % 7])


def simulate_series(D, F, sig, P, z=1.65, cycles=CADENCES["Weekly (Mon)"]) -> dict[str, np.ndarray]:
    """Run the policy; return per-series totals (arrays of length n_series)."""
    n_days, n = D.shape
    inv = np.zeros(n)
    sold = np.zeros((n_days, n)); lost = np.zeros((n_days, n)); stock = np.zeros((n_days, n))
    for start, length in cycles:
        days = slice(start, start + length)
        target = np.ceil(np.nansum(F[days], axis=0) + z * sig * np.sqrt(length))
        inv = inv + np.maximum(target - inv, 0)
        for d in range(start, start + length):
            dem = np.nan_to_num(D[d])
            s = np.minimum(inv, dem); sold[d] = s; lost[d] = dem - s; inv = inv - s; stock[d] = inv
    price = np.nan_to_num(P, nan=float(np.nanmedian(P)))
    return {
        "demand": np.nansum(D, axis=0), "sold": sold.sum(0), "lost_units": lost.sum(0),
        "lost_usd": (lost * price).sum(0), "avg_stock_usd": (stock * price).mean(0),
        "stockout_days": (lost > 0).sum(0), "item_days": np.full(n, n_days),
    }
