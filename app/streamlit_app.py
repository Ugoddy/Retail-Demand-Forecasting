"""Retail Sales & Demand Forecasting — interactive dashboard.

Run locally from the project root:
    streamlit run app/streamlit_app.py

The app reads only the small aggregated files in app/data (built by
src/build_app_data.py), so it starts fast and contains no raw item-level data.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA, ASSETS = APP_DIR / "data", APP_DIR / "assets"

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="📦", layout="wide")

COLORS = {
    "Actual": "#222222",
    "Final model (calibrated)": "#257de0",
    "Final model": "#7fb3ef",
    "Moving average (28 days)": "#9c9c9c",
    "Seasonal naive (last week)": "#f47230",
}
FORECASTS = ["Final model (calibrated)", "Final model", "Moving average (28 days)", "Seasonal naive (last week)"]
SIM_METHODS = ["Final model (calibrated)", "Moving average (28 days)", "Seasonal naive (last week)"]


# ---------- data ----------
@st.cache_data
def load():
    j = lambda f: json.loads((DATA / f).read_text())
    return {
        "daily": pd.read_parquet(DATA / "daily_by_store_dept.parquet"),
        "sim": pd.read_parquet(DATA / "inventory_sim.parquet"),
        "bt_summary": pd.read_csv(DATA / "backtest_summary.csv", index_col=0),
        "bt_fold": pd.read_csv(DATA / "backtest_by_fold.csv"),
        "overall": pd.read_csv(DATA / "overall.csv", index_col=0),
        "by_store": pd.read_csv(DATA / "by_store.csv", index_col=0),
        "by_state": pd.read_csv(DATA / "by_state.csv", index_col=0),
        "by_dept": pd.read_csv(DATA / "by_dept.csv", index_col=0),
        "by_week": pd.read_csv(DATA / "by_forecast_week.csv", index_col=0),
        "by_tier": pd.read_csv(DATA / "by_volume_tier.csv", index_col=0),
        "importance": pd.read_csv(DATA / "feature_importance.csv", index_col=0)["share"],
        "final": j("final_metrics.json"), "head": j("headline_numbers.json"), "info": j("model_info.json"),
    }


d = load()
daily, sim, head, final, info = d["daily"], d["sim"], d["head"], d["final"], d["info"]


def style(fig, height=380, ytitle=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=90, b=10), hovermode="x unified",
                      title=dict(y=0.97, yanchor="top", x=0, xanchor="left", font=dict(size=16)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
                      plot_bgcolor="white", yaxis_title=ytitle)
    fig.update_xaxes(showgrid=False, linecolor="#bbbbbb")
    fig.update_yaxes(gridcolor="#ececec", zeroline=False)
    return fig


def daily_chart(frame, methods, title, height=400):
    g = frame.groupby(["date", "period"], as_index=False)[["actual"] + FORECASTS].sum(min_count=1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["date"], y=g["actual"], name="Actual", line=dict(color=COLORS["Actual"], width=2),
                             hovertemplate="%{y:,.0f}"))
    test = g[g["period"] == "Test window"]
    for m in methods:
        dash = "dash" if m in ("Moving average (28 days)", "Seasonal naive (last week)") else "solid"
        fig.add_trace(go.Scatter(x=test["date"], y=test[m], name=m, hovertemplate="%{y:,.0f}",
                                 line=dict(color=COLORS[m], width=2, dash=dash)))
    if len(test):
        fig.add_vrect(x0=test["date"].min(), x1=test["date"].max(), fillcolor="#257de0", opacity=0.05, line_width=0,
                      annotation_text="Forecast window", annotation_position="top left")
    fig.update_layout(title=title)
    return style(fig, height, "Units sold per day")


# ---------- sidebar filters ----------
st.sidebar.title("📦 Filters")
states = st.sidebar.multiselect("State", sorted(daily["state"].unique()), default=sorted(daily["state"].unique()))
store_opts = sorted(daily.loc[daily["state"].isin(states), "store"].unique())
stores = st.sidebar.multiselect("Store", store_opts, default=store_opts)
depts = st.sidebar.multiselect("Department", sorted(daily["dept"].unique()), default=sorted(daily["dept"].unique()))
if not (stores and depts):
    st.warning("Select at least one store and one department.")
    st.stop()
sel_daily = daily[daily["store"].isin(stores) & daily["dept"].isin(depts)]
sel_sim = sim[sim["store"].isin(stores) & sim["dept"].isin(depts)]
scope = "All 10 stores, all FOODS" if len(stores) == 10 and len(depts) == 3 else f"{len(stores)} store(s) · {', '.join(depts)}"
st.sidebar.caption(f"Showing: **{scope}**")
st.sidebar.divider()
st.sidebar.markdown(
    "**Data:** M5 Forecasting (Walmart), FOODS category, 10 stores in CA, TX and WI.  \n"
    "**Forecast window:** 25 Apr – 22 May 2016, never seen during training.  \n"
    "The app holds only aggregated results, no raw item-level sales.")

# ---------- header ----------
st.title("Retail Sales & Demand Forecasting")
st.markdown("Forecasting **28 days** of daily FOODS sales for **14,370 item-store combinations** to improve "
            "inventory planning: fewer stock shortages, less overstock.")

tab_over, tab_fc, tab_models, tab_inv, tab_ins = st.tabs(
    ["Overview", "Forecast explorer", "Model comparison", "Inventory simulator", "Insights & recommendations"])

# ---------- Overview ----------
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast accuracy (WRMSSE)", f"{final['wrmsse']:.3f}",
              f"{-final['wrmsse_improvement_vs_ma28']:.1%} vs 28-day average", delta_color="inverse",
              help="M5 competition metric; lower is better. Measured once on the untouched test window.")
    c2.metric("Error on total daily sales", f"{final['total_daily_mape_pct']:.1f}%",
              f"{final['total_daily_mape_pct'] - final['ma28_total_daily_mape_pct']:.1f} pts vs 28-day average",
              delta_color="inverse")
    c3.metric("Lost sales (simulated, 4 weeks)", f"${head['lost_sales_final_usd'] / 1000:,.0f}k",
              f"-{head['lost_sales_reduction_pct']:.1f}% vs 28-day average", delta_color="inverse",
              help="Weekly ordering at a 95% service target, same stock level.")
    c4.metric("Stock held, 2 deliveries/week", f"${head['twice_weekly_avg_stock_usd'] / 1000:,.0f}k",
              f"{head['twice_weekly_stock_change_pct']:.0f}% vs weekly", delta_color="inverse",
              help="Same service level, average stock on hand across 10 stores.")

    st.plotly_chart(daily_chart(daily, ["Final model (calibrated)", "Moving average (28 days)"],
                                "Total daily FOODS units — 16 weeks of history and the 28-day forecast"),
                    width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("How it works")
        st.markdown(f"""
1. **Data:** 5 years of daily Walmart sales, prices, events and SNAP benefit days (M5).
2. **Features:** {info['n_features']} features — calendar, SNAP, events, prices, and rolling sales statistics that only use data at least 28 days old (no leakage).
3. **Model:** **{info['selected_model']}** — LightGBM (Tweedie loss) blended 50/50 with a 28-day moving average, bias-calibrated using backtests.
4. **Validation:** 3 rolling 28-day backtests, then one final score on an untouched month.
5. **Business test:** simulated weekly replenishment for every item in every store.
""")
    with b:
        st.subheader("Headline results")
        st.markdown(f"""
- Beat the 28-day average in **every store, state, department and forecast week**.
- **{head['lost_sales_reduction_pct']:.0f}% fewer lost sales** at the same stock level (fill rate {head['fill_rate_final_pct']:.1f}% vs {head['fill_rate_ma28_pct']:.1f}%).
- Matching the old method's service needs **{head['stock_saving_at_equal_service_pct']:.0f}% less stock**.
- Twice-weekly deliveries keep service and cut stock held by **{abs(head['twice_weekly_stock_change_pct']):.0f}%**.
- Bias calibration (learned on backtests only) cut test-window bias from −7.0% to **−1.8%**.
- Remaining limitation: weekend peaks are still slightly under-forecast.
""")

# ---------- Forecast explorer ----------
with tab_fc:
    st.markdown(f"Daily units for **{scope}**. Use the sidebar to pick states, stores and departments.")
    methods = st.multiselect("Forecasts to show", FORECASTS, default=["Final model (calibrated)", "Moving average (28 days)"])
    st.plotly_chart(daily_chart(sel_daily, methods, "Actual vs forecast"), width="stretch")

    test = sel_daily[sel_daily["period"] == "Test window"].groupby("date")[["actual"] + FORECASTS].sum()
    rows = []
    for m in FORECASTS:
        err = (test[m] - test["actual"])
        rows.append({"Forecast": m,
                     "Error on daily totals (MAPE %)": (err.abs() / test["actual"]).mean() * 100,
                     "Bias %": err.sum() / test["actual"].sum() * 100,
                     "Forecast units": test[m].sum(), "Actual units": test["actual"].sum()})
    t = pd.DataFrame(rows).set_index("Forecast")
    st.markdown("**Accuracy for this selection (28-day window)**")
    st.dataframe(t.style.format({"Error on daily totals (MAPE %)": "{:.1f}", "Bias %": "{:+.1f}",
                                 "Forecast units": "{:,.0f}", "Actual units": "{:,.0f}"}), width="stretch")
    st.caption("Bias below zero means the forecast was too low (risk of stockouts); above zero means too high (risk of overstock).")

# ---------- Model comparison ----------
with tab_models:
    st.markdown("Every model was trained only on data before each 28-day window and forecast all 28 days in one go. "
                "**WRMSSE** is the M5 competition metric: lower is better, and items are weighted by dollar sales.")
    a, b = st.columns([3, 2])
    with a:
        bt = d["bt_summary"].sort_values("WRMSSE", ascending=False)
        ml = {"LightGBM", "XGBoost", info["selected_model"]}
        fig = go.Figure(go.Bar(x=bt["WRMSSE"], y=bt.index, orientation="h",
                               marker_color=["#257de0" if m in ml else "#9c9c9c" for m in bt.index],
                               text=[f"{v:.3f}" for v in bt["WRMSSE"]], textposition="outside",
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_layout(title="Backtests: average WRMSSE over 3 rolling windows")
        fig.update_xaxes(range=[0, bt["WRMSSE"].max() * 1.15])
        st.plotly_chart(style(fig, 360), width="stretch")
    with b:
        imp = d["importance"].sort_values().tail(12)
        fig = go.Figure(go.Bar(x=imp.values * 100, y=imp.index, orientation="h", marker_color="#257de0",
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.update_layout(title="What drives the LightGBM model (share of gain)")
        fig.update_xaxes(ticksuffix="%")
        st.plotly_chart(style(fig, 360), width="stretch")

    st.subheader("Final test window (scored once)")
    ov = d["overall"][["WRMSSE", "Backtest WRMSSE", "MAE", "Bias_%", "Total_daily_MAPE_%"]]
    st.dataframe(ov.rename(columns={"Bias_%": "Bias %", "Total_daily_MAPE_%": "Error on daily totals %"})
                 .style.format("{:.3f}"), width="stretch")

    breakdown = st.radio("Break down test accuracy by", ["Store", "State", "Department", "Forecast week", "Volume tier"],
                         horizontal=True)
    tbl = {"Store": d["by_store"], "State": d["by_state"], "Department": d["by_dept"],
           "Forecast week": d["by_week"], "Volume tier": d["by_tier"]}[breakdown]
    fig = go.Figure([go.Bar(name="28-day average", x=tbl.index, y=tbl["MA28 WRMSSE"], marker_color="#9c9c9c"),
                     go.Bar(name="Final model", x=tbl.index, y=tbl["WRMSSE"], marker_color="#257de0")])
    fig.update_layout(barmode="group", title=f"WRMSSE by {breakdown.lower()} (lower is better)")
    st.plotly_chart(style(fig, 340), width="stretch")
    with st.expander("Backtest results by window"):
        st.dataframe(d["bt_fold"].pivot(index="model", columns="fold", values="WRMSSE")
                     .add_prefix("Window ").style.format("{:.3f}"), width="stretch")
    st.caption(f"Feature set {info['feature_version']}: dropped {', '.join(info['dropped_features'])} after the first "
               "version under-forecast by ~9% (they let the model memorise 2015 sales levels).")

# ---------- Inventory simulator ----------
with tab_inv:
    st.markdown("Replays the forecast month as if every store had ordered stock using each method. "
                "At each delivery, stock is topped up to **forecast demand until the next delivery + safety stock**. "
                "Unsold stock carries over; demand that can't be met is lost.")
    a, b = st.columns(2)
    target = a.select_slider("Service target (safety stock level)",
                             options=sorted(sim["service_target"].unique(), key=lambda s: int(s[:-1])), value="95%")
    cadence = b.radio("Delivery schedule", list(sim["cadence"].unique()), horizontal=True)

    agg = (sel_sim.groupby(["method", "cadence", "z", "service_target"], as_index=False)
           [["demand", "sold", "lost_units", "lost_usd", "avg_stock_usd", "stockout_days", "item_days"]].sum())
    agg["fill_rate"] = agg["sold"] / agg["demand"] * 100
    agg["stockout_rate"] = agg["stockout_days"] / agg["item_days"] * 100
    cur = agg[(agg["cadence"] == cadence) & (agg["service_target"] == target)].set_index("method")

    f, m = cur.loc["Final model (calibrated)"], cur.loc["Moving average (28 days)"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Fill rate (demand served)", f"{f['fill_rate']:.1f}%", f"{f['fill_rate'] - m['fill_rate']:+.1f} pts vs 28-day avg")
    k2.metric("Stockout item-days", f"{f['stockout_rate']:.2f}%", f"{f['stockout_rate'] - m['stockout_rate']:+.2f} pts",
              delta_color="inverse")
    k3.metric("Lost sales", f"${f['lost_usd']:,.0f}", f"{(f['lost_usd'] / m['lost_usd'] - 1) * 100:+.1f}%",
              delta_color="inverse")
    k4.metric("Average stock held", f"${f['avg_stock_usd']:,.0f}", f"{(f['avg_stock_usd'] / m['avg_stock_usd'] - 1) * 100:+.1f}%",
              delta_color="inverse")
    st.caption(f"Final model vs the 28-day-average rule for **{scope}**, {cadence.lower()}, {target} service target.")

    fig = go.Figure()
    for meth in SIM_METHODS:
        c = agg[(agg["method"] == meth) & (agg["cadence"] == cadence)].sort_values("z")
        fig.add_trace(go.Scatter(x=c["avg_stock_usd"] / 1000, y=c["fill_rate"], mode="lines+markers", name=meth,
                                 line=dict(color=COLORS[meth], width=2), marker=dict(size=8),
                                 customdata=c[["service_target", "lost_usd"]],
                                 hovertemplate="Target %{customdata[0]}<br>Stock $%{x:,.0f}k<br>"
                                               "Fill rate %{y:.1f}%<br>Lost sales $%{customdata[1]:,.0f}<extra>" + meth + "</extra>"))
        p = c[c["service_target"] == target]
        fig.add_trace(go.Scatter(x=p["avg_stock_usd"] / 1000, y=p["fill_rate"], mode="markers", showlegend=False,
                                 marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color="#222222", width=2)),
                                 hoverinfo="skip"))
    fig.update_layout(title="Service vs stock held — higher and further left is better (rings = selected target)",
                      hovermode="closest")
    fig.update_xaxes(title="Average stock held ($ thousands)")
    fig.update_yaxes(title="Fill rate (%)")
    st.plotly_chart(style(fig, 420), width="stretch")

    show = cur[["fill_rate", "stockout_rate", "lost_units", "lost_usd", "avg_stock_usd"]].rename(columns={
        "fill_rate": "Fill rate %", "stockout_rate": "Stockout item-days %", "lost_units": "Lost units",
        "lost_usd": "Lost sales $", "avg_stock_usd": "Average stock $"})
    st.dataframe(show.style.format({"Fill rate %": "{:.2f}", "Stockout item-days %": "{:.2f}", "Lost units": "{:,.0f}",
                                    "Lost sales $": "${:,.0f}", "Average stock $": "${:,.0f}"}), width="stretch")
    st.caption("Assumptions: actual sales used as demand; no delivery lead time, case packs or spoilage; real weekly shelf prices. "
               "Safety stock uses each method's error size from the backtests only. Dollar values are illustrative; "
               "the comparison between methods is the point.")

# ---------- Insights ----------
with tab_ins:
    st.subheader("What drives FOODS demand")
    a, b = st.columns(2)
    with a:
        st.markdown("""
- **Weekends:** Saturday and Sunday sell ~30% more than weekdays — the most stable pattern in the data.
- **SNAP benefit days** lift food sales: Wisconsin +29%, Texas +14%, California +9%.
- **Holidays:** Labor Day ≈ +22%, Thanksgiving ≈ −21%; stores close on Christmas Day.
- **Sporadic demand:** only ~10% of item-stores sell smoothly; ~87% sell intermittently.
- **Concentration:** FOODS_3 is ~71% of units; the top 20% of item-stores deliver ~66% of units.
""")
    with b:
        if (ASSETS / "03_day_of_week.png").exists():
            st.image(str(ASSETS / "03_day_of_week.png"), width="stretch")
    c1, c2 = st.columns(2)
    for col, img in [(c1, "05_snap_effect.png"), (c2, "06_events.png")]:
        if (ASSETS / img).exists():
            col.image(str(ASSETS / img), width="stretch")

    st.subheader("Recommendations")
    st.markdown(f"""
1. **Switch replenishment to the calibrated forecast** — about {head['lost_sales_reduction_pct']:.0f}% fewer lost sales at the same stock.
2. **Deliver FOODS twice a week** (e.g. Monday + Thursday) — same service with ~{abs(head['twice_weekly_stock_change_pct']):.0f}% less stock on hand, less spoilage risk.
3. **Weekend-aware safety stock** — most lost demand falls on Friday to Sunday.
4. **SNAP-calendar stocking** in Wisconsin and Texas ahead of benefit days.
5. **Event playbook** — build stock before Labor Day and Memorial Day; cut orders before Thanksgiving and Christmas.
6. **Segment the policy** — forecast-driven ordering for the top 20% of items; simple min/max rules for slow sellers; review FOODS_1 (highest lost demand).
7. **Monitor monthly** — recalibrate when bias drifts beyond ±3%.
""")
    with st.expander("More analysis charts"):
        for img in ["02_sales_by_state.png", "08_demand_patterns.png", "10_stl_decomposition.png", "12_feature_memory.png"]:
            if (ASSETS / img).exists():
                st.image(str(ASSETS / img), width="stretch")

st.divider()
st.caption("Built with Python, pandas, LightGBM, XGBoost, Plotly and Streamlit · Data: M5 Forecasting – Accuracy (Kaggle), "
           "used under its non-commercial terms; only aggregated results are shown.")
