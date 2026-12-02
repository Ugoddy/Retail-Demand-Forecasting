"""Smoke tests for the Streamlit app and its data (run with: pytest -q tests)."""
import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
DATA = ROOT / "app" / "data"


def run_app():
    return AppTest.from_file(APP, default_timeout=60).run()


def test_app_data_is_aggregated_only():
    """The app must not ship raw item-level competition data."""
    daily = pd.read_parquet(DATA / "daily_by_store_dept.parquet")
    assert not {"id", "item_id"} & set(daily.columns)
    assert daily.groupby(["store", "dept"]).ngroups == 30
    sim = pd.read_parquet(DATA / "inventory_sim.parquet")
    assert not {"id", "item_id"} & set(sim.columns)


def test_app_starts_without_errors():
    at = run_app()
    assert not at.exception
    assert len(at.metric) >= 8
    assert len(at.tabs) == 5


def test_filters_and_simulator_controls():
    at = run_app()
    at.sidebar.multiselect[1].set_value(["WI_2"]).run()
    [r for r in at.radio if r.label == "Delivery schedule"][0].set_value("Twice weekly (Mon + Thu)").run()
    [s for s in at.select_slider if s.label.startswith("Service target")][0].set_value("99%").run()
    for label in ["Store", "State", "Department", "Forecast week", "Volume tier"]:
        [r for r in at.radio if r.label.startswith("Break down")][0].set_value(label).run()
    assert not at.exception


def test_empty_selection_shows_warning():
    at = run_app()
    at.sidebar.multiselect[2].set_value([]).run()
    assert not at.exception
    assert any("Select at least one" in w.value for w in at.warning)


def test_simulation_matches_reported_headline():
    head = json.loads((DATA / "headline_numbers.json").read_text())
    sim = pd.read_parquet(DATA / "inventory_sim.parquet")
    s = sim[(sim["method"] == "Final model (calibrated)") & (sim["cadence"] == "Weekly (Mon)") & (sim["z"] == 1.65)]
    fill = s["sold"].sum() / s["demand"].sum() * 100
    assert abs(fill - head["fill_rate_final_pct"]) < 0.05
