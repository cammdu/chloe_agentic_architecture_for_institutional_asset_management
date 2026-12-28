"""Tests for regime_model/phase_probs.py: the macro-only PR15 regime that drives the notebook's TAA regime signal.

Run with:  pytest tests/test_regime_phase_probs.py -q
No network access or API keys are needed: the probabilities come from the file committed in the repo.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent_tactical_allocation as taa  # noqa: E402
from regime_model import phase_probs as pp  # noqa: E402


@pytest.fixture(scope="module")
def config():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_snapshot_has_every_model_with_four_separate_phases():
    for model in pp.MODELS:
        probs, info = pp.load_phase_probabilities(model, 0, [pp.SNAPSHOT])
        assert list(probs.columns) == ["Recovery", "Expansion", "Late-cycle", "Recession"]
        assert ((probs.sum(axis=1) - 1).abs() < 1e-9).all()
        assert (probs >= 0).all().all()
        assert info["last_month"] >= "2026-11-30"


def test_default_is_corrected_pr15_and_rule_out_has_no_outlook():
    frame, info = pp.regime_frame(paths=[pp.SNAPSHOT])
    assert info["model"] == "pr15_corrected" and "macro-only" in info["name"]
    assert "yield curve" in info["inputs"]
    assert list(frame.columns) == ["regime", "p_Recovery", "p_Expansion", "p_Late-cycle", "p_Recession"]
    assert (frame["regime"] == frame.drop(columns="regime").idxmax(axis=1).str[2:]).all()
    assert info["three_months_ahead"] is not None
    _, ro = pp.regime_frame("rule_out", paths=[pp.SNAPSHOT])
    assert ro["three_months_ahead"] is None


def test_unknown_model_is_refused():
    with pytest.raises(ValueError):
        pp.load_phase_probabilities("pr15_with_curve")


def test_newest_file_wins(tmp_path):
    old = pd.read_csv(pp.SNAPSHOT, index_col=0)
    newer = old.copy()
    newer.loc["2026-12-31"] = newer.iloc[-1]
    a, b = tmp_path / "old.csv", tmp_path / "new.csv"
    old.to_csv(a)
    newer.to_csv(b)
    _, info = pp.load_phase_probabilities("pr15_corrected", 0, [a, b])
    assert info["file"] == str(b) and info["last_month"] == "2026-12-31"
    with pytest.raises(ValueError):
        pp.update_snapshot(src=a, dst=b)        # never goes back in time


def test_regime_signal_uses_the_reading_of_the_same_month(config):
    """Lag 0: the tilt at month-end t comes from the probabilities dated t."""
    inputs = taa.make_synthetic_taa_inputs(config, n_months=120, seed=3, end="2026-11-30")
    frame, _ = pp.regime_frame(paths=[pp.SNAPSHOT])
    plugged = taa.regime_inputs_from_frame(inputs, frame, publication_lag_months=0)
    sig, reg = taa.compute_signals(plugged, config)
    t = pd.Timestamp("2026-09-30")
    p = frame.loc[t]
    tilts = config["TAA_PARAMS"]["REGIME_TILTS"]
    a = "Long-Term Treasuries"
    expected = sum(p[f"p_{ph}"] * tilts[ph].get(a, 0.0) for ph in tilts)
    assert sig["regime"].loc[t, a] == pytest.approx(expected)
    assert reg.loc[t] == p["regime"]


def test_report_names_the_model_and_splits_late_cycle_from_recession(tmp_path, config):
    inputs = taa.make_synthetic_taa_inputs(config, n_months=200, seed=3, end="2026-11-30")
    frame, info = pp.regime_frame(paths=[pp.SNAPSHOT])
    plugged = taa.regime_inputs_from_frame(inputs, frame, publication_lag_months=0)
    out = taa.run_tactical_allocation(config, plugged, tmp_path, with_attribution=False, regime_info=info)
    text = out["paths"]["report"].read_text()
    assert f"Regime model: {info['name']}" in text
    assert "| Late-cycle |" in text and "| Recession |" in text and "3 months ahead" in text
    rec = json.loads(out["paths"]["recommendation"].read_text())
    assert rec["regime_model"] == info["name"]
    assert set(rec["regime_model_detail"]["now"]) == {"Recovery", "Expansion", "Late-cycle", "Recession"}


def test_report_names_built_in_rules_when_no_model_is_given(tmp_path, config):
    inputs = taa.make_synthetic_taa_inputs(config, n_months=200, seed=3)
    out = taa.run_tactical_allocation(config, inputs, tmp_path, with_attribution=False)
    assert "Regime model: built-in regime rules" in out["paths"]["report"].read_text()
