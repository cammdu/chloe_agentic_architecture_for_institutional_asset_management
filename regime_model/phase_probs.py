"""Business-cycle regime for the notebook's tactical layer: macro-only PR15 phase probabilities.

What it gives
-------------
A regime frame for `agent_tactical_allocation.regime_inputs_from_frame`: one row per month-end, a `regime`
column (the most likely phase) and `p_Recovery`, `p_Expansion`, `p_Late-cycle`, `p_Recession`. Late cycle
and recession are separate phases: Recession = an NBER recession; Late-cycle = growth turning down without
one (see regime_model/answer_keys.py).

Models (all macro-only: no yield curve, Baa spread or NFCI, so market signals are never explained by the
same market prices; Chloe, 17 Dec 2026). The default is the one Chloe approved as the playbook primary:
  * pr15_corrected     (default) PR15 direct model + persistence ensemble, with the 4-parameter correction
                        fitted once on 1992-2014 and frozen before the 2015-2026 holdout.
  * pr15_raw           PR15 direct model only, no correction.
  * pr15_corrected_rt  the same correction refitted each January on real-time labels.
  * rule_out           the rule-out model (nowcast only: its 3-month-ahead reading is not defined).

Where the numbers come from
---------------------------
Computing PR15 needs ALFRED vintages (a free FRED key) and hours of model refits, so the notebook does not
recompute it. It reads `regime_model/published/phase_probs_macro_only.csv`, the output of
`scripts/taa_core/phase_probs_export.py`, committed to the repo so the notebook works in Colab with anyone's
Google Drive and no key. If a newer export sits at `data/regime_model/taa_core/phase_probs.csv` (for example
from the monthly forward test, or copied into the Drive `data/` folder), the newer of the two is used.
Refresh the committed copy with `python -m regime_model.phase_probs --update-snapshot` after an export.

Point in time: the probability dated month-end t uses only data as published at t (ALFRED vintages),
so the tactical layer may trade on it at t (publication lag 0).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "regime_model" / "published" / "phase_probs_macro_only.csv"
LIVE_EXPORT = ROOT / "data" / "regime_model" / "taa_core" / "phase_probs.csv"
PHASES = ("Recovery", "Expansion", "Late-cycle", "Recession")
DEFAULT_MODEL = "pr15_corrected"

MODELS: Dict[str, Dict[str, str]] = {
    "pr15_corrected": {
        "name": "PR15 corrected, macro-only (frozen correction)",
        "detail": ("PR15 direct model averaged with a persistence model, then a 4-parameter correction fitted "
                   "once on 1992-2014 forecasts and frozen before the 2015-2026 holdout."),
    },
    "pr15_raw": {
        "name": "PR15 raw, macro-only",
        "detail": "PR15 direct model only, with no correction.",
    },
    "pr15_corrected_rt": {
        "name": "PR15 corrected, macro-only (correction refitted yearly)",
        "detail": ("The same correction refitted each January on real-time labels at least 24 months old "
                   "(no correction until about 1999)."),
    },
    "rule_out": {
        "name": "Rule-out model, macro-only",
        "detail": "Rules out phases the latest macro data contradict. Nowcast only.",
    },
}

# Phase calls checked against the final NBER/CBO dates (top pick right), from docs/results_recession_split.md
# and the 17 Dec accuracy table. Only for the report; not used in any calculation.
ACCURACY = {
    "pr15_corrected": ("57% of months in 1992-2024 (its correction was fitted on 1992-2014) and 62% in "
                       "2015-2024, which it had not seen"),
    "pr15_raw": "45% of months in 1992-2024 and 42% in 2015-2024",
    "pr15_corrected_rt": "43% of months in 1992-2024 and 36% in 2015-2024",
    "rule_out": "52% of months in 1992-2024 and 49% in 2015-2024",
}
ALWAYS_EXPANSION = "40% in 1992-2024 and 58% in 2015-2024"


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.DatetimeIndex(df.index) + pd.offsets.MonthEnd(0)
    return df.sort_index()


def _last_date(df: pd.DataFrame, model: str) -> Optional[pd.Timestamp]:
    cols = [c for c in df.columns if c.startswith(model + "|")]
    s = df[cols].dropna(how="all") if cols else df.iloc[0:0]
    return None if s.empty else s.index.max()


def load_phase_probabilities(model: str = DEFAULT_MODEL, horizon: int = 0,
                             paths: Optional[Sequence[Path]] = None) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Phase probabilities for one model and horizon (0 = now, 3 = three months ahead).

    Returns (frame, info): frame has one column per phase, rows sum to 1; info says which file was used
    and the last month it covers. Raises ValueError if the model has no data at that horizon.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown regime model '{model}'. Choose one of {sorted(MODELS)}.")
    candidates = [Path(p) for p in (paths if paths is not None else (LIVE_EXPORT, SNAPSHOT))]
    found = []
    for p in candidates:
        if p.exists():
            df = _read(p)
            last = _last_date(df, model)
            if last is not None:
                found.append((last, p, df))
    if not found:
        raise FileNotFoundError(f"No phase-probability file with model '{model}' in {[str(p) for p in candidates]}.")
    # The newest file wins; on a tie the earlier candidate (the live export) wins
    last, path, df = max(found, key=lambda x: (x[0], -candidates.index(x[1])))
    cols = [f"{model}|{ph}|h{horizon}" for ph in PHASES]
    if not set(cols) <= set(df.columns):
        raise ValueError(f"'{model}' has no {horizon}-month-ahead reading in {path.name}.")
    probs = df[cols].dropna(how="all")
    probs.columns = list(PHASES)
    probs = probs.div(probs.sum(axis=1), axis=0)
    info = {"model": model, "file": str(path), "first_month": str(probs.index.min().date()),
            "last_month": str(probs.index.max().date())}
    return probs, info


def regime_frame(model: str = DEFAULT_MODEL, paths: Optional[Sequence[Path]] = None) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Frame for agent_tactical_allocation.regime_inputs_from_frame (regime + p_<phase>), plus report info.

    The tactical signal uses the nowcast (h0), as the cycle playbook does. The 3-month-ahead reading is
    returned in info for the report only.
    """
    now, src = load_phase_probabilities(model, 0, paths)
    frame = now.add_prefix("p_")
    frame.insert(0, "regime", now.idxmax(axis=1))
    try:
        ahead, _ = load_phase_probabilities(model, 3, [Path(src["file"])])
    except ValueError:
        ahead = None
    info = describe(model, now, ahead, src)
    return frame, info


def describe(model: str, now: pd.DataFrame, ahead: Optional[pd.DataFrame], src: Dict[str, Any]) -> Dict[str, Any]:
    """Everything the TAA report says about the regime model, as plain data."""
    last = now.index.max()
    hist = now.tail(6)
    return {
        "kind": "cycle_phase_probabilities",
        "model": model,
        "name": MODELS[model]["name"],
        "detail": MODELS[model]["detail"],
        "inputs": "macro data only (no yield curve, Baa spread or financial conditions index), "
                  "as published at each month-end (ALFRED vintages)",
        "source_file": src["file"],
        "first_month": src["first_month"],
        "last_month": str(last.date()),
        "now": {ph: float(now.loc[last, ph]) for ph in PHASES},
        "three_months_ahead": (None if ahead is None or last not in ahead.index
                               else {ph: float(ahead.loc[last, ph]) for ph in PHASES}),
        "history": [{"month": str(t.date()), **{ph: float(hist.loc[t, ph]) for ph in PHASES}} for t in hist.index],
        "accuracy": ACCURACY.get(model, ""),
        "always_expansion_accuracy": ALWAYS_EXPANSION,
        "publication_lag_months": 0,
    }


def update_snapshot(src: Path = LIVE_EXPORT, dst: Path = SNAPSHOT) -> Path:
    """Copy a fresh phase_probs.csv export over the committed snapshot (refuses to go back in time)."""
    new, old = _read(src), _read(dst) if dst.exists() else None
    if old is not None and _last_date(new, DEFAULT_MODEL) < _last_date(old, DEFAULT_MODEL):
        raise ValueError(f"{src} ends before the committed snapshot; not copied.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


if __name__ == "__main__":
    if "--update-snapshot" in sys.argv:
        print("wrote", update_snapshot())
    else:
        f, i = regime_frame()
        print(i["name"], i["first_month"], "to", i["last_month"])
        print(f.tail(3).round(3).to_string())
