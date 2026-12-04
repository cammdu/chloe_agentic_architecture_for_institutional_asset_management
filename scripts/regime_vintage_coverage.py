"""Step 1 of the regime model build: how far back each input is truly real time.

Run:  FRED_API_KEY=... python scripts/regime_vintage_coverage.py
Writes data/regime_model/vintage_coverage.csv (free FRED/ALFRED data only).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regime_model.catalog import CATALOG  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from regime_model.pit_data import PointInTimeStore, coverage_report  # noqa: E402

if __name__ == "__main__":
    store = PointInTimeStore()
    report = coverage_report(store, [s.fred_id for s in CATALOG])
    out = Path("data/regime_model/vintage_coverage.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(preserve(out), index=False)
    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(report.drop(columns=["description"]).to_string(index=False))
