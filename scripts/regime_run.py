"""Run the regime model for one as-of date and write macro-view.json, regime-model.json and a manifest.

    FRED_API_KEY=... python scripts/regime_run.py 2026-12-02 [out_dir]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regime_model.run import run  # noqa: E402

if __name__ == "__main__":
    as_of = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else "data/regime_model/latest"
    import pandas as pd
    print(json.dumps(run(as_of or pd.Timestamp.today(), out), indent=2))
