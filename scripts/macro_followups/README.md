# Follow-ups to the macro cross study

Run from the repo root after `scripts/macro_cross_study.py` (outputs go to `data/regime_model/macro_crosses/`, which is git-ignored; copies live in the project files under `regime_model/results/macro_crosses/`). None of these were pre-registered: they examine crosses picked after the main study.

- `export_heatmap.py`: scoring matrix -> `heatmap_matrix.json` for the heat-map dashboard.
- `incremental_vix_prec.py`: models A (d VIX), B (recession odds), C (both) on AAA-Baa, 3m; OOS R2 and Clark-West tests.
- `signal_pnl.py`: walk-forward sign trades for the three predictive picks, net of costs, vs a static-direction benchmark; equal-risk combination at 5% vol -> `signal_pnl.json`.
- `quintile_matrix.py`: quintile excess returns for every cross, signal and horizon (data for the quintile heat map) -> `quintile_matrix.json`.
- `tilt_test.py`: pre-registered tilt and extremes-only rules vs the static direction (config `taa_inputs/config_tilt.json`) -> `tilt_test.json`.
- `quintiles_top_crosses.py`: mean/median returns by signal quintile vs whole-sample mean/median, NW t-stats, Q5-Q1, plus a real-time version (cut-offs and benchmark from data known at each date) -> `quintiles_top_crosses.json`.
