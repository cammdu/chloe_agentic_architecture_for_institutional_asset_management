# Dev v1.2

*Plan, 17 Dec 2026. Branch `claude/project-thread-8tny7j` ([PR 23](https://github.com/cammdu/chloe_agentic_architecture_for_institutional_asset_management/pull/23)).*

## Where we stand

v1.2 makes the macro signals honest before they drive a TAA layer. Removing the market inputs from the regime models (yield curve, Baa spread, NFCI) removed a circular loop: the old recession probability was partly built from the bond prices it was then tested against. With that loop gone, the recession signal is weaker, but what remains can be trusted.

| Signal | Status | Evidence |
|---|---|---|
| Inflation direction → cash vs US equities (6m) | **Ready** | OOS R² +5.5%, Clark-West p 0.007, reality check p 0.04 across 120 crosses, net Sharpe 0.57, same sign in 6/6 sub-periods |
| Change in VIX → AAA vs Baa (3m) | **Ready** | OOS R² +4.4%, Clark-West p < 0.001, reality check p 0.002, net Sharpe 0.32, 6/6 sub-periods |
| Late-cycle probability → Treasuries and cash vs Baa | **Promising: in forward test** | Passes walk-forward under raw PR15 (3m OOS R² +1.1%, CW p 0.009; 12m +5.1%, CW p 0.001) but not under corrected PR15, the model chosen in advance |
| Returns by cycle phase (10 core crosses) | Not proven | Alignment with expected signs p 0.26 (corrected PR15); late-cycle signs right, recession signs reversed because markets lead the economy |
| Macro view minus market-implied recession probability | Not proven | Alignment p 0.13, average OOS R² −2.4% |
| Regime models themselves | Context, not a trade signal | Corrected PR15 calls the phase best (3m log loss 1.09 on 2015–2024, 58% top pick); raw PR15 is worse than a flat guess there (1.54 vs 1.39) |

## Done in v1.2

1. **Circularity fix.** Macro-only variants of the PR15 cycle model (`regime_model/cycle_direct.py`, `--macro-only` in the eval and holdout scripts) and of the rule-out model (`agent_regime_elimination.py`, `indicator_set(exclude=MARKET_INDICATORS)`). Pre-registered; scored on 1992–2014 and 2015–2024.
2. **Rule-out model in the repo** as an alternative regime model next to PR15, without replacing it (`scripts/regime_rule_out_realtime.py`).
3. **Heat map with a model picker** (private draft): every late-cycle-or-recession row can be switched between corrected PR15, raw PR15, rule-out and the 8 Dec model (`scripts/macro_followups/prec_variants*.py`). The public page is unchanged.
4. **Core TAA crosses** (second tab of the private heat map): cash, 2y and 10y Treasuries, Baa and US equities; returns by cycle phase and the macro-vs-market gap, pre-registered in `taa_inputs/config_taa_core.json` (`scripts/taa_core/taa_core_test.py`).
5. **Late-cycle out-of-sample test**, pre-registered in `taa_inputs/config_late_cycle.json` (`scripts/taa_core/late_cycle_test.py`).
6. **Forward test (incubation) of the late-cycle signal**, pre-registered in `taa_inputs/config_late_cycle_forward.json`. Runs monthly on the 4th (`scripts/taa_core/forward_monthly.py`); positions are committed to `taa_inputs/forward/late_cycle_forward_log.csv` before their returns are known. First decision month: Nov 2026.

## Plan

### 1. TAA layer v1 on inflation direction and VIX (next)

Build the first tilt layer on the two signals that are ready. Recession probability stays out until the forward test confirms it.

- **Anchor:** a fixed strategic mix of the five core assets (cash, 2y, 10y, Baa, US equities). The weights are written down before testing.
- **Tilts:** inflation direction drives cash vs equities, and the VIX change drives high grade vs Baa. Each is sized from the signal's z-score, capped (a few % per tilt), with a no-trade band.
- **Risk and costs:** tracking-error budget of 1–3% against the anchor; costs from `config_crosses.json`.
- **Test:** pre-register first, then a walk-forward from 2002 judged on active return after costs (information ratio, hit rate, turnover). Then add to the monthly live paper-tracking (`scripts/live_track.py`) next to the existing TAA sleeves.
- **Done when:** pre-registration committed, test scored once, result reported, and, if it passes, logging live.

### 2. Forward test of the late-cycle signal (running)

- Monthly run on the 4th; a short update in the project thread each month.
- Interim look after 12 decision months (Oct 2027), report only.
- Verdict after 24 (Oct 2028): raw PR15 becomes "ready" if both its net trade return and its 3m OOS R² are positive over the forward window.
- Stop rule: fails early if its cumulative net return is below −12.6% within the first 12 months.
- If it passes, it joins the TAA layer as a capped credit tilt, not as a regime call.

### 3. Heat map

- Held at Chloë's request: the "best cross" box should follow the model picked (it still describes the 8 Dec model), and a table of where the regime models disagree. Both are drafted and not yet published.
- Decide whether, and when, the public heat map moves to the macro-only models.
- A filterable view by asset cross (equity vs cash, cash vs bonds, equity vs bonds, bonds vs credit, credit vs equity) showing which signals matter and at which point in the cycle.
- Minor: find why the "top − bottom third" figure differs on about 540 asset rows between the 8 Dec page and a rerun, even though every regression matches.

### 4. New indicators

- EPS growth and P/E, both 12-month forward and trailing ("realized"). Open question: a source for forward EPS, which is usually paid; ask before using anything that costs money.
- The yield curve and credit spreads come back as **signals in their own right**, never as regime-model inputs.
- Each new indicator goes through the same route: pre-register, walk-forward, reality check, then forward test.

### 5. Regime models

- Keep corrected PR15 as the regime reading (it measures the cycle best), with raw PR15 and rule-out as checks.
- Look into why raw PR15 lines up with credit returns while calling the phase poorly. If it turns out to be a credit signal, test it as one.

## Ground rules

- **Pre-register** every test (assets, signs, pass marks) in `taa_inputs/` and commit it before computing results. Nothing is tuned after seeing the results.
- **No market prices inside the regime models.** Market data enters only as a signal or as what is being predicted.
- **Out of sample:** a signal is "ready" only after a walk-forward from 2002 (OOS R², Clark-West) and the reality check across all crosses tested. A signal chosen after seeing results needs a forward test.
- **Costs:** every trade is judged net of costs, against the strategic anchor.
- **Repo and pages:** pull requests go only to `cammdu/chloe_agentic_architecture_for_institutional_asset_management`, never to the original repo. The public heat map changes only with Chloë's sign-off.
- **Money and keys:** ask Chloë before using any API key or anything that costs money (the FRED key is approved for the monthly runs).
