# taa_inputs: the TAA layer

This layer is separate from the regime picker (`regime_model/`). Rules, configs and test scripts are versioned: v1 files are never edited after their test; later versions get new files.

## TAA layer: trend as a risk overlay (decided by Chloë, 4 Dec 2026)

**Framing.** The TAA layer is judged as insurance: it should give smaller drawdowns at little cost. It is not an alpha engine. Every pre-registered return or alpha test failed out of sample:
- 2-asset step on 2015–24
- relative momentum/value/carry on six developed markets
- vol-managed v1 on 1931–72 (p 0.058)
- v2 on six developed markets

So no return edge is claimed. What the evidence does support is drawdown reduction.

**Evidence.** Each row compares the trend component with the static SAA in the same test. Nothing was re-run for this table: the numbers come from the result files listed.

| Test (file) | Period | Clean test? | Max drawdown, trend vs SAA | Drawdown cut | Return give-up per year | Sharpe, trend vs SAA |
|---|---|---|---|---|---|---|
| US stock/bond trend rule, equities 60→30 (`taa_overlay_dev.json`) | 1973–2014 | no, development | −18.7% vs −28.8% | 10.1pp | none (+0.49%) | 0.58 vs 0.48 |
| same (`taa_overlay_dev.json`) | 1992–2014 | no, development | −10.5% vs −28.8% | 18.3pp | none (+0.81%) | 0.91 vs 0.69 |
| Governed TAA step, trend capped at the 15pp IPS tilt (`taa_decision_dev.json`) | 1973–2014 | no, development | −22.7% vs −28.8% | 6.1pp | none (+0.54%) | 0.56 vs 0.48 |
| Governed TAA step (`taa_decision_2015_2024.json`) | 2015–2024 | **yes** | −21.1% vs −21.7% | 0.6pp | 0.45% | 0.64 vs 0.65 |
| Trend rule 60→30, reported alongside (`taa_decision_2015_2024.json`) | 2015–2024 | out of sample, reported but not the pre-registered rule | −20.3% vs −21.7% | 1.4pp | 1.07% | 0.63 vs 0.65 |
| v2 trend only, US multi-asset (`taa_v2_dev_us.json`) | 1973–2014 | no, development | −25.1% vs −35.1% | 10.0pp | 0.13% | 0.57 vs 0.51 |
| **v2 trend only, six developed markets** (`taa_v2_test_intl.json`) | 1980–2025 | **yes, fresh markets** | −25.8% vs −35.8% | **10.0pp** | **0.61%** | 0.54 vs 0.50 |
| Related, volatility not trend: vol-managed v1, US (`taa_vol_test_A_us_pre1973.json`) | 1931–1972 | **yes** | −40.7% vs −46.2% | 5.5pp | 0.33% | 0.54 vs 0.51 |

**How to read it.**
- When a long bear market happens (1973–74, 2000–02, 2008), trend cuts the worst drawdown by about 6–10pp, and by more when the cut is larger.
- In a mostly calm bull market with fast V-shaped falls (2015–2024: 2018, 2020, 2022), it protected little and cost about 0.5–1% a year. That is the insurance premium in a quiet decade.
- The governed step's 15pp cap and 3% tracking-error limit roughly halve the protection compared with the 30pp rule (6pp vs 10pp on 1973–2014).
- Volatility scaling helps only with daily data. On monthly data it reacts too late (v2 "volatility only" lost 0.44%/yr).

**Proposed IPS criteria for the overlay.** These are proposals for Chloë to approve. They were written after seeing the results above, so they are not a test. The live log (`/mnt/project-files/live_tracking/`) is the honest check against them.
1. **Purpose:** reduce drawdowns, not add return. The overlay may only cut risk (move to cash or T-bills). It never levers up.
2. **Drawdown target:** over any period that includes an equity bear market (a fall of 20% or more), the portfolio's maximum drawdown is at least **5pp smaller** than the SAA's.
3. **Cost ceiling, long run:** return give-up of at most **0.75%/yr**, and a Sharpe no more than **0.05** below the SAA's.
4. **Cost tolerance, calm periods:** over any 5-year window without a bear market, a give-up of up to **2.0%/yr** is accepted as the premium. In 2015–2024 it was 0.45–1.07%. *Raised from 1.5% by Chloë on 8 Dec 2026, after the overlay + FX check showed a worst calm window of −2.0%/yr (1990–95 whipsaw). This limit was set after seeing the data.*
5. **Limits:** allow de-risking tilts of up to **30pp** of equities, with the 3% tracking-error limit not applying to risk-reducing moves. This keeps the full protection seen on 1973–2014. The 15pp/3% limits stay for any tilt that adds risk.
6. **Review cadence:** check signals every 3 months (best in the horizon test), keep turnover at or below about 0.6 per year, and review the overlay yearly against the live log.

Result files live in the project files under `regime_model/results/`. The scripts are in `scripts/taa_*.py`, and live tracking is `scripts/live_track.py`.

## Currency carry + momentum (pre-registered 8 Dec 2026, scored once 8 Dec 2026: passes)
`fx.py`, `config_fx.json`, `scripts/taa_fx_backtest.py`. Nine G10 currencies against the USD (FRED H.10 spot, OECD 3-month
rates), 0.5 rate-differential carry + 0.5 12-month time-series momentum, each sleeve at 5% ex-ante vol, 5bp costs.
Pass rule: net mean > 0 with one-sided NW(6) p < 0.05 over the whole window AND net mean > 0 from 2000 on.
Written before any exchange-rate data was downloaded. Scored once (`TAA_FX_SCORED` marker).
Result (Jan 1984 to Dec 2025): combined net 1.9%/yr, vol 4.1%, Sharpe 0.46, NW t 2.82, one-sided p 0.002. Flat since 2015
(-0.04%/yr). Carry loses in equity sell-offs (-0.77%/month when US equities fall >5%); momentum gains (+1.06%), so the
50/50 mix is roughly neutral there (+0.15%). Files in the project results folder: taa_fx_test.json, taa_fx_test_months.csv.

## Overlay + FX sleeve vs the proposed IPS criteria (8 Dec 2026)
`scripts/taa_combo_check.py`, a compliance check, not a fresh test. Six markets, Feb 1984 to Dec 2025, trend overlay + 0.5x FX
sleeve: return 5.98% vs SAA 5.77%/yr, Sharpe 0.66 vs 0.55, max drawdown −27.9% vs −35.8%. Meets C1 (drawdown), C2 (cost)
and C4 (risk); misses C3: worst calm 5-year window gives up 2.0%/yr against a 1.5% limit (early-1990s whipsaw, from the trend
part). Results in the project results folder.

## Robustness report (8 Dec 2026): robust
`scripts/taa_robustness.py`. Every nearby setting (trend lookback 9-15 months, downtrend keep 0.33-0.67, 2x costs, FX
momentum 9/15, FX leave-one-out, FX size 0.375-0.625x) still meets the drawdown and cost criteria; the FX sleeve stays
positive in every variant (1.4-2.1%/yr). Combo lost less than the SAA in all five >15% drawdowns since 1984. Bootstrap:
drawdown cut >= 5pp in 85% of resamples. Live: the FX sleeve is logged monthly as fx_g10 from the Nov 2026 decision
(GBP out until a UK rate source replaces the OECD series, which stops in Jan 2026).

## Step 4 idea 1: fast + slow trend blend on 12 fresh markets (scored once, 8 Dec 2026)
`taa_trend_blend_test.json`, `_months.csv`; pre-registered in 7c1cdb4. Austria, Australia, Belgium, Denmark, Finland, Ireland, Netherlands, New Zealand, Norway, Spain, Sweden, Switzerland; Feb 1980 to Dec 2025.
- **R1 replication of the locked 12-month overlay: passes.** Max drawdown −31.2% vs SAA −41.7% (10.5pp cut); return gap −0.74%/yr (limit −0.75); Sharpe 0.58 vs 0.55.
- **R2 blend: fails.** Drawdown only 0.1pp better than base, return 0.32%/yr lower, turnover 0.81 vs 0.61. It did not help in 2020 Q1 (−14.3% vs −14.5%) and hurt in 2000–02.
- Warning: worst calm 5-year window for the base overlay here is −2.7%/yr vs SAA, above the 2.0%/yr IPS limit set earlier today.

## Step 4 idea 2: daily volatility scaling on the trend overlay (scored once, 8 Dec 2026)
`taa_daily_vol_test.json`, `_months.csv`; pre-registered in e4b3951. Four French daily regions (Europe, Japan, Asia Pacific ex Japan, North America), equity only, Sep 1995 to Oct 2026. **Fails** the adoption rule.
- Trend + daily vol vs trend alone: max drawdown −30.9% vs −35.8% (4.9pp better), but return 4.48% vs 5.63%/yr (−1.16%/yr; limit −0.25). Sharpe 0.47 vs 0.48: it mostly holds less equity rather than timing better.
- It did help in fast falls: 2020 Q1 −18.2% vs −22.4%, 2022 −13.3% vs −17.3%, 2008 −24.4% vs −35.8%.
- Same picture without North America. Trend alone vs hold here: drawdown −35.8% vs −54.4%, Sharpe 0.48 vs 0.41 (a third, partly overlapping confirmation of the overlay).
