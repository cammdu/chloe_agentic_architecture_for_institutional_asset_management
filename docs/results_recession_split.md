# Recession definition: late cycle and NBER recession split (dev v1.2, step 1)

Pre-registration: `taa_inputs/config_recession_definition.json` (committed before the runs).
This is a post-hoc check with no decision rule. It decides how we *define* the signal, not what we trade.

## What changed

The heat-map study used one "recession odds" signal that added P(Late-cycle) and P(Recession).
We split it into two signals and reran the full study (assets and industries, horizons 1, 3, 6, 12 months,
walk-forward forecasts from 2002) for both corrected and raw PR15 at h3:

- **P(Late-cycle)**: growth-cycle downturn, but not an NBER recession.
- **P(Recession)**: NBER recession months only.

## Results (asset crosses)

| Signal | Model | Cells with q < 0.10 | With the expected sign | Reality check p (6m / 12m) | Best out-of-sample cross |
|---|---|---|---|---|---|
| Combined (old) | corrected | 0 | 0 | 0.17 / 0.29 | none with the expected sign |
| Combined (old) | raw | 4 | 3 | 0.08 / 0.03 | 2y over Baa 12m, OOS R² 4.2% |
| Late-cycle only | corrected | 0 | 0 | 0.80 / 0.30 | 2y over equities 12m, OOS R² 2.8% |
| Late-cycle only | raw | 17 | 12 (5 have no prior) | 0.10 / 0.04 | 2y over Baa 12m, OOS R² 17.2%, CW p 0.002 |
| Recession only | corrected | 13 | 0 (rebound pattern) | 0.05 / 0.09 | large over small caps 12m, negative: small caps win, OOS R² 18.3% |
| Recession only | raw | 0 | 0 | 0.01 / 0.002 | 2y Treasuries over cash, CW p < 0.001, OOS R² 3% |
| Late-cycle only | rule-out (this month) | 0 | 0 | 0.61 / 0.20 | none |
| Recession only | rule-out (this month) | 36 | 0 (rebound pattern) | 0.13 / 0.08 | Baa over cash and 2y Treasuries 12m, OOS R² 11–15% |

Rule-out rows added 17 Dec after the PR15 results (Chloe's rule to keep all three models).

## Reading

1. **The two parts push in opposite directions.** Late-cycle odds point to defensive trades (Treasuries and cash beat Baa credit and equities). Recession odds point to the rebound (small caps, commodities and cyclical industries beat), plus Treasuries beating cash as the Fed cuts. Adding them together cancelled both effects, which is why the combined signal looked empty or reversed.
2. **The late-cycle prior holds, but only with raw PR15.** Raw PR15 late-cycle odds give 12 of 17 passing cells with the textbook sign, a reality check of 0.04 at 12 months, and Treasuries or cash over Baa as the strongest trades. Corrected PR15 shrinks late-cycle odds and finds almost nothing.
3. **Recession odds arrive too late to be a risk-off signal.** By the time the macro data say "recession", markets have mostly fallen. The forward returns that follow are the recovery.

## Decision

- Keep the split. P(Recession) means NBER recession only. P(Late-cycle) is its own signal.
- Late-cycle is the defensive signal. Recession is a rebound and duration signal. Neither replaces the other.
- The combined signal stays on the heat map for reference only.
- This supports the forward test already running (raw PR15 late-cycle, Treasuries and cash over Baa). It does not change its rules.

## Caveats

- Post-hoc and not pre-registered as a trading test.
- 2002 to 2024 holds only two NBER recessions (2008, 2020) and few late-cycle spells, so 12-month results lean on a handful of episodes.
- 12-month returns overlap; t-stats use Newey-West, but the effective sample is small.
- Raw and corrected PR15 still disagree on late cycle. The forward test is where that gets settled.
