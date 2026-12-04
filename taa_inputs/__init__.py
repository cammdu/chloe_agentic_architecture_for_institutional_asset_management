"""TAA inputs: what to lean towards next month. Kept separate from the regime picker (regime_model/), Chloe 4 Dec 2026.

regime picker  regime_model/   "what phase is the economy in"     output: phase probabilities
                                                                   judged on: log loss, calibration
TAA inputs     taa_inputs/     "what to lean towards next month"  output: target weights
                                                                   judged on: return, Sharpe, drawdown after costs
The TAA layer reads the regime through exactly one explicit channel (overlay.regime_channel), which is tested
on its own (with vs without) and kept only if it passes its own rule.
"""
