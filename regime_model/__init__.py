"""Regime identification model (design: "Regime identification: a first-principles redesign", Dec 2026).

Layers
  1. pit_data      point-in-time data: every value as it was known on a decision date
  2. answer_keys   hindsight labels for the cycle and inflation, plus when each label became knowable
  3. inflation     G7 hierarchical switch odds + US inflation filter
  4. cycle         Chauvet-style dynamic factor model with Markov switching
  5. joint         8-cell posterior, falsification and conformal sets
  6. validation    look-ahead tests, synthetic recovery, rolling-origin log loss
"""
