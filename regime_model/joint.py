"""8-cell posterior, falsification layer and conformal sets.

Cells: (phase j, inflation k) for j in PHASES (4) and k in {Low, High} (2).

1. Joint probability (baseline: the two filters are combined as independent):
       P(j, k) = P_cycle(j) * P_infl(k)
   Interaction terms enter only if they lower held-out log loss (validation plan).

2. Falsification: a cell is ruled out when P(j, k) < 0.05. Probabilities are floored at 0.002 (then
   renormalised) so that a ruled-out cell can always come back.

3. Conformal set (adaptive conformal inference, Gibbs and Candes 2021, with an APS-style score):
       order cells by probability, descending: p_(1) >= p_(2) >= ...
       set_t = the first n cells with  sum_{i<=n} p_(i) >= 1 - a_t      (at least one cell)
   a_t is updated online so that the long-run miss rate is the target alpha = 0.10:
       a_{t+1} = a_t + gamma * (alpha - miss_{t-L}),   miss_s = 1{true cell of month s not in set_s}
   with gamma = 0.005 and L = 24: the true cell of month s is only known 24 months later (label lag),
   so the update uses the miss from 24 months ago. a_t is clipped to [0, 1].
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from .answer_keys import INFLATION_STATES, PHASES

CELLS: Tuple[Tuple[str, str], ...] = tuple((p, i) for p in PHASES for i in INFLATION_STATES)
RULE_OUT = 0.05
FLOOR = 0.002
ALPHA = 0.10
GAMMA = 0.005
FEEDBACK_LAG = 24


def joint_probs(p_cycle: np.ndarray, p_high: float) -> np.ndarray:
    """(8,) vector in CELLS order: P(j, Low) = P(j)(1 - p_high), P(j, High) = P(j) p_high, floored."""
    p = np.outer(p_cycle, [1.0 - p_high, p_high]).ravel()
    p = np.maximum(p, FLOOR)
    return p / p.sum()


def ruled_out(p: np.ndarray) -> List[Tuple[str, str]]:
    return [c for c, v in zip(CELLS, p) if v < RULE_OUT]


def conformal_set(p: np.ndarray, a: float) -> List[int]:
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, 1.0 - a) + 1) if a > 0 else len(p)
    return sorted(order[:max(1, min(n, len(p)))].tolist())


def adaptive_conformal(probs: np.ndarray, truth: Sequence[int], alpha: float = ALPHA, gamma: float = GAMMA,
                       lag: int = FEEDBACK_LAG, a0: float = ALPHA) -> pd.DataFrame:
    """Run ACI over a sequence. probs: (T, 8); truth: (T,) cell index (or -1 if unknown).
    Returns per month: a_t, set size, covered (truth in set)."""
    T = probs.shape[0]
    a = a0
    out = []
    misses = np.full(T, np.nan)
    for t in range(T):
        s = conformal_set(probs[t], a)
        covered = truth[t] in s if truth[t] >= 0 else np.nan
        misses[t] = np.nan if truth[t] < 0 else float(not covered)
        out.append({"a": a, "size": len(s), "covered": covered, "set": s})
        if t - lag >= 0 and not np.isnan(misses[t - lag]):
            a = float(np.clip(a + gamma * (alpha - misses[t - lag]), 0.0, 1.0))
    return pd.DataFrame(out)
