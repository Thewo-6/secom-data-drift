"""
Act-or-defer helpers for the CS531 final project.

The model "acts" (decides on its own) when its confidence >= threshold lam,
otherwise it "defers" to a human. Two ways of choosing lam with a guarantee:

1. conformal_risk_control(...)
   Controls the EXPECTED rate of "auto-decided AND wrong" per case:
       E[ 1{conf >= lam and wrong} ] <= alpha
   (Angelopoulos et al., "Conformal Risk Control", 2022)

2. learn_then_test_selective(...)
   Controls the SELECTIVE error (error among auto-decided cases) with high
   probability:
       P( error | auto-decided  <=  alpha )  >=  1 - delta
   using one-sided Binomial tests and a Bonferroni correction
   (Angelopoulos et al., "Learn then Test", 2021).

Candidate thresholds come from a FIXED grid (fixed_grid), chosen before seeing any data.

Both assume the calibration and test data are exchangeable (same distribution).
The shift experiment in the notebook is about what happens when they are not.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


# ---------------------------------------------------------------- basics
def confidence_and_correct(p_fail: np.ndarray, y: np.ndarray, threshold: float = 0.5):
    """For a binary model: predicted label, its confidence, and whether it is right.

    p_fail    : predicted probability of class 1 (failure)
    y         : true labels (0/1)
    threshold : probability above which we predict 'failure'
    """
    p_fail = np.asarray(p_fail, dtype=float)
    y = np.asarray(y).astype(int)
    y_hat = (p_fail >= threshold).astype(int)
    conf = np.where(y_hat == 1, p_fail, 1.0 - p_fail)
    correct = (y_hat == y)
    return y_hat, conf, correct


def threshold_grid(conf: np.ndarray, n: int = 400) -> np.ndarray:
    """Candidate thresholds: quantiles of the confidence values, ascending."""
    qs = np.linspace(0.0, 1.0, n)
    grid = np.unique(np.quantile(conf, qs))
    return grid


def risk_coverage(conf: np.ndarray, correct: np.ndarray, grid: np.ndarray | None = None):
    """Coverage (share auto-decided) and selective risk (error among auto-decided)
    for each threshold. Returns arrays (grid, coverage, selective_risk, joint_risk)."""
    if grid is None:
        grid = threshold_grid(conf)
    wrong = ~np.asarray(correct, dtype=bool)
    cov, sel, joint = [], [], []
    for lam in grid:
        acc = conf >= lam
        m = acc.sum()
        cov.append(m / len(conf))
        sel.append(wrong[acc].mean() if m > 0 else np.nan)
        joint.append((acc & wrong).mean())
    return grid, np.array(cov), np.array(sel), np.array(joint)


# ---------------------------------------------------------------- method 1: CRC
def conformal_risk_control(conf_cal, correct_cal, alpha: float, grid=None):
    """Smallest threshold lam such that the CRC bound holds for
    loss_i(lam) = 1{conf_i >= lam and wrong_i}  (bounded by B = 1, non-increasing in lam).

    Rule: (n * Rhat(lam) + B) / (n + 1) <= alpha.
    Returns lam_hat, or None if even the strictest threshold fails.
    """
    conf_cal = np.asarray(conf_cal, dtype=float)
    wrong = ~np.asarray(correct_cal, dtype=bool)
    n = len(conf_cal)
    if grid is None:
        grid = fixed_grid(200)
    grid = np.append(np.sort(grid), np.inf)  # inf = defer everything (loss 0)
    for lam in grid:                     # ascending: most lenient first
        rhat = ((conf_cal >= lam) & wrong).mean()
        if (n * rhat + 1.0) / (n + 1) <= alpha:
            return float(lam)
    return None


# ---------------------------------------------------------------- method 2: LTT
def fixed_grid(n: int = 30) -> np.ndarray:
    """Data-independent thresholds for a binary model's confidence (which lies in [0.5, 1]).
    Log-spaced so there are many candidates close to 1, where confident predictions cluster.
    Fixed in advance, so the choice of candidates never looks at the calibration labels."""
    return np.unique(np.r_[0.5, 1.0 - np.logspace(-4, np.log10(0.5), n)])


def learn_then_test_selective(conf_cal, correct_cal, alpha: float, delta: float, grid=None):
    """Most lenient threshold whose selective error is <= alpha, with probability >= 1 - delta.

    For each candidate threshold lam (a fixed grid):
      H0(lam): the true error among auto-decided cases is > alpha.
      With m accepted calibration cases and k errors, the one-sided Binomial p-value is
          p(lam) = P( Binomial(m, alpha) <= k ).
      Small p => so few errors would be unlikely if the error rate really exceeded alpha.
    Bonferroni correction: we test |grid| hypotheses, so each is tested at level delta / |grid|.
    This controls the family-wise error rate: the chance that ANY accepted threshold is
    actually worse than alpha is at most delta.

    Returns (lam_hat or None, DataFrame-ready list of (lam, m, k, p, rejected)).
    lam_hat = None means no threshold could be certified: defer everything.
    """
    conf_cal = np.asarray(conf_cal, dtype=float)
    wrong = ~np.asarray(correct_cal, dtype=bool)
    grid = fixed_grid() if grid is None else np.asarray(grid)
    level = delta / len(grid)
    rows, ok = [], []
    for lam in grid:
        acc = conf_cal >= lam
        m = int(acc.sum()); k = int(wrong[acc].sum())
        p = float(binom.cdf(k, m, alpha)) if m > 0 else 1.0
        rows.append((float(lam), m, k, p, p <= level))
        if p <= level:
            ok.append(float(lam))
    return (min(ok) if ok else None), rows


# ---------------------------------------------------------------- evaluation
def evaluate_threshold(conf, correct, y, y_hat, lam):
    """What happens on a (test) set if we auto-decide when conf >= lam."""
    conf = np.asarray(conf); y = np.asarray(y); y_hat = np.asarray(y_hat)
    wrong = ~np.asarray(correct, dtype=bool)
    if lam is None:
        lam = np.inf
    acc = conf >= lam
    m = acc.sum()
    return {
        "threshold": lam,
        "coverage": m / len(conf),                       # share decided by the model
        "deferral_rate": 1 - m / len(conf),              # share sent to a human
        "selective_error": wrong[acc].mean() if m else np.nan,
        "wrong_auto_per_case": (acc & wrong).mean(),     # what CRC controls
        # the dangerous mistake: auto-saying "no failure" when it IS a failure
        "missed_failures_auto": int((acc & (y == 1) & (y_hat == 0)).sum()),
        "failures_total": int((y == 1).sum()),
    }


def evaluate_by_group(conf, correct, y, y_hat, lam, groups):
    """evaluate_threshold separately for each group (e.g. product type L/M/H).
    Asks the fairness-lecture question: does the error bound hold for every group,
    or only on average?"""
    import pandas as pd
    conf = np.asarray(conf); correct = np.asarray(correct); y = np.asarray(y)
    y_hat = np.asarray(y_hat); groups = np.asarray(groups)
    rows = []
    for g in np.unique(groups):
        m = groups == g
        r = evaluate_threshold(conf[m], correct[m], y[m], y_hat[m], lam)
        r["group"] = g; r["n"] = int(m.sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index("group")


def expected_calibration_error(p, y, n_bins: int = 10):
    """ECE on the predicted-class confidence (standard top-label version)."""
    p = np.asarray(p, dtype=float); y = np.asarray(y).astype(int)
    y_hat = (p >= 0.5).astype(int)
    conf = np.where(y_hat == 1, p, 1 - p)
    correct = (y_hat == y)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)
