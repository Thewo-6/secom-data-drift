"""
Drift helpers for the CS531 final project (notebook 03).

Two questions, two groups of functions:

A. HAS THE DATA CHANGED?  (data drift detection)
   ks_drift_table(...)         per-feature two-sample Kolmogorov-Smirnov test, early vs late
   psi(...)                    Population Stability Index of one feature (industry drift score)
   adversarial_validation(...) can a classifier tell early runs from late runs?

B. DOES THE ERROR PROMISE SURVIVE IT?  (deployment simulation)
   simulate_stream(...)        feed runs one by one in time order and decide act / defer with
                               three policies: static threshold, rolling recalibration, ACI
   rolling_risk(...)           error rate in a sliding window, to see WHEN the promise breaks

Notation, the same as in selective.py:
   conf_t    confidence of the model's prediction for run t   (in [0.5, 1])
   wrong_t   1 if that prediction is wrong
   lam       threshold: the model acts alone when conf_t >= lam, otherwise a human decides
   err_t     1{acted alone AND wrong}: the loss that conformal risk control (CRC) bounds by alpha
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from selective import conformal_risk_control


# ======================================================================= A. data drift
def ks_drift_table(X_early: pd.DataFrame, X_late: pd.DataFrame, min_n: int = 20) -> pd.DataFrame:
    """Two-sample KS test for every feature: does its distribution differ between two periods?

    KS statistic D = largest vertical gap between the two empirical CDFs (0 = identical, 1 = disjoint).
    H0: both periods draw this feature from the same distribution.
    Because we test hundreds of features, we add two multiple-testing corrections:
      * Bonferroni (family-wise error, conservative: p * m)
      * Benjamini-Hochberg (false discovery rate: expected share of false alarms among the flagged)
    Missing values are dropped per feature; constant features are skipped.
    """
    rows = []
    for c in X_early.columns:
        a, b = X_early[c].dropna(), X_late[c].dropna()
        if len(a) < min_n or len(b) < min_n or pd.concat([a, b]).nunique() <= 1:
            continue
        res = ks_2samp(a, b)
        rows.append((c, res.statistic, res.pvalue, a.median(), b.median()))
    t = pd.DataFrame(rows, columns=["feature", "ks_D", "p", "median_early", "median_late"]).set_index("feature")
    m = len(t)
    t["p_bonferroni"] = np.minimum(t.p * m, 1.0)
    # Benjamini-Hochberg adjusted p-values (step-up procedure)
    order = np.argsort(t.p.values)
    ranked = t.p.values[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m); adj[order] = np.minimum(ranked, 1.0)
    t["p_bh"] = adj
    return t.sort_values("ks_D", ascending=False)


def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index of one feature.

    Bin edges = deciles of the EXPECTED (reference) period. Then
        PSI = sum_bins (a_i - e_i) * ln(a_i / e_i)
    where e_i, a_i are the shares of each period in bin i. It is a symmetrised KL divergence.
    Rule of thumb from credit-risk monitoring: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
    """
    e = pd.Series(expected).dropna().values
    a = pd.Series(actual).dropna().values
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ei = np.histogram(e, edges)[0] / len(e) + eps
    ai = np.histogram(a, edges)[0] / len(a) + eps
    return float(np.sum((ai - ei) * np.log(ai / ei)))


def adversarial_validation(X, period_label, model, cv) -> tuple[float, np.ndarray]:
    """Train a classifier to predict WHICH PERIOD a run comes from, using only its sensor values.

    If early and late runs were exchangeable, no model could beat a coin flip: AUC ~ 0.5.
    AUC near 1 means the periods are almost perfectly separable, i.e. strong drift.
    Out-of-fold predictions (cross_val_predict) so the AUC is honest.
    Returns (AUC, out-of-fold probabilities).
    """
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    p = cross_val_predict(model, X, period_label, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(period_label, p)), p


# ======================================================================= B. deployment simulation
def simulate_stream(conf, correct, n_warmup: int, alpha: float,
                    eta: float = 0.05, window: int = 300, grid=None) -> pd.DataFrame:
    """Replay a deployment run by run, in the given order.

    The first n_warmup runs are the initial calibration window. From run n_warmup on, for every run t:
      1. each policy decides: act alone (conf_t >= its threshold) or defer to a human,
      2. the true outcome of run t becomes known (assumption: every run is eventually tested),
      3. each policy may update its threshold for run t+1.

    Policies
    --------
    static : CRC threshold computed once on the warm-up window and never changed.
             This is what the classic guarantee assumes is enough.
    rolling: CRC threshold recomputed before every run on the most recent `window` labelled runs.
             Forgets the old regime, but needs a full window of data to react.
    aci    : Adaptive Conformal Inference (Gibbs & Candes 2021), in its risk-control form
             (Angelopoulos, Candes & Tibshirani 2023):
                 lam_{t+1} = lam_t + eta * (err_t - alpha)
             A mistake (err_t = 1) raises the threshold by eta*(1-alpha): be more careful.
             A non-mistake lowers it by eta*alpha: you may act a bit more.
             It is a feedback controller (like a thermostat) with a guarantee that needs NO
             assumption about the data: for EVERY sequence of runs,
                 (1/T) sum_t err_t  <=  alpha + (1 + eta - lam_0) / (eta * T)
             so the long-run error rate cannot stay above alpha, whatever the drift.
             Proof in two lines: summing the update gives
                 lam_T - lam_0 = eta * sum_t (err_t - alpha).
             lam can never exceed 1 + eta, because once lam > 1 the model defers everything,
             err_t = 0, and lam goes down. Divide by eta*T and rearrange.
             Note what it does NOT promise: nothing about any particular week, and nothing
             about the share deferred (that is the price we measure).

    Returns one row per streamed run: the decision (acted), the loss (err) and the threshold of each policy.
    """
    conf = np.asarray(conf, dtype=float)
    wrong = ~np.asarray(correct, dtype=bool)
    T = len(conf)

    def crc(lo, hi):
        lam = conformal_risk_control(conf[lo:hi], ~wrong[lo:hi], alpha, grid)
        return np.inf if lam is None else lam

    lam_static = crc(0, n_warmup)
    lam_aci = min(lam_static, 1.0 + eta)      # start ACI where the static method starts
    rows = []
    for t in range(n_warmup, T):
        lam_roll = crc(max(0, t - window), t)
        row = {"t": t}
        for name, lam in [("static", lam_static), ("rolling", lam_roll), ("aci", lam_aci)]:
            acted = conf[t] >= lam
            row[f"{name}_lam"] = lam
            row[f"{name}_acted"] = int(acted)
            row[f"{name}_err"] = int(acted and wrong[t])
        rows.append(row)
        lam_aci = lam_aci + eta * (row["aci_err"] - alpha)    # the whole of ACI is this line
    return pd.DataFrame(rows).set_index("t")


POLICIES = ["static", "rolling", "aci"]


def stream_summary(sim: pd.DataFrame, window: int = 100) -> dict:
    """Per policy: overall error rate (what the promise is about), share deferred to humans (the price),
    and the worst error rate in any `window` consecutive runs (does the promise break locally?)."""
    out = {}
    for p in POLICIES:
        e = sim[f"{p}_err"]
        out[f"{p}_risk"] = e.mean()
        out[f"{p}_deferral"] = 1 - sim[f"{p}_acted"].mean()
        out[f"{p}_worst_window"] = e.rolling(window).mean().max()
    return out


def rolling_risk(sim: pd.DataFrame, window: int = 100) -> pd.DataFrame:
    """Sliding-window error rate of each policy, for the 'error over time' figure."""
    return pd.DataFrame({p: sim[f"{p}_err"].rolling(window).mean() for p in POLICIES})
