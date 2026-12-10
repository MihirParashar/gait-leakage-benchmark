"""Statistical tests appropriate for cross-validation and subject-level data.

Two corrections matter for this paper.

1. ``corrected_resampled_ttest`` (Nadeau & Bengio, 2003). The per-fold accuracies
   of k-fold CV are *not* independent: training sets overlap heavily, so the naive
   standard error underestimates the true variance and the naive t-test is
   massively anti-conservative. The correction inflates the variance by
   ``1/k + n_test/n_train``. We use it for the record-wise vs subject-disjoint
   comparison, whose per-fold differences are exactly of this form.

2. ``bootstrap_subject_ci``. Under LOSO each subject yields one prediction, and
   the subject -- not the window -- is the independent sampling unit. A CI over
   folds/windows is therefore too narrow. We resample *subjects* with replacement.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


# --------------------------------------------------------------------------- #
def corrected_resampled_ttest(a, b, n_train, n_test):
    """Nadeau-Bengio corrected resampled t-test on paired CV scores.

    Parameters
    ----------
    a, b : array-like of per-fold scores from the two protocols (paired).
    n_train, n_test : sizes of one training / test fold.

    Returns
    -------
    dict with the mean difference, corrected t statistic, dof and two-sided p.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = d.size
    if n < 2:
        return dict(mean_diff=float(d.mean()) if n else np.nan,
                    t=np.nan, df=0, p=np.nan)
    var = d.var(ddof=1)
    # the correction: naive 1/n replaced by 1/n + n_test/n_train
    denom = var * (1.0 / n + float(n_test) / float(n_train))
    if denom <= 0:
        return dict(mean_diff=float(d.mean()), t=np.inf, df=n - 1, p=0.0)
    t = d.mean() / np.sqrt(denom)
    p = 2.0 * sps.t.sf(abs(t), df=n - 1)
    return dict(mean_diff=float(d.mean()), t=float(t), df=int(n - 1),
                p=float(p), naive_p=float(2.0 * sps.t.sf(
                    abs(d.mean() / (d.std(ddof=1) / np.sqrt(n) + 1e-12)), n - 1)))


# --------------------------------------------------------------------------- #
def bootstrap_subject_ci(y_true, y_pred, n_boot=10000, alpha=0.05, seed=0,
                         statistic=None):
    """Percentile bootstrap CI for a subject-level metric, resampling subjects.

    ``y_true``/``y_pred`` hold ONE entry per subject (e.g. the LOSO majority
    vote). ``statistic(y_true, y_pred) -> float`` defaults to accuracy.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if statistic is None:
        def statistic(t, p):
            return float(np.mean(t == p))
    n = len(y_true)
    rng = np.random.default_rng(seed)
    point = statistic(y_true, y_pred)
    if n < 2:
        return dict(point=point, lo=np.nan, hi=np.nan, n_subjects=n)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = statistic(y_true[idx], y_pred[idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return dict(point=float(point), lo=float(lo), hi=float(hi),
                n_subjects=int(n), n_boot=int(n_boot))


def bootstrap_subject_gap_ci(gold, pred_a, pred_b, n_boot=10000, alpha=0.05,
                             seed=0):
    """Bootstrap CI for the *difference* in subject-level accuracy between two
    prediction vectors, resampling subjects (paired)."""
    gold = np.asarray(gold)
    pa, pb = np.asarray(pred_a), np.asarray(pred_b)
    n = len(gold)
    rng = np.random.default_rng(seed)
    point = float(np.mean(pa == gold) - np.mean(pb == gold))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = np.mean(pa[idx] == gold[idx]) - np.mean(pb[idx] == gold[idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    # two-sided bootstrap p: fraction of resamples on the other side of 0
    p = 2.0 * min((boots <= 0).mean(), (boots >= 0).mean())
    return dict(point=point, lo=float(lo), hi=float(hi), p=float(min(p, 1.0)),
                n_subjects=int(n))
