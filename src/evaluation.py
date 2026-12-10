"""Cross-validation protocols and metrics.

The whole paper hinges on one contrast:

  * ``record``  : windows are pooled and split *ignoring subject identity*
                  (StratifiedKFold). Windows from the same subject land in both
                  train and test -> this is the leaky protocol used (often
                  implicitly) by much of the literature.

  * ``subject`` : StratifiedGroupKFold with ``groups = subject_id``. No subject
                  contributes windows to more than one fold.

  * ``loso``    : LeaveOneGroupOut -- the strictest, one subject held out at a
                  time. Reported as the honest headline.

Everything else (features, windows, model, scaler-inside-pipeline) is held
identical between protocols, so any performance difference is attributable to
the split, i.e. to subject-level leakage.
"""

from __future__ import annotations

import numpy as np
from collections import defaultdict, Counter

from sklearn.model_selection import (
    StratifiedKFold, StratifiedGroupKFold, LeaveOneGroupOut)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix


# --------------------------------------------------------------------------- #
# Splitters
# --------------------------------------------------------------------------- #
def _splits(protocol, X, y, groups, n_splits, seed):
    """Yield (train_idx, test_idx) for the requested protocol."""
    if protocol == "record":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        yield from skf.split(X, y)
    elif protocol == "subject":
        sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        yield from sgk.split(X, y, groups)
    elif protocol == "loso":
        logo = LeaveOneGroupOut()
        yield from logo.split(X, y, groups)
    else:
        raise ValueError(protocol)


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def _scores_from(estimator, X_te, y_te_enc, classes):
    """Compute decision scores for AUC: predict_proba, else decision_function."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X_te)
    if hasattr(estimator, "decision_function"):
        d = estimator.decision_function(X_te)
        if d.ndim == 1:  # binary
            return np.column_stack([-d, d])
        return d
    return None


def _auc(y_true_enc, scores, n_classes):
    if scores is None:
        return np.nan
    try:
        if n_classes == 2:
            return roc_auc_score(y_true_enc, scores[:, 1])
        return roc_auc_score(y_true_enc, scores, multi_class="ovr",
                             average="macro", labels=list(range(n_classes)))
    except ValueError:
        return np.nan


def run_cv(make_model, X, y, groups, protocol="subject",
           n_splits=5, n_repeats=1, seed=0):
    """Run cross-validation and return a results dict.

    Returns
    -------
    dict with keys:
      acc, f1, auc        : lists of per-fold window-level metrics
      subj_acc, subj_f1   : subject-level metrics (majority vote per subject;
                            only meaningful when each subject is in one test
                            fold, i.e. subject/loso protocols)
      subj_cm, subj_labels: subject-level confusion matrix + class order
    """
    le = LabelEncoder().fit(y)
    y_enc = le.transform(y)
    classes = le.classes_
    n_classes = len(classes)

    accs, f1s, aucs = [], [], []
    # subject -> list of predicted-class votes pooled across repeats/folds
    subj_votes = defaultdict(list)
    subj_true = {}

    repeats = 1 if protocol == "loso" else n_repeats
    for rep in range(repeats):
        s = seed + 1000 * rep
        for tr, te in _splits(protocol, X, y_enc, groups, n_splits, s):
            model = make_model()
            model.fit(X[tr], y_enc[tr])
            pred = model.predict(X[te])
            accs.append(accuracy_score(y_enc[te], pred))
            f1s.append(f1_score(y_enc[te], pred, average="macro"))
            scores = _scores_from(model, X[te], y_enc[te], classes)
            aucs.append(_auc(y_enc[te], scores, n_classes))
            for idx, p in zip(te, pred):
                g = groups[idx]
                subj_votes[g].append(p)
                subj_true[g] = y_enc[idx]

    # subject-level majority vote
    subj_pred, subj_gold = [], []
    for g, votes in subj_votes.items():
        subj_pred.append(Counter(votes).most_common(1)[0][0])
        subj_gold.append(subj_true[g])
    subj_pred, subj_gold = np.array(subj_pred), np.array(subj_gold)
    subj_acc = accuracy_score(subj_gold, subj_pred) if len(subj_gold) else np.nan
    subj_f1 = (f1_score(subj_gold, subj_pred, average="macro")
               if len(subj_gold) else np.nan)
    cm = (confusion_matrix(subj_gold, subj_pred, labels=list(range(n_classes)))
          if len(subj_gold) else None)

    return dict(
        acc=np.array(accs), f1=np.array(f1s), auc=np.array(aucs),
        subj_acc=subj_acc, subj_f1=subj_f1,
        subj_cm=cm, subj_labels=list(classes),
        # per-subject predictions: the subject is the independent sampling unit,
        # so these are what a *subject-level* bootstrap must resample (src/stats.py)
        subj_ids=list(subj_votes.keys()),
        subj_pred=subj_pred.tolist(), subj_gold=subj_gold.tolist(),
        n_windows=len(X), n_subjects=len(set(groups)),
    )


def summarize(res):
    """Return (mean, lo, hi) 95% normal CI across folds for a metric array."""
    def mci(a):
        a = np.asarray(a, float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return (np.nan, np.nan, np.nan)
        m = a.mean()
        if a.size == 1:
            return (m, m, m)
        se = a.std(ddof=1) / np.sqrt(a.size)
        return (m, m - 1.96 * se, m + 1.96 * se)
    return {k: mci(res[k]) for k in ("acc", "f1", "auc")}


def majority_baseline(y):
    """Accuracy of always predicting the most frequent class."""
    c = Counter(y)
    return c.most_common(1)[0][1] / len(y)
