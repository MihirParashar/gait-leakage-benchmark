"""leakaudit -- a self-contained identity-leakage audit for repeated-measurement data.

Drop this single file into any project. It depends only on numpy + scikit-learn.

    from leakaudit import audit
    report = audit(X, subjects, labels)
    print(report)

It answers three questions before you trust an accuracy number:

    1. Is identity recoverable from the features?        -> rho, ILI
    2. Does identity determine the label?                -> kappa
    3. How much can a leaky split therefore be inflated? -> rho * kappa
       ...and which protocol should you use instead?     -> recommendation

The theory (Prop. 1 of the accompanying paper): a record-wise protocol admits a
classifier whose accuracy is at least rho*kappa, obtained by re-identifying the
test subject and reading off that subject's training label. So rho*kappa is a
floor on what a leaky benchmark can be won by *without learning the task at all*.
Compare it against the accuracy you are about to publish.

READ THIS BEFORE TRUSTING A GREEN LIGHT
---------------------------------------
The audit is ONE-SIDED, by construction.

    Lambda > 0   ->  SUFFICIENT for "record-wise accuracy is not evidence".
                     A label-blind classifier beats the trivial baseline outright.

    Lambda <= 0  ->  proves NOTHING. It says the identity channel cannot *on its
                     own* beat the majority baseline. A real model can still combine
                     residual identity with genuine task signal and be inflated
                     anyway (UCI-HAR: Lambda = -0.04, yet a 5.6-point gap remains).

And even a clean identity verdict says nothing about the *other* leakage channels --
session/device, temporal, preprocessing, or selecting your model on the fold you then
report. This audit measures one channel. Closing it does not close the others; use a
subject-disjoint protocol regardless.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

__all__ = ["audit", "AuditReport", "identity_only", "identity_only_accuracy",
           "ili", "kappa"]


def _default_model():
    return RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                  n_jobs=-1, random_state=0)


# --------------------------------------------------------------------------- #
def kappa(labels, subjects) -> float:
    """Identity--label determinacy: Pr[y_i = modal label of subject s_i].

    kappa == 1 exactly when labels are subject-level (every observation of a
    subject shares one label) -- the regime in which identity leakage is
    dangerous. kappa near the modal-class rate means identity says little about
    the label, and recoverable identity is harmless.
    """
    labels, subjects = np.asarray(labels), np.asarray(subjects)
    modal = {s: Counter(labels[subjects == s]).most_common(1)[0][0]
             for s in np.unique(subjects)}
    return float(np.mean([y == modal[s] for y, s in zip(labels, subjects)]))


def _reid(X, subjects, n_splits, model_fn, seed):
    """Closed-set subject re-ID accuracy under an observation-level split."""
    subjects = np.asarray(subjects)
    uniq, counts = np.unique(subjects, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    if len(keep) < 2:
        return float("nan"), len(keep)
    m = np.array([s in keep for s in subjects])
    Xk, sk = np.asarray(X)[m], subjects[m]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = [accuracy_score(sk[te], model_fn().fit(Xk[tr], sk[tr]).predict(Xk[te]))
            for tr, te in skf.split(Xk, sk)]
    return float(np.mean(accs)), len(keep)


def ili(X, subjects, labels, n_splits=5, model_fn=_default_model, seed=0):
    """Identity-Leakage Index: min over classes of the chance-normalized
    within-class re-identification advantage, in [0, 1].

    Restricting to one label class is what makes this a clean probe: if subjects
    who share a label are still separable, the exploitable signal is identity and
    not the label.
    """
    labels = np.asarray(labels)
    per_class, nras = {}, []
    for c in np.unique(labels):
        m = labels == c
        acc, nsub = _reid(np.asarray(X)[m], np.asarray(subjects)[m],
                          n_splits, model_fn, seed)
        if nsub < 2 or not np.isfinite(acc):
            continue
        chance = 1.0 / nsub
        nra = (acc - chance) / (1.0 - chance)
        per_class[str(c)] = dict(reid_acc=acc, chance=chance, nra=nra,
                                 n_subjects=nsub)
        nras.append(nra)
    if not nras:
        return float("nan"), per_class
    # A below-chance re-ID advantage is sampling noise, not negative information;
    # clamp so the index keeps its stated range [0, 1].
    return float(max(0.0, min(nras))), per_class


def identity_only(X, subjects, labels, n_splits=5, model_fn=_default_model,
                  seed=0):
    """The disease-blind classifier, in two forms, plus rho_tilde.

    Under a record-wise (subject-stratified) split we train a subject classifier
    and, for each test observation, predict a *label* two ways:

      hard      -- re-identify the subject (argmax), emit that subject's modal
                   TRAINING label. This realizes the rho_tilde*kappa bound of
                   Prop. 1.
      posterior -- the Bayes-optimal identity-only rule given the re-ID posterior:
                   y_hat = argmax_y  sum_{s: modal(s)=y} P(s | x). Marginalizing
                   over subjects instead of committing to one can only help, so
                   this rebuts "the bound is an artifact of a weak construction".

    We also measure rho_tilde = P(correct re-ID | y = modal label of the subject),
    the conditional re-identifiability that Prop. 1 actually uses (rho_tilde=rho
    exactly when kappa=1).

    Returns a dict with hard_acc, posterior_acc, rho, rho_tilde.
    """
    X, labels, subjects = np.asarray(X), np.asarray(labels), np.asarray(subjects)
    uniq, counts = np.unique(subjects, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    m = np.array([s in keep for s in subjects])
    X, labels, subjects = X[m], labels[m], subjects[m]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    hard, post, rho, rho_t = [], [], [], []
    for tr, te in skf.split(X, subjects):
        clf = model_fn().fit(X[tr], subjects[tr])
        classes = clf.classes_
        modal = {s: Counter(labels[tr][subjects[tr] == s]).most_common(1)[0][0]
                 for s in np.unique(subjects[tr])}

        s_hat = clf.predict(X[te])
        hard.append(accuracy_score(labels[te], [modal[s] for s in s_hat]))
        rho.append(accuracy_score(subjects[te], s_hat))

        # rho_tilde: re-ID accuracy on the subset whose label IS the modal label
        is_modal = np.array([modal.get(s, None) == y
                             for s, y in zip(subjects[te], labels[te])])
        if is_modal.any():
            rho_t.append(accuracy_score(subjects[te][is_modal], s_hat[is_modal]))

        # posterior / Bayes identity-only rule: sum subject-posterior mass by label
        if hasattr(clf, "predict_proba"):
            P = clf.predict_proba(X[te])
            lab_of = np.array([modal[c] for c in classes])
            ulabels = np.unique(lab_of)
            score = np.column_stack([P[:, lab_of == u].sum(1) for u in ulabels])
            post.append(accuracy_score(labels[te], ulabels[score.argmax(1)]))

    out = dict(hard_acc=float(np.mean(hard)), rho=float(np.mean(rho)),
               rho_tilde=float(np.mean(rho_t)) if rho_t else float(np.mean(rho)))
    out["posterior_acc"] = float(np.mean(post)) if post else out["hard_acc"]
    return out


def identity_only_accuracy(X, subjects, labels, **kw):
    """Backward-compatible scalar: the hard identity-only accuracy."""
    return identity_only(X, subjects, labels, **kw)["hard_acc"]


# --------------------------------------------------------------------------- #
@dataclass
class AuditReport:
    n_observations: int
    n_subjects: int
    obs_per_subject: float
    ili: float
    kappa: float
    rho_overall: float
    rho_tilde: float
    bound: float                      # rho_tilde * kappa  (Prop. 1)
    majority_baseline: float
    leakage_capacity: float           # Lambda = rho_tilde*kappa - pi_max
    identity_only_acc: float | None
    identity_only_posterior: float | None
    recommendation: str
    per_class: dict = field(default_factory=dict)

    def __str__(self) -> str:
        L = [
            "=" * 66,
            "  IDENTITY-LEAKAGE AUDIT",
            "=" * 66,
            f"  observations              : {self.n_observations}",
            f"  subjects                  : {self.n_subjects} "
            f"({self.obs_per_subject:.1f} obs/subject)",
            "",
            f"  rho   (subject re-ID)     : {self.rho_overall:.3f}",
            f"  rho~  (cond. on modal y)  : {self.rho_tilde:.3f}",
            f"  ILI   (within-class)      : {self.ili:.3f}",
            f"  kappa (identity->label)   : {self.kappa:.3f}",
            f"  rho~*kappa  (Prop. 1)     : {self.bound:.3f}",
            f"  majority baseline (pi_max): {self.majority_baseline:.3f}",
            f"  leakage capacity Lambda   : {self.leakage_capacity:+.3f}",
        ]
        if self.identity_only_acc is not None:
            L.append(f"  identity-only accuracy    : {self.identity_only_acc:.3f}"
                     "  <- never sees the label")
        L += [
            "",
            "  " + self.recommendation,
            "=" * 66,
        ]
        return "\n".join(L)


def audit(X, subjects, labels, n_splits=5, model_fn=_default_model, seed=0,
          run_identity_only=True) -> AuditReport:
    """Run the full audit. ``X`` (n, d) features, ``subjects`` (n,) ids,
    ``labels`` (n,) targets.

    The decision statistic is the leakage capacity Lambda = rho_tilde*kappa - pi_max
    (Prop. 1): the accuracy a disease-blind classifier can reach, minus the trivial
    baseline. Lambda > 0 means a leaky benchmark can be won without learning the task,
    so a subject-disjoint protocol is required.

    Lambda <= 0 is NOT an all-clear -- see the module docstring. The alarm is
    one-sided.

    Note also that rho_tilde is only as large as the probe that measures it: a weak
    probe silently understates the risk. Prop. 1 is a *lower* bound, so the honest
    estimate is the strongest probe you have. ``model_fn`` defaults to a random
    forest, the strongest probe on most of our tasks (logistic regression was
    stronger on EEG; see the 10-probe sweep in scripts/exp18_rebuttal.py); pass your own if
    you have a better one.
    """
    X = np.asarray(X)
    subjects, labels = np.asarray(subjects), np.asarray(labels)
    n, ns = len(X), len(np.unique(subjects))

    idx, per_class = ili(X, subjects, labels, n_splits, model_fn, seed)
    k = kappa(labels, subjects)
    io = identity_only(X, subjects, labels, n_splits, model_fn, seed)
    rho, rho_t = io["rho"], io["rho_tilde"]
    maj = Counter(labels).most_common(1)[0][1] / n
    lam = rho_t * k - maj

    # The test is ONE-SIDED. Lambda > 0 is *sufficient* for record-wise accuracy to
    # be uninformative. Lambda <= 0 certifies nothing: it says only that the identity
    # channel cannot *by itself* beat the majority baseline, NOT that no inflation
    # remains -- a model can still combine residual identity with genuine task
    # signal. Measured counterexamples from our own paper: UCI-HAR has Lambda = -0.04
    # yet still shows a 5.6-point record-vs-subject gap, and per-subject z-scored
    # gaitndd has Lambda < 0 while a 10.7-point gap survives. An earlier version of
    # this function printed "record-wise CV is acceptable here" in that branch. That
    # was wrong, and it is the kind of false reassurance this project exists to
    # prevent.
    if lam > 0:
        rec = ("STOP (Lambda>0): use leave-one-subject-out / subject-disjoint CV. "
               "A disease-blind\n  classifier can reach "
               f"{rho_t * k:.2f} > {maj:.2f} baseline, so record-wise numbers on "
               "this\n  dataset are not evidence about the task.")
    else:
        rec = ("INCONCLUSIVE (Lambda<=0): the identity channel alone cannot beat the "
               "majority\n  baseline -- but this is NOT an all-clear. Residual "
               "identity can still inflate a\n  real model, and other leakage "
               "channels (session, temporal, model selection on\n  the reported "
               "fold) are untested by this audit. Subject-disjoint CV remains the\n"
               "  safe default.")

    return AuditReport(
        n_observations=n, n_subjects=ns, obs_per_subject=n / max(ns, 1),
        ili=idx, kappa=k, rho_overall=rho, rho_tilde=rho_t, bound=rho_t * k,
        majority_baseline=maj, leakage_capacity=lam,
        identity_only_acc=io["hard_acc"] if run_identity_only else None,
        identity_only_posterior=io["posterior_acc"] if run_identity_only else None,
        recommendation=rec, per_class=per_class)
