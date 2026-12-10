"""Experiment 6 -- cross-domain validation of the leakage audit.

We apply the *same* audit and the *same* controlled leakage measurement used for
gait to a different sensing modality: the UCI Human Activity Recognition (HAR)
smartphone-inertial dataset. Goal: show the audit is not gait-specific.

Two measurements, both reusing src/evaluation.py and src/models.py unchanged:
  (1) Leakage gap: activity-classification accuracy under record-wise vs
      subject-wise vs LOSO cross-validation (features/windows/model fixed).
  (2) Audit: closed-set subject re-identification overall and *within each
      activity class* -> Identity-Leakage Index (ILI) -> protocol recommendation.

If the audit works, it should flag HAR as high risk (identity highly recoverable
within an activity) and the leakage gap should be correspondingly large -- the
same internal consistency we observe on gait.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import har_data as H
import models as M
from evaluation import run_cv, summarize, majority_baseline

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp6_crossdomain.json")


def reid_accuracy(X, subject_ids, factory, n_splits=5, seed=0):
    """Closed-set re-ID: predict subject_id from a held-out window (as exp3)."""
    y = np.asarray(subject_ids)
    uniq, counts = np.unique(y, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    mask = np.array([s in keep for s in y])
    Xk, yk = X[mask], y[mask]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(Xk, yk):
        m = factory()
        m.fit(Xk[tr], yk[tr])
        accs.append(accuracy_score(yk[te], m.predict(Xk[te])))
    return float(np.mean(accs)), len(keep), int(mask.sum())


def main():
    t0 = time.time()
    X, y, g, names = H.har_dataset()
    classes = sorted(set(y))
    out = {"dataset": "ucihar", "modality": "smartphone inertial (IMU)",
           "n_windows": int(X.shape[0]), "n_features": int(len(names)),
           "n_subjects": int(len(set(g))), "n_classes": len(classes),
           "majority": float(majority_baseline(y))}
    print(f"HAR windows={X.shape[0]} feats={len(names)} subjects={len(set(g))} "
          f"classes={len(classes)} majority={out['majority']:.3f}", flush=True)

    # (1) Leakage gap for a light model set (logreg, rf) --------------------
    # NOTE: unlike the gait datasets we do NOT use LOSO subject-vote here. That
    # metric assumes one label per subject (y = l(s)); in HAR each subject
    # performs all six activities, so majority-voting a subject to a single label
    # is meaningless. The honest leakage gap is the *window-level* record-wise
    # accuracy minus the *subject-disjoint* (subject-wise) accuracy, both of which
    # are valid regardless of label structure. Subject-wise grouping already
    # guarantees no subject spans train/test, so it is the leakage-free reference.
    out["models"] = {}
    for mname in ["logreg", "rf"]:
        factory = M.REGISTRY[mname]
        rec = summarize(run_cv(factory, X, y, g, "record", 5, 2))
        sub = summarize(run_cv(factory, X, y, g, "subject", 5, 2))
        row = {"record": {k: list(map(float, rec[k])) for k in rec},
               "subject": {k: list(map(float, sub[k])) for k in sub}}
        row["inflation_acc"] = float(rec["acc"][0] - sub["acc"][0])
        out["models"][mname] = row
        print(f"  {mname:7s} rec={rec['acc'][0]:.3f} sub={sub['acc'][0]:.3f} "
              f"gap={row['inflation_acc']:+.3f} [{time.time()-t0:.0f}s]", flush=True)

    # (2) Audit: within-class subject re-identification -> ILI --------------
    audit = {}
    acc, nsub, nwin = reid_accuracy(X, g, M.REGISTRY["rf"])
    audit["overall"] = dict(reid_acc=acc, n_subjects=nsub, n_windows=nwin,
                            chance=1.0 / nsub)
    print(f"  audit overall re-ID: acc={acc:.3f} chance={1.0/nsub:.4f}", flush=True)
    audit["within_class"] = {}
    nras = []
    for lab in classes:
        m = (y == lab)
        acc, nsub, nwin = reid_accuracy(X[m], np.asarray(g)[m], M.REGISTRY["rf"])
        chance = 1.0 / max(nsub, 1)
        nra = (acc - chance) / (1.0 - chance)
        nras.append(nra)
        audit["within_class"][lab] = dict(reid_acc=acc, n_subjects=nsub,
                                           chance=chance, nra=nra)
        print(f"    within '{lab}': reID={acc:.3f} chance={chance:.4f} "
              f"NRA={nra:.3f}", flush=True)
    ili = float(min(nras))
    cat = "HIGH" if ili >= 0.5 else "MEDIUM" if ili >= 0.2 else "LOW"
    audit["ili"] = ili
    audit["ili_category"] = cat
    out["audit"] = audit
    print(f"  ILI = {ili:.3f} ({cat})", flush=True)

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
