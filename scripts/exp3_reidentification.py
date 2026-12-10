"""Experiment 3 -- the leakage *mechanism*: gait is a biometric.

If a model can recognise *which individual* a held-out window came from -- even
among subjects who share the same clinical label -- then under a record-wise
split the classifier can match a test window to the same person's training
windows and read off their label. We quantify closed-set subject
re-identification accuracy (windows of each subject split across train/test).

A high within-class re-ID accuracy is direct evidence that the inflation in
Experiment 1 is driven by identity leakage rather than by learning the disease.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import tasks as T
import models as M

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "exp3_reid.json")


def reid_accuracy(X, subject_ids, factory, n_splits=5, seed=0):
    """Closed-set re-ID: predict subject_id from a held-out window."""
    y = np.asarray(subject_ids)
    # keep only subjects with >= n_splits windows so each appears in every fold
    uniq, counts = np.unique(y, return_counts=True)
    keep_subj = set(uniq[counts >= n_splits])
    mask = np.array([s in keep_subj for s in y])
    Xk, yk = X[mask], y[mask]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(Xk, yk):
        m = factory()
        m.fit(Xk[tr], yk[tr])
        accs.append(accuracy_score(yk[te], m.predict(Xk[te])))
    return float(np.mean(accs)), len(keep_subj), int(mask.sum())


def run_block(tag, X, y, g, within_labels, factory_name="rf"):
    factory = M.REGISTRY[factory_name]
    res = {}
    # overall re-ID
    acc, nsub, nwin = reid_accuracy(X, g, factory)
    res["overall"] = dict(reid_acc=acc, n_subjects=nsub, n_windows=nwin,
                          chance=1.0 / nsub)
    print(f"[{tag}] overall re-ID ({factory_name}): acc={acc:.3f} "
          f"chance={1.0/nsub:.4f} (n_subj={nsub})", flush=True)
    # within each clinical class (identity leak that is NOT disease information)
    res["within_class"] = {}
    for lab in within_labels:
        m = (y == lab)
        if m.sum() == 0:
            continue
        acc, nsub, nwin = reid_accuracy(X[m], np.asarray(g)[m], factory)
        res["within_class"][str(lab)] = dict(reid_acc=acc, n_subjects=nsub,
                                              chance=1.0 / max(nsub, 1))
        print(f"    within '{lab}': acc={acc:.3f} chance={1.0/max(nsub,1):.4f} "
              f"(n_subj={nsub})", flush=True)
    return res


def main():
    t0 = time.time()
    out = {}
    # gaitndd (stride-interval windows)
    X, y, g, _ = T.ndd_dataset(win=20, step=10)
    out["gaitndd"] = run_block("gaitndd", X, y, g,
                               within_labels=["control", "pd", "hd", "als"])
    # gaitpdb (VGRF windows)
    Xp, yp, gp, _ = T.pdb_dataset(win=500, step=250)
    out["gaitpdb"] = run_block("gaitpdb", Xp, yp, gp,
                               within_labels=["control", "pd"])
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
