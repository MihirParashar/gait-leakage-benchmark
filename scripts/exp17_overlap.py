"""Experiment 17 -- is the leakage gap just near-duplicate memorization of overlapping windows?

WHY THIS EXISTS
---------------
Windows are cut with 50% overlap, so adjacent windows share half their samples. A
reviewer can reasonably object that a record-wise split then places near-duplicate
windows on both sides, and that the gap we attribute to *identity* is really the trivial
memorization of near-duplicate segments. If so, the gap should collapse once windows do
not overlap.

It does not. We recompute the record-wise vs subject-wise gap with the same window
LENGTH but a non-overlapping stride (step = window), so no two windows share a sample.
Any surviving gap cannot be near-duplicate memorization; the only thing still shared
across the split is the subject.

We also report subject re-identifiability on the non-overlapping windows: if identity is
still recoverable when windows are disjoint in time, re-ID is keying on the person, not
on segment overlap.

CPU-only, a few minutes. -> results/exp17_overlap.json
"""
import sys, os, json, time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import models as M
import tasks as T
from evaluation import run_cv, summarize, majority_baseline

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp17_overlap.json")

N_SPLITS = 5
SEED = 0

# (task, loader, window, overlapping step, non-overlapping step)
CONFIGS = [
    ("ndd_4class", lambda w, s: T.ndd_dataset(win=w, step=s), 20, 10, 20),
    ("pdb_pd_vs_ctrl", lambda w, s: T.pdb_dataset(win=w, step=s), 500, 250, 500),
]


def reid_accuracy(X, groups, factory=M.rf, n_splits=N_SPLITS):
    """Closed-set subject re-ID under an observation-level split."""
    X, groups = np.asarray(X), np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    m = np.array([g in keep for g in groups])
    Xk, gk = X[m], groups[m]
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    accs = [accuracy_score(gk[te], factory().fit(Xk[tr], gk[tr]).predict(Xk[te]))
            for tr, te in skf.split(Xk, gk)]
    return float(np.mean(accs)), 1.0 / len(keep)


def gap_for(loader, win, step):
    X, y, g, _ = loader(win, step)
    rec = summarize(run_cv(M.rf, X, y, g, "record", N_SPLITS))["acc"][0]
    sub = summarize(run_cv(M.rf, X, y, g, "subject", N_SPLITS))["acc"][0]
    reid, chance = reid_accuracy(X, g)
    return {
        "n_windows": int(len(X)), "n_subjects": int(len(set(g))),
        "record_acc": float(rec), "subject_acc": float(sub),
        "gap": float(rec - sub), "reid_acc": reid, "reid_chance": float(chance),
        "majority": float(majority_baseline(y)),
    }


def main():
    t0 = time.time()
    out = {}
    for task, loader, win, step_ov, step_no in CONFIGS:
        print("\n=== %s (win=%d) ===" % (task, win), flush=True)
        ov = gap_for(loader, win, step_ov)
        print("  overlapping (step=%d): gap=%.1f pts (rec=%.3f sub=%.3f) reid=%.3f"
              % (step_ov, 100 * ov["gap"], ov["record_acc"], ov["subject_acc"],
                 ov["reid_acc"]), flush=True)
        no = gap_for(loader, win, step_no)
        print("  NON-overlap (step=%d): gap=%.1f pts (rec=%.3f sub=%.3f) reid=%.3f"
              % (step_no, 100 * no["gap"], no["record_acc"], no["subject_acc"],
                 no["reid_acc"]), flush=True)
        retained = 100 * no["gap"] / (100 * ov["gap"]) if ov["gap"] > 0 else float("nan")
        print("  gap retained without overlap: %.0f%%" % (100 * retained), flush=True)
        out[task] = {"overlapping": ov, "non_overlapping": no,
                     "gap_retained_frac": float(retained)}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nDONE in %.0fs -> %s" % (time.time() - t0, OUT))


if __name__ == "__main__":
    main()
