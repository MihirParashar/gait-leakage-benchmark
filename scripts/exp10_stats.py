"""Experiment 10 -- statistical rigour for the headline claims.

Two corrections that reviewers of CV-based papers rightly demand.

1. The leakage gap is a *paired difference of cross-validated scores* on
   overlapping training sets. A naive paired t-test on per-fold accuracies is
   anti-conservative because the folds are not independent. We report the
   Nadeau-Bengio corrected resampled t-test (src/stats.py) alongside the naive p
   so the reader can see how much the correction matters.

2. Honest LOSO accuracy is estimated from a few dozen subjects, and the SUBJECT
   is the independent unit. We therefore give percentile bootstrap CIs over
   resampled subjects, not over folds or windows.

Only the headline models/tasks are recomputed here; exp1 remains the full sweep.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

import tasks as T
import models as M
from evaluation import run_cv
from stats import corrected_resampled_ttest, bootstrap_subject_ci

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "exp10_stats.json")

N_SPLITS = 5


def to_disease(y):
    return np.array(["control" if v == "control" else "disease" for v in y])


def analyse(tag, X, y, g, model_names, repeats):
    res = {}
    n = len(X)
    n_test = n // N_SPLITS
    n_train = n - n_test
    for mname in model_names:
        factory = M.REGISTRY[mname]
        rec = run_cv(factory, X, y, g, "record", N_SPLITS, repeats)
        sub = run_cv(factory, X, y, g, "subject", N_SPLITS, repeats)
        # paired per-fold accuracies (same fold index, same seed sequence)
        tt = corrected_resampled_ttest(rec["acc"], sub["acc"], n_train, n_test)

        loso = run_cv(factory, X, y, g, "loso")
        boot = bootstrap_subject_ci(loso["subj_gold"], loso["subj_pred"])

        res[mname] = dict(
            record_folds=[float(v) for v in rec["acc"]],
            subject_folds=[float(v) for v in sub["acc"]],
            gap_test=tt,
            loso_subject_acc_boot=boot,
        )
        print(f"  [{tag}/{mname}] gap={100*tt['mean_diff']:+.1f}pts "
              f"corrected p={tt['p']:.2g} (naive p={tt['naive_p']:.2g})  "
              f"LOSO subj acc={boot['point']:.3f} "
              f"[{boot['lo']:.3f},{boot['hi']:.3f}] over n={boot['n_subjects']}",
              flush=True)
    return res


def main():
    t0 = time.time()
    out = {}
    X, y, g, _ = T.ndd_dataset(win=20, step=10)
    out["ndd_4class"] = analyse("ndd_4class", X, y, g, ["logreg", "rf"], 5)
    out["ndd_ctrl_vs_disease"] = analyse("ndd_ctrl_vs_disease", X, to_disease(y),
                                         g, ["logreg", "rf"], 5)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)

    Xp, yp, gp, _ = T.pdb_dataset(win=500, step=250)
    out["pdb_pd_vs_ctrl"] = analyse("pdb_pd_vs_ctrl", Xp, yp, gp,
                                    ["logreg", "rf"], 2)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
