"""Experiment 11 -- can preprocessing remove identity, or must the split change?

A tempting remedy for identity leakage is to *erase identity from the features*
rather than fix the evaluation protocol. The most common proposal is per-subject
standardisation: z-score each subject's windows against that subject's own mean
and variance, so that subject-specific offsets and scales cancel. It is cheap,
requires no held-out subjects, and is applicable at deployment (a new user's own
baseline windows supply the statistics). If it worked, record-wise CV would be
safe again.

We test it. For each dataset we compare RAW features against PER-SUBJECT
Z-SCORED features on three quantities:

  * rho   -- closed-set subject re-identification accuracy (is identity gone?)
  * ILI   -- the audit's within-class index
  * gap   -- record-wise minus subject-disjoint accuracy (is leakage gone?)
  * A     -- subject-disjoint accuracy itself (did we destroy the real signal?)

The per-subject statistics are computed from *that subject's own windows only*,
which is legitimate at deployment time and introduces no train/test leakage.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from collections import Counter

import numpy as np

import tasks as T
import models as M
from evaluation import run_cv, summarize

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from exp8_identity_oracle import identity_only          # noqa: E402
from exp3_reidentification import reid_accuracy         # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "exp11_mitigation.json")


def per_subject_zscore(X, groups):
    """Z-score every feature within each subject (uses only that subject's data)."""
    X = np.asarray(X, float).copy()
    groups = np.asarray(groups)
    for s in np.unique(groups):
        m = groups == s
        mu = X[m].mean(axis=0, keepdims=True)
        sd = X[m].std(axis=0, keepdims=True)
        sd[sd < 1e-12] = 1.0
        X[m] = (X[m] - mu) / sd
    return X


def ili_of(X, y, groups, n_splits=5):
    """Within-class ILI = min over classes of the chance-normalized re-ID advantage."""
    y, groups = np.asarray(y), np.asarray(groups)
    nras = []
    per_class = {}
    for c in np.unique(y):
        m = y == c
        acc, nsub, _ = reid_accuracy(X[m], groups[m], M.REGISTRY["rf"],
                                     n_splits=n_splits)
        chance = 1.0 / max(nsub, 1)
        nra = (acc - chance) / (1.0 - chance) if nsub > 1 else 0.0
        per_class[str(c)] = dict(reid_acc=acc, chance=chance, nra=nra,
                                 n_subjects=nsub)
        nras.append(nra)
    ili = float(min(nras)) if nras else float("nan")
    cat = "HIGH" if ili >= 0.5 else "MEDIUM" if ili >= 0.2 else "LOW"
    return ili, cat, per_class


def condition(tag, X, y, g, n_splits, repeats, models=("logreg", "rf")):
    row = {}
    # audit
    ili, cat, per_class = ili_of(X, y, g, n_splits=n_splits)
    row["ili"], row["ili_category"], row["within_class"] = ili, cat, per_class
    # identity-only classifier (rho, kappa, bound, achieved accuracy)
    idt = identity_only(X, y, g, n_splits=n_splits)
    row["identity_only"] = dict(rho=idt["rho"][0], kappa=idt["kappa"][0],
                                bound=idt["bound"][0],
                                acc=idt["acc_identity"][0])
    # leakage gap for real task models
    row["models"] = {}
    for mn in models:
        f = M.REGISTRY[mn]
        rec = summarize(run_cv(f, X, y, g, "record", n_splits, repeats))
        sub = summarize(run_cv(f, X, y, g, "subject", n_splits, repeats))
        row["models"][mn] = dict(record=rec["acc"][0], subject=sub["acc"][0],
                                 gap=rec["acc"][0] - sub["acc"][0])
    return row


def main():
    t0 = time.time()
    out = {}

    def do(tag, X, y, g, n_splits=5, repeats=2):
        out[tag] = {}
        out[tag]["raw"] = condition(tag, X, y, g, n_splits, repeats)
        out[tag]["persubj_z"] = condition(tag, per_subject_zscore(X, g), y, g,
                                          n_splits, repeats)
        for cond in ("raw", "persubj_z"):
            r = out[tag][cond]
            io = r["identity_only"]
            gaps = ", ".join(f"{m}:{100*v['gap']:+.1f}"
                             for m, v in r["models"].items())
            print(f"[{tag}/{cond:9s}] ILI={r['ili']:.2f} ({r['ili_category']:6s}) "
                  f"rho={io['rho']:.3f} identity-only acc={io['acc']:.3f} "
                  f"gap pts: {gaps}  [{time.time()-t0:.0f}s]", flush=True)
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=2)

    X, y, g, _ = T.ndd_dataset(win=20, step=10)
    do("ndd_4class", X, y, g, repeats=5)

    Xp, yp, gp, _ = T.pdb_dataset(win=500, step=250)
    do("pdb_pd_vs_ctrl", Xp, yp, gp, repeats=2)

    import voice_data as vd
    Xv, yv, gv, _ = vd.voice_dataset()
    do("voice", Xv, yv, gv, n_splits=3, repeats=5)

    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
