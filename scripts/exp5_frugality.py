"""Experiment 5 -- accessibility / frugality under HONEST evaluation.

Research insoles use 16 force sensors per pair; consumer/low-cost insoles have
far fewer. Under leakage-free (subject-wise + LOSO) evaluation we ask: how much
screening performance survives as we strip sensors away? This quantifies the
cost-accuracy trade-off for low-resource deployment -- and, because it is done
honestly, the numbers are the ones a deployed device would actually see.

gaitpdb : physical sensor subsets (18 -> 1 channel).
gaitndd : derived-feature subsets (which interval channels are needed).
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import tasks as T
from evaluation import run_cv, summarize
import models as M

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "exp5_frugality.json")

PDB_SETS = ["all16+totals", "all16", "4perfoot", "2perfoot", "totals_only",
            "1perfoot", "1sensor"]
N_PHYS = {"all16+totals": 16, "all16": 16, "4perfoot": 8, "2perfoot": 4,
          "totals_only": 2, "1perfoot": 2, "1sensor": 1}
MODELS = ["logreg", "rf"]


def pdb_frugality():
    # Honest = subject-wise grouped CV (leakage-free, far cheaper than 165-fold
    # LOSO for a 7-configuration x 2-model sweep). The full-array LOSO headline
    # lives in the honest-benchmark experiment (exp4).
    rows = []
    for sset in PDB_SETS:
        X, y, g, names = T.pdb_dataset(win=500, step=250, sensor_set=sset)
        entry = dict(sensor_set=sset, n_sensors=N_PHYS[sset],
                     n_features=len(names))
        for mn in MODELS:
            f = M.REGISTRY[mn]
            sub = summarize(run_cv(f, X, y, g, "subject", 5, 5))
            entry[mn] = dict(
                subject_acc=sub["acc"][0], subject_acc_ci=sub["acc"][1:],
                subject_auc=sub["auc"][0])
        rows.append(entry)
        print(f"[pdb] {sset:14s} nsens={N_PHYS[sset]:2d} "
              + " ".join(f"{mn}:sub={entry[mn]['subject_acc']:.3f}"
                         f"(auc {entry[mn]['subject_auc']:.3f})"
                         for mn in MODELS), flush=True)
    return rows


# gaitndd derived-feature channel groups (prefixes of feature names)
NDD_GROUPS = {
    "stride_only":      ["stride_L", "stride_R"],
    "stride+swing":     ["stride_L", "stride_R", "swing_L_s", "swing_R_s",
                         "swing_L_pct", "swing_R_pct"],
    "stride+stance":    ["stride_L", "stride_R", "stance_L_s", "stance_R_s",
                         "stance_L_pct", "stance_R_pct"],
    "all_intervals":    None,   # everything
}


def _select_cols(names, prefixes):
    if prefixes is None:
        return np.arange(len(names))
    idx = [i for i, n in enumerate(names)
           if any(n.startswith(p + "_") or n.startswith("asym_" + p) for p in prefixes)]
    return np.array(idx)


def ndd_frugality():
    X, y, g, names = T.ndd_dataset(win=20, step=10)
    rows = []
    for gname, prefixes in NDD_GROUPS.items():
        cols = _select_cols(names, prefixes)
        Xs = X[:, cols]
        entry = dict(group=gname, n_features=int(len(cols)))
        for mn in MODELS:
            f = M.REGISTRY[mn]
            loso = run_cv(f, Xs, y, g, "loso")
            entry[mn] = dict(loso_subject_acc=float(loso["subj_acc"]),
                             loso_subject_f1=float(loso["subj_f1"]))
        rows.append(entry)
        print(f"[ndd] {gname:16s} nfeat={len(cols):3d} "
              + " ".join(f"{mn}:loso={entry[mn]['loso_subject_acc']:.3f}"
                         for mn in MODELS), flush=True)
    return rows


def main():
    t0 = time.time()
    out = dict(gaitpdb=pdb_frugality(), gaitndd=ndd_frugality())
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
