"""Experiment 15 -- EEG (UCI alcoholic vs control): the theory's out-of-sample test.

WHY THIS EXISTS
---------------
Up to now the paper's claim that EEG is exposed to the identity channel was an
extrapolation. It is also the claim with the most at stake: EEG classification is a
large literature, and record-wise window splits are common in it.

This dataset is a genuine prediction, not a fitted one. Before running it we know:

    kappa = 1        (alcoholism is a property of the subject, not the trial)
    rho   >> chance  (EEG is famously subject-identifying)

so Prop. 1 predicts a LARGE leakage gap and an identity-only classifier that works.
Nothing about the dataset was inspected in choosing the features -- we reuse the same
generic per-channel statistics (moments, peak-to-peak, lag-1 autocorrelation, five
band powers) that the gait pipeline uses.

If the gap were small here, rho*kappa would be wrong. It is the cleanest falsification
opportunity in the paper.

Outputs the same JSON shape as exp6/exp7 (the other cross-domain audits) so the same
table/figure code consumes it. CPU-only, ~15-30 min. -> results/exp15_eeg.json
"""
import sys, os, json, time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import models as M
import eeg_data as ed
from evaluation import run_cv, summarize, majority_baseline
from exp8_identity_oracle import identity_only

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp15_eeg.json")

MODELS = ["logreg", "rf"]
N_SPLITS = 5
MAX_TRIALS = 25


def reid_accuracy(X, groups, factory, n_splits=5):
    """Closed-set subject re-ID under an observation-level split."""
    X, groups = np.asarray(X), np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    m = np.array([s in keep for s in groups])
    Xk, gk = X[m], groups[m]
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=0)
    accs = [accuracy_score(gk[te], factory().fit(Xk[tr], gk[tr]).predict(Xk[te]))
            for tr, te in skf.split(Xk, gk)]
    return float(np.mean(accs)), len(keep), int(m.sum())


def main():
    t0 = time.time()
    X, y, g, names = ed.eeg_dataset(max_trials_per_subject=MAX_TRIALS)

    out = dict(dataset="uci_eeg", modality="EEG (64ch scalp)",
               n_windows=int(X.shape[0]), n_features=int(X.shape[1]),
               n_subjects=int(len(set(g))), n_classes=int(len(set(y))),
               majority=float(majority_baseline(y)),
               trials_per_subject_cap=MAX_TRIALS,
               models={})

    # ---- the leakage gap: record-wise vs subject-wise, identical windows -------
    for mn in MODELS:
        f = M.REGISTRY[mn]
        rec = summarize(run_cv(f, X, y, g, "record", N_SPLITS, 2))
        sub = summarize(run_cv(f, X, y, g, "subject", N_SPLITS, 2))
        row = {"record": {k: list(map(float, rec[k])) for k in rec},
               "subject": {k: list(map(float, sub[k])) for k in sub}}
        out["models"][mn] = row
        print(f"  [{mn}] record={rec['acc'][0]:.3f} subject={sub['acc'][0]:.3f} "
              f"gap={100*(rec['acc'][0]-sub['acc'][0]):+.1f} pts "
              f"({time.time()-t0:.0f}s)", flush=True)
        json.dump(out, open(OUT, "w"), indent=2)

    # ---- the audit: is identity recoverable, and within each class? ------------
    audit = {"within_class": {}}
    acc, nsub, nwin = reid_accuracy(X, g, M.REGISTRY["rf"])
    audit["overall"] = dict(reid_acc=acc, n_subjects=nsub, n_windows=nwin,
                            chance=1.0 / max(nsub, 1))
    print(f"  [audit] overall re-ID={acc:.3f} (chance {1/max(nsub,1):.4f})",
          flush=True)

    nras = []
    for lab in sorted(set(y)):
        m = (np.asarray(y) == lab)
        a, ns, _ = reid_accuracy(X[m], np.asarray(g)[m], M.REGISTRY["rf"])
        chance = 1.0 / max(ns, 1)
        nra = (a - chance) / (1.0 - chance)
        nras.append(nra)
        audit["within_class"][lab] = dict(reid_acc=a, n_subjects=ns,
                                          chance=chance, nra=nra)
        print(f"    within '{lab}': re-ID={a:.3f} chance={chance:.4f} "
              f"NRA={nra:.3f}", flush=True)
    ili = float(max(0.0, min(nras)))
    audit["ili"] = ili
    audit["ili_category"] = ("HIGH" if ili >= 0.5 else
                             "MEDIUM" if ili >= 0.2 else "LOW")
    out["audit"] = audit
    print(f"  ILI = {ili:.3f} ({audit['ili_category']})", flush=True)
    json.dump(out, open(OUT, "w"), indent=2)

    # ---- the identity-only classifier (Prop. 1 made concrete) ------------------
    io = identity_only(X, y, g, n_splits=N_SPLITS, stratify_by="subject")
    out["identity_only"] = io
    lam = io["bound"][0] - io["majority"]
    out["lambda"] = float(lam)
    print(f"  [identity-only] rho~={io['rho_tilde'][0]:.3f} "
          f"kappa={io['kappa'][0]:.3f} bound={io['bound'][0]:.3f} "
          f"acc={io['acc_identity'][0]:.3f} (majority {io['majority']:.3f}) "
          f"Lambda={lam:+.3f} bound_holds={io['bound_holds']}", flush=True)

    json.dump(out, open(OUT, "w"), indent=2)
    gap = max(100 * (out["models"][m]["record"]["acc"][0]
                     - out["models"][m]["subject"]["acc"][0]) for m in MODELS)
    print(f"\n  ==> EEG leakage gap = {gap:.1f} pts; "
          f"identity-only = {100*io['acc_identity'][0]:.1f}% "
          f"vs majority {100*io['majority']:.1f}%")
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
