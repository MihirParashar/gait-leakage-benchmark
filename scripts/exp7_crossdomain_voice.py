"""Experiment 7 -- second cross-domain check, this time subject-level-label.

HAR (Exp 6) showed the audit fires in a new modality but, because HAR labels are
not subject-level, the leakage gap was modest. This experiment closes that gap in
the argument: the Oxford Parkinson's voice dataset is a *different modality*
(sustained-phonation acoustics) whose labels ARE subject-level (one status per
speaker). Our account predicts the large gait-style leakage gap should reappear.

Same code as the gait/HAR pipelines (evaluation.py, models.py) reused unchanged.
Because each subject has only ~6 recordings, the re-identification probe uses
3-fold splits (vs 5 elsewhere).
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import voice_data as V
import models as M
from evaluation import run_cv, summarize, majority_baseline

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp7_crossdomain_voice.json")


def reid_accuracy(X, subject_ids, factory, n_splits=3, seed=0):
    y = np.asarray(subject_ids)
    uniq, counts = np.unique(y, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    mask = np.array([s in keep for s in y])
    Xk, yk = X[mask], y[mask]
    if len(keep) < 2:
        return float("nan"), len(keep), int(mask.sum())
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(Xk, yk):
        m = factory()
        m.fit(Xk[tr], yk[tr])
        accs.append(accuracy_score(yk[te], m.predict(Xk[te])))
    return float(np.mean(accs)), len(keep), int(mask.sum())


def main():
    t0 = time.time()
    X, y, g, names = V.voice_dataset()
    out = {"dataset": "pdvoice", "modality": "sustained-phonation acoustics",
           "subject_level_label": True,
           "n_windows": int(X.shape[0]), "n_features": int(len(names)),
           "n_subjects": int(len(set(g))), "n_classes": len(set(y)),
           "majority": float(majority_baseline(y))}
    print(f"voice recordings={X.shape[0]} feats={len(names)} "
          f"subjects={len(set(g))} majority={out['majority']:.3f}", flush=True)

    # (1) Leakage gap: record-wise vs subject-disjoint; LOSO is valid here
    # because labels are subject-level (one status per speaker).
    out["models"] = {}
    for mname in ["logreg", "rf"]:
        factory = M.REGISTRY[mname]
        rec = summarize(run_cv(factory, X, y, g, "record", 5, 5))
        sub = summarize(run_cv(factory, X, y, g, "subject", 5, 5))
        loso = run_cv(factory, X, y, g, "loso")
        row = {"record": {k: list(map(float, rec[k])) for k in rec},
               "subject": {k: list(map(float, sub[k])) for k in sub},
               "loso_subject_vote": {"acc": float(loso["subj_acc"]),
                                     "f1": float(loso["subj_f1"])}}
        row["gap_record_subject"] = float(rec["acc"][0] - sub["acc"][0])
        row["gap_record_loso"] = float(rec["acc"][0] - loso["subj_acc"])
        out["models"][mname] = row
        print(f"  {mname:7s} rec={rec['acc'][0]:.3f} sub={sub['acc'][0]:.3f} "
              f"loso={loso['subj_acc']:.3f} "
              f"gap(rec-sub)={row['gap_record_subject']:+.3f} "
              f"[{time.time()-t0:.0f}s]", flush=True)

    # (2) Audit: within-class subject re-identification -> ILI
    audit = {}
    acc, nsub, nwin = reid_accuracy(X, g, M.REGISTRY["rf"])
    audit["overall"] = dict(reid_acc=acc, n_subjects=nsub, n_windows=nwin,
                            chance=1.0 / nsub)
    print(f"  audit overall re-ID: acc={acc:.3f} chance={1.0/nsub:.4f}", flush=True)
    audit["within_class"] = {}
    nras = []
    for lab in sorted(set(y)):
        m = (y == lab)
        acc, nsub, nwin = reid_accuracy(X[m], np.asarray(g)[m], M.REGISTRY["rf"])
        chance = 1.0 / max(nsub, 1)
        nra = (acc - chance) / (1.0 - chance)
        nras.append(nra)
        audit["within_class"][lab] = dict(reid_acc=acc, n_subjects=nsub,
                                           chance=chance, nra=nra)
        print(f"    within '{lab}': reID={acc:.3f} chance={chance:.4f} "
              f"NRA={nra:.3f} (n_subj={nsub})", flush=True)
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
