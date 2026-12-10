"""Experiment 2 -- dose-response: inflation grows with windows-per-subject.

As windows get shorter, each subject contributes more windows, giving a
record-wise split more opportunities to leak identity. We sweep the window
length and plot record-wise vs subject-wise accuracy against the resulting
number of windows per subject. The honest (subject-wise) curve should be flat;
the record-wise curve should climb with window count -- a signature of leakage,
not of better disease modelling.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import tasks as T
from evaluation import run_cv, summarize, majority_baseline
import models as M

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "exp2_doseresponse.json")

NDD_WINS = [120, 80, 50, 30, 20, 12, 8]      # strides ('120' ~ whole record)
PDB_WINS_S = [60, 10, 5, 3, 2, 1]            # seconds ('60' ~ whole record)
MODELS = ["logreg", "rf"]


def sweep_ndd():
    rows = []
    for win in NDD_WINS:
        X, y, g, _ = T.ndd_dataset(win=win, step=max(1, win // 2))
        wps = X.shape[0] / len(set(g))
        entry = dict(win=win, windows_per_subject=wps, n_windows=int(X.shape[0]))
        for mn in MODELS:
            f = M.REGISTRY[mn]
            rec = summarize(run_cv(f, X, y, g, "record", 5, 5))["acc"][0]
            sub = summarize(run_cv(f, X, y, g, "subject", 5, 5))["acc"][0]
            entry[mn] = dict(record=rec, subject=sub)
        rows.append(entry)
        print(f"[ndd] win={win:4d} wps={wps:5.1f} "
              + " ".join(f"{mn}:{entry[mn]['record']:.3f}/{entry[mn]['subject']:.3f}"
                         for mn in MODELS), flush=True)
    return rows


def sweep_pdb():
    rows = []
    for s in PDB_WINS_S:
        win = int(s * 100)
        X, y, g, _ = T.pdb_dataset(win=win, step=max(1, win // 2),
                                   max_w=50)   # cap windows/subject for tractability
        wps = X.shape[0] / len(set(g))
        entry = dict(win_s=s, windows_per_subject=wps, n_windows=int(X.shape[0]))
        for mn in MODELS:
            f = M.REGISTRY[mn]
            rec = summarize(run_cv(f, X, y, g, "record", 5, 2))["acc"][0]
            sub = summarize(run_cv(f, X, y, g, "subject", 5, 2))["acc"][0]
            entry[mn] = dict(record=rec, subject=sub)
        rows.append(entry)
        print(f"[pdb] win={s:4.1f}s wps={wps:5.1f} "
              + " ".join(f"{mn}:{entry[mn]['record']:.3f}/{entry[mn]['subject']:.3f}"
                         for mn in MODELS), flush=True)
    return rows


def main():
    t0 = time.time()
    out = dict(gaitndd=sweep_ndd(), gaitpdb=sweep_pdb())
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
