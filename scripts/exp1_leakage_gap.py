"""Experiment 1 -- the leakage gap.

For every (task, model) we measure window-level performance under three
protocols (record-wise / subject-wise / LOSO) holding features, windows and
model fixed. The difference between record-wise and the honest protocols is the
leakage-induced inflation. Results are streamed to results/exp1_leakage.json so
partial progress is always readable.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import tasks as T
from evaluation import run_cv, summarize, majority_baseline
import models as M

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp1_leakage.json")


def to_disease(y):
    return np.array(["control" if v == "control" else "disease" for v in y])


def build_tasks():
    tasks = []
    # gaitndd 4-class
    X, y, g, names = T.ndd_dataset(win=20, step=10)
    tasks.append(dict(name="ndd_4class", X=X, y=y, g=g, n_feat=len(names),
                      repeats=5, loso_models=list(M.REGISTRY)))
    # gaitndd binary control vs (PD/HD/ALS)
    tasks.append(dict(name="ndd_ctrl_vs_disease", X=X, y=to_disease(y), g=g,
                      n_feat=len(names), repeats=5, loso_models=list(M.REGISTRY)))
    # gaitpdb PD vs control
    Xp, yp, gp, namesp = T.pdb_dataset(win=500, step=250)
    tasks.append(dict(name="pdb_pd_vs_ctrl", X=Xp, y=yp, g=gp, n_feat=len(namesp),
                      repeats=2, loso_models=M.LIGHT))
    return tasks


def main():
    all_res = {}
    t_start = time.time()
    for task in build_tasks():
        X, y, g = task["X"], task["y"], task["g"]
        nm = task["name"]
        print(f"\n##### {nm} | windows={X.shape[0]} feats={task['n_feat']} "
              f"subjects={len(set(g))} majority={majority_baseline(y):.3f}",
              flush=True)
        all_res[nm] = dict(
            n_windows=int(X.shape[0]), n_features=int(task["n_feat"]),
            n_subjects=int(len(set(g))), majority=float(majority_baseline(y)),
            classes=sorted(set(map(str, y))), models={})
        for mname, factory in M.REGISTRY.items():
            row = {}
            rec = summarize(run_cv(factory, X, y, g, "record", 5, task["repeats"]))
            sub = summarize(run_cv(factory, X, y, g, "subject", 5, task["repeats"]))
            row["record"] = {k: list(map(float, rec[k])) for k in rec}
            row["subject"] = {k: list(map(float, sub[k])) for k in sub}
            if mname in task["loso_models"]:
                loso = run_cv(factory, X, y, g, "loso")
                lsum = summarize(loso)
                row["loso"] = {k: list(map(float, lsum[k])) for k in lsum}
                row["loso_subject_vote"] = dict(acc=float(loso["subj_acc"]),
                                                f1=float(loso["subj_f1"]))
                row["loso_confusion"] = (loso["subj_cm"].tolist()
                                         if loso["subj_cm"] is not None else None)
                row["loso_labels"] = loso["subj_labels"]
            infl = rec["acc"][0] - (row.get("loso_subject_vote", {}).get("acc",
                                                                          sub["acc"][0]))
            row["inflation_acc"] = float(infl)
            all_res[nm]["models"][mname] = row
            with open(OUT, "w") as fh:
                json.dump(all_res, fh, indent=2)
            print(f"  {mname:7s} rec={rec['acc'][0]:.3f} sub={sub['acc'][0]:.3f} "
                  f"loso={row.get('loso_subject_vote',{}).get('acc', float('nan')):.3f} "
                  f"infl={infl:+.3f}  [{time.time()-t_start:.0f}s]", flush=True)
    print(f"\nDONE in {time.time()-t_start:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
