"""Fast end-to-end sanity check on BOTH datasets (logreg + rf only)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import tasks as T
from evaluation import run_cv, summarize, majority_baseline
import models as M

def show(tag, X, y, g):
    print(f"\n=== {tag} ===", flush=True)
    print(f"windows={X.shape[0]} feats={X.shape[1]} subjects={len(set(g))} "
          f"majority={majority_baseline(y):.3f}", flush=True)
    for name in ["logreg", "rf"]:
        f = M.REGISTRY[name]
        rec = summarize(run_cv(f, X, y, g, "record", 5, 3))["acc"]
        sub = summarize(run_cv(f, X, y, g, "subject", 5, 3))["acc"]
        loso = run_cv(f, X, y, g, "loso")
        print(f"  {name:7s} record={rec[0]:.3f}  subject={sub[0]:.3f}  "
              f"LOSO(win)={summarize(loso)['acc'][0]:.3f}  "
              f"LOSO(subj)={loso['subj_acc']:.3f}  inflation={rec[0]-loso['subj_acc']:+.3f}",
              flush=True)

t0 = time.time()
X, y, g, n = T.ndd_dataset(win=20, step=10)
show("gaitndd 4-class (win=20 strides)", X, y, g)

X, y, g, n = T.pdb_dataset(win=500, step=250)
show("gaitpdb PD-vs-control (win=5s)", X, y, g)
print(f"\ntotal time {time.time()-t0:.1f}s", flush=True)
