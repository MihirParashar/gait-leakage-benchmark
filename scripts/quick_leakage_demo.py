"""Proof-of-concept: show the record-wise vs subject-wise leakage gap on the
gaitndd 4-class problem. This is a sanity check, not the final experiment."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gait_data import load_gaitndd, build_windowed_dataset, NDD_ASYM_PAIRS
from evaluation import run_cv, summarize, majority_baseline
import models as M

recs = load_gaitndd()
X, y, g, names = build_windowed_dataset(recs, win=20, step=10,
                                        asym_pairs=NDD_ASYM_PAIRS)
print(f"gaitndd 4-class | windows={X.shape[0]} feats={X.shape[1]} "
      f"subjects={len(set(g))} | majority baseline={majority_baseline(y):.3f}\n")

print(f"{'model':8s} {'record-wise acc':>22s} {'subject-wise acc':>22s} "
      f"{'LOSO acc':>16s} {'LOSO subj-vote':>16s}")
for name in ["logreg", "rf", "hgb"]:
    f = M.REGISTRY[name]
    rec = summarize(run_cv(f, X, y, g, "record", n_splits=5, n_repeats=3))
    sub = summarize(run_cv(f, X, y, g, "subject", n_splits=5, n_repeats=3))
    loso = run_cv(f, X, y, g, "loso")
    losos = summarize(loso)
    print(f"{name:8s} "
          f"{rec['acc'][0]:.3f} [{rec['acc'][1]:.3f},{rec['acc'][2]:.3f}]  "
          f"{sub['acc'][0]:.3f} [{sub['acc'][1]:.3f},{sub['acc'][2]:.3f}]  "
          f"{losos['acc'][0]:.3f}        {loso['subj_acc']:.3f}")
