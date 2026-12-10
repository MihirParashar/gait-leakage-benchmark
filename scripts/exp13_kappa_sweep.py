"""Experiment 13 -- a controlled sweep of kappa: turning the rho*kappa ordering
into a quantitative law.

WHY THIS EXISTS
---------------
Across our four datasets, kappa takes essentially two values: 1.0 (gait, voice --
one diagnosis per subject) and 0.20 (HAR). That is enough to show the *ordering*
Prop. 1 predicts, but it is only two points; a reviewer is entitled to ask whether
rho*kappa is a real functional law or a post-hoc rationalization of "gait leaks and
HAR does not".

So we dial kappa continuously, on a dataset where we control it exactly.

THE DESIGN
----------
Take a kappa=1 dataset (gaitndd, gaitpdb). For a mixing weight q, relabel each
window independently:

    with probability q      keep the subject's true label      (identity-determined)
    with probability 1 - q  draw a label uniformly at random   (identity-independent)

This sweeps kappa from ~chance (q=0) to 1 (q=1). Crucially it *never touches X*,
so subject re-identifiability rho is held FIXED by construction -- the features are
byte-identical across the sweep. Any change in leakage is therefore attributable to
kappa alone. This is the controlled experiment the cross-dataset comparison cannot
be: there, rho and kappa both vary and the domains differ in a hundred other ways.

WHAT PROP. 1 PREDICTS
---------------------
  (a) The identity-only classifier's accuracy should track rho_tilde * kappa along
      the whole sweep -- not merely stay above it. The bound is achieved, not just
      respected, because the identity channel is the ONLY channel this classifier
      has.
  (b) The leakage gap of a real (disease-trained) model should grow with kappa,
      vanishing as kappa -> chance. Leakage danger is a function of kappa, not an
      intrinsic property of the modality.

Both are falsifiable: nothing forces the measured curve onto the predicted line.

CPU-only; ~10-20 min. Writes results/exp13_kappa_sweep.json.
"""
import sys, os, json, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

import tasks as T
import models as M
import evaluation as E
from exp8_identity_oracle import identity_only

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp13_kappa_sweep.json")

QS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SEEDS = [0, 1, 2]


def corrupt(y, q, rng):
    """Keep the true (subject-determined) label w.p. q; else draw uniformly.

    q=1 leaves the dataset untouched (kappa=1). q=0 makes the label independent of
    identity, so kappa falls to the modal rate of a uniform draw. Note we corrupt
    at the WINDOW level, which is what breaks the identity->label map: a subject's
    windows no longer share one label.
    """
    y = np.asarray(y)
    labels = np.unique(y)
    keep = rng.random(len(y)) < q
    rand = rng.choice(labels, size=len(y))
    return np.where(keep, y, rand)


def real_model_gap(X, y, groups, n_splits=5, seed=0):
    """Record-wise minus subject-wise accuracy for a disease-trained random forest.

    This is the quantity a practitioner would actually be fooled by, measured on the
    corrupted labels -- i.e. the leakage gap as a function of kappa.
    """
    rec = E.run_cv(M.REGISTRY["rf"], X, y, groups, protocol="record",
                   n_splits=n_splits, seed=seed)
    sub = E.run_cv(M.REGISTRY["rf"], X, y, groups, protocol="subject",
                   n_splits=n_splits, seed=seed)
    r, s = float(np.mean(rec["acc"])), float(np.mean(sub["acc"]))
    return r, s, r - s


def sweep(tag, X, y, groups, n_splits=5):
    rows = []
    for q in QS:
        for seed in SEEDS:
            rng = np.random.default_rng(1000 * seed + int(100 * q))
            yc = corrupt(y, q, rng)

            # the disease-blind classifier, on the corrupted labels
            io = identity_only(X, yc, groups, n_splits=n_splits, seed=seed,
                               stratify_by="subject")
            rec, sub, gap = real_model_gap(X, yc, groups, n_splits=n_splits,
                                           seed=seed)

            rows.append(dict(
                q=q, seed=seed,
                rho=io["rho"][0], rho_tilde=io["rho_tilde"][0],
                kappa=io["kappa"][0], bound=io["bound"][0],
                acc_identity=io["acc_identity"][0],
                bound_holds=io["bound_holds"],
                majority=io["majority"],
                rf_record=rec, rf_subject=sub, rf_gap=gap,
            ))
            print(f"  [{tag}] q={q:.1f} seed={seed} | rho~={io['rho_tilde'][0]:.3f} "
                  f"kappa={io['kappa'][0]:.3f} bound={io['bound'][0]:.3f} "
                  f"id-only={io['acc_identity'][0]:.3f} "
                  f"| RF rec={rec:.3f} sub={sub:.3f} gap={100*gap:+.1f}pts",
                  flush=True)
    return rows


def summarize(rows):
    """Fit the predicted law acc_identity = rho_tilde * kappa and report residuals."""
    b = np.array([r["bound"] for r in rows])
    a = np.array([r["acc_identity"] for r in rows])
    k = np.array([r["kappa"] for r in rows])
    g = np.array([r["rf_gap"] for r in rows])
    rho = np.array([r["rho"] for r in rows])

    # how well does the bound PREDICT (not merely bound) the achieved accuracy?
    mae = float(np.mean(np.abs(a - b)))
    slope, intercept = np.polyfit(b, a, 1)
    corr_ab = float(np.corrcoef(b, a)[0, 1])
    # does the real-model gap track kappa?
    corr_kg = float(np.corrcoef(k, g)[0, 1])
    return dict(
        n_points=len(rows),
        bound_holds_all=bool(all(r["bound_holds"] for r in rows)),
        mae_identity_vs_bound=mae,
        fit_slope=float(slope), fit_intercept=float(intercept),
        corr_bound_vs_identity=corr_ab,
        corr_kappa_vs_gap=corr_kg,
        rho_mean=float(rho.mean()), rho_std=float(rho.std()),
        kappa_min=float(k.min()), kappa_max=float(k.max()),
        gap_at_min_kappa=float(g[k.argmin()]),
        gap_at_max_kappa=float(g[k.argmax()]),
    )


def main():
    t0 = time.time()
    out = {}

    X, y, g, _ = T.ndd_dataset(win=20, step=10)
    print("[gaitndd 4-class]", flush=True)
    out["ndd_4class"] = dict(rows=sweep("ndd", X, y, g))
    out["ndd_4class"]["summary"] = summarize(out["ndd_4class"]["rows"])
    json.dump(out, open(OUT, "w"), indent=2)

    Xp, yp, gp, _ = T.pdb_dataset(win=500, step=250)
    print("[gaitpdb PD/ctrl]", flush=True)
    out["pdb_pd_vs_ctrl"] = dict(rows=sweep("pdb", Xp, yp, gp))
    out["pdb_pd_vs_ctrl"]["summary"] = summarize(out["pdb_pd_vs_ctrl"]["rows"])
    json.dump(out, open(OUT, "w"), indent=2)

    for tag, d in out.items():
        s = d["summary"]
        print(f"\n[{tag}] rho held fixed at {s['rho_mean']:.3f} "
              f"(sd {s['rho_std']:.4f}) across the sweep")
        print(f"  identity-only vs predicted rho~*kappa: MAE={s['mae_identity_vs_bound']:.4f}, "
              f"slope={s['fit_slope']:.3f}, r={s['corr_bound_vs_identity']:.4f}, "
              f"bound holds everywhere: {s['bound_holds_all']}")
        print(f"  real-model leakage gap vs kappa: r={s['corr_kappa_vs_gap']:.3f}; "
              f"gap {100*s['gap_at_min_kappa']:+.1f} pts at kappa={s['kappa_min']:.2f} "
              f"-> {100*s['gap_at_max_kappa']:+.1f} pts at kappa={s['kappa_max']:.2f}")

    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
