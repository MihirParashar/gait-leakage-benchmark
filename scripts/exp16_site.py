"""Experiment 16 -- is the collection SITE a second leakage channel on gaitpdb?

WHY THIS EXISTS
---------------
The paper's Limitations concede that gaitpdb pools three separately-collected
studies (Ga, Ju, Si) and that "session/site leakage is a channel we flag but do not
measure". This script measures it. There are two logically distinct questions and
they have different answers, so we run both.

(A) IS SITE AN *IDENTITY* CHANNEL?  Re-run the audit with s = site instead of
    s = subject. Prop. 1 applies verbatim to any grouping variable: if knowing the
    group determines the label (kappa) and the group is recoverable from x (rho),
    a leaky protocol hands out rho*kappa for free. This is a specificity test of
    our own tool -- we have no stake in it firing.

(B) DOES SITE SHIFT INFLATE *SUBJECT-DISJOINT* NUMBERS?  A subject-disjoint split
    does not close the site channel: LOSO trains on subjects from all three studies
    and tests on a subject whose study the model has already seen. Leave-one-SITE-out
    (LOSiO) is the external-validity test. If LOSiO << subject-disjoint CV, then
    subject-disjoint splitting -- the fix this paper recommends -- is itself
    optimistic, which is exactly the "necessary but not sufficient" claim of Sec. 6.4.

THE CONTROL THAT MAKES (B) INTERPRETABLE
----------------------------------------
LOSiO trains on fewer subjects than 5-fold subject CV, so a raw drop is confounded
with training-set size. We therefore add a SIZE-MATCHED random subject split: same
number of training subjects, same number of test subjects as the corresponding
LOSiO fold, but drawn at random across sites. Any gap that survives that control is
attributable to site shift and not to having less data.

CPU-only, ~10-20 min. -> results/exp16_site.json
"""
import sys, os, json, time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import accuracy_score

import models as M
import tasks as T
import leakaudit as LA
from evaluation import majority_baseline

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp16_site.json")

MODELS = ["logreg", "rf"]
N_SPLITS = 5
N_MATCHED_REPEATS = 20          # random size-matched splits per LOSiO fold
SEED = 0


def site_of(subject_id: str) -> str:
    """gaitpdb subject ids are '<Site><Grp><Num>', e.g. GaPt03 -> 'Ga'."""
    return subject_id[:2]


def subject_vote(groups_te, y_te, pred):
    """Subject-level accuracy by majority vote over that subject's windows."""
    votes, gold = {}, {}
    for g, t, p in zip(groups_te, y_te, pred):
        votes.setdefault(g, []).append(p)
        gold[g] = t
    correct = sum(Counter(v).most_common(1)[0][0] == gold[g]
                  for g, v in votes.items())
    return correct / len(votes), len(votes)


def fit_eval(factory, X, y, groups, tr, te):
    """Fit on tr, evaluate on te. Returns (window acc, subject acc, n test subj)."""
    m = factory().fit(X[tr], y[tr])
    pred = m.predict(X[te])
    wacc = accuracy_score(y[te], pred)
    sacc, nsub = subject_vote(groups[te], y[te], pred)
    return float(wacc), float(sacc), nsub


# --------------------------------------------------------------------------- #
# (A) site as an identity channel
# --------------------------------------------------------------------------- #
def site_as_identity(X, y, sites, subjects):
    """Run the audit with the SITE as the grouping variable."""
    rep = LA.audit(X, sites, y, n_splits=N_SPLITS, seed=SEED,
                   run_identity_only=True)
    print(rep, flush=True)

    # Composition: does knowing the site tell you the label at all?
    comp = {}
    for st in sorted(set(sites)):
        m = sites == st
        subj = sorted(set(subjects[m]))
        # per-SUBJECT composition (the unit that matters), not per-window
        lab = {s: y[subjects == s][0] for s in subj}
        c = Counter(lab.values())
        n = sum(c.values())
        comp[st] = {"n_subjects": n, "n_windows": int(m.sum()),
                    "counts": dict(c),
                    "modal_label": c.most_common(1)[0][0],
                    "pd_frac": float(c.get("pd", 0) / n)}
    return rep, comp


def site_reid(X, sites):
    """Can a model tell which STUDY a window came from? Establishes that
    site-specific artifacts exist at all, independent of whether they carry
    the label."""
    out = {}
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    for name in MODELS:
        f = getattr(M, name)
        accs = [accuracy_score(sites[te], f().fit(X[tr], sites[tr]).predict(X[te]))
                for tr, te in skf.split(X, sites)]
        out[name] = {"acc": float(np.mean(accs)), "sd": float(np.std(accs))}
        print(f"  [site re-ID/{name}] acc={np.mean(accs):.3f}", flush=True)
    out["chance"] = float(Counter(sites).most_common(1)[0][1] / len(sites))
    return out


# --------------------------------------------------------------------------- #
# (B) does site shift inflate subject-disjoint numbers?
# --------------------------------------------------------------------------- #
def leave_one_site_out(X, y, groups, sites, rng):
    """LOSiO vs a size-matched random subject-disjoint split."""
    out = {}
    subjects = np.array(sorted(set(groups)))
    subj_site = {s: site_of(s) for s in subjects}

    for name in MODELS:
        f = getattr(M, name)
        folds = []
        for st in sorted(set(sites)):
            te = np.where(sites == st)[0]
            tr = np.where(sites != st)[0]
            n_tr_subj = len({groups[i] for i in tr})
            n_te_subj = len({groups[i] for i in te})
            wacc, sacc, nsub = fit_eval(f, X, y, groups, tr, te)
            maj = majority_baseline(y[te])

            # size-matched random subject split: same subject counts, sites mixed
            matched_w, matched_s = [], []
            for r in range(N_MATCHED_REPEATS):
                perm = rng.permutation(subjects)
                te_subj = set(perm[:n_te_subj])
                mte = np.array([g in te_subj for g in groups])
                if len(set(y[mte])) < 2 or len(set(y[~mte])) < 2:
                    continue
                w2, s2, _ = fit_eval(f, X, y, groups,
                                     np.where(~mte)[0], np.where(mte)[0])
                matched_w.append(w2)
                matched_s.append(s2)

            rec = {
                "site": st, "n_test_subjects": n_te_subj,
                "n_train_subjects": n_tr_subj,
                "losio_window_acc": wacc, "losio_subject_acc": sacc,
                "majority_baseline": float(maj),
                "matched_window_acc": float(np.mean(matched_w)),
                "matched_window_sd": float(np.std(matched_w)),
                "matched_subject_acc": float(np.mean(matched_s)),
                "matched_subject_sd": float(np.std(matched_s)),
                "site_penalty_window": float(wacc - np.mean(matched_w)),
                "site_penalty_subject": float(sacc - np.mean(matched_s)),
            }
            folds.append(rec)
            print(f"  [LOSiO/{name}] test={st} n={n_te_subj:3d} "
                  f"win={wacc:.3f} subj={sacc:.3f} | "
                  f"matched win={np.mean(matched_w):.3f} subj={np.mean(matched_s):.3f} "
                  f"| penalty(subj)={sacc-np.mean(matched_s):+.3f}", flush=True)

        # subject-disjoint 5-fold with sites MIXED (the standard "honest" protocol)
        gkf = GroupKFold(n_splits=N_SPLITS)
        mixed_w, mixed_s = [], []
        for tr, te in gkf.split(X, y, groups):
            w, s, _ = fit_eval(f, X, y, groups, tr, te)
            mixed_w.append(w)
            mixed_s.append(s)

        out[name] = {
            "folds": folds,
            "losio_window_acc": float(np.mean([f_["losio_window_acc"] for f_ in folds])),
            "losio_subject_acc": float(np.mean([f_["losio_subject_acc"] for f_ in folds])),
            "matched_window_acc": float(np.mean([f_["matched_window_acc"] for f_ in folds])),
            "matched_subject_acc": float(np.mean([f_["matched_subject_acc"] for f_ in folds])),
            "site_penalty_window": float(np.mean([f_["site_penalty_window"] for f_ in folds])),
            "site_penalty_subject": float(np.mean([f_["site_penalty_subject"] for f_ in folds])),
            "mixed_site_window_acc": float(np.mean(mixed_w)),
            "mixed_site_subject_acc": float(np.mean(mixed_s)),
        }
        print(f"  [{name}] MEAN losio_subj={out[name]['losio_subject_acc']:.3f} "
              f"matched_subj={out[name]['matched_subject_acc']:.3f} "
              f"mixed5fold_subj={out[name]['mixed_site_subject_acc']:.3f}", flush=True)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    X, y, groups, _ = T.pdb_dataset(win=500, step=250)
    sites = np.array([site_of(g) for g in groups])
    print(f"[data] {len(X)} windows, {len(set(groups))} subjects, "
          f"{len(set(sites))} sites {sorted(set(sites))}", flush=True)

    print("\n--- (A) is SITE an identity channel? ---", flush=True)
    rep, comp = site_as_identity(X, y, sites, groups)
    for st, c in comp.items():
        print(f"  {st}: {c['n_subjects']:3d} subjects, PD frac={c['pd_frac']:.3f}, "
              f"modal={c['modal_label']}", flush=True)

    print("\n--- site re-identifiability ---", flush=True)
    reid = site_reid(X, sites)

    print("\n--- (B) leave-one-SITE-out vs size-matched subject split ---", flush=True)
    gen = leave_one_site_out(X, y, groups, sites, rng)

    out = {
        "n_windows": int(len(X)), "n_subjects": int(len(set(groups))),
        "n_sites": int(len(set(sites))),
        "site_composition": comp,
        "site_as_identity": {
            "kappa": rep.kappa, "rho_tilde": rep.rho_tilde,
            "rho_overall": rep.rho_overall, "bound": rep.bound,
            "majority_baseline": rep.majority_baseline,
            "leakage_capacity": rep.leakage_capacity,
            "identity_only_acc": rep.identity_only_acc,
            "recommendation": rep.recommendation,
        },
        "site_reid": reid,
        "generalization": gen,
        "config": {"win": 500, "step": 250, "models": MODELS,
                   "n_matched_repeats": N_MATCHED_REPEATS, "seed": SEED},
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
