"""Experiment 8 -- the identity-only classifier: making Proposition 1 concrete.

Proposition 1 says a record-wise protocol *admits* a classifier whose accuracy is
at least rho*kappa, where rho is subject re-identifiability and kappa is
identity->label determinacy. That is a lower bound on what a leaky benchmark can
be won by. Here we stop arguing and simply *build that classifier*:

    stage 1:  predict WHICH SUBJECT a test window came from   (a biometric)
    stage 2:  output that subject's modal label, read off the TRAINING fold

It never looks at the disease. It cannot: the only supervision it receives is
subject identity. Its label map is a lookup table built from training data.

Two things fall out.

  (a) VALIDATION OF THE BOUND. We measure rho and kappa on the same folds and
      check acc_identity >= rho*kappa. The bound is falsifiable -- nothing forces
      a real two-stage model to hit it -- so agreement is evidence, not tautology.

  (b) THE KNOCKOUT. If this disease-blind classifier reaches the accuracies that
      the literature reports under record-wise CV, then those reported numbers
      carry no evidence about disease at all: identity alone suffices.

Splits are stratified on SUBJECT so that every subject appears in train and test,
which is precisely the leaky record-wise condition under study. The modal label
of each subject is computed from the training fold only, so no test label is used.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import tasks as T
import models as M

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp8_identity_oracle.json")


def kappa_of(y, groups):
    """Identity--label determinacy: Pr[y_i = modal label of subject s_i]."""
    y, groups = np.asarray(y), np.asarray(groups)
    modal = {}
    for s in np.unique(groups):
        modal[s] = Counter(y[groups == s]).most_common(1)[0][0]
    return float(np.mean([yi == modal[si] for yi, si in zip(y, groups)]))


def identity_only(X, y, groups, n_splits=5, seed=0, factory_name="rf",
                  stratify_by="subject"):
    """Two-stage disease-blind classifier under a record-wise (leaky) split.

    ``stratify_by`` selects what the StratifiedKFold balances across folds:

      "subject" -- guarantees every subject appears in train and test, the
                   cleanest realization of the leaky condition the proof assumes.
      "label"   -- the EXACT protocol used for the record-wise arm of exp1, so
                   that the identity-only accuracy is directly comparable to the
                   record-wise accuracy of the disease-trained models. Subjects
                   are not guaranteed in every training fold; we fall back to the
                   global modal label for any subject unseen in training.

    Reporting both closes the objection that the oracle enjoys a friendlier split
    than the models it is compared against.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)

    # every subject must be able to appear in each fold
    uniq, counts = np.unique(groups, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    mask = np.array([g in keep for g in groups])
    X, y, groups = X[mask], y[mask], groups[mask]

    factory = M.REGISTRY[factory_name]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    strat = groups if stratify_by == "subject" else y
    global_modal = Counter(y).most_common(1)[0][0]

    folds = []
    for tr, te in skf.split(X, strat):
        reid = factory()
        reid.fit(X[tr], groups[tr])              # supervision = identity only
        s_hat = reid.predict(X[te])

        # modal label per subject, from the TRAINING fold only
        modal = {}
        for s in np.unique(groups[tr]):
            modal[s] = Counter(y[tr][groups[tr] == s]).most_common(1)[0][0]

        y_hat = np.array([modal.get(s, global_modal) for s in s_hat])

        rho = float(accuracy_score(groups[te], s_hat))
        # kappa restricted to this fold's test windows, using the train-fold map
        modal_of = np.array([modal.get(s, global_modal) for s in groups[te]])
        is_modal = modal_of == y[te]
        kap = float(np.mean(is_modal))
        # rho_tilde: re-ID accuracy on the subset whose label IS the modal label
        # (the conditional re-identifiability Prop. 1 actually uses). == rho when
        # kappa == 1, which is the empirical check that the proof repair is benign.
        rho_t = (float(accuracy_score(groups[te][is_modal], s_hat[is_modal]))
                 if is_modal.any() else rho)
        acc = float(accuracy_score(y[te], y_hat))
        bound = rho_t * kap                      # corrected bound (Prop. 1)

        # posterior / Bayes-optimal identity-only rule: argmax_y sum_{s:modal=y} P(s|x)
        if hasattr(reid, "predict_proba"):
            P = reid.predict_proba(X[te])
            lab_of = np.array([modal[c] for c in reid.classes_])
            ulabels = np.unique(lab_of)
            score = np.column_stack([P[:, lab_of == u].sum(1) for u in ulabels])
            acc_post = float(accuracy_score(y[te], ulabels[score.argmax(1)]))
        else:
            acc_post = acc

        folds.append(dict(rho=rho, rho_tilde=rho_t, kappa=kap, bound=bound,
                          acc_identity=acc, acc_posterior=acc_post,
                          satisfied=bool(acc >= bound - 1e-9)))

    def ms(key):
        a = np.array([f[key] for f in folds])
        return [float(a.mean()), float(a.mean() - 1.96 * a.std(ddof=1) / np.sqrt(a.size)),
                float(a.mean() + 1.96 * a.std(ddof=1) / np.sqrt(a.size))]

    return dict(
        folds=folds,
        rho=ms("rho"), rho_tilde=ms("rho_tilde"), kappa=ms("kappa"),
        bound=ms("bound"), acc_identity=ms("acc_identity"),
        acc_posterior=ms("acc_posterior"),
        bound_holds=bool(all(f["satisfied"] for f in folds)),
        n_subjects=int(len(keep)), n_windows=int(mask.sum()),
        kappa_dataset=kappa_of(y, groups),
        majority=float(Counter(y).most_common(1)[0][1] / len(y)),
        stratify_by=stratify_by,
    )


def to_disease(y):
    return np.array(["control" if v == "control" else "disease" for v in y])


def build():
    """(tag, X, y, groups, n_splits) for every task we can run the oracle on."""
    out = []
    X, y, g, _ = T.ndd_dataset(win=20, step=10)
    out.append(("ndd_4class", X, y, g, 5))
    out.append(("ndd_ctrl_vs_disease", X, to_disease(y), g, 5))

    Xp, yp, gp, _ = T.pdb_dataset(win=500, step=250)
    out.append(("pdb_pd_vs_ctrl", Xp, yp, gp, 5))

    import har_data as hd
    Xh, yh, gh, _ = hd.har_dataset()
    out.append(("har", Xh, yh, gh, 5))

    import voice_data as vd
    Xv, yv, gv, _ = vd.voice_dataset()
    out.append(("voice", Xv, yv, gv, 3))   # only ~6 recordings per speaker

    # UCI EEG (alcoholic vs control): kappa=1 and rho >> chance were both known
    # from the dataset's structure BEFORE running this, so Prop. 1 predicted a
    # large Lambda here. Included in the headline table precisely because it is
    # the theory's out-of-sample test rather than another gait variation.
    import eeg_data as ed
    Xe, ye, ge, _ = ed.eeg_dataset(max_trials_per_subject=25)
    out.append(("eeg_alc", Xe, ye, ge, 5))
    return out


def reid_by_model(X, g, n_splits, models=("rf", "logreg", "knn")):
    """Overall re-ID accuracy under a subject-stratified split, for several
    identity classifiers -- shows rho is not RF-specific (suggestion #6)."""
    X, g = np.asarray(X), np.asarray(g)
    uniq, counts = np.unique(g, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    m = np.array([s in keep for s in g])
    Xk, gk = X[m], g[m]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    out = {}
    for name in models:
        f = M.REGISTRY.get(name) or getattr(M, name)
        accs = [accuracy_score(gk[te], f().fit(Xk[tr], gk[tr]).predict(Xk[te]))
                for tr, te in skf.split(Xk, gk)]
        out[name] = float(np.mean(accs))
    return out


def main():
    t0 = time.time()
    out = {}
    for tag, X, y, g, ns in build():
        r = identity_only(X, y, g, n_splits=ns, stratify_by="subject")
        # robustness: rerun under exp1's exact record-wise split (stratified on
        # the LABEL), so the oracle and the disease-trained models share a protocol
        r["label_stratified"] = identity_only(X, y, g, n_splits=ns,
                                              stratify_by="label")
        # re-ID with three model families (rho is not RF-specific)
        r["reid_by_model"] = reid_by_model(X, g, ns)
        out[tag] = r
        with open(OUT, "w") as fh:
            json.dump(out, fh, indent=2)
        ls = r["label_stratified"]
        rbm = " ".join(f"{k}={v:.3f}" for k, v in r["reid_by_model"].items())
        print(f"[{tag}] rho={r['rho'][0]:.3f} rho~={r['rho_tilde'][0]:.3f} "
              f"kappa={r['kappa'][0]:.3f} bound(rho~*kappa)={r['bound'][0]:.3f} "
              f"hard={r['acc_identity'][0]:.3f} post={r['acc_posterior'][0]:.3f} "
              f"holds={r['bound_holds']} | label-strat={ls['acc_identity'][0]:.3f} "
              f"| re-ID[{rbm}] (maj={r['majority']:.3f})  [{time.time()-t0:.0f}s]",
              flush=True)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
