"""Experiment 14 -- the permutation baseline of Chaibub Neto et al. (KDD 2019).

WHY THIS EXISTS
---------------
"A permutation approach to assess confounding in machine learning applications for
digital health" (Chaibub Neto, Perumal, Pratap, Bot, Mangravite, Omberg; KDD '19) is
the closest methodological relative of this paper. It detects *identity confounding*
in repeated-measurement digital-health data using permutation tests. A reviewer is
entitled to ask what rho*kappa buys that their test does not, and we cannot answer
that by assertion. So we run their test.

THE TWO NULLS
-------------
Given a record-wise (leaky) protocol and an observed accuracy, we build two null
distributions by refitting the model on permuted labels:

  unrestricted : shuffle y across ALL windows, destroying both the disease signal AND
                 the subject->label map. This is the *standard* permutation test that
                 most papers would reach for. Null accuracy ~ chance.

  restricted   : permute the labels at the SUBJECT level -- reassign the diagnoses
                 among subjects, then give every window of a subject that subject's
                 new label. This preserves the identity->label structure (kappa is
                 unchanged) while destroying any true association between the SIGNAL
                 and the disease. This is the Chaibub Neto null: it asks whether the
                 observed accuracy exceeds what subject identity alone can buy.

The contrast is the whole point:

  * Against the UNRESTRICTED null, a leaky record-wise score is wildly "significant"
    (p ~ 0). The standard permutation test does NOT detect identity leakage -- it
    certifies it as real signal. That is a result worth showing.

  * Against the RESTRICTED null, a leaky record-wise score should NOT be significant
    on a dataset whose accuracy is explained by identity. If it is not, the reported
    number carries no evidence of disease signal beyond identity.

WHAT THIS ADDS, AND WHAT IT DOES NOT
------------------------------------
Their test is post-hoc and model-dependent: it audits *a fitted model* and returns a
p-value, and it costs one full CV refit per permutation (we use 200). Our Lambda is
computed from (x, s, y) alone -- no model, no test labels, no refits -- so it is
available *before* training and bounds what the protocol offers *every* model. It
returns a magnitude in accuracy points rather than a verdict on one classifier.

They should AGREE on which datasets are exposed. If they do, that is mutual
validation, and the contribution is the cheaper, earlier, model-free statistic --
not a claim that the permutation test is wrong. If they disagree, we want to know.

CPU-only. ~30-60 min. Writes results/exp14_permutation.json.
"""
import sys, os, json, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import tasks as T
import models as M

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp14_permutation.json")

N_PERM = 200
N_SPLITS = 5
SEED = 0
MODEL = "rf"


def record_wise_acc(X, y, groups, seed=0):
    """Accuracy under the leaky record-wise protocol (stratified on the label,
    exactly the arm of exp1 that the literature's numbers correspond to)."""
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(X, y):
        m = M.REGISTRY[MODEL]().fit(X[tr], y[tr])
        accs.append(accuracy_score(y[te], m.predict(X[te])))
    return float(np.mean(accs))


def permute_unrestricted(y, groups, rng):
    """Standard permutation: shuffle labels across all observations."""
    return rng.permutation(y)


def permute_restricted(y, groups, rng):
    """Chaibub Neto: permute the SUBJECT-level label assignment.

    Each subject keeps a single label (so kappa is preserved exactly), but which
    label they get is shuffled among subjects. This destroys the signal->disease
    association while leaving the identity->label channel wide open.
    """
    subs = np.unique(groups)
    # each subject's (modal) label
    lab = np.array([y[groups == s][0] if len(set(y[groups == s])) == 1
                    else np.bincount(
                        np.unique(y, return_inverse=True)[1][groups == s]).argmax()
                    for s in subs])
    if lab.dtype.kind in "iu":
        pass
    perm = rng.permutation(lab)
    mapping = dict(zip(subs, perm))
    return np.array([mapping[s] for s in groups])


def run(tag, X, y, groups, n_perm=N_PERM):
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    t0 = time.time()
    observed = record_wise_acc(X, y, groups, seed=SEED)

    out = dict(tag=tag, observed_record_acc=observed, n_perm=int(n_perm),
               n_windows=int(len(y)), n_subjects=int(len(np.unique(groups))),
               model=MODEL)

    for name, permfn in (("unrestricted", permute_unrestricted),
                         ("restricted", permute_restricted)):
        rng = np.random.default_rng(SEED)
        null = []
        for i in range(n_perm):
            yp = permfn(y, groups, rng)
            null.append(record_wise_acc(X, yp, groups, seed=SEED))
            if (i + 1) % 50 == 0:
                print(f"    [{tag}/{name}] {i+1}/{n_perm} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        null = np.array(null)
        # one-sided p: how often does the null match or beat the observed score?
        p = float((1 + (null >= observed).sum()) / (1 + len(null)))
        out[name] = dict(
            null_mean=float(null.mean()), null_sd=float(null.std()),
            null_q95=float(np.quantile(null, 0.95)),
            null_max=float(null.max()), p_value=p,
            significant=bool(p < 0.05),
        )
        print(f"  [{tag}/{name}] null={null.mean():.3f}+-{null.std():.3f} "
              f"(q95={np.quantile(null,0.95):.3f})  observed={observed:.3f}  "
              f"p={p:.4f}  {'SIGNIF' if p < 0.05 else 'n.s.'}", flush=True)

    out["seconds"] = round(time.time() - t0, 1)
    return out


def build():
    tasks = []
    X, y, g, _ = T.ndd_dataset(win=20, step=10)
    tasks.append(("ndd_4class", X, y, g))

    Xp, yp, gp, _ = T.pdb_dataset(win=500, step=250)
    tasks.append(("pdb_pd_vs_ctrl", Xp, yp, gp))

    import har_data as hd
    Xh, yh, gh, _ = hd.har_dataset()
    tasks.append(("har", Xh, yh, gh))
    return tasks


def main():
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for tag, X, y, g in build():
        print(f"[{tag}] n={len(y)} subjects={len(set(g))}", flush=True)
        out[tag] = run(tag, X, y, g)
        json.dump(out, open(OUT, "w"), indent=2)

    print("\n=== SUMMARY ===================================================")
    print(f"{'task':18s} {'observed':>9s} {'unrestr.null':>13s} {'p':>8s} "
          f"{'restr.null':>11s} {'p':>8s}")
    for tag, d in out.items():
        u, r = d["unrestricted"], d["restricted"]
        print(f"{tag:18s} {d['observed_record_acc']:9.3f} "
              f"{u['null_mean']:13.3f} {u['p_value']:8.4f} "
              f"{r['null_mean']:11.3f} {r['p_value']:8.4f}")
    print("\nRead: the UNRESTRICTED (standard) test calls a leaked score significant.")
    print("      The RESTRICTED (Chaibub Neto) test is the one that catches it.")
    print(f"\nDONE -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
