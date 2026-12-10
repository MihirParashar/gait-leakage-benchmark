"""Experiment 4 -- the honest benchmark.

Under strict LOSO we aggregate each subject's window probabilities into a single
subject-level prediction and report the metrics a deployed screen would actually
achieve: per-class precision/recall/F1, confusion matrices, and (for the binary
gaitpdb task) ROC, average precision, Brier score and a calibration curve.
These are offered as reference numbers future work can be compared against.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from collections import defaultdict, Counter
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, average_precision_score,
                             roc_curve, brier_score_loss)
from sklearn.calibration import calibration_curve
import tasks as T
import models as M

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "exp4_honest.json")


def loso_subject_probs(make_model, X, y, groups):
    """LOSO; return (classes, subject_ids, P[n_subj,n_class], y_true_enc, vote).

    Two ways to turn a subject's many window predictions into ONE subject-level
    prediction, and they do not agree:

      soft  -- mean predicted probability over the subject's windows, then argmax.
               Uses more information and is what the AUC/calibration curves need.
      hard  -- majority vote over the windows' argmax predictions.

    Earlier versions of this study reported the soft rule here and the hard rule in
    the leakage-gap experiment, which made two tables disagree about the same
    quantity (e.g. gaitpdb RF LOSO: 73.9% soft vs 75.8% hard). Both are legitimate;
    reporting them under one label was not. We now return BOTH, the paper states
    which it uses (majority vote, matching exp1), and the difference is well inside
    the subject-bootstrap CI.
    """
    le = LabelEncoder().fit(y)
    ye = le.transform(y)
    groups = np.asarray(groups)
    logo = LeaveOneGroupOut()
    subj_p, subj_y, subj_id, subj_vote = [], [], [], []
    for tr, te in logo.split(X, ye, groups):
        m = make_model()
        m.fit(X[tr], ye[tr])
        proba = m.predict_proba(X[te])
        # align to full class set (a fold's train may miss a class only in theory)
        P = np.zeros((proba.shape[0], len(le.classes_)))
        P[:, m.classes_] = proba
        subj_p.append(P.mean(axis=0))
        # Hard majority vote over this subject's window predictions. Tie-breaking
        # must match evaluation.run_cv (Counter.most_common -> first-seen wins),
        # or the two experiments disagree on a handful of subjects purely because
        # of how they break ties.
        subj_vote.append(Counter(P.argmax(1).tolist()).most_common(1)[0][0])
        subj_y.append(ye[te][0])
        subj_id.append(groups[te][0])
    return (le.classes_, np.array(subj_id), np.vstack(subj_p),
            np.array(subj_y), np.array(subj_vote))


def evaluate(tag, X, y, g, model_name, positive=None):
    classes, sid, P, yt, vote = loso_subject_probs(M.REGISTRY[model_name], X, y, g)
    # The paper's headline subject-level rule is MAJORITY VOTE (see Setup); the
    # soft rule is retained for AUC/calibration and reported alongside.
    pred = vote
    rep = classification_report(yt, pred, target_names=list(classes),
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(yt, pred, labels=list(range(len(classes)))).tolist()
    res = dict(model=model_name, classes=list(classes),
               accuracy=float((pred == yt).mean()),
               accuracy_softvote=float((P.argmax(1) == yt).mean()),
               macro_f1=float(rep["macro avg"]["f1-score"]),
               per_class=rep, confusion=cm, n_subjects=int(len(yt)))
    if len(classes) == 2 and positive in classes:
        pi = list(classes).index(positive)
        scores = P[:, pi]
        ybin = (yt == pi).astype(int)
        res["auc"] = float(roc_auc_score(ybin, scores))
        res["avg_precision"] = float(average_precision_score(ybin, scores))
        res["brier"] = float(brier_score_loss(ybin, scores))
        fpr, tpr, thr = roc_curve(ybin, scores)
        res["roc"] = dict(fpr=fpr.tolist(), tpr=tpr.tolist())
        # Youden operating point
        j = int(np.argmax(tpr - fpr))
        res["operating_point"] = dict(threshold=float(thr[j]),
                                      tpr=float(tpr[j]), fpr=float(fpr[j]))
        frac_pos, mean_pred = calibration_curve(ybin, scores, n_bins=8,
                                                strategy="quantile")
        res["calibration"] = dict(mean_pred=mean_pred.tolist(),
                                  frac_pos=frac_pos.tolist())
        res["subject_scores"] = dict(score=scores.tolist(),
                                     label=ybin.tolist())
    else:
        res["auc"] = float(roc_auc_score(yt, P, multi_class="ovr",
                                         average="macro"))
    print(f"[{tag}/{model_name}] acc(vote)={res['accuracy']:.3f} "
          f"acc(soft)={res['accuracy_softvote']:.3f} "
          f"macroF1={res['macro_f1']:.3f} auc={res['auc']:.3f}", flush=True)
    return res


def main():
    t0 = time.time()
    out = {}
    Xn, yn, gn, _ = T.ndd_dataset(win=20, step=10)
    out["ndd_4class"] = {m: evaluate("ndd4", Xn, yn, gn, m)
                         for m in ["logreg", "rf"]}
    yb = np.array(["control" if v == "control" else "disease" for v in yn])
    out["ndd_ctrl_vs_disease"] = {m: evaluate("nddbin", Xn, yb, gn, m,
                                              positive="disease")
                                  for m in ["logreg", "rf"]}
    Xp, yp, gp, _ = T.pdb_dataset(win=500, step=250)
    out["pdb_pd_vs_ctrl"] = {m: evaluate("pdb", Xp, yp, gp, m, positive="pd")
                             for m in ["logreg", "rf"]}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
