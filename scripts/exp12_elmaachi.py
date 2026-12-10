"""Experiment 12 -- replicating El Maachi et al. (2020) to resolve the gaitpdb discrepancy.

WHY THIS EXISTS
---------------
Our honest subject-disjoint baseline on gaitpdb is ~75% (random forest, LOSO),
and our own small CNN reaches ~68.5%. But El Maachi et al. (ESWA 143:113075,
2020) report 98.7% and explicitly state a subject-disjoint split:

    "We divided each of the Parkinson and the control group into 10 folds at the
     subject-level. [...] This segmentation was done inside each fold. Thus, the
     segments of a given subject are never divided between the training and
     validation set."

That is an honest split by our definition, so identity leakage does NOT explain
their number. Either they are right and our baselines are just weak, or some
*other* channel is open. The paper currently flags this as an open discrepancy.
This script closes it, either way.

WHAT WE TEST
------------
We reimplement their architecture and protocol faithfully (Table 1 of their
paper), then vary ONE thing at a time:

  A. ``faithful``    -- their protocol as described. Note their early stopping
                        monitors validation accuracy on the SAME fold that is
                        then reported, restoring best weights and halving the LR
                        four times. That is model selection on the test fold: a
                        *preprocessing/selection* leakage channel (see the paper's
                        taxonomy), which subject-disjoint splitting does not close.
  B. ``corrected``   -- identical, except early stopping uses an inner validation
                        set carved out of the TRAINING subjects. The test fold is
                        never touched until the final evaluation.
  C. ``record_wise`` -- identical to B, but segments are split ignoring subject.
                        This measures the identity-leakage gap *for their exact
                        architecture*, which our small CNN could only approximate.

The gap (A - B) isolates test-fold selection leakage. The gap (C - B) isolates
identity leakage. Both are reported at segment level (their headline unit) and at
subject level (majority vote over a subject's segments, the clinically relevant
unit).

Their reported accuracy is the proportion of correctly classified *segments* over
the combined validation predictions, so ``segment_acc`` in arm A is the number
directly comparable to their 98.7%.

USAGE
-----
    python scripts/exp12_elmaachi.py                 # all three arms
    python scripts/exp12_elmaachi.py --arms faithful # just one
    python scripts/exp12_elmaachi.py --folds 3       # quick smoke test
    python scripts/exp12_elmaachi.py --identity      # + identity-only baseline

Needs a GPU to be pleasant (~1-2 h on an RTX 2060); runs on CPU but slowly.
Writes results/exp12_elmaachi.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

import gait_data as gd

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp12_elmaachi.json")

SEG_LEN = 100          # 100 time steps @ 100 Hz = 1 s   (their section 4.2)
SEG_STEP = 50          # 50% overlap
N_CH = 18
BATCH = 800            # their batch size
LR0 = 1e-3             # their initial learning rate
PATIENCE = 10          # their early-stopping patience (epochs)
LR_CYCLES = 4          # "This process was repeated 4 times"
MAX_EPOCHS = 200       # safety cap per LR cycle
SEED = 0

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_segments(all_walks=True):
    """(X, y, subj, walk) with X of shape (N, 18, 100).

    They use 300 walks -- i.e. every walk file, not only the standard self-paced
    ``_01``. They do not describe trimming the gait-initiation transient, so we
    do not trim (unlike the rest of this repo). Both choices are recorded here so
    the difference from our main pipeline is auditable rather than silent.
    """
    recs = gd.load_gaitpdb(walks=None if all_walks else ("01",),
                           strip_seconds=0.0, min_seconds=5.0)
    X, y, subj, walk = [], [], [], []
    for r in recs:
        for w in gd.make_windows(r.signal, SEG_LEN, SEG_STEP):
            X.append(w.T.astype(np.float32))          # (18, 100)
            y.append(1 if r.label == "pd" else 0)
            subj.append(r.subject_id)
            walk.append(r.meta.get("record", r.subject_id))
    X = np.stack(X)
    print(f"[data] {X.shape[0]} segments, {len(set(subj))} subjects, "
          f"{len(set(walk))} walks, PD frac {np.mean(y):.3f}", flush=True)
    return X, np.asarray(y, np.int64), np.asarray(subj), np.asarray(walk)


# --------------------------------------------------------------------------- #
# Model: El Maachi et al., Table 1
# --------------------------------------------------------------------------- #
class Branch(nn.Module):
    """One 1D-Convnet branch: conv8-conv16-pool-conv16-conv16-pool-flatten-FC100."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(1, 8, 3, padding=1), nn.SELU(),
            nn.Conv1d(8, 16, 3, padding=1), nn.SELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 16, 3, padding=1), nn.SELU(),
            nn.Conv1d(16, 16, 3, padding=1), nn.SELU(),
            nn.MaxPool1d(2),
            nn.Flatten(),
            nn.Linear(16 * (SEG_LEN // 4), 100), nn.SELU(),
            nn.Dropout(0.5),
        )

    def forward(self, x):                      # x: (B, 1, T)
        return self.f(x)


class ElMaachiNet(nn.Module):
    """18 parallel branches -> concat -> FC100 -> FC20 -> 1 logit."""

    def __init__(self, n_ch=N_CH):
        super().__init__()
        self.branches = nn.ModuleList([Branch() for _ in range(n_ch)])
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(100 * n_ch, 100), nn.SELU(), nn.Dropout(0.5),
            nn.Linear(100, 20), nn.SELU(), nn.Dropout(0.5),
            nn.Linear(20, 1),
        )

    def forward(self, x):                      # x: (B, 18, T)
        feats = [b(x[:, i:i + 1, :]) for i, b in enumerate(self.branches)]
        return self.head(torch.cat(feats, dim=1)).squeeze(1)


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #
def _epoch(model, X, y, opt, lossf, train):
    model.train(train)
    n = X.shape[0]
    perm = torch.randperm(n, device=X.device) if train else torch.arange(n, device=X.device)
    tot, correct, loss_sum = 0, 0, 0.0
    for i in range(0, n, BATCH):
        idx = perm[i:i + BATCH]
        xb, yb = X[idx], y[idx]
        if train and xb.shape[0] < 2:
            continue
        with torch.set_grad_enabled(train):
            out = model(xb)
            loss = lossf(out, yb.float())
        if train:
            opt.zero_grad(); loss.backward(); opt.step()
        loss_sum += float(loss) * xb.shape[0]
        correct += int(((out > 0).long() == yb).sum())
        tot += xb.shape[0]
    return loss_sum / max(tot, 1), correct / max(tot, 1)


@torch.no_grad()
def predict(model, X):
    model.eval()
    out = []
    for i in range(0, X.shape[0], 2048):
        out.append(torch.sigmoid(model(X[i:i + 2048])).cpu().numpy())
    return np.concatenate(out)


def fit(Xtr, ytr, Xval, yval, verbose=False):
    """Their schedule: early stop on `val` (patience 10, restore best), then halve
    the LR and continue. Repeat LR_CYCLES times. `Xval` is whatever the caller
    designates as the monitored set -- that choice is the whole experiment."""
    torch.manual_seed(SEED)
    model = ElMaachiNet().to(DEV)
    opt = torch.optim.NAdam(model.parameters(), lr=LR0)
    lossf = nn.BCEWithLogitsLoss()

    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_acc, lr = -1.0, LR0

    for cycle in range(LR_CYCLES):
        for g in opt.param_groups:
            g["lr"] = lr
        bad = 0
        for ep in range(MAX_EPOCHS):
            _epoch(model, Xtr, ytr, opt, lossf, True)
            _, vacc = _epoch(model, Xval, yval, opt, lossf, False)
            if vacc > best_acc:
                best_acc, bad = vacc, 0
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        model.load_state_dict(best_state)
        lr /= 2.0
        if verbose:
            print(f"    cycle {cycle}: best monitored acc {best_acc:.4f}", flush=True)
    return model


def _to_dev(X, y):
    return (torch.from_numpy(X).to(DEV), torch.from_numpy(y).to(DEV))


def group_vote(keys, prob, y):
    """Majority vote of segment predictions within each key (subject or walk)."""
    votes, gold = defaultdict(list), {}
    for k, p, t in zip(keys, prob, y):
        votes[k].append(int(p > 0.5))
        gold[k] = int(t)
    ks = list(votes)
    pred = np.array([Counter(votes[k]).most_common(1)[0][0] for k in ks])
    true = np.array([gold[k] for k in ks])
    return float(accuracy_score(true, pred)), len(ks)


# --------------------------------------------------------------------------- #
def run_arm(arm, X, y, subj, walk, n_folds=10, verbose=True):
    """arm in {faithful, corrected, record_wise}."""
    rng = np.random.default_rng(SEED)
    subjects = np.unique(subj)
    slab = np.array([y[subj == s][0] for s in subjects])   # subject-level label

    seg_prob = np.zeros(len(y), float)
    seg_seen = np.zeros(len(y), bool)

    if arm == "record_wise":
        splitter = StratifiedKFold(n_folds, shuffle=True, random_state=SEED)
        folds = list(splitter.split(X, y))                  # ignores subject!
    else:
        sk = StratifiedKFold(n_folds, shuffle=True, random_state=SEED)
        folds = []
        for tr_s, te_s in sk.split(subjects, slab):
            te_subj = set(subjects[te_s])
            te = np.where(np.isin(subj, list(te_subj)))[0]
            tr = np.where(~np.isin(subj, list(te_subj)))[0]
            folds.append((tr, te))

    t0 = time.time()
    for fi, (tr, te) in enumerate(folds):
        # channel standardization from the TRAINING fold only
        mu = X[tr].mean(axis=(0, 2), keepdims=True)
        sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
        Xtr = (X[tr] - mu) / sd
        Xte = (X[te] - mu) / sd

        if arm == "faithful":
            # THEIR protocol: the monitored set IS the reported test fold.
            Xt, yt = _to_dev(Xtr, y[tr])
            Xv, yv = _to_dev(Xte, y[te])
        else:
            # Hold out an inner validation set from TRAINING data only. For the
            # subject-disjoint arm take whole SUBJECTS, so the inner split is
            # itself leakage-free; for record_wise, random segments (matching the
            # leaky condition under study).
            if arm == "corrected":
                tr_subj = np.unique(subj[tr])
                rng.shuffle(tr_subj)
                n_val = max(2, int(0.15 * len(tr_subj)))
                vmask = np.isin(subj[tr], list(tr_subj[:n_val]))
            else:
                vmask = rng.random(len(tr)) < 0.15
            Xt, yt = _to_dev(Xtr[~vmask], y[tr][~vmask])
            Xv, yv = _to_dev(Xtr[vmask], y[tr][vmask])

        model = fit(Xt, yt, Xv, yv, verbose=False)

        Xte_t = torch.from_numpy(Xte).to(DEV)
        seg_prob[te] = predict(model, Xte_t)
        seg_seen[te] = True

        del Xt, yt, Xv, yv, Xte_t, model
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        if verbose:
            print(f"  [{arm}] fold {fi+1}/{len(folds)} ({time.time()-t0:.0f}s)",
                  flush=True)

    assert seg_seen.all(), "some segments never evaluated"
    seg_pred = (seg_prob > 0.5).astype(int)
    res = dict(
        arm=arm,
        segment_acc=float(accuracy_score(y, seg_pred)),
        segment_f1=float(f1_score(y, seg_pred)),
        segment_auc=float(roc_auc_score(y, seg_prob)),
        n_segments=int(len(y)), n_folds=int(len(folds)),
        seconds=round(time.time() - t0, 1),
        device=str(DEV),
    )
    res["subject_acc"], res["n_subjects"] = group_vote(subj, seg_prob, y)
    res["walk_acc"], res["n_walks"] = group_vote(walk, seg_prob, y)
    print(f"[{arm}] segment acc={res['segment_acc']:.4f} auc={res['segment_auc']:.4f} "
          f"| subject-vote acc={res['subject_acc']:.4f} "
          f"| walk-vote acc={res['walk_acc']:.4f}  ({res['seconds']:.0f}s)",
          flush=True)
    return res


def identity_only_segments(X, y, subj, n_splits=5):
    """The disease-blind classifier on THEIR segmentation, for reference.

    Uses cheap per-channel summary statistics rather than raw 1800-dim segments so
    it stays tractable; this can only *understate* how recoverable identity is.
    """
    from sklearn.ensemble import RandomForestClassifier
    F = np.concatenate([X.mean(2), X.std(2), X.min(2), X.max(2)], axis=1)
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    accs, rhos = [], []
    for tr, te in skf.split(F, subj):
        m = RandomForestClassifier(200, n_jobs=-1, random_state=0).fit(F[tr], subj[tr])
        s_hat = m.predict(F[te])
        modal = {s: Counter(y[tr][subj[tr] == s]).most_common(1)[0][0]
                 for s in np.unique(subj[tr])}
        gl = Counter(y).most_common(1)[0][0]
        accs.append(accuracy_score(y[te], [modal.get(s, gl) for s in s_hat]))
        rhos.append(accuracy_score(subj[te], s_hat))
    out = dict(identity_only_acc=float(np.mean(accs)), rho=float(np.mean(rhos)))
    print(f"[identity-only on their segments] rho={out['rho']:.3f} "
          f"acc={out['identity_only_acc']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+",
                    default=["corrected", "faithful", "record_wise"],
                    choices=["faithful", "corrected", "record_wise"])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--identity", action="store_true",
                    help="also run the disease-blind classifier on these segments")
    ap.add_argument("--first-walk-only", action="store_true",
                    help="use only the _01 walk (matches the rest of this repo)")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the global seed. Results are stored under "
                         "'<arm>__seed<N>' so several seeds can accumulate in the "
                         "same JSON; make_tables.py then reports mean +- sd. The "
                         "arms differ by one line, but a single run has no variance "
                         "estimate, and this paper is in no position to skip one.")
    args = ap.parse_args()

    global SEED
    if args.seed is not None:
        SEED = args.seed
        torch.manual_seed(SEED)

    print(f"device: {DEV}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else ""),
          flush=True)
    X, y, subj, walk = load_segments(all_walks=not args.first_walk_only)

    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    out["_config"] = dict(seg_len=SEG_LEN, seg_step=SEG_STEP, batch=BATCH,
                          lr0=LR0, patience=PATIENCE, lr_cycles=LR_CYCLES,
                          folds=args.folds, all_walks=not args.first_walk_only,
                          n_segments=int(X.shape[0]),
                          n_subjects=int(len(set(subj))))
    if args.identity:
        out["identity_only"] = identity_only_segments(X, y, subj)
        json.dump(out, open(OUT, "w"), indent=2)

    for arm in args.arms:
        res = run_arm(arm, X, y, subj, walk, n_folds=args.folds)
        res["seed"] = SEED
        # Seed 0 keeps the canonical key (existing consumers keep working); extra
        # seeds accumulate alongside it for the variance estimate.
        #
        # Re-read the file immediately before writing. Two seed runs launched in
        # parallel would otherwise each hold a snapshot taken at start-up and the
        # last writer would silently drop the other's arms -- a data-loss bug we
        # actually hit. Sequential runs are still the safe way to do this.
        out = json.load(open(OUT)) if os.path.exists(OUT) else out
        out[arm if args.seed in (None, 0) else f"{arm}__seed{SEED}"] = res
        json.dump(out, open(OUT, "w"), indent=2)

    if "faithful" in out and "corrected" in out:
        d = out["faithful"]["segment_acc"] - out["corrected"]["segment_acc"]
        out["selection_leakage_pts"] = round(100 * d, 2)
        print(f"\n>> test-fold selection leakage (faithful - corrected): "
              f"{100*d:+.2f} pts", flush=True)
    if "record_wise" in out and "corrected" in out:
        d = out["record_wise"]["segment_acc"] - out["corrected"]["segment_acc"]
        out["identity_leakage_pts"] = round(100 * d, 2)
        print(f">> identity leakage (record_wise - corrected): {100*d:+.2f} pts",
              flush=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"\nDONE -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
