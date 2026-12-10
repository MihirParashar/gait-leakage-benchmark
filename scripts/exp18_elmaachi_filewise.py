"""Experiment 18b -- El Maachi et al. (2020): fold construction of the released code.

During the rebuttal we read (as text, without running it) the official repository
https://github.com/imanneelmaachi/Parkinson-disease-detection-and-severity-prediction-from-gait
(src/train.py, src/data_utils.py). Two facts matter for our exp12 reimplementation:

  (a) Folds are formed over WALK FILES, not subjects. data_utils.Data globs every
      *.txt file, splits the list into control ("Co") and PD ("Pt") files, shuffles
      each list, and separate_fold(i) holds out, per class, the files
      [i*n, (i+1)*n) with n = int(0.1 * number_of_files_in_class). gaitpdb has 306
      walk files from 165 subjects, so a subject's other walks usually stay in
      training. Files beyond 10*n are never held out (int truncation).
  (b) The checkpoint is selected on the held-out fold: train.py uses
      ModelCheckpoint(monitor='val_acc', save_best_only=True) with
      validation_data = the held-out fold, reloads those weights, and
      results.validate_patient scores the same fold.

This script reimplements (a) and (b) inside the exp12 reimplementation (same
architecture, segmentation, optimizer and schedule as scripts/exp12_elmaachi.py)
and compares two arms that differ only in the fold construction:

  file_folds     folds over walk files as in their code; checkpoint on held-out fold
  subject_folds  exp12's subject-level folds (10-fold stratified over subjects);
                 checkpoint on held-out fold (exp12's "faithful" arm)

Part `identity` (no CNN): under the file-wise folds, the share of test segments
whose subject has another walk in training, the subject re-identification rate
for those segments, and the label-free classifier m(s_hat(x)) against the
majority baseline, with Lambda computed on in-training subjects only.

Memory: segments are stored once as float16 and standardized per batch; the 18
branches are computed as grouped convolutions (identical function and identical
initial weights: an exp12 ElMaachiNet is built under the same seed and its
weights are copied in). Random-forest re-ID uses warm-started tree chunks.

Usage:
  python scripts/exp18_elmaachi_filewise.py --part identity
  python scripts/exp18_elmaachi_filewise.py --part cnn --arm file_folds --seed 0
  # or split the folds over several workers (CPU and/or GPU) and merge:
  python scripts/exp18_elmaachi_filewise.py --part cnn --arm file_folds --seed 0 --only-folds 0 1 2
  python scripts/exp18_elmaachi_filewise.py --part merge --arm file_folds --seed 0 --device any
Writes results/exp18_elmaachi.json (re-read before every write).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

import gait_data as gd

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "exp18_elmaachi.json")
SEG_LEN, SEG_STEP, N_CH = 100, 50, 18
N_FOLDS = 10


# --------------------------------------------------------------------------- #
def _save(key, value):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = value
    tmp = OUT + ".tmp"
    json.dump(d, open(tmp, "w"), indent=2)
    os.replace(tmp, OUT)


def load_segments_f16():
    """Same segments as exp12.load_segments (all walks, no trimming, records of
    at least 5 s), stored as float16 (N, 18, 100) to keep memory low."""
    files = sorted(glob.glob(os.path.join(gd.GAITPDB_DIR, "*.txt")))
    keep = []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        m = gd._PDB_RE.match(name)
        if not m:
            continue
        keep.append((path, name, m.groups()))
    sigs, n_win = [], 0
    meta = []
    for path, name, (study, grp, num, walk) in keep:
        arr = np.loadtxt(path)
        if arr.ndim != 2 or arr.shape[1] < 19:
            continue
        sig = arr[:, 1:19].astype(np.float32)
        if sig.shape[0] < int(5.0 * gd.GAITPDB_FS):
            continue
        nw = (sig.shape[0] - SEG_LEN) // SEG_STEP + 1
        sigs.append(sig)
        meta.append((f"{study}{grp}{num}", 0 if grp == "Co" else 1, name, nw))
        n_win += nw
    X = np.empty((n_win, N_CH, SEG_LEN), np.float16)
    y = np.empty(n_win, np.int64)
    subj = np.empty(n_win, object)
    walk = np.empty(n_win, object)
    i = 0
    for sig, (sid, lab, name, nw) in zip(sigs, meta):
        for k in range(nw):
            X[i] = sig[k * SEG_STEP:k * SEG_STEP + SEG_LEN].T
            y[i], subj[i], walk[i] = lab, sid, name
            i += 1
    del sigs
    subj, walk = subj.astype(str), walk.astype(str)
    print(f"[data] {n_win} segments, {len(set(subj))} subjects, "
          f"{len(set(walk))} walks, PD frac {y.mean():.3f}", flush=True)
    return X, y, subj, walk


# --------------------------------------------------------------------------- #
def file_folds(y, walk, seed):
    """Their separate_fold over walk files (per class, shuffled, int(0.1 n))."""
    rng = np.random.default_rng(seed)
    files = np.unique(walk)
    flab = {f: int(y[walk == f][0]) for f in files}
    ctrl = rng.permutation(sorted(f for f in files if flab[f] == 0))
    pd_ = rng.permutation(sorted(f for f in files if flab[f] == 1))
    folds = []
    for i in range(N_FOLDS):
        held = []
        for lst in (ctrl, pd_):
            n = int(len(lst) * 0.1)
            held += list(lst[i * n:(i + 1) * n])
        te = np.where(np.isin(walk, held))[0]
        tr = np.where(~np.isin(walk, held))[0]
        folds.append((tr, te))
    never = [f for f in files if not any(np.isin(f, walk[te]).any() for _, te in folds)]
    return folds, dict(n_files=int(len(files)), n_ctrl_files=int(len(ctrl)),
                       n_pd_files=int(len(pd_)), n_never_held_out=len(never))


def subject_folds(y, subj, seed):
    """exp12.run_arm subject-level folds (StratifiedKFold over subjects)."""
    from sklearn.model_selection import StratifiedKFold
    subjects = np.unique(subj)
    slab = np.array([y[subj == s][0] for s in subjects])
    sk = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    folds = []
    for _, te_s in sk.split(subjects, slab):
        te_subj = set(subjects[te_s])
        te = np.where(np.isin(subj, list(te_subj)))[0]
        tr = np.where(~np.isin(subj, list(te_subj)))[0]
        folds.append((tr, te))
    return folds, {}


def in_train_mask(folds, subj):
    """For every tested segment: is its subject present in that fold's training?"""
    m = np.zeros(len(subj), bool)
    tested = np.zeros(len(subj), bool)
    for tr, te in folds:
        trs = set(subj[tr])
        m[te] = [s in trs for s in subj[te]]
        tested[te] = True
    return m, tested


# --------------------------------------------------------------------------- #
# Identity channel under file-wise folds (no CNN)
# --------------------------------------------------------------------------- #
def part_identity(seeds):
    from sklearn.ensemble import RandomForestClassifier
    X, y, subj, walk = load_segments_f16()
    # same cheap summary features as exp12.identity_only_segments
    Xf = X.astype(np.float32)
    F = np.concatenate([Xf.mean(2), Xf.std(2), Xf.min(2), Xf.max(2)], axis=1)
    del Xf
    res_all = {}
    for seed in seeds:
        folds, info = file_folds(y, walk, seed)
        s_hat = np.empty(len(y), object)
        modal_true = np.full(len(y), -1)
        modal_hat = np.full(len(y), -1)
        tested = np.zeros(len(y), bool)
        intrain = np.zeros(len(y), bool)
        fold_of = np.full(len(y), -1)
        t0 = time.time()
        for fi, (tr, te) in enumerate(folds):
            rf = RandomForestClassifier(n_estimators=0, max_features="sqrt",
                                        n_jobs=-1, random_state=0, warm_start=True)
            acc_p, done = None, 0
            while done < 200:
                rf.set_params(n_estimators=done + 10)
                rf.fit(F[tr], subj[tr])
                p = sum(t.predict_proba(F[te]) for t in rf.estimators_[done:])
                acc_p = p if acc_p is None else acc_p + p
                for k in range(done, done + 10):
                    rf.estimators_[k] = None
                done += 10
            pred = rf.classes_[acc_p.argmax(1)]
            modal = {s: Counter(y[tr][subj[tr] == s]).most_common(1)[0][0]
                     for s in np.unique(subj[tr])}
            gl = Counter(y[tr]).most_common(1)[0][0]
            s_hat[te] = pred
            modal_hat[te] = [modal[s] for s in pred]
            modal_true[te] = [modal.get(s, -1) for s in subj[te]]
            intrain[te] = [s in modal for s in subj[te]]
            tested[te] = True
            fold_of[te] = fi
            print(f"  [identity seed {seed}] fold {fi+1}/{N_FOLDS} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        T = tested
        I = tested & intrain
        corr = (s_hat == subj)
        io = (modal_hat == y)

        def maj(mask):
            return float(max(np.mean(y[mask] == c) for c in (0, 1)))
        rho_in = float(corr[I].mean())
        modal_in = (modal_true == y) & I
        kappa_in = float(modal_in.sum() / I.sum())
        rho_t_in = float((corr & modal_in).sum() / modal_in.sum())
        r = dict(
            fold_info=info,
            n_tested_segments=int(T.sum()),
            share_test_segments_subject_in_train=float(I.sum() / T.sum()),
            reid_rate_in_train=rho_in,
            kappa_in_train=kappa_in,
            rho_tilde_in_train=rho_t_in,
            majority_in_train=maj(I),
            lambda_in_train=rho_t_in * kappa_in - maj(I),
            idonly_acc_all_tested=float(io[T].mean()),
            majority_all_tested=maj(T),
            idonly_acc_in_train=float(io[I].mean()),
            idonly_acc_not_in_train=float(io[T & ~intrain].mean()),
            per_fold_share_in_train=[float((intrain[fold_of == f]).mean())
                                     for f in range(N_FOLDS)],
        )
        res_all[f"seed{seed}"] = r
        print(f"[identity seed {seed}] share in-train={r['share_test_segments_subject_in_train']:.3f} "
              f"re-ID(in-train)={rho_in:.3f} idonly(all)={r['idonly_acc_all_tested']:.3f} "
              f"vs majority {r['majority_all_tested']:.3f}; Lambda(in-train)="
              f"{r['lambda_in_train']:+.3f}", flush=True)
        _save("identity_file_folds", res_all)


# --------------------------------------------------------------------------- #
# CNN
# --------------------------------------------------------------------------- #
def make_grouped_net(seed):
    import torch
    import torch.nn as nn
    import exp12_elmaachi as E12

    class GroupedElMaachi(nn.Module):
        def __init__(self):
            super().__init__()
            G = N_CH
            self.c1 = nn.Conv1d(G, G * 8, 3, padding=1, groups=G)
            self.c2 = nn.Conv1d(G * 8, G * 16, 3, padding=1, groups=G)
            self.c3 = nn.Conv1d(G * 16, G * 16, 3, padding=1, groups=G)
            self.c4 = nn.Conv1d(G * 16, G * 16, 3, padding=1, groups=G)
            self.pool = nn.MaxPool1d(2)
            self.act = nn.SELU()
            self.W = nn.Parameter(torch.empty(G, 100, 16 * (SEG_LEN // 4)))
            self.b = nn.Parameter(torch.empty(G, 100))
            self.drop = nn.Dropout(0.5)
            self.head = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(100 * G, 100), nn.SELU(), nn.Dropout(0.5),
                nn.Linear(100, 20), nn.SELU(), nn.Dropout(0.5),
                nn.Linear(20, 1))

        def forward(self, x):
            B = x.shape[0]
            h = self.act(self.c1(x))
            h = self.pool(self.act(self.c2(h)))
            h = self.act(self.c3(h))
            h = self.pool(self.act(self.c4(h)))
            h = h.reshape(B, N_CH, -1)                         # (B, 18, 400)
            h = torch.einsum("bgi,goi->bgo", h, self.W) + self.b
            h = self.drop(self.act(h)).reshape(B, -1)          # (B, 1800)
            return self.head(h).squeeze(1)

    torch.manual_seed(seed)
    ref = E12.ElMaachiNet()                     # exp12 init under the same seed
    net = GroupedElMaachi()
    with torch.no_grad():
        convs = [(net.c1, 0), (net.c2, 2), (net.c3, 5), (net.c4, 7)]
        for conv, idx in convs:
            conv.weight.copy_(torch.cat([b.f[idx].weight for b in ref.branches], 0))
            conv.bias.copy_(torch.cat([b.f[idx].bias for b in ref.branches], 0))
        net.W.copy_(torch.stack([b.f[11].weight for b in ref.branches], 0))
        net.b.copy_(torch.stack([b.f[11].bias for b in ref.branches], 0))
        net.head.load_state_dict(ref.head.state_dict())
    return net, ref


def check_equivalence():
    import torch
    net, ref = make_grouped_net(0)
    net.eval(); ref.eval()
    x = torch.randn(7, N_CH, SEG_LEN)
    d = (net(x) - ref(x)).abs().max().item()
    print(f"[check] max |grouped - exp12| = {d:.2e}", flush=True)
    assert d < 1e-4
    return d


FOLD_DIR = os.path.join(RESULTS, "exp18_cnn_folds")


def _fold_path(arm, seed, device, fi):
    return os.path.join(FOLD_DIR, f"{arm}_seed{seed}_{device}_fold{fi}.npz")


def run_cnn(arm, seed, threads, device="cpu", only_folds=None):
    import torch
    import torch.nn as nn
    import exp12_elmaachi as E12
    torch.set_num_threads(threads)
    DEV = torch.device(device)
    X, y, subj, walk = load_segments_f16()
    if arm == "file_folds":
        folds, info = file_folds(y, walk, seed)
    else:
        folds, info = subject_folds(y, subj, seed)
    intrain, tested = in_train_mask(folds, subj)
    BATCH, LR0, PATIENCE, LR_CYCLES, MAX_EPOCHS = (E12.BATCH, E12.LR0, E12.PATIENCE,
                                                    E12.LR_CYCLES, E12.MAX_EPOCHS)
    prob = np.full(len(y), np.nan)
    per_fold = []
    t0 = time.time()

    def batches(idx, mu, sd):
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            xb = (X[b].astype(np.float32) - mu) / sd
            yield torch.from_numpy(xb).to(DEV), torch.from_numpy(y[b]).to(DEV)

    os.makedirs(FOLD_DIR, exist_ok=True)
    for fi, (tr, te) in enumerate(folds):
        if only_folds is not None and fi not in only_folds:
            continue
        # channel standardization from the training fold only (float64 accumulators)
        s1 = np.zeros((1, N_CH, 1)); s2 = np.zeros((1, N_CH, 1)); n = 0
        for i in range(0, len(tr), 4096):
            xb = X[tr[i:i + 4096]].astype(np.float64)
            s1 += xb.sum(axis=(0, 2), keepdims=True)
            s2 += (xb ** 2).sum(axis=(0, 2), keepdims=True)
            n += xb.shape[0] * SEG_LEN
        mu = (s1 / n).astype(np.float32)
        sd = (np.sqrt(s2 / n - (s1 / n) ** 2) + 1e-6).astype(np.float32)

        net, _ = make_grouped_net(seed)          # torch.manual_seed(seed) inside
        net = net.to(DEV)
        opt = torch.optim.NAdam(net.parameters(), lr=LR0)
        lossf = nn.BCEWithLogitsLoss()
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        best_acc, lr, epochs = -1.0, LR0, 0
        for cycle in range(LR_CYCLES):
            for g in opt.param_groups:
                g["lr"] = lr
            bad = 0
            for ep in range(MAX_EPOCHS):
                net.train()
                perm = tr[torch.randperm(len(tr)).numpy()]
                for xb, yb in batches(perm, mu, sd):
                    if xb.shape[0] < 2:
                        continue
                    out = net(xb)
                    loss = lossf(out, yb.float())
                    opt.zero_grad(); loss.backward(); opt.step()
                # monitored set = the held-out fold (their checkpoint rule)
                net.eval()
                correct = 0
                with torch.no_grad():
                    for xb, yb in batches(te, mu, sd):
                        correct += int(((net(xb) > 0).long() == yb).sum())
                vacc = correct / len(te)
                epochs += 1
                if vacc > best_acc:
                    best_acc, bad = vacc, 0
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        break
            net.load_state_dict(best_state)
            lr /= 2.0
        net.eval()
        ps = []
        with torch.no_grad():
            for xb, _ in batches(te, mu, sd):
                ps.append(torch.sigmoid(net(xb)).cpu().numpy())
        prob[te] = np.concatenate(ps)
        fa = float(np.mean((prob[te] > 0.5) == y[te]))
        per_fold.append(dict(fold=fi, n_test=int(len(te)), seg_acc=fa,
                             share_in_train=float(intrain[te].mean()),
                             epochs=epochs, best_monitored=best_acc))
        print(f"  [{arm} seed {seed}] fold {fi+1}/{len(folds)} seg acc={fa:.4f} "
              f"in-train share={intrain[te].mean():.2f} epochs={epochs} "
              f"({time.time()-t0:.0f}s)", flush=True)
        np.savez_compressed(_fold_path(arm, seed, device, fi), te=te, prob=prob[te],
                            stats=json.dumps(per_fold[-1]))
        if only_folds is None:
            _save(f"{arm}__seed{seed}__{device}__partial", dict(per_fold=per_fold))

    if only_folds is not None:
        return
    finalize(arm, seed, device, threads, info, prob, per_fold, y, subj, walk, intrain,
             tested, time.time() - t0)


def merge_folds(arm, seed, device):
    """Combine per-fold files written by --only-folds workers into the final result."""
    X, y, subj, walk = load_segments_f16()
    folds, info = (file_folds(y, walk, seed) if arm == "file_folds"
                   else subject_folds(y, subj, seed))
    intrain, tested = in_train_mask(folds, subj)
    prob = np.full(len(y), np.nan)
    per_fold = []
    used = []
    for fi, (tr, te) in enumerate(folds):
        # device="any": take each fold from whichever device trained it (CPU preferred)
        cands = [device] if device != "any" else ["cpu", "cuda"]
        path = next(p for p in (_fold_path(arm, seed, dv, fi) for dv in cands)
                    if os.path.exists(p))
        used.append(os.path.basename(path).split("_")[-2])
        d = np.load(path)
        assert np.array_equal(d["te"], te), f"fold {fi} indices differ"
        prob[te] = d["prob"]
        per_fold.append(json.loads(str(d["stats"])))
    print("fold devices:", used, flush=True)
    finalize(arm, seed, device if device != "any" else "+".join(sorted(set(used))), None,
             info, prob, per_fold, y, subj, walk, intrain, tested, None)


def finalize(arm, seed, device, threads, info, prob, per_fold, y, subj, walk, intrain,
             tested, seconds):
    T = tested
    pred = (prob > 0.5).astype(int)
    from sklearn.metrics import roc_auc_score
    res = dict(arm=arm, seed=seed, fold_info=info,
               segment_acc_pooled=float(np.mean(pred[T] == y[T])),
               segment_acc_foldmean=float(np.mean([f["seg_acc"] for f in per_fold])),
               segment_auc=float(roc_auc_score(y[T], prob[T])),
               n_tested_segments=int(T.sum()),
               share_test_segments_subject_in_train=float(intrain[T].mean()),
               seg_acc_subject_in_train=(float(np.mean(pred[T & intrain] == y[T & intrain]))
                                         if (T & intrain).any() else None),
               seg_acc_subject_not_in_train=float(np.mean(pred[T & ~intrain] == y[T & ~intrain])),
               per_fold=per_fold, seconds=(round(seconds, 1) if seconds is not None else None), device=device,
               threads=threads)
    for key, groups in (("subject_vote_acc", subj), ("walk_vote_acc", walk)):
        votes, gold = defaultdict(list), {}
        for k, p, t in zip(groups[T], prob[T], y[T]):
            votes[k].append(int(p > 0.5)); gold[k] = int(t)
        ks = list(votes)
        res[key] = float(np.mean([Counter(votes[k]).most_common(1)[0][0] == gold[k]
                                  for k in ks]))
    print(f"[{arm} seed {seed}] pooled seg acc={res['segment_acc_pooled']:.4f} "
          f"fold-mean={res['segment_acc_foldmean']:.4f} subject-vote={res['subject_vote_acc']:.4f} "
          f"in-train share={res['share_test_segments_subject_in_train']:.3f}", flush=True)
    _save(f"{arm}__seed{seed}" + ("" if device == "cpu" else f"__{device}"), res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["identity", "cnn", "check", "folds", "merge"],
                    required=True)
    ap.add_argument("--arm", choices=["file_folds", "subject_folds"], default="file_folds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "any"])
    ap.add_argument("--only-folds", type=int, nargs="+", default=None,
                    help="run only these folds (0-based) and write per-fold files; "
                         "combine them afterwards with --part merge")
    a = ap.parse_args()
    if a.part == "identity":
        part_identity(a.seeds)
    elif a.part == "merge":
        merge_folds(a.arm, a.seed, a.device)
    elif a.part == "check":
        check_equivalence()
    elif a.part == "folds":
        X, y, subj, walk = load_segments_f16()
        for s in a.seeds:
            folds, info = file_folds(y, walk, s)
            m, t = in_train_mask(folds, subj)
            print(s, info, "share in-train", round(float(m[t].mean()), 3), "tested", int(t.sum()))
    else:
        run_cnn(a.arm, a.seed, a.threads, a.device, a.only_folds)


if __name__ == "__main__":
    main()
