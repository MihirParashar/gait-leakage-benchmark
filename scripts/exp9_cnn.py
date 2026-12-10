"""Experiment 9 -- does the leakage gap survive a deep model on the raw signal?

A natural objection to the rest of this paper: the models are shallow and operate
on hand-crafted window statistics, so perhaps the leakage gap is an artifact of a
weak feature space, and an end-to-end network that actually learns gait dynamics
would generalise across subjects.

We test this directly with a 1D convolutional network trained on the RAW windowed
multichannel signal (no summary features at all), evaluated under exactly the two
protocols compared everywhere else: record-wise (leaky) and subject-wise
(subject-disjoint). Everything but the split is held fixed.

The prediction from Proposition 1 is that capacity makes leakage *worse*: a model
better able to memorise individuals extracts more from the identity channel, so
its record-wise score rises while its subject-disjoint score does not.

CPU-only by design; the networks are small and the datasets tiny.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

import gait_data as gd
import tasks as T

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "exp9_cnn.json")

torch.set_num_threads(max(1, (os.cpu_count() or 4)))
SEED = 0


# --------------------------------------------------------------------------- #
def raw_windows(recordings, win, step, decimate=1):
    """(N, T, C) raw windows + labels + subject ids -- no feature extraction."""
    X, y, g = [], [], []
    for rec in recordings:
        for w in gd.make_windows(rec.signal, win, step):
            X.append(w[::decimate])
            y.append(rec.label)
            g.append(rec.subject_id)
    return np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(g)


class CNN1D(nn.Module):
    """Small 1D CNN over (batch, channels, time)."""

    def __init__(self, n_ch, n_cls):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(64, n_cls),
        )

    def forward(self, x):
        return self.net(x)


def _fit_predict(Xtr, ytr, Xte, n_cls, epochs, bs, lr):
    """Train from scratch on the training fold; return test predictions.

    Standardisation statistics are computed on the TRAINING FOLD ONLY (per
    channel), so no preprocessing leakage is introduced (cf. the taxonomy).
    """
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    # (N, T, C) -> (N, C, T)
    xtr = torch.from_numpy(np.ascontiguousarray(Xtr.transpose(0, 2, 1)))
    xte = torch.from_numpy(np.ascontiguousarray(Xte.transpose(0, 2, 1)))
    ttr = torch.from_numpy(ytr.astype(np.int64))

    torch.manual_seed(SEED)
    model = CNN1D(xtr.shape[1], n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    n = xtr.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if idx.numel() < 2:            # BatchNorm needs >1 sample
                continue
            opt.zero_grad()
            loss = lossf(model(xtr[idx]), ttr[idx])
            loss.backward()
            opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, xte.shape[0], 256):
            preds.append(model(xte[i:i + 256]).argmax(1).numpy())
    return np.concatenate(preds)


def run_protocol(protocol, X, y_enc, g, n_cls, n_splits, epochs, bs, lr):
    if protocol == "record":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=SEED).split(X, y_enc)
    else:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                        random_state=SEED).split(X, y_enc, g)
    accs, f1s = [], []
    for tr, te in splitter:
        pred = _fit_predict(X[tr], y_enc[tr], X[te], n_cls, epochs, bs, lr)
        accs.append(accuracy_score(y_enc[te], pred))
        f1s.append(f1_score(y_enc[te], pred, average="macro"))
    return np.array(accs), np.array(f1s)


def analyse(tag, X, y, g, n_splits=5, epochs=40, bs=64, lr=1e-3):
    le = LabelEncoder().fit(y)
    y_enc = le.transform(y)
    n_cls = len(le.classes_)
    t0 = time.time()
    rec_a, rec_f = run_protocol("record", X, y_enc, g, n_cls, n_splits, epochs, bs, lr)
    sub_a, sub_f = run_protocol("subject", X, y_enc, g, n_cls, n_splits, epochs, bs, lr)

    def ci(a):
        m = float(a.mean())
        se = float(a.std(ddof=1) / np.sqrt(a.size))
        return [m, m - 1.96 * se, m + 1.96 * se]

    row = dict(record=dict(acc=ci(rec_a), f1=ci(rec_f)),
               subject=dict(acc=ci(sub_a), f1=ci(sub_f)),
               record_folds=[float(v) for v in rec_a],
               subject_folds=[float(v) for v in sub_a],
               gap=float(rec_a.mean() - sub_a.mean()),
               n_windows=int(X.shape[0]), n_channels=int(X.shape[2]),
               window_len=int(X.shape[1]), n_subjects=int(len(set(g))),
               epochs=epochs, seconds=round(time.time() - t0, 1))
    print(f"[{tag}] CNN record={rec_a.mean():.3f} subject={sub_a.mean():.3f} "
          f"gap={100*row['gap']:+.1f} pts  ({row['seconds']:.0f}s)", flush=True)
    return row


def main():
    t0 = time.time()
    out = {}

    # ---- gaitndd: 20-stride windows of 12 interval channels ------------------
    recs = T.ndd_recordings()
    X, y, g = raw_windows(recs, win=20, step=10)
    out["ndd_4class"] = analyse("ndd_4class", X, y, g, epochs=60)
    y_bin = np.array(["control" if v == "control" else "disease" for v in y])
    out["ndd_ctrl_vs_disease"] = analyse("ndd_ctrl_vs_disease", X, y_bin, g, epochs=60)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)

    # ---- gaitpdb: 5 s VGRF windows, 18 channels, decimated 100 -> 50 Hz ------
    recsp = T.pdb_recordings()
    Xp, yp, gp = raw_windows(recsp, win=500, step=250, decimate=2)
    out["pdb_pd_vs_ctrl"] = analyse("pdb_pd_vs_ctrl", Xp, yp, gp, epochs=25)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"\nDONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
