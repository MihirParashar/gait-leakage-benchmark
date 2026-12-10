"""UCI EEG Database (Begleiter, SUNY) -- alcoholic vs. control.

WHY THIS DATASET
----------------
The paper's Discussion claims that EEG is exposed to the identity channel. Until
now that was an extrapolation from gait and voice. This dataset lets us test it,
and it is close to a worst case for the theory's prediction:

  * 122 subjects, 77 alcoholic + 45 control;
  * the label is a property of the SUBJECT, not of the trial -> kappa = 1;
  * each subject contributes dozens of 1-second trials -> strong repeated
    measurement (N >> |S|), exactly the structure Prop. 1 needs;
  * EEG is famously subject-identifying ("brainprints").

So the theory predicts a large leakage gap. If instead the gap were small, the
rho*kappa story would be in trouble.

FORMAT
------
`data/raw/eeg/eeg_full/` holds one gzipped tarball per subject. Inside are trial
files, each an ASCII table of

    <chan_idx> <chan_name> <sample_idx> <microvolts>

for 64 channels x 256 samples (256 Hz, 1 s), preceded by `#` header lines. The
diagnosis is encoded in the subject id: the 4th character is 'a' (alcoholic) or
'c' (control) -- e.g. co2a0000364 is alcoholic, co2c0000337 is control.
"""
from __future__ import annotations

import glob
import gzip
import os
import tarfile
import tempfile

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy import stats as sst

ROOT = os.path.join(os.path.dirname(__file__), "..")
EEG_DIR = os.path.join(ROOT, "data", "raw", "eeg", "eeg_full")

FS = 256.0
N_CHAN = 64
N_SAMP = 256
BANDS = [("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13),
         ("beta", 13, 30), ("gamma", 30, 45)]


def _label_of(subject_id: str) -> str:
    """4th character of the id: 'a' -> alcoholic, 'c' -> control."""
    return "alcoholic" if subject_id[3] == "a" else "control"


def _read_trial(path: str) -> np.ndarray | None:
    """Return a (64, 256) array of microvolts, or None if the trial is malformed."""
    op = gzip.open if path.endswith(".gz") else open
    try:
        with op(path, "rt") as fh:
            df = pd.read_csv(fh, sep=r"\s+", comment="#", header=None,
                             usecols=[3], dtype=np.float32,
                             on_bad_lines="skip")
    except Exception:
        return None
    v = df[3].to_numpy(np.float32)
    if v.size != N_CHAN * N_SAMP:
        return None                      # truncated / error trial
    return v.reshape(N_CHAN, N_SAMP)


def _trial_features(x: np.ndarray) -> np.ndarray:
    """Per-channel time- and frequency-domain summary of one (64, 256) trial.

    Deliberately generic -- the same family of statistics we use for gait -- so the
    audit is not tuned to EEG. Per channel: mean, sd, skew, kurtosis, peak-to-peak,
    lag-1 autocorrelation, and the relative power in five canonical bands.
    """
    feats = [
        x.mean(1), x.std(1),
        sst.skew(x, axis=1), sst.kurtosis(x, axis=1),
        x.max(1) - x.min(1),
    ]
    # lag-1 autocorrelation, per channel
    xc = x - x.mean(1, keepdims=True)
    denom = (xc * xc).sum(1) + 1e-9
    feats.append((xc[:, 1:] * xc[:, :-1]).sum(1) / denom)

    # relative band power (Welch)
    f, p = sps.welch(x, fs=FS, nperseg=min(128, N_SAMP), axis=1)
    tot = p.sum(1) + 1e-12
    for _, lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        feats.append(p[:, m].sum(1) / tot)

    v = np.concatenate(feats).astype(np.float32)
    # A dead/flat channel makes skew and kurtosis undefined (0/0). Those are real
    # recording artifacts, not information: map them to 0 rather than dropping the
    # trial, so every subject contributes the same number of windows and the
    # record-wise/subject-wise comparison stays exactly matched.
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def feature_names() -> list[str]:
    base = ["mean", "sd", "skew", "kurt", "ptp", "ac1"] + [b[0] for b in BANDS]
    return [f"ch{c}_{b}" for b in base for c in range(N_CHAN)]


def eeg_dataset(max_trials_per_subject: int = 25, max_subjects: int | None = None,
                cache: bool = True):
    """(X, y, groups, feature_names).

    ``max_trials_per_subject`` caps trials so the whole set stays CPU-tractable;
    every subject is capped identically, so it cannot bias the record-wise vs
    subject-wise comparison (the protocols see exactly the same windows).
    """
    cache_p = os.path.join(ROOT, "data", "raw",
                           f"eeg_cache_{max_trials_per_subject}.npz")
    if cache and os.path.exists(cache_p):
        d = np.load(cache_p, allow_pickle=True)
        return d["X"], d["y"], d["g"], list(d["names"])

    tarballs = sorted(glob.glob(os.path.join(EEG_DIR, "*.tar.gz")))
    if not tarballs:
        raise FileNotFoundError(
            f"no subject tarballs under {EEG_DIR}. "
            "Run scripts/download_eeg.py first.")
    if max_subjects:
        tarballs = tarballs[:max_subjects]

    X, y, g = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, tb in enumerate(tarballs):
            sid = os.path.basename(tb).replace(".tar.gz", "")
            sub_dir = os.path.join(tmp, sid)
            try:
                with tarfile.open(tb, "r:gz") as t:
                    t.extractall(tmp)
            except Exception:
                continue
            trials = sorted(glob.glob(os.path.join(sub_dir, "*")))
            kept = 0
            for tp in trials:
                if kept >= max_trials_per_subject:
                    break
                arr = _read_trial(tp)
                if arr is None:
                    continue
                X.append(_trial_features(arr))
                y.append(_label_of(sid))
                g.append(sid)
                kept += 1
            if (i + 1) % 20 == 0:
                print(f"    [eeg] {i+1}/{len(tarballs)} subjects, "
                      f"{len(X)} trials", flush=True)

    X = np.vstack(X)
    y = np.asarray(y)
    g = np.asarray(g)
    names = feature_names()
    print(f"[eeg] {X.shape[0]} trials, {X.shape[1]} features, "
          f"{len(set(g))} subjects "
          f"({(y=='alcoholic').sum()} alcoholic / {(y=='control').sum()} control)",
          flush=True)
    if cache:
        np.savez_compressed(cache_p, X=X, y=y, g=g, names=names)
    return X, y, g, names
