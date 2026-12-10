"""
Data layer for the gait-leakage-benchmark project.

Provides loaders + windowing + feature extraction for two open PhysioNet datasets:

  * gaitndd  -- Gait in Neurodegenerative Disease Database (64 subjects:
                16 control, 15 Parkinson, 20 Huntington, 13 ALS).
                We use the derived stride/swing/stance interval time series (.ts).

  * gaitpdb  -- Gait in Parkinson's Disease Database (166 subjects:
                73 control, 93 PD).  Vertical ground reaction force (VGRF),
                16 sensors + 2 totals at 100 Hz.

Design goals
------------
* Labels are derived from the *filename*, never from metadata columns, so a single
  corrupt metadata row cannot mislabel a subject.
* Every emitted sample carries its ``subject_id`` so that group-aware
  (leakage-free) cross-validation is possible.
* Windowing parameters (length, overlap) are explicit and identical across the
  record-wise (leaky) and subject-wise (honest) evaluation protocols, so the only
  thing that differs between protocols is *how folds are split*.
"""

from __future__ import annotations

import os
import re
import glob
from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
RAW = os.path.join(PROJECT, "data", "raw")

GAITNDD_DIR = os.path.join(
    RAW, "gaitndd", "gait-in-neurodegenerative-disease-database-1.0.0"
)
GAITPDB_DIR = os.path.join(
    RAW, "gaitpdb", "gait-in-parkinsons-disease-1.0.0"
)

# Canonical class labels
NDD_GROUPS = {"control": "control", "park": "pd", "hunt": "hd", "als": "als"}


# --------------------------------------------------------------------------- #
# Generic containers
# --------------------------------------------------------------------------- #
@dataclass
class Recording:
    """One subject's recording reduced to a 2-D array (time/stride index x channels)."""
    subject_id: str
    label: str                      # canonical class label
    signal: np.ndarray              # shape (n_samples, n_channels)
    channel_names: list             # len == n_channels
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# gaitndd loading
# --------------------------------------------------------------------------- #
NDD_TS_COLUMNS = [
    "time", "stride_L", "stride_R", "swing_L_s", "swing_R_s",
    "swing_L_pct", "swing_R_pct", "stance_L_s", "stance_R_s",
    "stance_L_pct", "stance_R_pct", "dsupport_s", "dsupport_pct",
]
# Channels actually used as gait features (exclude the time column).
NDD_FEATURE_CHANNELS = NDD_TS_COLUMNS[1:]


def _robust_stride_filter(arr: np.ndarray, n_mad: float = 4.0) -> np.ndarray:
    """Remove physiologically implausible strides (e.g. turning points in the
    walk where the subject reverses direction). A stride is dropped if its left
    OR right stride interval deviates from the per-record median by more than
    ``n_mad`` median-absolute-deviations. This mirrors the standard Hausdorff
    preprocessing and is applied identically to every group.
    """
    keep = np.ones(arr.shape[0], dtype=bool)
    for col in (1, 2):  # stride_L, stride_R
        x = arr[:, col]
        med = np.median(x)
        mad = np.median(np.abs(x - med)) + 1e-9
        keep &= np.abs(x - med) <= n_mad * 1.4826 * mad
    return arr[keep]


def load_gaitndd(strip_seconds: float = 0.0,
                 robust_filter: bool = True) -> list[Recording]:
    """Load all 64 gaitndd records as :class:`Recording` objects.

    Parameters
    ----------
    strip_seconds : drop strides whose elapsed time is within the first
        ``strip_seconds`` of the recording (transient removal). The published
        .ts series already begins ~20 s in, so the default is 0.
    robust_filter : drop outlier strides (turning artifacts).
    """
    recs = []
    ts_files = sorted(glob.glob(os.path.join(GAITNDD_DIR, "*.ts")))
    if not ts_files:
        raise FileNotFoundError(f"No .ts files under {GAITNDD_DIR}")
    demo = _parse_ndd_description()
    for path in ts_files:
        rid = os.path.splitext(os.path.basename(path))[0]
        prefix = re.match(r"[a-z]+", rid).group(0)
        label = NDD_GROUPS[prefix]
        arr = np.loadtxt(path)
        if arr.ndim == 1:
            arr = arr[None, :]
        if strip_seconds > 0:
            t0 = arr[0, 0]
            arr = arr[arr[:, 0] >= t0 + strip_seconds]
        if robust_filter:
            arr = _robust_stride_filter(arr)
        recs.append(Recording(
            subject_id=rid,
            label=label,
            signal=arr[:, 1:],                  # drop time column
            channel_names=list(NDD_FEATURE_CHANNELS),
            meta=demo.get(rid, {}),
        ))
    return recs


def _parse_ndd_description() -> dict:
    """Parse subject-description.txt leniently. Returns {record_id: {...}}.

    The file is tab/space delimited and contains a couple of malformed rows
    (a wrapped hunt20 line; ALS rows whose GROUP column literally says
    'subjects'). We key strictly off the record id token and never trust the
    GROUP column for the class label.
    """
    path = os.path.join(GAITNDD_DIR, "subject-description.txt")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            toks = line.replace("\t", " ").split()
            if not toks:
                continue
            rid = toks[0]
            if not re.match(r"(control|park|hunt|als)\d+$", rid):
                continue

            def _num(i):
                try:
                    return float(toks[i])
                except (IndexError, ValueError):
                    return np.nan
            # tokens: rid GROUP age height weight gender speed severity
            gender = toks[5].lower() if len(toks) > 5 and toks[5].lower() in ("m", "f") else "?"
            out[rid] = dict(
                age=_num(2), height=_num(3), weight=_num(4),
                gender=gender, speed=_num(6), severity=_num(7),
            )
    return out


# --------------------------------------------------------------------------- #
# Windowing (shared by both datasets)
# --------------------------------------------------------------------------- #
def make_windows(signal: np.ndarray, win: int, step: int) -> list[np.ndarray]:
    """Slice ``signal`` (n_samples x n_channels) into windows of ``win`` rows
    advancing by ``step`` rows. Returns a list of (win x n_channels) arrays.
    A trailing partial window is dropped. If the signal is shorter than ``win``
    a single (truncated) window with the whole signal is returned so that even
    short records contribute exactly one sample.
    """
    n = signal.shape[0]
    if n < win:
        return [signal]
    out = []
    start = 0
    while start + win <= n:
        out.append(signal[start:start + win])
        start += step
    return out


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def _channel_features(x: np.ndarray) -> list[float]:
    """Summary statistics + simple dynamical features for one 1-D channel."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [0.0] * 9
    mean = float(np.mean(x))
    std = float(np.std(x))
    cv = std / (abs(mean) + 1e-9)
    med = float(np.median(x))
    iqr = float(np.subtract(*np.percentile(x, [75, 25])))
    rng = float(np.ptp(x))
    # Higher moments and autocorrelation are undefined for (near-)constant
    # windows; guard on variance to avoid NaNs from catastrophic cancellation.
    if std > 1e-9 and x.size > 2:
        skew = float(sps.skew(x))
        kurt = float(sps.kurtosis(x)) if x.size > 3 else 0.0
        ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    else:
        skew = kurt = ac1 = 0.0
    vals = [mean, std, cv, med, iqr, rng, skew, kurt, ac1]
    return [v if np.isfinite(v) else 0.0 for v in vals]


_CHAN_FEAT_NAMES = ["mean", "std", "cv", "med", "iqr", "range", "skew", "kurt", "ac1"]


def _spectral_features(x: np.ndarray, fs: float) -> list[float]:
    """Dominant gait-band frequency, its spectral power share, and stride
    regularity (height of the dominant autocorrelation peak). Computed on a
    continuous channel such as the total VGRF (gaitpdb)."""
    x = x[np.isfinite(x)]
    n = x.size
    if n < 8 or np.std(x) < 1e-9:
        return [0.0, 0.0, 0.0]
    x = x - np.mean(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    P = np.abs(np.fft.rfft(x)) ** 2
    band = (freqs >= 0.3) & (freqs <= 3.5)        # stride + step harmonics
    if band.any() and P[band].sum() > 0:
        idx = np.where(band)[0]
        k = idx[int(np.argmax(P[idx]))]
        dom = float(freqs[k])
        ratio = float(P[k] / (P[1:].sum() + 1e-12))
    else:
        dom, ratio = 0.0, 0.0
    ac = np.correlate(x, x, mode="full")[n - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = max(1, int(0.3 * fs)), min(len(ac) - 1, int(2.0 * fs))
    reg = float(np.max(ac[lo:hi])) if hi > lo else 0.0
    return [dom, ratio, reg]


_SPEC_FEAT_NAMES = ["domfreq", "specratio", "reg"]


def window_features(window: np.ndarray, channel_names: list,
                    asym_pairs: list | None = None,
                    spectral_idx: list | None = None,
                    fs: float | None = None) -> tuple[np.ndarray, list]:
    """Turn a (win x n_channels) window into a flat feature vector.

    ``asym_pairs`` is a list of (left_idx, right_idx) channel pairs for which a
    left/right asymmetry feature (mean |L-R| / mean(L+R)) is added -- a clinically
    meaningful gait marker.  ``spectral_idx`` lists channels for which gait-band
    spectral features are added (requires ``fs``).
    """
    feats, names = [], []
    for ci, cname in enumerate(channel_names):
        feats.extend(_channel_features(window[:, ci]))
        names.extend(f"{cname}_{fn}" for fn in _CHAN_FEAT_NAMES)
    if asym_pairs:
        for li, ri in asym_pairs:
            L, R = window[:, li], window[:, ri]
            denom = np.abs(L) + np.abs(R) + 1e-9
            asym = float(np.mean(np.abs(L - R) / denom))
            feats.append(asym if np.isfinite(asym) else 0.0)
            names.append(f"asym_{channel_names[li]}_{channel_names[ri]}")
    if spectral_idx and fs:
        for ci in spectral_idx:
            feats.extend(_spectral_features(window[:, ci], fs))
            names.extend(f"{channel_names[ci]}_{s}" for s in _SPEC_FEAT_NAMES)
    return np.asarray(feats, dtype=float), names


# Asymmetry channel pairs for gaitndd (indices into NDD_FEATURE_CHANNELS)
NDD_ASYM_PAIRS = [(0, 1), (2, 3), (6, 7)]  # stride, swing_s, stance_s  L/R


def build_windowed_dataset(recordings: list[Recording], win: int, step: int,
                           asym_pairs=None, spectral_idx=None, fs=None,
                           max_windows_per_subject: int | None = None,
                           seed: int = 0):
    """Return (X, y, groups, feature_names) where each row of X is one window's
    feature vector, y the class label, groups the subject id.

    ``max_windows_per_subject`` optionally caps (by random subsample) the number
    of windows contributed by any one record -- used to keep the larger gaitpdb
    sweeps tractable without changing the leakage structure.
    """
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    names = None
    for rec in recordings:
        wins = make_windows(rec.signal, win, step)
        if max_windows_per_subject and len(wins) > max_windows_per_subject:
            sel = rng.choice(len(wins), max_windows_per_subject, replace=False)
            wins = [wins[i] for i in sorted(sel)]
        for w in wins:
            fv, fn = window_features(w, rec.channel_names, asym_pairs,
                                     spectral_idx, fs)
            X.append(fv)
            y.append(rec.label)
            groups.append(rec.subject_id)
            if names is None:
                names = fn
    return np.asarray(X), np.asarray(y), np.asarray(groups), names


# --------------------------------------------------------------------------- #
# gaitpdb loading
# --------------------------------------------------------------------------- #
GAITPDB_FS = 100.0
GAITPDB_CHANNELS = ([f"L{i}" for i in range(1, 9)] +
                    [f"R{i}" for i in range(1, 9)] + ["Ltotal", "Rtotal"])
GAITPDB_ASYM_PAIRS = [(16, 17)]     # Ltotal vs Rtotal
GAITPDB_SPECTRAL_IDX = [16, 17]     # both total-force channels
_PDB_RE = re.compile(r"(Ga|Ju|Si)(Co|Pt)(\d+)_(\d+)$")


def load_gaitpdb(walks=("01",), strip_seconds: float = 5.0,
                 min_seconds: float = 30.0) -> list[Recording]:
    """Load gaitpdb VGRF recordings.

    Parameters
    ----------
    walks : keep only these walk suffixes (``("01",)`` = the standard
        self-paced walk shared by all subjects; ``None`` keeps every walk,
        including Ga-study dual-task ``_10`` trials).
    strip_seconds : trim the first seconds (gait initiation transient).
    min_seconds : skip records shorter than this after trimming.
    """
    recs = []
    files = sorted(glob.glob(os.path.join(GAITPDB_DIR, "*.txt")))
    if not files:
        raise FileNotFoundError(f"No .txt files under {GAITPDB_DIR}")
    demo = _parse_pdb_demographics()
    n0 = int(strip_seconds * GAITPDB_FS)
    nmin = int(min_seconds * GAITPDB_FS)
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        m = _PDB_RE.match(name)
        if not m:
            continue                       # skips format.txt, SHA256SUMS, etc.
        study, grp, num, walk = m.groups()
        if walks is not None and walk not in walks:
            continue
        subject_id = f"{study}{grp}{num}"  # unique per physical subject
        label = "control" if grp == "Co" else "pd"
        arr = np.loadtxt(path)
        if arr.ndim != 2 or arr.shape[1] < 19:
            continue
        sig = arr[n0:, 1:19]               # drop time col + initiation transient
        if sig.shape[0] < nmin:
            continue
        recs.append(Recording(
            subject_id=subject_id, label=label, signal=sig,
            channel_names=list(GAITPDB_CHANNELS),
            meta={**demo.get(subject_id, {}), "study": study,
                  "walk": walk, "record": name},
        ))
    return recs


def _parse_pdb_demographics() -> dict:
    """Parse demographics.txt (tab-delimited) if present. Keyed by record ID.
    Tolerant to column layout; only used for the descriptive table / subgroup
    analyses, never for labels."""
    out = {}
    cand = [os.path.join(GAITPDB_DIR, f)
            for f in ("demographics.txt", "demographics.tsv")]
    path = next((p for p in cand if os.path.exists(p)), None)
    if path is None:
        return out
    import csv
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    if not rows:
        return out
    header = [h.strip().lower() for h in rows[0]]

    def col(*keys):
        for k in keys:
            for i, h in enumerate(header):
                if h.startswith(k):
                    return i
        return None
    ci_id = col("id", "subjid", "subject")
    ci_age = col("age")
    ci_sex = col("gender", "sex")
    ci_hy = col("hoehnyahr", "hoehn", "hy")
    ci_updrs = col("updrsm", "updrs")
    ci_sp = col("speed")
    for r in rows[1:]:
        if ci_id is None or ci_id >= len(r) or not r[ci_id].strip():
            continue
        rid = r[ci_id].strip()

        def g(ci, cast=float):
            if ci is None or ci >= len(r):
                return np.nan
            try:
                return cast(r[ci].strip())
            except (ValueError, TypeError):
                return np.nan
        out[rid] = dict(
            age=g(ci_age),
            gender=(r[ci_sex].strip().lower()[:1] if ci_sex is not None
                    and ci_sex < len(r) and r[ci_sex].strip() else "?"),
            hoehn_yahr=g(ci_hy), updrs=g(ci_updrs), speed=g(ci_sp),
        )
    return out


# --------------------------------------------------------------------------- #
# Self-test / quick stats
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    recs = load_gaitndd()
    from collections import Counter
    print(f"gaitndd: loaded {len(recs)} recordings")
    print("class counts:", Counter(r.label for r in recs))
    lens = [r.signal.shape[0] for r in recs]
    print(f"strides per record: min={min(lens)} median={int(np.median(lens))} max={max(lens)}")
    # show a couple of records
    for r in recs[:2]:
        print(f"  {r.subject_id:10s} label={r.label:7s} shape={r.signal.shape} meta={r.meta}")
    # quick windowed dataset
    X, y, g, names = build_windowed_dataset(recs, win=20, step=10,
                                            asym_pairs=NDD_ASYM_PAIRS)
    print(f"windowed (win=20,step=10): X={X.shape}, n_features={len(names)}, "
          f"n_subjects={len(set(g))}, windows/subject~{X.shape[0]/len(set(g)):.1f}")
    print("first 6 feature names:", names[:6])
    print("any Na/inf in X:", (~np.isfinite(X)).sum())
