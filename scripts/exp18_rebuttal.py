"""Experiment 18 -- analyses added during the AAAI-27 rebuttal, rerun from scratch.

Parts (select with --parts; default runs all CPU parts):

  probes  The 10-probe sweep. For every task and every probe (kNN, logistic
          regression and random forest at three capacities each, plus the MLP of
          src/models.py) we run the subject-stratified record-wise CV of exp8 (same
          folds, seed 0) and keep, for every record, the out-of-fold predicted
          subject. From those predictions we compute per probe: rho (re-ID
          accuracy), rho_tilde (re-ID accuracy on records whose label equals the
          training-fold modal label of their subject, Def. 4), kappa, pi_max,
          Lambda = rho_tilde*kappa - pi_max, identity-only accuracy m(s_hat(x)),
          and q = Pr[m(s_hat(x)) = y | s_hat(x) != s] (the identity-only error
          decomposition: at kappa = 1, acc = rho + (1 - rho) q exactly).
          A fit is flagged degenerate when its re-ID accuracy on its own TRAINING
          fold is below 0.5 (it failed to fit the identity task at all).

  boot    Subject-level bootstrap (B = 2000) of Lambda, using the stored
          out-of-fold predictions (no refits). Each resample draws subjects with
          replacement; every record of a drawn subject enters with that
          multiplicity, and rho_tilde, kappa and pi_max are all recomputed on the
          resample. Reported per probe, and for the audit statistic with the probe
          choice NESTED: inside every resample the max over probes is taken
          again, so the interval reflects the selection.

  icc     Per-feature one-way ICC(1) by subject on every dataset (median over
          features), the label ICC (mean over one-vs-rest class indicators), the
          same by collection site on gaitpdb, and a within-activity feature ICC on
          UCI-HAR (activity-driven variance removed).

  perm    Restricted permutation test of Chaibub Neto et al. on EEG and voice,
          through the submitted code path (scripts/exp14_permutation.py:
          record_wise_acc + permute_restricted, RF, 5-fold label-stratified
          record-wise CV, seed 0), 100 permutations. The unrestricted null is
          run too for reference.

Writes results/exp18_rebuttal.json (merged on every write; parts can be rerun
independently) and logs to stdout. CPU only.

The random-forest probes are fitted in chunks of trees with warm_start so that
peak memory stays low on a shared machine. Tree seeds are drawn exactly as in a
single fit (sklearn advances the generator past existing trees under warm_start),
so the ensemble is the same 200-tree forest as src/models.py:rf(); the summed
class probabilities are accumulated chunk by chunk and the trees are discarded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import models as M

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
OUT = os.path.join(RESULTS, "exp18_rebuttal.json")
PRED_DIR = os.path.join(RESULTS, "exp18_oof")       # out-of-fold predictions
os.makedirs(PRED_DIR, exist_ok=True)

SEED = 0
B_BOOT = 2000
N_PERM = 100


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def _load():
    if os.path.exists(OUT):
        with open(OUT) as fh:
            return json.load(fh)
    return {}


def _save(key, value):
    """Re-read immediately before writing so parallel parts do not clobber."""
    d = _load()
    d[key] = value
    tmp = OUT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=2)
    os.replace(tmp, OUT)


def _save_sub(key, sub, value):
    d = _load()
    d.setdefault(key, {})[sub] = value
    tmp = OUT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=2)
    os.replace(tmp, OUT)


# --------------------------------------------------------------------------- #
# Tasks (identical construction to exp8_identity_oracle.build)
# --------------------------------------------------------------------------- #
TASK_ORDER = ["voice", "ndd_4class", "ndd_ctrl_vs_disease", "eeg_alc",
              "pdb_pd_vs_ctrl", "har"]


def load_task(tag):
    """One task at a time, constructed exactly as in exp8_identity_oracle.build
    (loading all six at once does not fit in memory on a shared machine)."""
    import tasks as T
    from exp8_identity_oracle import to_disease
    if tag in ("ndd_4class", "ndd_ctrl_vs_disease"):
        X, y, g, _ = T.ndd_dataset(win=20, step=10)
        if tag == "ndd_ctrl_vs_disease":
            y = to_disease(y)
        ns = 5
    elif tag == "pdb_pd_vs_ctrl":
        X, y, g, _ = T.pdb_dataset(win=500, step=250)
        ns = 5
    elif tag == "har":
        import har_data as hd
        X, y, g, _ = hd.har_dataset()
        ns = 5
    elif tag == "voice":
        import voice_data as vd
        X, y, g, _ = vd.voice_dataset()
        ns = 3
    elif tag == "eeg_alc":
        import eeg_data as ed
        X, y, g, _ = ed.eeg_dataset(max_trials_per_subject=25)
        ns = 5
    else:
        raise KeyError(tag)
    out = (tag, np.asarray(X), np.asarray(y), np.asarray(g), ns)
    # drop the raw-recording caches; only the feature matrix is needed
    T._PDB.clear()
    T._NDD = None
    import gc
    gc.collect()
    return out


def build_tasks(names=None):
    """Generator: yields one task at a time."""
    for tag in TASK_ORDER:
        if names is None or tag in names:
            yield load_task(tag)


def site_task():
    import tasks as T
    from exp16_site import site_of
    Xp, yp, gp, _ = T.pdb_dataset(win=500, step=250)
    sites = np.array([site_of(s) for s in gp])
    return np.asarray(Xp), np.asarray(yp), np.asarray(gp), sites


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #
class ChunkedRF:
    """Memory-light equivalent of RandomForestClassifier(n_estimators=200,
    max_features='sqrt', random_state=0, max_depth=...). Accumulates summed
    class probabilities over chunks of trees and keeps no trees afterwards."""

    def __init__(self, n_estimators=200, max_depth=None, chunk=20):
        self.n_estimators, self.max_depth, self.chunk = n_estimators, max_depth, chunk

    def fit_predict(self, Xtr, ytr, Xeval_list):
        rf = RandomForestClassifier(n_estimators=0, max_features="sqrt",
                                    max_depth=self.max_depth, n_jobs=-1,
                                    random_state=0, warm_start=True)
        sums = [None] * len(Xeval_list)
        done = 0
        while done < self.n_estimators:
            n_new = min(self.chunk, self.n_estimators - done)
            rf.set_params(n_estimators=done + n_new)
            rf.fit(Xtr, ytr)
            new = rf.estimators_[done:]
            for j, Xe in enumerate(Xeval_list):
                p = sum(t.predict_proba(Xe) for t in new)
                sums[j] = p if sums[j] is None else sums[j] + p
            # drop the fitted trees but keep the list length, which is what
            # warm_start uses to advance the seed stream
            for k in range(done, done + n_new):
                rf.estimators_[k] = _Stub()
            done += n_new
        classes = rf.classes_
        return [classes[s.argmax(1)] for s in sums]


class _Stub:
    pass


def _scaled(est):
    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


PROBES = {
    "knn_k1":   lambda: _scaled(KNeighborsClassifier(n_neighbors=1)),
    "knn_k5":   lambda: _scaled(KNeighborsClassifier(n_neighbors=5)),
    "knn_k25":  lambda: _scaled(KNeighborsClassifier(n_neighbors=25)),
    "lr_C0.01": lambda: _scaled(LogisticRegression(C=0.01, max_iter=2000)),
    "lr_C1":    lambda: _scaled(LogisticRegression(C=1.0, max_iter=2000)),
    "lr_C100":  lambda: _scaled(LogisticRegression(C=100.0, max_iter=2000)),
    "rf_d3":    lambda: ChunkedRF(max_depth=3),
    "rf_d10":   lambda: ChunkedRF(max_depth=10),
    "rf_full":  lambda: ChunkedRF(max_depth=None),   # == models.rf (Table 1 probe)
    "mlp":      M.mlp,                               # == models.mlp
}
FAMILY = {"knn_k1": "kNN", "knn_k5": "kNN", "knn_k25": "kNN",
          "lr_C0.01": "LR", "lr_C1": "LR", "lr_C100": "LR",
          "rf_d3": "RF", "rf_d10": "RF", "rf_full": "RF", "mlp": "MLP"}


def _fit_predict(name, Xtr, str_, Xte):
    est = PROBES[name]()
    if isinstance(est, ChunkedRF):
        pte, ptr = est.fit_predict(Xtr, str_, [Xte, Xtr])
        return pte, ptr
    est.fit(Xtr, str_)
    return est.predict(Xte), est.predict(Xtr)


def oof_predictions(tag, X, y, g, n_splits, probe):
    """Out-of-fold subject predictions under exp8's subject-stratified split."""
    path = os.path.join(PRED_DIR, f"{tag}__{probe}.npz")
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return {k: d[k] for k in d.files}
    uniq, counts = np.unique(g, return_counts=True)
    keep = set(uniq[counts >= n_splits])
    m = np.array([s in keep for s in g])
    X, y, g = X[m], y[m], g[m]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    s_hat = np.empty(len(g), dtype=g.dtype)
    modal_true = np.empty(len(g), dtype=y.dtype)   # m_tr(s_i)
    modal_hat = np.empty(len(g), dtype=y.dtype)    # m_tr(s_hat_i)
    fold = np.empty(len(g), int)
    train_acc = []
    for fi, (tr, te) in enumerate(skf.split(X, g)):
        pte, ptr = _fit_predict(probe, X[tr], g[tr], X[te])
        modal = {s: Counter(y[tr][g[tr] == s]).most_common(1)[0][0]
                 for s in np.unique(g[tr])}
        s_hat[te] = pte
        modal_true[te] = [modal[s] for s in g[te]]
        modal_hat[te] = [modal[s] for s in pte]
        fold[te] = fi
        train_acc.append(float(np.mean(ptr == g[tr])))
    out = dict(y=y, g=g, s_hat=s_hat, modal_true=modal_true,
               modal_hat=modal_hat, fold=fold, train_acc=np.array(train_acc))
    np.savez_compressed(path, **out)
    return out


def stats_from(o, w=None):
    """Audit quantities from out-of-fold predictions, optional record weights."""
    y, g = o["y"], o["g"]
    if w is None:
        w = np.ones(len(y))
    corr = (o["s_hat"] == g)
    modal = (o["modal_true"] == y)
    io = (o["modal_hat"] == y)
    W = w.sum()
    kappa = (w * modal).sum() / W
    rho = (w * corr).sum() / W
    rho_t = (w * (corr & modal)).sum() / max((w * modal).sum(), 1e-12)
    classes = np.unique(y)
    pi_max = max((w * (y == c)).sum() for c in classes) / W
    acc = (w * io).sum() / W
    mis = ~corr
    q = (w * (io & mis)).sum() / max((w * mis).sum(), 1e-12)
    return dict(rho=rho, rho_tilde=rho_t, kappa=kappa, pi_max=pi_max,
                lam=rho_t * kappa - pi_max, idonly_acc=acc, q=q)


def part_probes(task_names=None, probe_names=None):
    tasks = build_tasks(task_names)
    for tag, X, y, g, ns in tasks:
        print(f"[probes] {tag}: n={len(y)} subjects={len(set(g))} folds={ns}",
              flush=True)
        res = _load().get("probes", {}).get(tag, {})
        for p in (probe_names or PROBES):
            t0 = time.time()
            o = oof_predictions(tag, X, y, g, ns, p)
            st = {k: float(v) for k, v in stats_from(o).items()}
            # fold-mean versions, matching exp8's averaging over folds
            fm = []
            for f in np.unique(o["fold"]):
                sel = o["fold"] == f
                fm.append(stats_from({k: (v[sel] if k != "train_acc" else v)
                                      for k, v in o.items()}))
            st["rho_tilde_foldmean"] = float(np.mean([s["rho_tilde"] for s in fm]))
            st["idonly_acc_foldmean"] = float(np.mean([s["idonly_acc"] for s in fm]))
            st["train_reid_acc"] = float(np.mean(o["train_acc"]))
            st["degenerate"] = bool(st["train_reid_acc"] < 0.5)
            st["chance"] = 1.0 / len(np.unique(o["g"]))
            st["family"] = FAMILY[p]
            st["seconds"] = round(time.time() - t0, 1)
            res[p] = st
            _save_sub("probes", tag, res)
            print(f"   {p:9s} rho={st['rho']:.3f} rho~={st['rho_tilde']:.3f} "
                  f"kappa={st['kappa']:.3f} pi={st['pi_max']:.3f} "
                  f"Lam={st['lam']:+.3f} idonly={st['idonly_acc']:.3f} "
                  f"q={st['q']:.3f} train={st['train_reid_acc']:.3f}"
                  f"{' DEGENERATE' if st['degenerate'] else ''} "
                  f"({st['seconds']:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def part_boot(task_names=None, B=B_BOOT):
    from exp8_identity_oracle import build  # noqa: F401  (tags only)
    probes_done = _load().get("probes", {})
    tags = task_names or list(probes_done)
    for tag in tags:
        oofs = {}
        for p in PROBES:
            path = os.path.join(PRED_DIR, f"{tag}__{p}.npz")
            if os.path.exists(path):
                d = np.load(path, allow_pickle=True)
                oofs[p] = {k: d[k] for k in d.files}
        if not oofs:
            continue
        g = next(iter(oofs.values()))["g"]
        subs, inv = np.unique(g, return_inverse=True)
        rng = np.random.default_rng(SEED)
        lam = {p: np.empty(B) for p in oofs}
        lam_max = np.empty(B)
        argmax = []
        for b in range(B):
            draw = rng.integers(0, len(subs), len(subs))
            mult = np.bincount(draw, minlength=len(subs)).astype(float)
            w = mult[inv]
            best, bestp = -np.inf, None
            for p, o in oofs.items():
                v = stats_from(o, w)["lam"]
                lam[p][b] = v
                if v > best:
                    best, bestp = v, p
            lam_max[b] = best
            argmax.append(bestp)

        def summ(a):
            return dict(lo=float(np.quantile(a, 0.025)),
                        hi=float(np.quantile(a, 0.975)),
                        mean=float(a.mean()), p_pos=float((a > 0).mean()))
        point = {p: float(stats_from(o)["lam"]) for p, o in oofs.items()}
        out = dict(B=B, n_subjects=int(len(subs)), probes_included=list(oofs),
                   per_probe={p: dict(point=point[p], **summ(lam[p]))
                              for p in oofs},
                   nested_max=dict(point=float(max(point.values())),
                                   point_probe=max(point, key=point.get),
                                   **summ(lam_max),
                                   selected_counts=dict(Counter(argmax))))
        _save_sub("bootstrap", tag, out)
        rf = out["per_probe"].get("rf_full")
        nm = out["nested_max"]
        print(f"[boot] {tag}: rf_full Lam={rf['point']:+.3f} "
              f"[{rf['lo']:+.3f},{rf['hi']:+.3f}] P>0={rf['p_pos']:.3f} | "
              f"nested max Lam={nm['point']:+.3f} [{nm['lo']:+.3f},{nm['hi']:+.3f}] "
              f"P>0={nm['p_pos']:.3f}", flush=True)


# --------------------------------------------------------------------------- #
# ICC
# --------------------------------------------------------------------------- #
def icc1(X, groups):
    """One-way random-effects ICC(1) per column, unbalanced groups (k0 form)."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    _, inv, n_i = np.unique(groups, return_inverse=True, return_counts=True)
    k, N = len(n_i), len(X)
    gm = X.mean(0)
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, inv, X)
    means = sums / n_i[:, None]
    ssb = (n_i[:, None] * (means - gm) ** 2).sum(0)
    ssw = ((X - means[inv]) ** 2).sum(0)
    msb, msw = ssb / (k - 1), ssw / (N - k)
    k0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    denom = msb + (k0 - 1) * msw
    with np.errstate(invalid="ignore", divide="ignore"):
        icc = np.where(denom > 0, (msb - msw) / denom, np.nan)
    return icc


def label_icc(y, groups):
    """Mean ICC(1) of the one-vs-rest indicators of each class."""
    y = np.asarray(y)
    cls = np.unique(y)
    if len(cls) == 2:
        cls = cls[:1]
    vals = [icc1((y == c).astype(float), groups)[0] for c in cls]
    return float(np.nanmean(vals))


def part_icc():
    out = {}
    datasets = [("gaitndd", "ndd_4class"), ("gaitpdb", "pdb_pd_vs_ctrl"),
                ("voice", "voice"), ("eeg", "eeg_alc"), ("har", "har")]
    for name, tag in datasets:
        _, X, y, g, _ = load_task(tag)
        icc = icc1(X, g)
        r = dict(median_feature_icc=float(np.nanmedian(icc)),
                 iqr=[float(np.nanquantile(icc, .25)), float(np.nanquantile(icc, .75))],
                 n_features=int(np.isfinite(icc).sum()),
                 label_icc=label_icc(y, g), group="subject")
        if name == "gaitndd":
            r["label_icc_ctrl_vs_disease"] = label_icc(
                np.where(y == "control", "control", "disease"), g)
        if name == "har":
            per_act = {}
            for a in np.unique(y):
                m = y == a
                per_act[str(a)] = float(np.nanmedian(icc1(X[m], g[m])))
            r["within_activity_median_icc"] = per_act
            r["within_activity_median_of_medians"] = float(np.median(list(per_act.values())))
        out[name] = r
        print(f"[icc] {name}: median feature ICC(1)={r['median_feature_icc']:.3f} "
              f"label ICC={r['label_icc']:.3f}", flush=True)
    X, y, g, sites = site_task()
    icc = icc1(X, sites)
    out["gaitpdb_by_site"] = dict(median_feature_icc=float(np.nanmedian(icc)),
                                  label_icc=label_icc(y, sites), group="site")
    print(f"[icc] gaitpdb by site: median ICC={out['gaitpdb_by_site']['median_feature_icc']:.3f} "
          f"label ICC={out['gaitpdb_by_site']['label_icc']:.3f}", flush=True)
    _save("icc", out)


# --------------------------------------------------------------------------- #
# Restricted permutation test (submitted code path: exp14)
# --------------------------------------------------------------------------- #
def part_perm(task_names=("eeg_alc", "voice"), n_perm=N_PERM, nulls=("restricted", "unrestricted")):
    import exp14_permutation as P
    for tag in task_names:
        _, X, y, g, _ = load_task(tag)
        t0 = time.time()
        obs = P.record_wise_acc(X, y, g, seed=P.SEED)
        res = dict(observed_record_acc=obs, n_perm=n_perm, model=P.MODEL,
                   n_windows=int(len(y)), n_subjects=int(len(np.unique(g))),
                   code_path="scripts/exp14_permutation.py record_wise_acc + "
                             "permute_restricted/permute_unrestricted")
        print(f"[perm] {tag}: observed record-wise RF acc={obs:.4f} "
              f"(n={len(y)}, subjects={len(np.unique(g))})", flush=True)
        for name in nulls:
            fn = P.permute_restricted if name == "restricted" else P.permute_unrestricted
            rng = np.random.default_rng(P.SEED)
            null = []
            for i in range(n_perm):
                null.append(P.record_wise_acc(X, fn(y, g, rng), g, seed=P.SEED))
                if (i + 1) % 20 == 0:
                    print(f"   {tag}/{name} {i+1}/{n_perm} ({time.time()-t0:.0f}s)",
                          flush=True)
            null = np.array(null)
            p = float((1 + (null >= obs).sum()) / (1 + len(null)))
            res[name] = dict(null_mean=float(null.mean()), null_sd=float(null.std()),
                             null_q95=float(np.quantile(null, .95)), p_value=p,
                             null=null.tolist())
            print(f"   {tag}/{name}: null={null.mean():.4f} (sd {null.std():.4f}) "
                  f"observed={obs:.4f} p={p:.3f}", flush=True)
        res["seconds"] = round(time.time() - t0, 1)
        _save_sub("permutation", tag, res)


# --------------------------------------------------------------------------- #
# EEG with all 122 subjects (the cached feature file used for every EEG result in
# the paper holds 115: the seven 'co3' archives are absent from it)
# --------------------------------------------------------------------------- #
def eeg_all_subjects(max_trials=25):
    """Same features and trial cap as src/eeg_data.eeg_dataset, read directly from
    the tarballs in memory (no extraction to disk, no cache written)."""
    import glob
    import gzip
    import io
    import tarfile
    import pandas as pd
    import eeg_data as ed
    X, y, g = [], [], []
    for tb in sorted(glob.glob(os.path.join(ed.EEG_DIR, "*.tar.gz"))):
        sid = os.path.basename(tb).replace(".tar.gz", "")
        with tarfile.open(tb, "r:gz") as t:
            members = sorted((m for m in t.getmembers() if m.isfile()),
                             key=lambda m: m.name)
            kept = 0
            for m in members:
                if kept >= max_trials:
                    break
                raw = t.extractfile(m).read()
                if m.name.endswith(".gz"):
                    raw = gzip.decompress(raw)
                try:
                    df = pd.read_csv(io.BytesIO(raw), sep=r"\s+", comment="#",
                                     header=None, usecols=[3], dtype=np.float32,
                                     on_bad_lines="skip")
                except Exception:
                    continue
                v = df[3].to_numpy(np.float32)
                if v.size != ed.N_CHAN * ed.N_SAMP:
                    continue
                X.append(ed._trial_features(v.reshape(ed.N_CHAN, ed.N_SAMP)))
                y.append(ed._label_of(sid)); g.append(sid)
                kept += 1
    return np.vstack(X), np.asarray(y), np.asarray(g)


def part_eeg122(n_perm=N_PERM):
    import exp14_permutation as P
    from evaluation import run_cv, summarize
    X, y, g = eeg_all_subjects()
    print(f"[eeg122] {len(y)} trials, {len(set(g))} subjects "
          f"({(y == 'alcoholic').sum()} alcoholic trials)", flush=True)
    out = dict(n_trials=int(len(y)), n_subjects=int(len(set(g))))
    o = oof_predictions("eeg122", X, y, g, 5, "rf_full")
    out["rf_probe"] = {k: float(v) for k, v in stats_from(o).items()}
    for mn in ("logreg", "rf"):
        rec = summarize(run_cv(M.REGISTRY[mn], X, y, g, "record", 5, 2))
        sub = summarize(run_cv(M.REGISTRY[mn], X, y, g, "subject", 5, 2))
        out[f"{mn}_record_acc"] = float(rec["acc"][0])
        out[f"{mn}_subject_acc"] = float(sub["acc"][0])
    obs = P.record_wise_acc(X, y, g, seed=P.SEED)
    rng = np.random.default_rng(P.SEED)
    null = np.array([P.record_wise_acc(X, P.permute_restricted(y, g, rng), g, seed=P.SEED)
                     for _ in range(n_perm)])
    out["perm_restricted"] = dict(observed=obs, null_mean=float(null.mean()),
                                  p_value=float((1 + (null >= obs).sum()) / (1 + n_perm)),
                                  n_perm=n_perm)
    print(f"[eeg122] {json.dumps(out)}", flush=True)
    _save("eeg_all_122_subjects", out)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["icc", "probes", "boot", "perm"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--probes", nargs="+", default=None)
    args = ap.parse_args()
    t0 = time.time()
    for part in args.parts:
        print(f"===== part {part} =====", flush=True)
        if part == "probes":
            part_probes(args.tasks, args.probes)
        elif part == "boot":
            part_boot(args.tasks)
        elif part == "icc":
            part_icc()
        elif part == "perm_voice3":
            # robustness: voice with 3 folds, the fold count every other voice
            # analysis uses (exp8); same code path otherwise
            import exp14_permutation as P
            P.N_SPLITS = 3
            d = _load().get("permutation", {})
            part_perm(("voice",), nulls=("restricted",))
            r = _load()["permutation"]["voice"]
            d2 = _load()
            d2.setdefault("permutation_voice_3fold", r)
            d2["permutation"]["voice"] = d.get("voice", r)
            json.dump(d2, open(OUT, "w"), indent=2)
        elif part == "eeg122":
            part_eeg122()
        elif part == "perm":
            part_perm(tuple(args.tasks) if args.tasks else ("eeg_alc", "voice"))
        else:
            raise SystemExit(f"unknown part {part}")
    print(f"DONE in {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
