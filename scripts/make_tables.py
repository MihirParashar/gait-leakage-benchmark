"""Generate paper/numbers.tex (inline \\val macros) and paper/tables/*.tex from
results/*.json. Re-run after the experiments; missing results degrade to
"(pending)" placeholders so the paper always compiles."""
import os, json

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
PAPER = os.path.join(ROOT, "paper", "src")
TAB = os.path.join(PAPER, "tables")
os.makedirs(TAB, exist_ok=True)

MODEL_NAMES = {"logreg": "Logistic reg.", "linsvm": "Linear SVM",
               "rbfsvm": "RBF SVM", "rf": "Random forest",
               "hgb": "Hist.\\ grad.\\ boost", "mlp": "MLP"}
TASK_NAMES = {"ndd_4class": "gaitndd 4-class",
              "ndd_ctrl_vs_disease": "gaitndd ctrl/dis.",
              "pdb_pd_vs_ctrl": "gaitpdb PD/ctrl"}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def pct(x, d=1):
    return "(pending)" if x is None else f"{100*x:.{d}f}\\%"


def dec(x, d=2):
    return "(pending)" if x is None else f"{x:.{d}f}"


def honest_of(modelrow):
    """Honest accuracy for a model row: LOSO subject-vote if present else subj CV."""
    if "loso_subject_vote" in modelrow:
        return modelrow["loso_subject_vote"]["acc"]
    return modelrow["subject"]["acc"][0]


# --------------------------------------------------------------------------- #
NUM = {}   # key -> already-formatted LaTeX string


def set_num(k, v):
    if v is not None and v != "(pending)":
        NUM[k] = v


def build_numbers(exp1, exp3, exp4, exp5):
    if exp1:
        if "ndd_4class" in exp1:
            t = exp1["ndd_4class"]
            set_num("nsubj_ndd", str(t["n_subjects"]))
            set_num("nfeat_ndd", str(t["n_features"]))
            rf = t["models"].get("rf")
            if rf:
                set_num("ndd_rf_record", pct(rf["record"]["acc"][0]))
                set_num("ndd_rf_subject", pct(rf["subject"]["acc"][0]))
                if "loso_subject_vote" in rf:
                    set_num("ndd_rf_loso", pct(rf["loso_subject_vote"]["acc"]))
        if "pdb_pd_vs_ctrl" in exp1:
            t = exp1["pdb_pd_vs_ctrl"]
            set_num("nsubj_pdb", str(t["n_subjects"]))
            set_num("nfeat_pdb", str(t["n_features"]))
            best, best_acc = None, -1
            for m, row in t["models"].items():
                h = honest_of(row)
                if "loso_subject_vote" in row and h > best_acc:
                    best, best_acc = m, h
            if best:
                set_num("pdb_best_record",
                        pct(t["models"][best]["record"]["acc"][0]))
                set_num("pdb_best_loso",
                        pct(t["models"][best]["loso_subject_vote"]["acc"]))
        # max inflation in percentage points (record - honest LOSO/subject vote)
        mx = 0.0
        for t in exp1.values():
            for row in t["models"].values():
                mx = max(mx, row["record"]["acc"][0] - honest_of(row))
        set_num("max_infl_pts", f"{100*mx:.0f}")
        # per-dataset record - subject-disjoint gap (same metric as HAR), so the
        # cross-domain table compares like with like.
        for tk, key in [("ndd_4class", "ndd_gap"), ("pdb_pd_vs_ctrl", "pdb_gap")]:
            if tk in exp1:
                g = max(r["record"]["acc"][0] - r["subject"]["acc"][0]
                        for r in exp1[tk]["models"].values())
                set_num(key, f"{100*g:.1f}")
    if exp3:
        for ds, pre in [("gaitndd", "ndd"), ("gaitpdb", "pdb")]:
            if ds not in exp3:
                continue
            b = exp3[ds]
            set_num(f"reid_{pre}_all", pct(b["overall"]["reid_acc"]))
            set_num(f"reid_{pre}_all_chance", pct(b["overall"]["chance"], 2))
            ctrl = b["within_class"].get("control")
            if ctrl:
                set_num(f"reid_{pre}_ctrl", pct(ctrl["reid_acc"]))
                set_num(f"reid_{pre}_ctrl_chance", pct(ctrl["chance"], 2))
            # Identity-Leakage Index (ILI): the chance-normalized within-class
            # re-identification advantage, min over classes (conservative).
            #   NRA = (reid_acc - chance) / (1 - chance)  in [0, 1]
            # 0 = identity indistinguishable from chance (safe to pool windows);
            # 1 = perfect within-class re-identification (record-wise CV invalid).
            nras = [(cd["reid_acc"] - cd["chance"]) / (1.0 - cd["chance"])
                    for cd in b["within_class"].values()]
            if nras:
                # below-chance re-ID is noise, not negative information -> clamp
                ili = max(0.0, min(nras))
                set_num(f"ili_{pre}", dec(ili))
                cat = ("HIGH" if ili >= 0.5 else
                       "MEDIUM" if ili >= 0.2 else "LOW")
                set_num(f"ilicat_{pre}", cat)
    if exp4:
        if "pdb_pd_vs_ctrl" in exp4:
            best = max(exp4["pdb_pd_vs_ctrl"].values(),
                       key=lambda r: r.get("auc", 0))
            set_num("honest_pdb_auc", dec(best["auc"]))
            set_num("honest_pdb_acc", pct(best["accuracy"]))
        if "ndd_4class" in exp4:
            best = max(exp4["ndd_4class"].values(),
                       key=lambda r: r.get("macro_f1", 0))
            set_num("honest_ndd_f1", dec(best["macro_f1"]))
    if exp5 and "gaitpdb" in exp5:
        rows = {r["sensor_set"]: r for r in exp5["gaitpdb"]}
        if "all16+totals" in rows:
            set_num("frug_all", pct(rows["all16+totals"]["rf"]["subject_acc"]))
        if "2perfoot" in rows:                     # 4 sensors (two per foot)
            set_num("frug_four", pct(rows["2perfoot"]["rf"]["subject_acc"]))
        if "1perfoot" in rows:                     # 2 sensors (one per foot)
            set_num("frug_two", pct(rows["1perfoot"]["rf"]["subject_acc"]))
        if "1sensor" in rows:
            set_num("frug_one", pct(rows["1sensor"]["rf"]["subject_acc"]))


def build_har_numbers(exp6):
    """Cross-domain (UCI-HAR) numbers: leakage gap + audit/ILI."""
    if not exp6:
        return
    set_num("har_nsubj", str(exp6["n_subjects"]))
    set_num("har_nwin", str(exp6["n_windows"]))
    set_num("har_maj", pct(exp6["majority"]))
    mdl = exp6.get("models", {})
    mx = 0.0
    for m, row in mdl.items():
        rec = row["record"]["acc"][0]
        sub = row["subject"]["acc"][0]   # subject-disjoint = leakage-free ref
        set_num(f"har_{m}_record", pct(rec))
        set_num(f"har_{m}_subject", pct(sub))
        mx = max(mx, rec - sub)
    set_num("har_gap_max", f"{100*mx:.1f}")
    aud = exp6.get("audit", {})
    if aud:
        set_num("har_reid_all", pct(aud["overall"]["reid_acc"]))
        set_num("har_reid_all_chance", pct(aud["overall"]["chance"], 2))
        set_num("har_ili", dec(aud["ili"]))
        set_num("har_ilicat", aud["ili_category"])
        # worst (most identifiable) within-class re-ID for prose
        wc = aud.get("within_class", {})
        if wc:
            best = max(wc.values(), key=lambda d: d["reid_acc"])
            set_num("har_reid_within_max", pct(best["reid_acc"]))


def build_voice_numbers(exp7):
    """Cross-domain (Oxford PD voice, subject-level-label) numbers."""
    if not exp7:
        return
    set_num("voice_nsubj", str(exp7["n_subjects"]))
    set_num("voice_nwin", str(exp7["n_windows"]))
    set_num("voice_maj", pct(exp7["majority"]))
    mdl = exp7.get("models", {})
    mx = 0.0
    for m, row in mdl.items():
        rec = row["record"]["acc"][0]
        sub = row["subject"]["acc"][0]
        set_num(f"voice_{m}_record", pct(rec))
        set_num(f"voice_{m}_subject", pct(sub))
        mx = max(mx, rec - sub)
    set_num("voice_gap_max", f"{100*mx:.1f}")
    aud = exp7.get("audit", {})
    if aud:
        set_num("voice_ili", dec(aud["ili"]))
        set_num("voice_ilicat", aud["ili_category"])
        wc = aud.get("within_class", {})
        if wc:
            best = max(wc.values(), key=lambda d: d["reid_acc"])
            set_num("voice_reid_within_max", pct(best["reid_acc"]))


def build_kappa_numbers(kap):
    if not kap:
        return
    set_num("kappa_har", dec(kap.get("har")))
    set_num("kappa_voice", dec(kap.get("voice")))
    set_num("kappa_ndd", dec(kap.get("gaitndd")))


ORACLE_ROWS = [("ndd_4class", "gaitndd 4-class"),
               ("ndd_ctrl_vs_disease", "gaitndd ctrl/dis."),
               ("pdb_pd_vs_ctrl", "gaitpdb PD/ctrl"),
               ("voice", "PD voice"),
               ("eeg_alc", "UCI EEG (alc./ctrl)"),
               ("har", "UCI-HAR")]


def _best_record_honest(tag, exp1, exp6, exp7, exp15=None):
    """(best record-wise acc, best subject-disjoint acc) for any task tag.

    BOTH are WINDOW-level accuracies, so they are directly comparable to the
    identity-only classifier's window-level accuracy. (LOSO subject-level
    majority-vote accuracy is a different unit and is reported separately, e.g.
    \\val{ndd_rf_loso}, \\val{pdb_best_loso}.)
    """
    if exp1 and tag in exp1:
        rows = exp1[tag]["models"].values()
        return (max(r["record"]["acc"][0] for r in rows),
                max(r["subject"]["acc"][0] for r in rows))
    src = {"har": exp6, "voice": exp7, "eeg_alc": exp15}.get(tag)
    if src and src.get("models"):
        rows = src["models"].values()
        return (max(r["record"]["acc"][0] for r in rows),
                max(r["subject"]["acc"][0] for r in rows))
    return None, None


def build_oracle_numbers(exp8, exp1, exp6, exp7, exp15=None):
    """The identity-only classifier: Prop. 1 realized."""
    if not exp8:
        return
    set_num("oracle_bound_holds",
            "all" if all(b["bound_holds"] for b in exp8.values()) else "not all")
    set_num("oracle_nfolds", str(sum(len(b["folds"]) for b in exp8.values())))
    for tag, _ in ORACLE_ROWS:
        if tag not in exp8:
            continue
        b = exp8[tag]
        short = {"ndd_4class": "ndd4", "ndd_ctrl_vs_disease": "nddcd",
                 "pdb_pd_vs_ctrl": "pdb", "voice": "voice", "har": "har",
                 "eeg_alc": "eegalc"}[tag]
        set_num(f"idonly_{short}", pct(b["acc_identity"][0]))
        set_num(f"idonly_{short}_lo", pct(b["acc_identity"][1]))
        set_num(f"idonly_{short}_hi", pct(b["acc_identity"][2]))
        set_num(f"rho_{short}", dec(b["rho"][0], 3))
        set_num(f"bound_{short}", dec(b["bound"][0], 3))
        set_num(f"maj_{short}", pct(b["majority"]))
        if "rho_tilde" in b:
            set_num(f"rhot_{short}", dec(b["rho_tilde"][0], 3))
        if "acc_posterior" in b:
            set_num(f"idonlypost_{short}", pct(b["acc_posterior"][0]))
        # Leakage capacity Lambda = rho_tilde*kappa - pi_max (the audit's decision
        # statistic). Its sign drives a go/no-go call, so it needs an interval: a
        # rule whose boundary is at exactly 0 is worthless if the estimate's error
        # bar straddles 0. We compute Lambda per fold and take a normal 95% CI
        # across folds. (Fold-level, not subject-level -- stated as such.)
        lam = b["bound"][0] - b["majority"]
        set_num(f"lam_{short}", f"{lam:+.3f}")
        lams = [f["bound"] - b["majority"] for f in b.get("folds", [])]
        if len(lams) > 1:
            import statistics as _st
            m = _st.mean(lams)
            h = 1.96 * _st.stdev(lams) / (len(lams) ** 0.5)
            set_num(f"lamlo_{short}", f"{m-h:+.3f}")
            set_num(f"lamhi_{short}", f"{m+h:+.3f}")
            set_num(f"lamci_{short}", f"[{m-h:+.2f}, {m+h:+.2f}]")
            # does the interval cross the decision boundary?
            set_num(f"lamsig_{short}", "yes" if (m - h) * (m + h) > 0 else "no")
        rec, hon = _best_record_honest(tag, exp1, exp6, exp7, exp15)
        if rec is not None:
            set_num(f"bestrec_{short}", pct(rec))
            set_num(f"besthon_{short}", pct(hon))
        # robustness arm: identity-only under exp1's exact label-stratified split
        ls = b.get("label_stratified")
        if ls:
            set_num(f"idonlyls_{short}", pct(ls["acc_identity"][0]))
        # re-ID by three model families (rho not RF-specific)
        rbm = b.get("reid_by_model", {})
        for mname, v in rbm.items():
            set_num(f"reidm_{short}_{mname}", pct(v))
    lsb = [b["label_stratified"] for b in exp8.values() if b.get("label_stratified")]
    if lsb:
        set_num("oracle_ls_holds",
                "all" if all(x["bound_holds"] for x in lsb) else "not all")
        set_num("oracle_ls_maxdiff", f"{100*max(abs(b['acc_identity'][0] - b['label_stratified']['acc_identity'][0]) for b in exp8.values() if b.get('label_stratified')):.1f}")


def build_stats_numbers(exp10):
    """Nadeau-Bengio corrected significance + subject-level bootstrap CIs."""
    if not exp10:
        return
    short = {"ndd_4class": "ndd4", "ndd_ctrl_vs_disease": "nddcd",
             "pdb_pd_vs_ctrl": "pdb"}

    def fmt_p(p):
        """p-value as MATH-MODE BODY (no $ delimiters -- the caller supplies them,
        e.g. the paper writes ``$p=\\val{p_ndd4_rf}$'')."""
        if p is None:
            return None
        if p < 1e-9:
            return "<10^{-9}"
        if p < 0.001:
            mant, exp = f"{p:.0e}".split("e")
            return f"{mant}\\times 10^{{{int(exp)}}}"
        return f"{p:.3f}".replace("0.", ".")

    for tag, ms in exp10.items():
        s = short.get(tag, tag)
        for m, r in ms.items():
            g = r["gap_test"]
            set_num(f"p_{s}_{m}", fmt_p(g["p"]))
            set_num(f"pnaive_{s}_{m}", fmt_p(g["naive_p"]))
            set_num(f"gap_{s}_{m}", f"{100*g['mean_diff']:.1f}")
            b = r["loso_subject_acc_boot"]
            set_num(f"boot_{s}_{m}", pct(b["point"]))
            set_num(f"bootci_{s}_{m}",
                    f"[{100*b['lo']:.1f}, {100*b['hi']:.1f}]")
            set_num(f"nsubj_{s}", str(b["n_subjects"]))


def build_cnn_numbers(exp9, exp1):
    if not exp9:
        return
    short = {"ndd_4class": "ndd4", "ndd_ctrl_vs_disease": "nddcd",
             "pdb_pd_vs_ctrl": "pdb"}
    for tag, r in exp9.items():
        s = short.get(tag, tag)
        set_num(f"cnn_{s}_record", pct(r["record"]["acc"][0]))
        set_num(f"cnn_{s}_subject", pct(r["subject"]["acc"][0]))
        set_num(f"cnn_{s}_gap", f"{100*r['gap']:.1f}")
        if exp1 and tag in exp1:
            sh = max(x["record"]["acc"][0] - x["subject"]["acc"][0]
                     for x in exp1[tag]["models"].values())
            set_num(f"shallow_{s}_gap", f"{100*sh:.1f}")


def build_mitigation_numbers(exp11):
    if not exp11:
        return
    short = {"ndd_4class": "ndd4", "pdb_pd_vs_ctrl": "pdb", "voice": "voice"}
    for tag, conds in exp11.items():
        s = short.get(tag, tag)
        for cond, key in (("raw", "raw"), ("persubj_z", "pz")):
            if cond not in conds:
                continue
            c = conds[cond]
            set_num(f"mit_{s}_{key}_ili", dec(max(0.0, c["ili"])))
            set_num(f"mit_{s}_{key}_idonly", pct(c["identity_only"]["acc"]))
            set_num(f"mit_{s}_{key}_rho", dec(c["identity_only"]["rho"], 3))
            g = max(v["gap"] for v in c["models"].values())
            a = max(v["subject"] for v in c["models"].values())
            set_num(f"mit_{s}_{key}_gap", f"{100*g:.1f}")
            set_num(f"mit_{s}_{key}_honest", pct(a))


def _em_seeds(exp12, arm):
    """All runs of one arm across seeds: the canonical key plus '<arm>__seedN'."""
    runs = []
    if arm in exp12:
        runs.append(exp12[arm])
    for k, v in exp12.items():
        if k.startswith(arm + "__seed") and isinstance(v, dict):
            runs.append(v)
    return runs


def build_elmaachi_numbers(exp12):
    """Replication of El Maachi et al. (2020). Optional: needs a GPU run.

    Reports mean +- sd over seeds where more than one seed has been run. A paper
    that criticizes other people's statistical rigor cannot report a single run.
    """
    if not exp12:
        return
    import statistics as st
    for arm, key in (("faithful", "em_faith"), ("corrected", "em_corr"),
                     ("record_wise", "em_rec")):
        runs = _em_seeds(exp12, arm)
        if not runs:
            continue
        a = runs[0]
        set_num(f"{key}_seg", pct(a["segment_acc"]))
        set_num(f"{key}_subj", pct(a["subject_acc"]))
        set_num(f"{key}_auc", dec(a["segment_auc"]))
        set_num(f"{key}_nseeds", str(len(runs)))
        if len(runs) > 1:
            segs = [100 * r["segment_acc"] for r in runs]
            subs = [100 * r["subject_acc"] for r in runs]
            set_num(f"{key}_seg_mean", f"{st.mean(segs):.1f}\\%")
            set_num(f"{key}_seg_sd", f"{st.stdev(segs):.1f}")
            set_num(f"{key}_seg_ms",
                    f"{st.mean(segs):.1f}$\\pm${st.stdev(segs):.1f}\\%")
            set_num(f"{key}_subj_ms",
                    f"{st.mean(subs):.1f}$\\pm${st.stdev(subs):.1f}\\%")
    # selection / identity leakage, averaged over seeds when available
    f_runs, c_runs, r_runs = (_em_seeds(exp12, a)
                              for a in ("faithful", "corrected", "record_wise"))
    if f_runs and c_runs:
        n = min(len(f_runs), len(c_runs))
        d = [100 * (f_runs[i]["segment_acc"] - c_runs[i]["segment_acc"])
             for i in range(n)]
        set_num("em_sel_pts", f"{st.mean(d):.1f}")
        if n > 1:
            set_num("em_sel_pts_ms", f"{st.mean(d):.1f}$\\pm${st.stdev(d):.1f}")
        set_num("em_sel_nseeds", str(n))
    elif "selection_leakage_pts" in exp12:
        set_num("em_sel_pts", f"{exp12['selection_leakage_pts']:.1f}")
    if r_runs and c_runs:
        n = min(len(r_runs), len(c_runs))
        d = [100 * (r_runs[i]["segment_acc"] - c_runs[i]["segment_acc"])
             for i in range(n)]
        set_num("em_id_pts", f"{st.mean(d):.1f}")
        if n > 1:
            set_num("em_id_pts_ms", f"{st.mean(d):.1f}$\\pm${st.stdev(d):.1f}")
    elif "identity_leakage_pts" in exp12:
        set_num("em_id_pts", f"{exp12['identity_leakage_pts']:.1f}")
    io = exp12.get("identity_only")
    if io:
        set_num("em_idonly", pct(io["identity_only_acc"]))
        set_num("em_rho", dec(io["rho"], 3))
    cfg = exp12.get("_config", {})
    if cfg:
        set_num("em_nseg", str(cfg.get("n_segments", "")))


def build_eeg_numbers(exp15):
    """UCI EEG (alcoholic vs control): the theory's out-of-sample test.

    kappa = 1 and rho >> chance were both KNOWN before running it, so Prop. 1
    predicted a large gap here. This records what actually happened.
    """
    if not exp15:
        return
    set_num("eeg_nsubj", str(exp15["n_subjects"]))
    set_num("eeg_nwin", str(exp15["n_windows"]))
    set_num("eeg_maj", pct(exp15["majority"]))
    mdl = exp15.get("models", {})
    mx = 0.0
    for m, row in mdl.items():
        rec, sub = row["record"]["acc"][0], row["subject"]["acc"][0]
        set_num(f"eeg_{m}_record", pct(rec))
        set_num(f"eeg_{m}_subject", pct(sub))
        mx = max(mx, rec - sub)
    set_num("eeg_gap_max", f"{100*mx:.1f}")
    if mdl:
        set_num("eeg_bestrec", pct(max(r["record"]["acc"][0] for r in mdl.values())))
        set_num("eeg_besthon", pct(max(r["subject"]["acc"][0] for r in mdl.values())))
    aud = exp15.get("audit", {})
    if aud:
        set_num("eeg_reid", pct(aud["overall"]["reid_acc"]))
        set_num("eeg_reid_chance", pct(aud["overall"]["chance"], 2))
        set_num("eeg_ili", dec(aud["ili"]))
        wc = aud.get("within_class", {})
        if wc:
            set_num("eeg_reid_within_min",
                    pct(min(d["reid_acc"] for d in wc.values())))
    io = exp15.get("identity_only")
    if io:
        set_num("eeg_idonly", pct(io["acc_identity"][0]))
        set_num("eeg_rho", dec(io["rho_tilde"][0], 3))
        set_num("eeg_kappa", dec(io["kappa"][0]))
        set_num("eeg_bound", dec(io["bound"][0], 3))
    if "lambda" in exp15:
        set_num("eeg_lam", f"{exp15['lambda']:+.3f}")


def build_permutation_numbers(exp14):
    """Chaibub Neto et al. (KDD'19) permutation baseline -- the closest prior art."""
    if not exp14:
        return
    short = {"ndd_4class": "ndd4", "pdb_pd_vs_ctrl": "pdb", "har": "har"}
    for tag, s in short.items():
        d = exp14.get(tag)
        if not d:
            continue
        set_num(f"perm_{s}_obs", pct(d["observed_record_acc"]))
        for arm, a in (("unrestricted", "un"), ("restricted", "re")):
            r = d.get(arm)
            if not r:
                continue
            set_num(f"perm_{s}_{a}_null", pct(r["null_mean"]))
            p = r["p_value"]
            set_num(f"perm_{s}_{a}_p", ("<.005" if p < 0.005 else f"{p:.3f}"))
            set_num(f"perm_{s}_{a}_sig", "yes" if r["significant"] else "no")


def build_kappa_sweep_numbers(exp13):
    """Controlled kappa sweep (exp13): does rho*kappa PREDICT, not merely bound?"""
    if not exp13:
        return
    tags = {"ndd_4class": "ks_ndd", "pdb_pd_vs_ctrl": "ks_pdb"}
    holds = []
    for tag, key in tags.items():
        d = exp13.get(tag)
        if not d:
            continue
        s = d["summary"]
        set_num(f"{key}_mae", f"{100*s['mae_identity_vs_bound']:.1f}")
        set_num(f"{key}_slope", dec(s["fit_slope"]))
        set_num(f"{key}_r", dec(s["corr_bound_vs_identity"], 3))
        set_num(f"{key}_rho", dec(s["rho_mean"], 3))
        set_num(f"{key}_rhosd", f"{s['rho_std']:.3f}")
        set_num(f"{key}_corrkg", dec(s["corr_kappa_vs_gap"], 2))
        set_num(f"{key}_kmin", dec(s["kappa_min"]))
        set_num(f"{key}_kmax", dec(s["kappa_max"]))
        set_num(f"{key}_gaplo", f"{100*s['gap_at_min_kappa']:.1f}")
        set_num(f"{key}_gaphi", f"{100*s['gap_at_max_kappa']:.1f}")
        set_num(f"{key}_npts", str(s["n_points"]))
        holds.append(s["bound_holds_all"])
    if holds:
        set_num("ks_holds", "all" if all(holds) else "not all")


def write_numbers():
    lines = ["% Auto-generated by scripts/make_tables.py. Do not edit by hand.",
             "\\makeatletter"]
    for k, v in sorted(NUM.items()):
        lines.append(f"\\@namedef{{val@{k}}}{{{v}}}")
    lines.append("\\makeatother")
    open(os.path.join(PAPER, "numbers.tex"), "w").write("\n".join(lines) + "\n")
    print(f"numbers.tex: {len(NUM)} values")


# --------------------------------------------------------------------------- #
def table1_leakage(exp1):
    tasks = [t for t in TASK_NAMES if exp1 and t in exp1]
    if not tasks:
        return
    models = list(exp1[tasks[0]]["models"])
    head = "l" + "".join("ccc" for _ in tasks)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Window-level accuracy under record-wise (Rec) and "
             r"subject-wise (Sub) cross-validation, with the leakage gap "
             r"$\Delta=\text{Rec}-\text{Sub}$ (percentage points). "
             r"Record-wise evaluation is optimistic for every model and every "
             r"task. The gap is not monotone in model capacity, since on gaitpdb the "
             r"RBF-SVM and MLP gaps exceed the random forest's, and we make no "
             r"such claim: capacity governs how thoroughly a model exploits the "
             r"identity channel, while what the channel makes available is "
             r"$\tilde\rho\kappa$.}",
             r"\label{tab:leakage}",
             r"\begin{tabular}{" + head + "}", r"\toprule"]
    hdr = "Model"
    for t in tasks:
        hdr += r" & \multicolumn{3}{c}{" + TASK_NAMES[t] + "}"
    lines.append(hdr + r" \\")
    cmid = "".join(rf"\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(tasks)))
    lines.append(cmid)
    lines.append(" & " + " & ".join("Rec & Sub & $\\Delta$" for _ in tasks) + r" \\")
    lines.append(r"\midrule")
    for m in models:
        row = MODEL_NAMES.get(m, m)
        for t in tasks:
            md = exp1[t]["models"][m]
            rec, sub = md["record"]["acc"][0], md["subject"]["acc"][0]
            row += f" & {100*rec:.1f} & {100*sub:.1f} & {100*(rec-sub):.1f}"
        lines.append(row + r" \\")
    # majority baselines
    maj = "Majority base"
    for t in tasks:
        maj += r" & \multicolumn{3}{c}{" + f"{100*exp1[t]['majority']:.1f}\\%" + "}"
    lines += [r"\midrule", maj + r" \\", r"\bottomrule",
              r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table1leakage.tex"), "w").write("\n".join(lines) + "\n")
    print("table1leakage.tex")


def table2_reid(exp3):
    if not exp3:
        return
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Closed-set subject re-identification accuracy from a "
             r"single gait window, overall and within each diagnostic class, "
             r"versus chance. High within-class identifiability is the leakage "
             r"channel exploited by record-wise splitting.}",
             r"\label{tab:reid}",
             r"\begin{tabular}{llccc}", r"\toprule",
             r"Dataset & Subset & Re-ID acc. & Chance & Ratio \\", r"\midrule"]
    for ds, name in [("gaitndd", "gaitndd"), ("gaitpdb", "gaitpdb")]:
        if ds not in exp3:
            continue
        b = exp3[ds]
        o = b["overall"]
        lines.append(f"{name} & overall & {pct(o['reid_acc'])} & "
                     f"{pct(o['chance'],2)} & {o['reid_acc']/o['chance']:.0f}$\\times$ \\\\")
        for cls, cd in b["within_class"].items():
            lines.append(f" & within {cls} & {pct(cd['reid_acc'])} & "
                         f"{pct(cd['chance'],2)} & {cd['reid_acc']/cd['chance']:.0f}$\\times$ \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table2reid.tex"), "w").write("\n".join(lines) + "\n")
    print("table2reid.tex")


def table3_honest(exp4):
    if not exp4:
        return
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Subject-disjoint (LOSO) reference performance, at the "
             r"subject level (majority vote over each subject's windows, the "
             r"rule used for every subject-level number in this paper). "
             r"Accuracy, macro-$F_1$ and AUC for the logistic-regression and "
             r"random-forest baselines; these are the numbers a deployed screen "
             r"would face.}",
             r"\label{tab:honest}",
             r"\begin{tabular}{llccc}", r"\toprule",
             r"Task & Model & Acc. & macro-$F_1$ & AUC \\", r"\midrule"]
    for tk in ["ndd_4class", "ndd_ctrl_vs_disease", "pdb_pd_vs_ctrl"]:
        if tk not in exp4:
            continue
        for i, (m, r) in enumerate(exp4[tk].items()):
            first = TASK_NAMES.get(tk, tk) if i == 0 else ""
            lines.append(f"{first} & {MODEL_NAMES.get(m,m)} & {pct(r['accuracy'])} "
                         f"& {dec(r['macro_f1'])} & {dec(r.get('auc'))} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table3honest.tex"), "w").write("\n".join(lines) + "\n")
    print("table3honest.tex")


def table4_frugal(exp5):
    if not exp5 or "gaitpdb" not in exp5:
        return
    rows = sorted(exp5["gaitpdb"], key=lambda r: -r["n_sensors"])
    def esc(s):
        return s.replace("_", r"\_")
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Subject-disjoint (subject-wise) gaitpdb PD-vs-control "
             r"accuracy as physical force sensors are removed. Most signal "
             r"survives drastic reduction.}",
             r"\label{tab:frugal}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Sensor set & \#Sens. & RF acc. & RF AUC & LR acc. \\",
             r"\midrule"]
    for r in rows:
        lines.append(f"\\texttt{{{esc(r['sensor_set'])}}} & {r['n_sensors']} & "
                     f"{pct(r['rf']['subject_acc'])} & "
                     f"{dec(r['rf']['subject_auc'])} & "
                     f"{pct(r['logreg']['subject_acc'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table4frugal.tex"), "w").write("\n".join(lines) + "\n")
    print("table4frugal.tex")


def table5_crossdomain(exp6, exp7, kap, exp15=None):
    """Cross-domain audit table across three modalities: identity is recoverable
    everywhere (high ILI), but the leakage gap tracks rho*kappa -- large only when
    labels are subject-level (kappa=1)."""
    kap = kap or {}

    def gap_of(exp):
        m = (exp or {}).get("models", {})
        return (100 * max(r["record"]["acc"][0] - r["subject"]["acc"][0]
                          for r in m.values())) if m else None

    def worst_reid(exp):
        """MIN over classes, to match the ILI (which is also a min over classes).
        Reporting a max here next to a min-derived index would flatter the table."""
        wc = ((exp or {}).get("audit", {}) or {}).get("within_class", {})
        return pct(min(d["reid_acc"] for d in wc.values())) if wc else "--"

    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{The audit across five datasets and four sensing "
             r"modalities. Identity is highly recoverable in every one, since "
             r"subjects are separable from a single window even within a "
             r"diagnostic class, yet the leakage gap (record-wise $-$ "
             r"subject-disjoint accuracy) is large only where identity determines "
             r"the label ($\kappa=1$). The ordering matches the "
             r"$\tilde\rho\kappa$ bound of Prop.~\ref{prop:gap}: gait, voice and "
             r"EEG ($\kappa=1$) inflate strongly, HAR "
             r"($\kappa=\val{kappa_har}$) barely at all, despite HAR subjects "
             r"being as identifiable as anyone's. \textbf{UCI EEG (bold) is an "
             r"out-of-sample test}: $\kappa=1$ and $\rho\gg$ chance were both "
             r"known from the dataset's structure before any model was trained, "
             r"so Prop.~\ref{prop:gap} predicted a large gap, and a small one "
             r"would have falsified it. The features are the same generic "
             r"per-channel statistics used for gait, not tuned to EEG. Re-ID and "
             r"ILI are both minima over label classes.}",
             r"\label{tab:crossdomain}",
             r"\begin{tabular}{llccccc}", r"\toprule",
             r"Dataset & Modality & $\kappa$ & Subj.\ label & Min within-cls re-ID "
             r"& ILI & Leak.\ gap \\", r"\midrule"]
    lines.append(f"gaitndd & force (stride) & {dec(kap.get('gaitndd'))} & yes & "
                 f"{NUM.get('reid_ndd_ctrl','--')} & {NUM.get('ili_ndd','--')} & "
                 f"{NUM.get('ndd_gap','--')} pts \\\\")
    lines.append(f"gaitpdb & force (VGRF) & 1.00 & yes & "
                 f"{NUM.get('reid_pdb_ctrl','--')} & {NUM.get('ili_pdb','--')} & "
                 f"{NUM.get('pdb_gap','--')} pts \\\\")
    g7 = gap_of(exp7)
    if exp7 and g7 is not None:
        lines.append(f"PD voice & phonation & {dec(kap.get('voice'))} & yes & "
                     f"{worst_reid(exp7)} & {dec(exp7['audit']['ili'])} & "
                     f"{g7:.1f} pts \\\\")
    g15 = gap_of(exp15)
    if exp15 and g15 is not None:
        lines.append(f"\\textbf{{UCI EEG}} & \\textbf{{EEG (64ch)}} & "
                     f"\\textbf{{{exp15['identity_only']['kappa'][0]:.2f}}} & "
                     f"\\textbf{{yes}} & \\textbf{{{worst_reid(exp15)}}} & "
                     f"\\textbf{{{dec(exp15['audit']['ili'])}}} & "
                     f"\\textbf{{{g15:.1f} pts}} \\\\")
    g6 = gap_of(exp6)
    if exp6 and g6 is not None:
        lines.append(f"UCI-HAR & IMU (phone) & {dec(kap.get('har'))} & no & "
                     f"{worst_reid(exp6)} & {dec(exp6['audit']['ili'])} & "
                     f"{g6:.1f} pts \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table5crossdomain.tex"), "w").write("\n".join(lines) + "\n")
    print("table5crossdomain.tex")


def table6_oracle(exp8, exp1, exp6, exp7, exp15=None):
    """The identity-only classifier vs. the models that actually see the label."""
    if not exp8:
        return
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{\textbf{The identity-only classifier.} It "
             r"re-identifies the test subject and emits that subject's modal "
             r"\emph{training} label, with no diagnostic supervision. Under "
             r"record-wise CV it matches or beats the best disease-trained model "
             r"on every subject-level-label dataset (including EEG) and collapses to "
             r"the majority baseline on UCI-HAR, where $\kappa$ is small. "
             r"$\Lambda=\tilde\rho\kappa-\pi_{\max}>0$ (bold) condemns a record-wise "
             r"protocol; the test is one-sided. Window-level, CIs across folds.}",
             r"\label{tab:oracle}",
             r"\begin{tabular}{lcccccccc}", r"\toprule",
             r"Task & $\tilde\rho$ & $\kappa$ & $\tilde\rho\kappa$ & "
             r"$\pi_{\max}$ & $\Lambda$ & 95\% CI & \textbf{Id-only} & Best rec. \\",
             r"\midrule"]
    for tag, name in ORACLE_ROWS:
        if tag not in exp8:
            continue
        b = exp8[tag]
        rec, hon = _best_record_honest(tag, exp1, exp6, exp7, exp15)
        rt = b.get("rho_tilde", b["rho"])[0]
        bound = b["bound"][0]
        maj = b["majority"]
        lam = bound - maj
        lamcell = (f"\\textbf{{{lam:+.2f}}}" if lam > 0 else f"{lam:+.2f}")
        lams = [f["bound"] - maj for f in b.get("folds", [])]
        if len(lams) > 1:
            import statistics as _st
            m = _st.mean(lams)
            h = 1.96 * _st.stdev(lams) / (len(lams) ** 0.5)
            cicell = f"[{m-h:+.2f}, {m+h:+.2f}]"
        else:
            cicell = "--"
        lines.append(
            f"{name} & {rt:.3f} & {b['kappa'][0]:.3f} & {bound:.3f} & "
            f"{maj:.3f} & {lamcell} & {cicell} & "
            f"\\textbf{{{100*b['acc_identity'][0]:.1f}}} & "
            f"{'--' if rec is None else f'{100*rec:.1f}'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\vspace{2pt}", r"\footnotesize",
              r"$\tilde\rho$: re-ID accuracy conditional on $y{=}\hat "
              r"m_{\mathrm{tr}}(s)$, maximised over three probe families "
              r"($=\rho$ when $\kappa{=}1$). $\kappa$ uses the training-fold "
              r"modal-label map (hence $0.17$ for HAR vs.\ the whole-data value "
              r"$\val{kappa_har}$ in Table~\ref{tab:crossdomain}). CI is a normal "
              r"95\% interval across CV folds. Id-only and Best rec.\ are "
              r"percentages.",
              r"\end{table}"]
    open(os.path.join(TAB, "table6oracle.tex"), "w").write("\n".join(lines) + "\n")
    print("table6oracle.tex")


# Verified against the published text of each paper (accuracy AND the sentence
# describing the split). "Not stated" means we could find no statement that
# subject-disjoint splitting was used -- it is NOT an accusation of leakage.
LIT_ROWS = [
    # study, cite key, dataset, task, reported, subject-disjoint stated?
    ("Nguyen et al.\\ 2020", "nguyen2020entropy", "gaitndd", "4-class", "99.7", "Not stated"),
    ("Erda\\c{s} \\& S\\\"umer 2024", "erdas2024qr", "gaitndd", "4-class", "84.7", "Not stated"),
    ("El Maachi et al.\\ 2020", "elmaachi2020convnet", "gaitpdb", "PD vs.\\ HC", "98.7", "\\textbf{Yes}"),
    ("Afzal et al.\\ 2025", "afzal2025crisp", "gaitpdb", "PD vs.\\ HC", "98.3", "\\textbf{Yes}"),
    ("Choi et al.\\ 2026", "choi2026subjectwise", "gaitpdb", "PD vs.\\ HC", "AUC .94", "\\textbf{Yes}"),
]


def table7_literature(exp8):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{\textbf{Auditing reported results.} For each paper we "
             r"verified the reported accuracy and the sentence describing the "
             r"split. ``Not stated'' means we found no statement of "
             r"subject-disjoint splitting; it is not a claim that the paper "
             r"leaked. The comparison rows are ours: on gaitndd, a disease-blind "
             r"identity-only classifier reaches \val{idonly_ndd4} on the 4-class "
             r"task, so any 4-class number at or below that, reported without a "
             r"subject-disjoint protocol, cannot be distinguished from identity "
             r"leakage. On gaitpdb the three papers we found \emph{do} state "
             r"subject-disjoint splits, and their results exceed our honest "
             r"baselines, an open discrepancy we discuss rather than dismiss.}",
             r"\label{tab:lit}",
             r"\begin{tabular}{lllcc}", r"\toprule",
             r"Study & Data & Task & Reported (\%) & Subj.-disjoint stated? \\",
             r"\midrule"]
    for study, key, ds, task, rep, split in LIT_ROWS:
        lines.append(f"\\citet{{{key}}} & {ds} & {task} & {rep} & {split} \\\\")
    lines += [r"\midrule",
              r"\multicolumn{5}{l}{\emph{This work, same datasets:}} \\",
              r"\;\;identity-only (no labels) & gaitndd & 4-class & "
              r"\val{idonly_ndd4} & n/a (record-wise) \\",
              r"\;\;identity-only (no labels) & gaitpdb & PD vs.\ HC & "
              r"\val{idonly_pdb} & n/a (record-wise) \\",
              r"\;\;honest LOSO baseline & gaitndd & 4-class & "
              r"\val{boot_ndd4_rf} & \textbf{Yes} \\",
              r"\;\;honest LOSO baseline & gaitpdb & PD vs.\ HC & "
              r"\val{pdb_best_loso} & \textbf{Yes} \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table7literature.tex"), "w").write("\n".join(lines) + "\n")
    print("table7literature.tex")


def table8_cnn(exp9, exp1):
    if not exp9:
        return
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{The leakage gap is not an artifact of hand-crafted "
             r"features. A 1D-CNN trained end-to-end on the \emph{raw} "
             r"multichannel signal shows the same large gap, and its honest "
             r"(subject-disjoint) accuracy is no better than the shallow "
             r"models'. We do not observe a monotone capacity--gap relation: on "
             r"gaitndd 4-class the CNN's gap is \emph{smaller} than the random "
             r"forest's.}",
             r"\label{tab:cnn}",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"Task & CNN rec. & CNN subj. & CNN $\Delta$ & Best shallow $\Delta$ \\",
             r"\midrule"]
    for tag, name in [("ndd_4class", "gaitndd 4-class"),
                      ("ndd_ctrl_vs_disease", "gaitndd ctrl/dis."),
                      ("pdb_pd_vs_ctrl", "gaitpdb PD/ctrl")]:
        if tag not in exp9:
            continue
        r = exp9[tag]
        sh = (max(x["record"]["acc"][0] - x["subject"]["acc"][0]
                  for x in exp1[tag]["models"].values())
              if exp1 and tag in exp1 else None)
        lines.append(f"{name} & {100*r['record']['acc'][0]:.1f} & "
                     f"{100*r['subject']['acc'][0]:.1f} & {100*r['gap']:.1f} & "
                     f"{'--' if sh is None else f'{100*sh:.1f}'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table8cnn.tex"), "w").write("\n".join(lines) + "\n")
    print("table8cnn.tex")


def table9_mitigation(exp11):
    if not exp11:
        return
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Removing identity by preprocessing rather than fixing the "
             r"split? Per-subject $z$-scoring (each subject standardized against "
             r"their own windows, which is legitimate at deployment) suppresses "
             r"identity to different degrees, but never yields a trustworthy "
             r"record-wise estimate: on gaitndd it removes identity only by "
             r"destroying the disease signal (honest accuracy falls below the "
             r"majority baseline); on gaitpdb it fails to remove identity at all; "
             r"on voice it removes identity, but there was no honest signal above "
             r"the \val{maj_voice} majority baseline to preserve. Honest = best "
             r"window-level subject-disjoint accuracy. Below-chance ILI values "
             r"(sampling noise) are clamped to $0$.}",
             r"\label{tab:mitigation}",
             r"\begin{tabular}{llccccc}", r"\toprule",
             r"Dataset & Features & $\rho$ & ILI & Identity-only & Honest & "
             r"Gap $\Delta$ \\",
             r"\midrule"]
    names = {"ndd_4class": "gaitndd 4-cls", "pdb_pd_vs_ctrl": "gaitpdb",
             "voice": "PD voice"}
    for tag, conds in exp11.items():
        for i, (cond, label) in enumerate([("raw", "raw"),
                                           ("persubj_z", "per-subj.\\ $z$")]):
            if cond not in conds:
                continue
            c = conds[cond]
            io = c["identity_only"]
            g = max(v["gap"] for v in c["models"].values())
            a = max(v["subject"] for v in c["models"].values())
            first = names.get(tag, tag) if i == 0 else ""
            lines.append(f"{first} & {label} & {io['rho']:.3f} & "
                         f"{max(0.0, c['ili']):.2f} & {100*io['acc']:.1f} & "
                         f"{100*a:.1f} & {100*g:+.1f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table9mitigation.tex"), "w").write("\n".join(lines) + "\n")
    print("table9mitigation.tex")


def widen(name):
    """Promote a table to a full-width (two-column-spanning) float.

    In the AAAI two-column layout a single column is ~3.3in; these tables are
    wider and would print into the gutter. Harmless in the one-column appendix,
    where table* degrades to table.
    """
    p = os.path.join(TAB, name + ".tex")
    if not os.path.exists(p):
        return
    s = open(p, encoding="utf-8").read()
    if r"\begin{table*}" in s:
        return
    s = s.replace(r"\begin{table}[t]", "\\begin{table*}[t]\n\\setlength{\\tabcolsep}{5pt}")
    s = s.replace(r"\end{table}", r"\end{table*}")
    open(p, "w", encoding="utf-8").write(s)


def table10_elmaachi(exp12):
    """Only emitted if the (GPU) replication has been run."""
    if not exp12 or "corrected" not in exp12:
        return
    rows = [("El Maachi et al., as reported", "98.7", "--", "subject-level folds"),
            ("\\;\\;our replication, their protocol", None, "faithful",
             "early stopping on the reported fold"),
            ("\\;\\;+ inner validation from training subjects", None, "corrected",
             "no test-fold selection"),
            ("\\;\\;+ segments split ignoring subject", None, "record_wise",
             "identity leakage restored")]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Reimplementing \citet{elmaachi2020convnet} on gaitpdb from "
             r"their paper's description. Their split is genuinely "
             r"subject-disjoint, and \textbf{we do not reproduce their 98.7\%}. "
             r"What the arms isolate is a \emph{second} channel: ``faithful'' "
             r"early-stops on the fold it then reports, and moving that decision "
             r"onto held-out training subjects (``corrected'') is a one-line change "
             r"that costs real accuracy. Splitting the same segments ignoring "
             r"subject restores the identity channel. Segment-level, their unit.}",
             r"\label{tab:elmaachi}",
             r"\begin{tabular}{lcc}", r"\toprule",
             r"Protocol & Segment acc.\ (\%) & Subject-vote (\%) \\", r"\midrule"]
    import statistics as st
    for name, static, arm, _note in rows:
        if static is not None:
            lines.append(f"{name} & {static} & -- \\\\")
            continue
        runs = _em_seeds(exp12, arm)
        if not runs:
            continue
        segs = [100 * r["segment_acc"] for r in runs]
        subs = [100 * r["subject_acc"] for r in runs]
        if len(runs) > 1:
            cell_seg = f"{st.mean(segs):.1f}$\\pm${st.stdev(segs):.1f}"
            cell_sub = f"{st.mean(subs):.1f}$\\pm${st.stdev(subs):.1f}"
        else:
            cell_seg, cell_sub = f"{segs[0]:.1f}", f"{subs[0]:.1f}"
        lines.append(f"{name} & {cell_seg} & {cell_sub} \\\\")
    if "identity_only" in exp12:
        lines += [r"\midrule",
                  r"\;\;identity-only (no labels), record-wise & "
                  f"{100*exp12['identity_only']['identity_only_acc']:.1f} & -- \\\\"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table10elmaachi.tex"), "w").write("\n".join(lines) + "\n")
    print("table10elmaachi.tex")


def table11_permutation(exp14):
    """The Chaibub Neto (KDD'19) permutation baseline -- closest prior art."""
    if not exp14:
        return
    rows = [("ndd_4class", "gaitndd 4-class"),
            ("pdb_pd_vs_ctrl", "gaitpdb PD/ctrl"),
            ("har", "UCI-HAR")]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{4pt}",
             r"\caption{\textbf{The permutation baseline of "
             r"\citet{chaibubneto2019}, the closest prior art.} Both nulls refit "
             r"the model 200 times under the same record-wise protocol. The "
             r"\emph{unrestricted} null shuffles labels across all windows, "
             r"giving the standard permutation test, and it \textbf{fails}: it "
             r"declares the leaked score highly significant, i.e.\ it certifies "
             r"identity leakage as real signal. The \emph{restricted} null "
             r"permutes the diagnosis among \emph{subjects}, preserving the "
             r"identity$\to$label map, and it is the one that catches the leak: "
             r"the observed accuracy is then no better than a model fitted to "
             r"randomly reassigned diagnoses (on gaitpdb the null is actually "
             r"\emph{higher} than the observed score, $p=1$). Their test and our "
             r"$\Lambda$ reach the same verdict, but theirs needs a trained "
             r"model and 200 cross-validated refits per dataset, while $\Lambda$ "
             r"needs neither.}",
             r"\label{tab:perm}",
             r"\begin{tabular}{lccccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{Unrestricted (standard)} & "
             r"\multicolumn{2}{c}{Restricted \citep{chaibubneto2019}} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Task & Observed & null & $p$ & null & $p$ \\", r"\midrule"]
    for tag, name in rows:
        d = exp14.get(tag)
        if not d:
            continue
        u, r = d["unrestricted"], d["restricted"]

        def fp(p):
            return "$<$.005" if p < 0.005 else f"{p:.3f}"
        verdict = ("\\textbf{" + fp(r["p_value"]) + "}"
                   if not r["significant"] else fp(r["p_value"]))
        lines.append(
            f"{name} & {100*d['observed_record_acc']:.1f} & "
            f"{100*u['null_mean']:.1f} & {fp(u['p_value'])} & "
            f"{100*r['null_mean']:.1f} & {verdict} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\vspace{2pt}", r"\footnotesize",
              r"Accuracies are record-wise, window-level (\%). Bold $p$: "
              r"\emph{not} significant, i.e.\ the reported score is not "
              r"distinguishable from what identity alone buys.",
              r"\end{table}"]
    open(os.path.join(TAB, "table11permutation.tex"), "w").write(
        "\n".join(lines) + "\n")
    print("table11permutation.tex")


def build_site_numbers(exp16):
    """gaitpdb collection site (Ga/Ju/Si) as a grouping variable.

    Two distinct findings, and they point opposite ways:

    (A) SPECIFICITY. Site is almost perfectly recoverable from x (rho~ ~ 1) yet
        carries no label information beyond the majority baseline (kappa = pi_max,
        because "pd" is the modal label at all three studies), so Lambda ~ 0. This
        is the only place in the paper where rho is HIGH and kappa is LOW -- every
        other dataset confounds the two. It is what rebuts "Lambda is just an
        identifiability detector".

    (B) SITE SHIFT. Leave-one-site-out vs a SIZE-MATCHED random subject split
        isolates covariate shift from training-set size. Three sites = three folds,
        so this is reported as a bounded caution, not a headline.
    """
    if not exp16:
        return
    set_num("site_nsites", str(exp16["n_sites"]))
    si = exp16["site_as_identity"]
    set_num("site_rho", dec(si["rho_tilde"], 3))
    set_num("site_kappa", dec(si["kappa"], 3))
    set_num("site_maj", pct(si["majority_baseline"]))
    set_num("site_lam", f"{si['leakage_capacity']:+.3f}")
    set_num("site_idonly", pct(si["identity_only_acc"]))
    rd = exp16["site_reid"]
    set_num("site_reid_rf", pct(rd["rf"]["acc"]))
    set_num("site_reid_chance", pct(rd["chance"]))

    gen = exp16["generalization"]
    # report the strongest model (largest matched-control accuracy) as the headline
    best = max(gen, key=lambda m: gen[m]["matched_subject_acc"])
    g = gen[best]
    set_num("site_bestmodel", best)
    set_num("site_losio", pct(g["losio_subject_acc"]))
    set_num("site_matched", pct(g["matched_subject_acc"]))
    set_num("site_mixed", pct(g["mixed_site_subject_acc"]))
    set_num("site_penalty", f"{-100*g['site_penalty_subject']:.1f}")
    set_num("site_mixed_minus_losio",
            f"{100*(g['mixed_site_subject_acc']-g['losio_subject_acc']):.1f}")
    worst = min(g["folds"], key=lambda f: f["site_penalty_subject"])
    set_num("site_worst", worst["site"])
    set_num("site_worst_penalty", f"{-100*worst['site_penalty_subject']:.1f}")
    set_num("site_worst_losio", pct(worst["losio_subject_acc"]))
    set_num("site_worst_matched", pct(worst["matched_subject_acc"]))
    set_num("site_matched_sd", f"{100*worst['matched_subject_sd']:.1f}")
    # how many of the folds show a penalty larger than the matched control's sd
    n_real = sum(1 for f in g["folds"]
                 if -f["site_penalty_subject"] > f["matched_subject_sd"])
    set_num("site_nfolds_penalized", str(n_real))


def table12_site(exp16):
    """Leave-one-site-out vs the size-matched control, per site."""
    if not exp16:
        return
    gen = exp16["generalization"]
    best = max(gen, key=lambda m: gen[m]["matched_subject_acc"])
    g = gen[best]
    rows = []
    for f in g["folds"]:
        rows.append(
            f"{f['site']} & {f['n_test_subjects']} & "
            f"{100*f['losio_subject_acc']:.1f} & "
            f"{100*f['matched_subject_acc']:.1f} $\\pm$ {100*f['matched_subject_sd']:.1f} & "
            f"{-100*f['site_penalty_subject']:+.1f} \\\\")
    body = "\n".join(rows)
    tex = f"""\\begin{{table}}[t]
\\centering\\small
\\caption{{\\textbf{{Leave-one-site-out on gaitpdb}} ({best}, subject-level).
Both protocols are subject-disjoint; they differ only in whether the held-out
subjects come from one study or from all three. The matched control draws the same
number of train/test subjects at random across sites, so the penalty is not a
training-set-size effect. Three sites means three folds, so we read this as a bounded
caution, not a headline.}}
\\label{{tab:site}}
\\begin{{tabular}}{{lcccc}}
\\toprule
Held-out site & $n$ subj & LOSiO & size-matched & penalty \\\\
\\midrule
{body}
\\midrule
mean & n/a & {100*g['losio_subject_acc']:.1f} & {100*g['matched_subject_acc']:.1f} & {-100*g['site_penalty_subject']:+.1f} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    open(os.path.join(TAB, "table12site.tex"), "w").write(tex)


def build_overlap_numbers(exp17):
    """Non-overlapping-window control: is the gap near-duplicate memorization?

    Records the record-vs-subject gap at 0% window overlap alongside the 50% figure,
    plus subject re-ID on the disjoint windows. Shows how much of the gap survives when
    no two windows share a sample.
    """
    if not exp17:
        return
    short = {"ndd_4class": "ndd", "pdb_pd_vs_ctrl": "pdb"}
    for task, pre in short.items():
        r = exp17.get(task)
        if not r:
            continue
        ov, no = r["overlapping"], r["non_overlapping"]
        set_num("ov_%s_gap_ov" % pre, "%.1f" % (100 * ov["gap"]))
        set_num("ov_%s_gap_no" % pre, "%.1f" % (100 * no["gap"]))
        set_num("ov_%s_retain" % pre, "%.0f" % (100 * r["gap_retained_frac"]))
        set_num("ov_%s_reid_no" % pre, pct(no["reid_acc"]))


def main():
    exp1, exp3 = load("exp1_leakage.json"), load("exp3_reid.json")
    exp4, exp5 = load("exp4_honest.json"), load("exp5_frugality.json")
    exp6 = load("exp6_crossdomain.json")
    exp7 = load("exp7_crossdomain_voice.json")
    exp8 = load("exp8_identity_oracle.json")
    exp9 = load("exp9_cnn.json")
    exp10 = load("exp10_stats.json")
    exp11 = load("exp11_mitigation.json")
    exp12 = load("exp12_elmaachi.json")     # optional; produced by a GPU run
    exp13 = load("exp13_kappa_sweep.json")
    exp14 = load("exp14_permutation.json")
    exp15 = load("exp15_eeg.json")
    exp16 = load("exp16_site.json")
    exp17 = load("exp17_overlap.json")
    kap = load("kappa.json")
    build_numbers(exp1, exp3, exp4, exp5)
    build_har_numbers(exp6)
    build_voice_numbers(exp7)
    build_kappa_numbers(kap)
    build_oracle_numbers(exp8, exp1, exp6, exp7, exp15)
    build_stats_numbers(exp10)
    build_cnn_numbers(exp9, exp1)
    build_mitigation_numbers(exp11)
    build_elmaachi_numbers(exp12)
    build_kappa_sweep_numbers(exp13)
    build_eeg_numbers(exp15)
    build_permutation_numbers(exp14)
    build_site_numbers(exp16)
    build_overlap_numbers(exp17)
    write_numbers()
    table1_leakage(exp1)
    table2_reid(exp3)
    table3_honest(exp4)
    table4_frugal(exp5)
    table5_crossdomain(exp6, exp7, kap, exp15)
    table6_oracle(exp8, exp1, exp6, exp7, exp15)
    table7_literature(exp8)
    table8_cnn(exp9, exp1)
    table9_mitigation(exp11)
    table10_elmaachi(exp12)
    table11_permutation(exp14)
    table12_site(exp16)
    # ensure every \input target exists so the paper always compiles
    for fn in ("table1leakage", "table2reid", "table3honest", "table4frugal",
               "table5crossdomain", "table6oracle",
               "table7literature", "table8cnn", "table9mitigation",
               "table10elmaachi", "table11permutation", "table12site"):
        p = os.path.join(TAB, fn + ".tex")
        if not os.path.exists(p):
            open(p, "w").write(
                "% pending: run the corresponding experiment\n"
                "\\begin{center}\\textit{(table pending experiment run)}"
                "\\end{center}\n")
    # these exceed a single AAAI column; span both
    for fn in ("table1leakage", "table5crossdomain", "table6oracle",
               "table7literature", "table8cnn", "table9mitigation"):
        widen(fn)
    print("tables done")


if __name__ == "__main__":
    main()
