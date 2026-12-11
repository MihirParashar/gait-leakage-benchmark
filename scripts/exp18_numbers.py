"""Write camera_ready/src/numbers_cr.tex and the new camera-ready tables from
results/exp18_rebuttal.json, results/exp18_elmaachi.json and results/exp12_elmaachi.json.

Every value that the camera-ready text adds beyond paper/numbers.tex (which
scripts/make_tables.py generates) comes from here. Run after exp18_rebuttal.py and
exp18_elmaachi_filewise.py. Missing results produce visible '??' placeholders.
"""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
# camera_ready/ in the development repo, paper/ in the public release
PAPERDIR = (os.path.join(ROOT, "camera_ready") if os.path.isdir(os.path.join(ROOT, "camera_ready"))
            else os.path.join(ROOT, "paper"))
OUTDIR = os.path.join(PAPERDIR, "src")
TABDIR = os.path.join(OUTDIR, "tables")
os.makedirs(TABDIR, exist_ok=True)

TASKS = [("ndd_4class", "ndd4", "gaitndd 4-class"),
         ("ndd_ctrl_vs_disease", "nddcd", "gaitndd ctrl/dis."),
         ("pdb_pd_vs_ctrl", "pdb", "gaitpdb PD/ctrl"),
         ("voice", "voice", "PD voice"),
         ("eeg_alc", "eegalc", "UCI EEG"),
         ("har", "har", "UCI-HAR")]
PROBES = ["knn_k1", "knn_k5", "knn_k25", "lr_C0.01", "lr_C1", "lr_C100",
          "rf_d3", "rf_d10", "rf_full", "mlp"]
PROBE_TEX = {"knn_k1": "$k$-NN, $k{=}1$", "knn_k5": "$k$-NN, $k{=}5$",
             "knn_k25": "$k$-NN, $k{=}25$", "lr_C0.01": "LR, $C{=}0.01$",
             "lr_C1": "LR, $C{=}1$", "lr_C100": "LR, $C{=}100$",
             "rf_d3": "RF, depth 3", "rf_d10": "RF, depth 10",
             "rf_full": "RF, full depth", "mlp": "MLP"}

NUM = {}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def pick_runs(EM, arm):
    """One finished run per seed and arm: the GPU run if there is one, else a run
    merged from per-fold files (CPU and GPU folds), else the CPU run. Returns a
    sorted list of (key, result)."""
    done = {k: v for k, v in EM.items() if k.startswith(arm + "__seed") and "partial" not in k}
    by_seed = {}
    for k, v in done.items():
        by_seed.setdefault(v["seed"], {})[v.get("device", "cpu")] = (k, v)
    out = []
    for seed in sorted(by_seed):
        runs = by_seed[seed]
        out.append(runs.get("cuda") or runs.get("cpu+cuda") or next(iter(runs.values())))
    return out


def sgn(x, d=2):
    return f"{x:+.{d}f}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def ci(lo, hi, d=2):
    return f"[{sgn(lo, d)}, {sgn(hi, d)}]"


def prob(p):
    return "1.00" if p >= 0.9995 else f"{p:.2f}"


def main():
    R = load("exp18_rebuttal.json")
    EM = load("exp18_elmaachi.json")
    probes = R.get("probes", {})
    boot = R.get("bootstrap", {})

    # ---- Table 1 columns: RF probe bootstrap -------------------------------
    for tag, k, _ in TASKS:
        b = boot.get(tag, {})
        rf = b.get("per_probe", {}).get("rf_full")
        if rf:
            NUM[f"cr_lam_{k}"] = sgn(rf["point"])
            NUM[f"cr_bci_{k}"] = ci(rf["lo"], rf["hi"])
            NUM[f"cr_bp_{k}"] = prob(rf["p_pos"])
        nm = b.get("nested_max")
        if nm:
            NUM[f"cr_nci_{k}"] = ci(nm["lo"], nm["hi"])
            NUM[f"cr_np_{k}"] = prob(nm["p_pos"])
            NUM[f"cr_npt_{k}"] = sgn(nm["point"])
        P = probes.get(tag, {})
        if P:
            NUM[f"cr_stop_{k}"] = str(sum(P[p]["lam"] > 0 for p in P))
            per = b.get("per_probe", {})
            fired = [p for p in per if per[p]["lo"] > 0]
            NUM[f"cr_stopci_{k}"] = str(len(fired))
            NUM[f"cr_fam_{k}"] = str(len({P[p]["family"] for p in fired if p in P}))
            if "rf_full" in P:
                NUM[f"cr_q_{k}"] = f"{P['rf_full']['q']:.2f}"
                NUM[f"cr_rhopool_{k}"] = f"{P['rf_full']['rho']:.3f}"
            for p in P:
                key = p.replace(".", "").replace("_", "")
                NUM[f"cr_rho_{k}_{key}"] = f"{P[p]['rho_tilde']:.3f}"
                NUM[f"cr_lam_{k}_{key}"] = sgn(P[p]["lam"])
                NUM[f"cr_train_{k}_{key}"] = f"{P[p]['train_reid_acc']:.2f}"
            best = max(P, key=lambda p: P[p]["rho_tilde"])
            NUM[f"cr_maxrho_{k}"] = f"{P[best]['rho_tilde']:.3f}"
            NUM[f"cr_maxprobe_{k}"] = PROBE_TEX[best]
    # convenient aliases used in the text
    for a, b_ in (("cr_rho_eegalc_knn5", "cr_rho_eegalc_knnk5"),
                  ("cr_lam_pdb_rfd3", "cr_lam_pdb_rfd3"),
                  ("cr_rho_voice_mlp", "cr_rho_voice_mlp"),
                  ("cr_train_voice_mlp", "cr_train_voice_mlp"),
                  ("cr_rho_eegalc_lr1", "cr_rho_eegalc_lrC1"),
                  ("cr_lam_eegalc_lr1", "cr_lam_eegalc_lrC1")):
        if b_ in NUM:
            NUM[a] = NUM[b_]

    # ---- ICC ----------------------------------------------------------------
    icc = R.get("icc", {})
    for ds, k in (("gaitndd", "ndd"), ("gaitpdb", "pdb"), ("voice", "voice"),
                  ("eeg", "eeg"), ("har", "har")):
        if ds in icc:
            NUM[f"cr_icc_{k}"] = f"{icc[ds]['median_feature_icc']:.2f}"
            NUM[f"cr_iccl_{k}"] = f"{abs(icc[ds]['label_icc']):.3f}" if abs(icc[ds]['label_icc']) < 5e-4 else (f"{icc[ds]['label_icc']:.3f}" if icc[ds]['label_icc'] < 0.995 else "1.00")
    if "gaitpdb_by_site" in icc:
        NUM["cr_icc_site"] = f"{icc['gaitpdb_by_site']['median_feature_icc']:.2f}"
        NUM["cr_iccl_site"] = f"{icc['gaitpdb_by_site']['label_icc']:.3f}"
    if "har" in icc and "within_activity_median_of_medians" in icc["har"]:
        NUM["cr_icc_harwithin"] = f"{icc['har']['within_activity_median_of_medians']:.2f}"

    # ---- permutation ----------------------------------------------------------
    for tag, k in (("eeg_alc", "eegalc"), ("voice", "voice")):
        d = R.get("permutation", {}).get(tag)
        if not d:
            continue
        NUM[f"cr_perm_{k}_obs"] = pct(d["observed_record_acc"])
        for nm_ in ("restricted", "unrestricted"):
            if nm_ in d:
                s = "re" if nm_ == "restricted" else "un"
                NUM[f"cr_perm_{k}_{s}_null"] = pct(d[nm_]["null_mean"])
                p = d[nm_]["p_value"]
                NUM[f"cr_perm_{k}_{s}_p"] = f"{p:.4f}"
                NUM[f"cr_perm_{k}_{s}_pfrac"] = f"{round(p * (d['n_perm'] + 1))}/{d['n_perm'] + 1}"
    v3 = R.get("permutation_voice_3fold")
    if v3:
        NUM["cr_perm_voice3_obs"] = pct(v3["observed_record_acc"])
        NUM["cr_perm_voice3_re_null"] = pct(v3["restricted"]["null_mean"])
        NUM["cr_perm_voice3_re_p"] = f"{v3['restricted']['p_value']:.2f}"

    # ---- El Maachi -------------------------------------------------------------
    idf = EM.get("identity_file_folds", {}).get("seed0")
    if idf:
        NUM["cr_em_share"] = pct(idf["share_test_segments_subject_in_train"], 0)
        NUM["cr_em_reid_in"] = pct(idf["reid_rate_in_train"], 0)
        NUM["cr_em_io_all"] = pct(idf["idonly_acc_all_tested"])
        NUM["cr_em_maj_all"] = pct(idf["majority_all_tested"])
        NUM["cr_em_lam_in"] = sgn(idf["lambda_in_train"])
        NUM["cr_em_io_in"] = pct(idf["idonly_acc_in_train"])
        NUM["cr_em_maj_in"] = pct(idf["majority_in_train"])
        NUM["cr_em_io_out"] = pct(idf["idonly_acc_not_in_train"])
        seeds = EM.get("identity_file_folds", {})
        if len(seeds) > 1:
            import statistics as st
            sh = [v["share_test_segments_subject_in_train"] for v in seeds.values()]
            rr = [v["reid_rate_in_train"] for v in seeds.values()]
            io = [v["idonly_acc_all_tested"] for v in seeds.values()]
            NUM["cr_em_id_nseeds"] = str(len(seeds))
            NUM["cr_em_share_range"] = f"{100*min(sh):.0f} to {100*max(sh):.0f}\\%"
            NUM["cr_em_reid_range"] = f"{100*min(rr):.1f} to {100*max(rr):.1f}\\%"
            NUM["cr_em_io_range"] = f"{100*min(io):.1f} to {100*max(io):.1f}\\%"
        NUM["cr_em_never"] = str(idf["fold_info"]["n_never_held_out"])
    file_runs = [v for _, v in pick_runs(EM, "file_folds")]
    subj_runs = [v for _, v in pick_runs(EM, "subject_folds")]

    def ms(runs, key):
        import statistics as st
        xs = [r[key] for r in runs]
        if not xs:
            return None
        if len(xs) == 1:
            return f"{100 * xs[0]:.1f}\\%"
        return f"{100 * st.mean(xs):.1f}$\\pm${100 * st.stdev(xs):.1f}\\%"
    if file_runs:
        NUM["cr_em_file_seg"] = ms(file_runs, "segment_acc_pooled")
        NUM["cr_em_file_nseeds"] = str(len(file_runs))
    if subj_runs:
        NUM["cr_em_subj_seg"] = ms(subj_runs, "segment_acc_pooled")
        NUM["cr_em_subj_nseeds"] = str(len(subj_runs))
    if file_runs:
        NUM["cr_em_file_foldmean"] = ms(file_runs, "segment_acc_foldmean")
        NUM["cr_em_file_subjvote"] = ms(file_runs, "subject_vote_acc")
        NUM["cr_em_file_walkvote"] = ms(file_runs, "walk_vote_acc")
        NUM["cr_em_file_acc_in"] = ms(file_runs, "seg_acc_subject_in_train")
        NUM["cr_em_file_acc_out"] = ms(file_runs, "seg_acc_subject_not_in_train")
    if subj_runs:
        NUM["cr_em_subj_foldmean"] = ms(subj_runs, "segment_acc_foldmean")
    # Reference for the file-wise arm: subject-level folds with the same selection rule.
    # Matched reruns if they finished; otherwise the submitted exp12 "faithful" runs.
    import statistics as st
    e12_ = load("exp12_elmaachi.json")
    faith = [v["segment_acc"] for v in e12_.values()
             if isinstance(v, dict) and v.get("arm") == "faithful"]
    ref = (st.mean(r["segment_acc_pooled"] for r in subj_runs) if subj_runs
           else (st.mean(faith) if faith else None))
    NUM["cr_em_ref_is_matched"] = "yes" if subj_runs else "no"
    if file_runs and ref is not None:
        # computed from the values as printed (one decimal), so the text adds up
        ref1 = round(100 * ref, 1)
        d = round(100 * st.mean(r["segment_acc_pooled"] for r in file_runs), 1) - ref1
        NUM["cr_em_gain_pts"] = f"{d:.1f}"
        NUM["cr_em_gap_share"] = f"{100 * d / (98.7 - ref1):.0f}\\%"
    part = EM.get("subject_folds__seed0__cuda__partial")
    if part:
        NUM["cr_em_partial_nfolds"] = str(len(part["per_fold"]))
        NUM["cr_em_partial_accs"] = ", ".join(f"{100 * f['seg_acc']:.1f}" for f in part["per_fold"]) + "\\%"

    # table-format (no % sign) versions for the main-text El Maachi table
    def ms_tab(runs, key):
        import statistics as st
        xs = [r[key] for r in runs]
        if not xs:
            return "pending"
        return f"{100 * xs[0]:.1f}" if len(xs) == 1 else             f"{100 * st.mean(xs):.1f}$\pm${100 * st.stdev(xs):.1f}"
    NUM["cr_em_file_segtab"] = ms_tab(file_runs, "segment_acc_pooled")
    NUM["cr_em_subj_segtab"] = ms_tab(subj_runs, "segment_acc_pooled")
    e12 = load("exp12_elmaachi.json")
    for arm, key in (("faithful", "em_faith_seg_tab"), ("corrected", "em_corr_seg_tab"),
                     ("record_wise", "em_rec_seg_tab")):
        runs = [v for v in e12.values() if isinstance(v, dict) and v.get("arm") == arm]
        NUM[key] = ms_tab(runs, "segment_acc")
    if "identity_only" in e12:
        NUM["em_idonly_tab"] = f"{100 * e12['identity_only']['identity_only_acc']:.1f}"
    if idf:
        NUM["cr_em_io_alltab"] = f"{100 * idf['idonly_acc_all_tested']:.1f}"

    # ---- EEG with all 122 subjects --------------------------------------------
    e = R.get("eeg_all_122_subjects")
    if e:
        NUM["cr_eeg122_ntr"] = str(e["n_trials"])
        NUM["cr_eeg122_nsub"] = str(e["n_subjects"])
        NUM["cr_eeg122_rho"] = f"{e['rf_probe']['rho_tilde']:.3f}"
        NUM["cr_eeg122_lam"] = sgn(e["rf_probe"]["lam"])
        NUM["cr_eeg122_io"] = pct(e["rf_probe"]["idonly_acc"])
        NUM["cr_eeg122_rfrec"] = pct(e["rf_record_acc"])
        NUM["cr_eeg122_rfsub"] = pct(e["rf_subject_acc"])
        NUM["cr_eeg122_pobs"] = pct(e["perm_restricted"]["observed"])
        NUM["cr_eeg122_pnull"] = pct(e["perm_restricted"]["null_mean"])
        NUM["cr_eeg122_pp"] = f"{e['perm_restricted']['p_value']:.2f}"

    write_numbers()
    write_tables(R, EM)


def write_numbers():
    lines = ["% Auto-generated by scripts/exp18_numbers.py. Do not edit by hand.",
             "\\makeatletter"]
    for k in sorted(NUM):
        lines.append(f"\\@namedef{{val@{k}}}{{{NUM[k]}}}")
    lines.append("\\makeatother")
    open(os.path.join(OUTDIR, "numbers_cr.tex"), "w").write("\n".join(lines) + "\n")
    print(f"numbers_cr.tex: {len(NUM)} values")


def write_tables(R, EM):
    probes, boot = R.get("probes", {}), R.get("bootstrap", {})
    # ---- Table A12: probe sweep ------------------------------------------------
    if probes:
        cols = [t for t in TASKS if t[0] in probes]
        L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3.5pt}",
             "\\caption{\\textbf{Ten probes per task.} $\\tilde\\rho$ / $\\Lambda$ for each probe "
             "under the same subject-stratified record-wise folds as Table~\\ref{tab:oracle}. "
             "$\\Lambda$ in bold: its subject-bootstrap 95\\% interval lies above $0$. "
             "$^\\ast$Degenerate fit (re-identification accuracy on its own training fold below 0.5). "
             "The last rows count probes with $\\Lambda>0$ (point estimate) and with the interval above $0$.}",
             "\\label{tab:probes}",
             "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Probe & " + " & ".join(c[2] for c in cols) + " \\\\", "\\midrule"]
        for p in PROBES:
            row = [PROBE_TEX[p]]
            for tag, k, _ in cols:
                s = probes[tag].get(p)
                if not s:
                    row.append("n/a")
                    continue
                b = boot.get(tag, {}).get("per_probe", {}).get(p)
                lam = sgn(s["lam"])
                if b and b["lo"] > 0:
                    lam = f"\\textbf{{{lam}}}"
                star = "$^\\ast$" if s["degenerate"] else ""
                row.append(f"{s['rho_tilde']:.2f}{star} / {lam}")
            L.append(" & ".join(row) + " \\\\")
        L.append("\\midrule")
        L.append("$\\Lambda>0$ (point) & " + " & ".join(
            f"{sum(probes[t][p]['lam'] > 0 for p in probes[t])}/{len(probes[t])}" for t, _, _ in cols) + " \\\\")
        L.append("interval above 0 & " + " & ".join(
            f"{sum(v['lo'] > 0 for v in boot.get(t, {}).get('per_probe', {}).values())}/{len(probes[t])}"
            for t, _, _ in cols) + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
        open(os.path.join(TABDIR, "table13probes.tex"), "w").write("\n".join(L) + "\n")

    # ---- Table A13: bootstrap ----------------------------------------------------
    if boot:
        L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
             "\\caption{Subject-level bootstrap of $\\Lambda$ (2,000 resamples, no refits). "
             "RF: the single probe of Table~\\ref{tab:oracle}. Nested max: the best of the ten "
             "probes, chosen again inside every resample.}",
             "\\label{tab:boot}",
             "\\begin{tabular}{lcccc}", "\\toprule",
             "Task & RF 95\\% CI & $P_{>0}$ & Nested-max CI & $P_{>0}$ \\\\", "\\midrule"]
        for tag, k, name in TASKS:
            b = boot.get(tag)
            if not b:
                continue
            rf, nm = b["per_probe"].get("rf_full"), b["nested_max"]
            L.append(f"{name} & {ci(rf['lo'], rf['hi'])} & {prob(rf['p_pos'])} & "
                     f"{ci(nm['lo'], nm['hi'])} & {prob(nm['p_pos'])} \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        open(os.path.join(TABDIR, "table16boot.tex"), "w").write("\n".join(L) + "\n")

    # ---- Table A14: ICC -------------------------------------------------------------
    icc = R.get("icc", {})
    if icc:
        rho = {"gaitndd": ("ndd_4class",), "gaitpdb": ("pdb_pd_vs_ctrl",), "voice": ("voice",),
               "eeg": ("eeg_alc",), "har": ("har",)}
        names = {"gaitndd": "gaitndd", "gaitpdb": "gaitpdb", "voice": "PD voice",
                 "eeg": "UCI EEG", "har": "UCI-HAR"}
        L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{Per-feature ICC(1) by subject (median over features) against the RF "
             "probe's re-identification accuracy $\\rho$ and the label ICC.}",
             "\\label{tab:icc}",
             "\\begin{tabular}{lccc}", "\\toprule",
             "Dataset (group) & median ICC(1) & $\\rho$ (RF) & label ICC \\\\", "\\midrule"]
        for ds in ("gaitndd", "gaitpdb", "voice", "eeg", "har"):
            if ds not in icc:
                continue
            t = rho[ds][0]
            r = probes.get(t, {}).get("rf_full", {}).get("rho")
            L.append(f"{names[ds]} (subject) & {icc[ds]['median_feature_icc']:.2f} & "
                     f"{r:.3f} & {abs(icc[ds]['label_icc']) if abs(icc[ds]['label_icc']) < 5e-4 else icc[ds]['label_icc']:.3f} \\\\" if r is not None else
                     f"{names[ds]} (subject) & {icc[ds]['median_feature_icc']:.2f} & n/a & {icc[ds]['label_icc']:.3f} \\\\")
        if "gaitpdb_by_site" in icc:
            s = icc["gaitpdb_by_site"]
            L.append(f"gaitpdb (site) & {s['median_feature_icc']:.2f} & n/a & {s['label_icc']:.3f} \\\\")
        if "har" in icc and "within_activity_median_of_medians" in icc["har"]:
            L.append(f"UCI-HAR, within activity & {icc['har']['within_activity_median_of_medians']:.2f} & n/a & n/a \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        open(os.path.join(TABDIR, "table14icc.tex"), "w").write("\n".join(L) + "\n")

    # ---- Table A15: error decomposition ---------------------------------------------
    if probes:
        L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
             "\\caption{Error decomposition of the identity-only classifier (RF probe, records "
             "pooled over folds). $q$: share of misidentified records that still receive their "
             "own label. At $\\kappa=1$, accuracy $=\\rho+(1-\\rho)q$ exactly.}",
             "\\label{tab:decomp}",
             "\\begin{tabular}{lccccc}", "\\toprule",
             "Task & $\\rho$ & $q$ & $\\rho+(1-\\rho)q$ & Id-only & $\\pi_{\\max}$ \\\\", "\\midrule"]
        for tag, k, name in TASKS:
            s = probes.get(tag, {}).get("rf_full")
            if not s or s["kappa"] < 0.999:
                continue
            rec = s["rho"] + (1 - s["rho"]) * s["q"]
            L.append(f"{name} & {s['rho']:.3f} & {s['q']:.2f} & {rec:.3f} & {s['idonly_acc']:.3f} & {s['pi_max']:.3f} \\\\")
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        open(os.path.join(TABDIR, "table15decomp.tex"), "w").write("\n".join(L) + "\n")

    # ---- Table A8: permutation (submitted gait rows + new EEG/voice rows) ----------------
    e14 = load("exp14_permutation.json")
    perm = R.get("permutation", {})
    rows = []
    for tag, name in (("ndd_4class", "gaitndd 4-class"), ("pdb_pd_vs_ctrl", "gaitpdb PD/ctrl")):
        d = e14.get(tag)
        if d:
            rows.append((name, d["observed_record_acc"], d["unrestricted"]["null_mean"],
                         d["unrestricted"]["p_value"], d["restricted"]["null_mean"],
                         d["restricted"]["p_value"], d["n_perm"]))
    for tag, name in (("voice", "PD voice"), ("eeg_alc", "UCI EEG")):
        d = perm.get(tag)
        if d and "unrestricted" in d:
            rows.append((name, d["observed_record_acc"], d["unrestricted"]["null_mean"],
                         d["unrestricted"]["p_value"], d["restricted"]["null_mean"],
                         d["restricted"]["p_value"], d["n_perm"]))

    def fp(p, n):
        return f"$<${1/(n+1):.3f}" if p <= 1.0 / (n + 1) + 1e-12 else f"{p:.3f}"
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\caption{\\textbf{Permutation tests of \\citet{chaibubneto2019}} under the record-wise "
         "protocol (RF, 5-fold). The unrestricted null shuffles labels across windows; the "
         "restricted null permutes the diagnosis among subjects. Gait: 200 permutations; "
         "voice and EEG: 100 permutations with the same code. Accuracies are record-wise, "
         "window-level (\\%); Observed is the score of the permutation run itself (one 5-fold run), so it can differ slightly from Table~\\ref{tab:leakage}. The restricted test and $\\Lambda$ agree on gait; on voice the test is "
         "borderline and the $\\Lambda$ interval crosses zero; they disagree on EEG, where the test is significant and $\\Lambda>0$ (Appendix~\\ref{app:perm}).}",
         "\\label{tab:perm}",
         "\\begin{tabular}{lcccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{Unrestricted} & \\multicolumn{2}{c}{Restricted} & \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         "Task & Observed & null & $p$ & null & $p$ & perms \\\\", "\\midrule"]
    for name, obs, un, unp, re, rep, n in rows:
        L.append(f"{name} & {100*obs:.1f} & {100*un:.1f} & {fp(unp, n)} & {100*re:.1f} & {fp(rep, n)} & {n} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(TABDIR, "table11permutation.tex"), "w").write("\n".join(L) + "\n")

    # ---- Table A6: El Maachi ------------------------------------------------------
    e12 = load("exp12_elmaachi.json")
    file_runs = pick_runs(EM, "file_folds")
    subj_runs = pick_runs(EM, "subject_folds")

    def msr(runs, key):
        xs = [v[key] for _, v in runs]
        if not xs:
            return "pending"
        if len(xs) == 1:
            return f"{100*xs[0]:.1f}"
        import statistics as st
        return f"{100*st.mean(xs):.1f}$\\pm${100*st.stdev(xs):.1f}"

    def ms12(arm, key):
        xs = [v[key] for kk, v in e12.items() if isinstance(v, dict) and v.get("arm") == arm]
        import statistics as st
        if len(xs) == 1:
            return f"{100*xs[0]:.1f}"
        return f"{100*st.mean(xs):.1f}$\\pm${100*st.stdev(xs):.1f}"
    names = {"cpu": "CPU", "cuda": "GPU"}
    devs = sorted({names[d] for _, v in file_runs + subj_runs
                   for d in v.get("device", "cpu").split("+")}) or ["CPU"]
    L = ["\\begin{table*}[t]", "\\centering", "\\small",
         "\\caption{Reimplementing \\citet{elmaachi2020convnet} on gaitpdb. Upper block: our first "
         "runs (GPU, one network per branch): subject-level folds and record-wise segments. Middle block: runs with the two choices "
         "of the released code (folds over walk files; checkpoint selection on the held-out "
         f"fold), grouped-convolution implementation ({' and '.join(devs)}). Lower block: the identity-only classifier, which trains on no diagnosis labels. Mean $\\pm$ s.d.\\ "
         "over seeds where more than one seed was run. Segment accuracy is pooled over tested "
         "segments; for file-wise folds, six never-held-out files are not tested.}",
         "\\label{tab:elmaachi}",
         "\\begin{tabular}{lccc}", "\\toprule",
         "Protocol & Segment acc.\\ (\\%) & Subject vote (\\%) & seeds \\\\", "\\midrule",
         "El Maachi et al., as reported & 98.7 & n/a & n/a \\\\",
         f"\\;\\;subject folds, selection on held-out fold & {ms12('faithful', 'segment_acc')} & {ms12('faithful', 'subject_acc')} & "
         f"{sum(1 for v in e12.values() if isinstance(v, dict) and v.get('arm') == 'faithful')} \\\\",
         f"\\;\\;subject folds, inner validation from training subjects & {ms12('corrected', 'segment_acc')} & {ms12('corrected', 'subject_acc')} & "
         f"{sum(1 for v in e12.values() if isinstance(v, dict) and v.get('arm') == 'corrected')} \\\\",
         f"\\;\\;record-wise segments & {ms12('record_wise', 'segment_acc')} & {ms12('record_wise', 'subject_acc')} & 1 \\\\",
         "\\midrule",
         f"\\;\\;file-wise folds, selection on held-out fold & {msr(file_runs, 'segment_acc_pooled')} & {msr(file_runs, 'subject_vote_acc')} & {len(file_runs)} \\\\",
         ] + ([f"\\;\\;subject folds, selection on held-out fold & {msr(subj_runs, 'segment_acc_pooled')} & {msr(subj_runs, 'subject_vote_acc')} & {len(subj_runs)} \\\\"]
              if subj_runs else []) + [
         "\\midrule"]
    idf = EM.get("identity_file_folds", {}).get("seed0")
    if idf:
        L.append(f"identity-only (no diagnosis labels), file-wise folds & {100*idf['idonly_acc_all_tested']:.1f} & n/a & 1 \\\\")
    L.append(f"identity-only (no diagnosis labels), record-wise & {100*e12.get('identity_only', {}).get('identity_only_acc', float('nan')):.1f} & n/a & 1 \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(TABDIR, "table10elmaachi.tex"), "w").write("\n".join(L) + "\n")
    for name, lab in (("table13probes", "tab:probes"), ("table16boot", "tab:boot"),
                      ("table14icc", "tab:icc"), ("table15decomp", "tab:decomp")):
        path = os.path.join(TABDIR, name + ".tex")
        if not os.path.exists(path):
            open(path, "w").write("\\begin{table}[t]\\centering\\caption{PENDING ??}"
                                  f"\\label{{{lab}}}\\end{{table}}\n")
    print("tables written")


if __name__ == "__main__":
    main()
