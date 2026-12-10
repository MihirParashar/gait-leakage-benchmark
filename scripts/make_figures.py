"""Generate all publication figures from results/*.json into figures/.
Each figure is guarded so the script degrades gracefully if an experiment has
not been run yet."""
import sys, os, json, shutil, subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ghostscript():
    """Locate a Ghostscript executable (system gs, or MiKTeX's bundled mgs)."""
    for name in ("gs", "gswin64c", "gswin32c", "mgs"):
        p = shutil.which(name)
        if p:
            return p
    cand = os.path.expandvars(
        r"%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\mgs.exe")
    return cand if os.path.exists(cand) else None


def _outline_fonts(pdf_path):
    """Convert all text in a figure PDF to vector outlines, leaving NO embedded
    fonts. AAAI rejects Type 3 *and* CID/Identity-H fonts even inside graphics;
    matplotlib can only emit one or the other, so we outline instead. Requires
    Ghostscript; if it is missing the figure is kept as-is with a warning."""
    gs = _ghostscript()
    if not gs:
        print("  WARNING: Ghostscript not found; fonts NOT outlined in",
              os.path.basename(pdf_path))
        return
    tmp = pdf_path + ".outlined"
    try:
        subprocess.run([gs, "-q", "-sDEVICE=pdfwrite", "-dNoOutputFonts",
                        "-dBATCH", "-dNOPAUSE", "-o", tmp, pdf_path], check=True)
        shutil.move(tmp, pdf_path)
    except Exception as e:  # noqa: BLE001 -- degrade gracefully
        print("  WARNING: outlining failed for", os.path.basename(pdf_path),
              "->", repr(e))
        if os.path.exists(tmp):
            os.remove(tmp)

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    # AAAI rejects any file containing Type 3 fonts, even inside graphics.
    # matplotlib defaults to Type 3 in PDF/PS output; force embedded TrueType
    # (Type 42) instead so the figures -- and therefore the paper -- are clean.
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
C_REC, C_SUB, C_LOSO = "#c0392b", "#2980b9", "#27ae60"
TASK_TITLES = {"ndd_4class": "gaitndd: 4-class",
               "ndd_ctrl_vs_disease": "gaitndd: control vs disease",
               "pdb_pd_vs_ctrl": "gaitpdb: PD vs control"}


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        print("  (skip, missing)", name)
        return None
    with open(p) as fh:
        return json.load(fh)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    _outline_fonts(os.path.join(FIG, f"{name}.pdf"))
    print("  wrote", name)


def fig_leakage_gap():
    d = load("exp1_leakage.json")
    if not d:
        return
    tasks = [t for t in TASK_TITLES if t in d]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.2 * len(tasks), 3.0),
                             squeeze=False)
    for ax, tk in zip(axes[0], tasks):
        models = list(d[tk]["models"])
        x = np.arange(len(models))
        w = 0.27
        rec = [d[tk]["models"][m]["record"]["acc"][0] for m in models]
        sub = [d[tk]["models"][m]["subject"]["acc"][0] for m in models]
        loso = [d[tk]["models"][m].get("loso_subject_vote", {}).get("acc", np.nan)
                for m in models]
        rec_e = [[d[tk]["models"][m]["record"]["acc"][0] - d[tk]["models"][m]["record"]["acc"][1] for m in models]] * 2
        sub_e = [[d[tk]["models"][m]["subject"]["acc"][0] - d[tk]["models"][m]["subject"]["acc"][1] for m in models]] * 2
        ax.bar(x - w, rec, w, yerr=rec_e, capsize=2, color=C_REC, label="record-wise (leaky)")
        ax.bar(x, sub, w, yerr=sub_e, capsize=2, color=C_SUB, label="subject-wise")
        ax.bar(x + w, loso, w, color=C_LOSO, label="LOSO (subject vote)")
        ax.axhline(d[tk]["majority"], ls="--", lw=0.8, color="gray")
        ax.set_xticks(x); ax.set_xticklabels(models, rotation=40, ha="right")
        ax.set_title(TASK_TITLES[tk]); ax.set_ylim(0, 1.02)
        if ax is axes[0][0]:
            ax.set_ylabel("accuracy")
    h, l = axes[0][-1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Record-wise evaluation inflates accuracy across models and datasets",
                 y=1.02)
    save(fig, "fig1leakage")


def fig_doseresponse():
    d = load("exp2_doseresponse.json")
    if not d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, key, xkey, xlab in [
            (axes[0], "gaitndd", "windows_per_subject", "windows / subject"),
            (axes[1], "gaitpdb", "windows_per_subject", "windows / subject")]:
        rows = sorted(d[key], key=lambda r: r[xkey])
        xs = [r[xkey] for r in rows]
        for mn, ls in [("rf", "-"), ("logreg", "--")]:
            ax.plot(xs, [r[mn]["record"] for r in rows], ls, color=C_REC,
                    marker="o", ms=3, label=f"{mn} record")
            ax.plot(xs, [r[mn]["subject"] for r in rows], ls, color=C_SUB,
                    marker="s", ms=3, label=f"{mn} subject")
        ax.set_xlabel(xlab); ax.set_title(key)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("accuracy")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="center left",
               bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Inflation grows with windows per subject; subject-wise accuracy stays flat",
                 y=1.02)
    save(fig, "fig2dose")


def fig_reid():
    d = load("exp3_reid.json")
    if not d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, key in zip(axes, ["gaitndd", "gaitpdb"]):
        blk = d[key]
        labels = ["overall"] + list(blk["within_class"])
        accs = [blk["overall"]["reid_acc"]] + [blk["within_class"][k]["reid_acc"]
                                               for k in blk["within_class"]]
        chance = [blk["overall"]["chance"]] + [blk["within_class"][k]["chance"]
                                               for k in blk["within_class"]]
        x = np.arange(len(labels))
        ax.bar(x, accs, 0.6, color="#8e44ad", label="re-ID accuracy")
        ax.plot(x, chance, "k_", ms=14, label="chance")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylim(0, 1.02); ax.set_title(key)
    axes[0].set_ylabel("subject re-ID accuracy")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Single-window subject re-identification far exceeds chance, "
                 "even within a class", y=1.02)
    save(fig, "fig3reid")


def fig_frugality():
    d = load("exp5_frugality.json")
    if not d:
        return
    # use a strictly decreasing sensor-count subset for a clean curve
    order = ["all16+totals", "4perfoot", "2perfoot", "1perfoot", "1sensor"]
    by = {r["sensor_set"]: r for r in d["gaitpdb"]}
    rows = [by[s] for s in order if s in by]
    xs = [r["n_sensors"] for r in rows]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for mn, c in [("rf", C_REC), ("logreg", C_SUB)]:
        ax.plot(xs, [r[mn]["subject_acc"] for r in rows], "-o", color=c,
                ms=4, label=f"{mn} (subj-wise)")
    ax.set_xlabel("number of physical force sensors")
    ax.set_ylabel("subject-wise PD-vs-control accuracy")
    ax.set_xscale("log", base=2); ax.set_xticks(xs)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0.5, 1.0)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_title("Screening accuracy survives heavy sensor reduction")
    save(fig, "fig5frugal")


def fig_confusion_and_roc():
    d = load("exp4_honest.json")
    if not d:
        return
    # confusion matrices (best model = rf) for ndd 4-class and pdb binary
    def cm_ax(ax, blk, title):
        cm = np.array(blk["confusion"], float)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        labs = blk["classes"]
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=40, ha="right")
        ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs)
        for i in range(len(labs)):
            for j in range(len(labs)):
                ax.text(j, i, f"{int(cm[i,j])}", ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
        ax.set_title(title); ax.set_xlabel("predicted"); ax.set_ylabel("true")
        return im
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    cm_ax(axes[0], d["ndd_4class"]["rf"], "gaitndd 4-class (RF, LOSO)")
    cm_ax(axes[1], d["pdb_pd_vs_ctrl"]["rf"], "gaitpdb PD/ctrl (RF, LOSO)")
    # ROC + calibration for pdb
    blk = d["pdb_pd_vs_ctrl"]["rf"]
    ax = axes[2]
    ax.plot(blk["roc"]["fpr"], blk["roc"]["tpr"], color=C_REC,
            label=f"ROC (AUC={blk['auc']:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.7)
    cal = blk["calibration"]
    ax.plot(cal["mean_pred"], cal["frac_pos"], "-s", color=C_SUB, ms=3,
            label="calibration")
    ax.set_xlabel("FPR  /  mean predicted"); ax.set_ylabel("TPR  /  obs. freq.")
    ax.set_title("gaitpdb subject-wise ROC + calibration")
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "fig4honest")


ORACLE_TITLES = {"ndd_4class": "gaitndd 4-cls", "ndd_ctrl_vs_disease": "gaitndd ctrl/dis",
                 "pdb_pd_vs_ctrl": "gaitpdb PD/ctrl", "voice": "PD voice",
                 "har": "UCI-HAR"}


def fig_bound_and_oracle():
    """Prop. 1 made empirical.

    Left: every CV fold of every dataset, predicted floor rho*kappa (x) against
    the accuracy actually attained by the disease-blind identity-only classifier
    (y). The bound predicts all points lie on or above y = x -- nothing in the
    construction forces this, so agreement is evidence.

    Right: what that means for a benchmark. The identity-only classifier is
    compared against the honest subject-disjoint accuracy of a model that *is*
    trained on the task, and against the majority baseline.
    """
    d = load("exp8_identity_oracle.json")
    if not d:
        return
    e1, e6, e7 = load("exp1_leakage.json"), load("exp6_crossdomain.json"), \
        load("exp7_crossdomain_voice.json")

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    cmap = plt.get_cmap("tab10")

    for i, (tag, blk) in enumerate(d.items()):
        xs = [f["bound"] for f in blk["folds"]]        # rho_tilde * kappa
        ys = [f["acc_identity"] for f in blk["folds"]]
        axL.scatter(xs, ys, s=34, color=cmap(i), alpha=.85, edgecolor="k",
                    linewidth=.4, label=ORACLE_TITLES.get(tag, tag), zorder=3)
        # posterior (Bayes) variant as open markers -- only strengthens the bound
        if "acc_posterior" in blk["folds"][0]:
            yp = [f["acc_posterior"] for f in blk["folds"]]
            axL.scatter(xs, yp, s=30, facecolors="none", edgecolor=cmap(i),
                        linewidth=1.0, zorder=3)
    axL.plot([0, 1], [0, 1], "k--", lw=1, zorder=2,
             label=r"bound: acc $=\tilde\rho\kappa$")
    axL.scatter([], [], s=30, facecolors="none", edgecolor="k",
                label="posterior variant")
    axL.fill_between([0, 1], [0, 1], [1, 1], color="#27ae60", alpha=.07, zorder=1)
    axL.set_xlim(0, 1.02); axL.set_ylim(0, 1.02)
    axL.set_xlabel(r"predicted floor  $\tilde\rho\kappa$")
    axL.set_ylabel("identity-only accuracy (measured)")
    axL.set_title(r"Prop. 1 holds on every fold")
    axL.legend(frameon=False, fontsize=7, loc="upper center",
               bbox_to_anchor=(0.5, -0.18), ncol=4)

    # ---- right panel: identity-only vs honest vs majority --------------------
    def honest_of(tag):
        """Best WINDOW-level subject-disjoint accuracy -- the same unit as the
        identity-only classifier, so the bars are directly comparable. (LOSO
        subject-level majority-vote accuracy is a different unit; see Table 6.)"""
        src = e1 if (e1 and tag in e1) else {"har": e6, "voice": e7}.get(tag)
        if src and tag in src:
            src = src[tag]
        if src and src.get("models"):
            return max(r["subject"]["acc"][0] for r in src["models"].values())
        return np.nan

    tags = list(d)
    idacc = [d[t]["acc_identity"][0] for t in tags]
    honest = [honest_of(t) for t in tags]
    maj = [d[t]["majority"] for t in tags]
    x = np.arange(len(tags)); w = 0.36
    axR.bar(x - w / 2, idacc, w, color="#8e44ad", label="identity-only (disease-blind)")
    axR.bar(x + w / 2, honest, w, color=C_LOSO, label="best subject-disjoint model")
    for xi, m in zip(x, maj):
        axR.plot([xi - 0.48, xi + 0.48], [m, m], "k--", lw=0.9)
    axR.plot([], [], "k--", lw=0.9, label="majority baseline")
    axR.set_xticks(x)
    axR.set_xticklabels([ORACLE_TITLES.get(t, t) for t in tags], rotation=20,
                        ha="right", fontsize=7.5)
    axR.set_ylabel("accuracy"); axR.set_ylim(0, 1.05)
    axR.set_title("A disease-blind classifier matches the best subject-disjoint model")
    axR.legend(frameon=False, fontsize=7, loc="upper center",
               bbox_to_anchor=(0.5, -0.28), ncol=1)
    save(fig, "fig6bound")


def fig_idonly_bars():
    """Compact single-column main-text figure: the right panel of fig6bound
    standalone -- the disease-blind identity-only classifier versus the best
    honest (subject-disjoint) model and the majority baseline, window-level.
    The full two-panel version (with the fold-by-fold bound scatter) is in the
    appendix as fig6bound."""
    d = load("exp8_identity_oracle.json")
    if not d:
        return
    e1, e6, e7 = load("exp1_leakage.json"), load("exp6_crossdomain.json"), \
        load("exp7_crossdomain_voice.json")

    def honest_of(tag):
        src = e1 if (e1 and tag in e1) else {"har": e6, "voice": e7}.get(tag)
        if src and tag in src:
            src = src[tag]
        if src and src.get("models"):
            return max(r["subject"]["acc"][0] for r in src["models"].values())
        return np.nan

    fig, ax = plt.subplots(figsize=(3.35, 1.7))
    tags = list(d)
    idacc = [d[t]["acc_identity"][0] for t in tags]
    honest = [honest_of(t) for t in tags]
    maj = [d[t]["majority"] for t in tags]
    x = np.arange(len(tags)); w = 0.38
    ax.bar(x - w / 2, idacc, w, color="#8e44ad", label="identity-only (disease-blind)")
    ax.bar(x + w / 2, honest, w, color=C_LOSO, label="best subject-disjoint model")
    for xi, m in zip(x, maj):
        ax.plot([xi - 0.48, xi + 0.48], [m, m], "k--", lw=0.9)
    ax.plot([], [], "k--", lw=0.9, label="majority baseline")
    ax.set_xticks(x)
    ax.set_xticklabels([ORACLE_TITLES.get(t, t) for t in tags], rotation=25,
                       ha="right", fontsize=7)
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.30), ncol=1)
    save(fig, "figidonly")


def fig_cnn():
    """The gap is not an artifact of the feature space or the model family.

    An end-to-end 1D-CNN trained on the RAW multichannel signal shows the same
    large leakage gap as feature-based models -- and its honest (subject-disjoint)
    accuracy is no better, so the low honest ceiling is not a consequence of
    hand-crafted features either. We deliberately do NOT claim the gap grows
    monotonically with capacity: on gaitndd 4-class the CNN's gap is smaller than
    the random forest's.
    """
    d = load("exp9_cnn.json")
    e1 = load("exp1_leakage.json")
    if not d or not e1:
        return
    tags = [t for t in d if t in e1]
    if not tags:
        return
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.0, 3.2))
    x = np.arange(len(tags)); w = 0.35

    def best_shallow(t, key):
        return max(r[key]["acc"][0] for r in e1[t]["models"].values())

    cnn_gap = [100 * d[t]["gap"] for t in tags]
    shal_gap = [100 * max(r["record"]["acc"][0] - r["subject"]["acc"][0]
                          for r in e1[t]["models"].values()) for t in tags]
    axA.bar(x - w / 2, shal_gap, w, color=C_SUB, label="best shallow (features)")
    axA.bar(x + w / 2, cnn_gap, w, color=C_REC, label="1D-CNN (raw signal)")
    axA.set_ylabel("leakage gap (pts)")
    axA.set_title("The gap survives end-to-end learning")

    cnn_hon = [100 * d[t]["subject"]["acc"][0] for t in tags]
    shal_hon = [100 * best_shallow(t, "subject") for t in tags]
    cnn_rec = [100 * d[t]["record"]["acc"][0] for t in tags]
    axB.bar(x - w / 2, shal_hon, w, color=C_SUB, label="best shallow (features)")
    axB.bar(x + w / 2, cnn_hon, w, color=C_REC, label="1D-CNN (raw signal)")
    for xi, r in zip(x, cnn_rec):
        axB.plot([xi - 0.48, xi + 0.48], [r, r], "k:", lw=1.1)
    axB.plot([], [], "k:", lw=1.1, label="CNN record-wise (leaky)")
    axB.set_ylabel("subject-wise accuracy (%)")
    axB.set_ylim(0, 118)
    axB.set_title("...and the subject-wise ceiling does not rise")

    for ax in (axA, axB):
        ax.set_xticks(x)
        ax.set_xticklabels([TASK_TITLES.get(t, t) for t in tags], rotation=12,
                           ha="right", fontsize=8)
    h, l = axB.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, loc="upper center",
               bbox_to_anchor=(0.5, -0.02), ncol=3)
    save(fig, "fig7cnn")


def fig_kappa_sweep():
    """The controlled sweep: rho held fixed, kappa dialed from chance to 1.

    Left: the bound is ACHIEVED, not merely respected -- the disease-blind
    classifier lands on y=x across the whole sweep, so rho*kappa *predicts* the
    accuracy a leaky protocol hands out. Right: the leakage gap of a real,
    disease-trained model is a function of kappa, vanishing as kappa -> chance.
    Because X is never touched, rho is constant by construction: the only thing
    varying along these curves is how strongly identity determines the label.
    """
    d = load("exp13_kappa_sweep.json")
    if not d:
        return
    tags = [t for t in ("ndd_4class", "pdb_pd_vs_ctrl") if t in d]
    if not tags:
        return
    styles = {"ndd_4class": ("o", "#c0392b", "gaitndd 4-class"),
              "pdb_pd_vs_ctrl": ("s", "#2980b9", "gaitpdb PD/ctrl")}

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.0, 3.3))

    axA.plot([0, 1], [0, 1], "k--", lw=1.0, zorder=1,
             label=r"$y=x$ (Prop. 1 achieved)")
    for t in tags:
        m, c, lab = styles[t]
        rows = d[t]["rows"]
        b = [r["bound"] for r in rows]
        a = [r["acc_identity"] for r in rows]
        axA.scatter(b, a, s=26, marker=m, c=c, alpha=.8, zorder=3,
                    edgecolors="white", linewidths=.4, label=lab)
    axA.set_xlabel(r"predicted floor $\tilde\rho\kappa$")
    axA.set_ylabel("identity-only accuracy")
    axA.set_title(r"$\tilde\rho\kappa$ predicts, not merely bounds")
    axA.set_xlim(0, 1.05); axA.set_ylim(0, 1.05)
    axA.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3)

    for t in tags:
        m, c, lab = styles[t]
        rows = d[t]["rows"]
        ks = np.array([r["kappa"] for r in rows])
        gs = np.array([100 * r["rf_gap"] for r in rows])
        o = np.argsort(ks)
        axB.plot(ks[o], gs[o], marker=m, ms=4, lw=1.2, color=c, alpha=.85,
                 label=lab)
    axB.axhline(0, color="k", lw=.8, ls=":")
    axB.set_xlabel(r"identity$\to$label determinacy $\kappa$")
    axB.set_ylabel("leakage gap of a real model (pts)")
    axB.set_title(r"Leakage gap scales with $\kappa$")
    axB.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)

    save(fig, "fig8kappa")


if __name__ == "__main__":
    import matplotlib.ticker  # noqa
    for fn in (fig_leakage_gap, fig_doseresponse, fig_reid, fig_frugality,
               fig_confusion_and_roc, fig_bound_and_oracle, fig_idonly_bars,
               fig_cnn, fig_kappa_sweep):
        try:
            fn()
        except Exception as e:
            print("  ERROR in", fn.__name__, "->", repr(e))
    # Keep a copy inside paper/figures/ so the manuscript is self-contained for
    # Overleaf (which only sees the uploaded paper/ folder). graphicspath in
    # main.tex looks in figures/ first, then ../figures/.
    import shutil
    paper_fig = os.path.join(ROOT, "paper", "figures")
    os.makedirs(paper_fig, exist_ok=True)
    for f in os.listdir(FIG):
        if f.endswith((".pdf", ".png")):
            shutil.copy2(os.path.join(FIG, f), os.path.join(paper_fig, f))
    print("figures done (copied into paper/figures/ for Overleaf)")
