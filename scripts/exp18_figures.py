"""Camera-ready figures -> camera_ready/figures/.

Reuses scripts/make_figures.py unchanged for every figure except the main-text
identity-only bar chart (figidonly), which gains the EEG subject-disjoint bar
(window-level best subject-wise model from results/exp15_eeg.json) and readable
task labels. Nothing is written to paper/ or figures/.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import make_figures as MF  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
# camera_ready/ in the development repo, paper/ in the public release
OUTDIR = os.path.join(ROOT, "camera_ready" if os.path.isdir(os.path.join(ROOT, "camera_ready")) else "paper", "figures")
os.makedirs(OUTDIR, exist_ok=True)
MF.FIG = OUTDIR
MF.ORACLE_TITLES["eeg_alc"] = "UCI EEG"

TITLES = {"ndd_4class": "gaitndd 4-cls", "ndd_ctrl_vs_disease": "gaitndd ctrl/dis",
          "pdb_pd_vs_ctrl": "gaitpdb PD/ctrl", "har": "UCI-HAR",
          "voice": "PD voice", "eeg_alc": "UCI EEG"}


def best_subject_window_acc(tag, e1, e6, e7, e15):
    src = {"har": e6, "voice": e7, "eeg_alc": e15}.get(tag)
    if src is None and e1 and tag in e1:
        src = e1[tag]
    if src and src.get("models"):
        return max(r["subject"]["acc"][0] for r in src["models"].values())
    return np.nan


# AAAI: text inside figures must print at >= 9 pt and lines at >= 0.5 pt. The three
# main-text figures are drawn at exactly the width they are included at (column
# 3.3125 in, text 7.0 in) and saved without bbox="tight", so they print 1:1.
COL_W, TEXT_W = 3.3125, 7.0
PRINT_RC = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
            "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
            "savefig.bbox": None, "axes.linewidth": 0.8,
            "xtick.major.width": 0.8, "ytick.major.width": 0.8}


def fig_leakage_gap_cr():
    """fig1leakage at full text width (replaces make_figures.fig_leakage_gap, which
    drew it 10.6 in wide and relied on LaTeX shrinking it to under half size)."""
    import matplotlib.pyplot as plt
    d = MF.load("exp1_leakage.json")
    tasks = [t for t in MF.TASK_TITLES if t in d]
    with plt.rc_context(PRINT_RC):
        fig, axes = plt.subplots(1, len(tasks), figsize=(TEXT_W, 2.55), squeeze=False,
                                 sharey=True, layout="constrained")
        for ax, tk in zip(axes[0], tasks):
            models = list(d[tk]["models"])
            x = np.arange(len(models)); w = 0.27
            M = d[tk]["models"]
            rec = [M[mm]["record"]["acc"][0] for mm in models]
            sub = [M[mm]["subject"]["acc"][0] for mm in models]
            loso = [M[mm].get("loso_subject_vote", {}).get("acc", np.nan) for mm in models]
            rec_e = [[M[mm]["record"]["acc"][0] - M[mm]["record"]["acc"][1] for mm in models]] * 2
            sub_e = [[M[mm]["subject"]["acc"][0] - M[mm]["subject"]["acc"][1] for mm in models]] * 2
            ek = dict(elinewidth=0.8, capthick=0.8)
            ax.bar(x - w, rec, w, yerr=rec_e, capsize=1.5, error_kw=ek, color=MF.C_REC,
                   label="record-wise (leaky)")
            ax.bar(x, sub, w, yerr=sub_e, capsize=1.5, error_kw=ek, color=MF.C_SUB,
                   label="subject-wise")
            ax.bar(x + w, loso, w, color=MF.C_LOSO, label="LOSO (subject vote)")
            ax.axhline(d[tk]["majority"], ls="--", lw=0.8, color="gray")
            ax.set_xticks(x); ax.set_xticklabels(models, rotation=35, ha="right")
            ax.set_title(MF.TASK_TITLES[tk]); ax.set_ylim(0, 1.02)
        axes[0][0].set_ylabel("accuracy")
        fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, ncol=3,
                   loc="outside upper center")
        MF.save(fig, "fig1leakage")


def fig_idonly_bars_cr():
    import matplotlib.pyplot as plt
    d = MF.load("exp8_identity_oracle.json")
    e1, e6, e7, e15 = (MF.load("exp1_leakage.json"), MF.load("exp6_crossdomain.json"),
                       MF.load("exp7_crossdomain_voice.json"), MF.load("exp15_eeg.json"))
    tags = list(d)
    idacc = [d[t]["acc_identity"][0] for t in tags]
    honest = [best_subject_window_acc(t, e1, e6, e7, e15) for t in tags]
    maj = [d[t]["majority"] for t in tags]
    for t, a, h, mj in zip(tags, idacc, honest, maj):
        print(f"  {t:22s} identity-only={a:.3f} best subject-disjoint={h:.3f} majority={mj:.3f}")
    with plt.rc_context(PRINT_RC):
        fig, ax = plt.subplots(figsize=(COL_W, 2.75), layout="constrained")
        x = np.arange(len(tags)); w = 0.38
        ax.bar(x - w / 2, idacc, w, color="#8e44ad", label="identity-only (disease-blind)")
        ax.bar(x + w / 2, honest, w, color=MF.C_LOSO, label="best subject-disjoint model")
        for xi, mj in zip(x, maj):
            ax.plot([xi - 0.48, xi + 0.48], [mj, mj], "k--", lw=0.9)
        ax.plot([], [], "k--", lw=0.9, label="majority baseline")
        ax.set_xticks(x)
        ax.set_xticklabels([TITLES.get(t, t) for t in tags], rotation=30, ha="right")
        ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=1,
                   loc="outside lower center", handlelength=1.6)
        MF.save(fig, "figidonly")


def fig_bound_and_oracle_cr():
    """make_figures.fig_bound_and_oracle with the EEG subject-disjoint bar added
    to the right panel (same source as figidonly)."""
    import inspect
    src = inspect.getsource(MF.fig_bound_and_oracle)
    src = src.replace("def fig_bound_and_oracle():", "def _f():")
    src = src.replace('src = e1 if (e1 and tag in e1) else {"har": e6, "voice": e7}.get(tag)',
                      'src = e1 if (e1 and tag in e1) else {"har": e6, "voice": e7, '
                      '"eeg_alc": MF.load("exp15_eeg.json")}.get(tag)')
    assert '"eeg_alc": MF.load' in src
    ns = dict(vars(MF)); ns["MF"] = MF
    exec(src, ns)
    ns["_f"]()


def fig_kappa_controls():
    """Main-text figure: the kappa sweep with the two task-intact controls beside it.
    Left: identity-only accuracy against kappa (sweep points; gaitpdb grouped by
    collection site; UCI-HAR). Right: the RF leakage gap against kappa (sweep), with
    UCI-HAR's RF gap."""
    import matplotlib.pyplot as plt
    d = MF.load("exp13_kappa_sweep.json")
    e8 = MF.load("exp8_identity_oracle.json")
    e16 = MF.load("exp16_site.json")
    e6 = MF.load("exp6_crossdomain.json")
    styles = {"ndd_4class": ("o", "#c0392b", "gaitndd sweep"),
              "pdb_pd_vs_ctrl": ("s", "#2980b9", "gaitpdb sweep")}
    with plt.rc_context(PRINT_RC):
        fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 2.8), layout="constrained")
        a.plot([0, 1], [0, 1], color="0.5", lw=0.8, ls="--", zorder=1)
        for t, (m, c, lab) in styles.items():
            rows = d[t]["rows"]
            a.scatter([r["kappa"] for r in rows], [r["acc_identity"] for r in rows], s=9,
                      marker=m, c=c, alpha=.75, linewidths=0, label=lab, zorder=2)
            ks = np.array([r["kappa"] for r in rows]); gs = np.array([100 * r["rf_gap"] for r in rows])
            o = np.argsort(ks)
            b.plot(ks[o], gs[o], marker=m, ms=2.5, lw=0.8, color=c, alpha=.85)
        site = e16["site_as_identity"]
        har = e8["har"]
        a.scatter([site["kappa"]], [site["identity_only_acc"]], s=30, marker="D",
                  facecolors="none", edgecolors="k", linewidths=0.9, zorder=4,
                  label="gaitpdb by site")
        a.scatter([har["kappa"][0]], [har["acc_identity"][0]], s=36, marker="^",
                  c="#27ae60", edgecolors="k", linewidths=0.6, zorder=4, label="UCI-HAR")
        rf = e6["har"]["models"]["rf"] if "har" in e6 else e6["models"]["rf"]
        har_gap = 100 * (rf["record"]["acc"][0] - rf["subject"]["acc"][0])
        b.scatter([har["kappa"][0]], [har_gap], s=36, marker="^", c="#27ae60",
                  edgecolors="k", linewidths=0.6, zorder=4)
        print(f"  controls: site kappa={site['kappa']:.3f} acc={site['identity_only_acc']:.3f}; "
              f"HAR kappa={har['kappa'][0]:.3f} acc={har['acc_identity'][0]:.3f} RF gap={har_gap:.1f}")
        b.axhline(0, color="k", lw=.6, ls=":")
        for ax in (a, b):
            ax.set_xlim(0, 1.03); ax.set_xlabel(r"$\kappa$")
            ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
        a.set_ylim(0, 1.03); a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "0.5", "1"])
        a.set_ylabel("identity-only acc.")
        b.set_ylabel("RF gap (points)")
        fig.legend(*a.get_legend_handles_labels(), frameon=False, ncol=2,
                   loc="outside lower center", handletextpad=0.3, columnspacing=1.0)
        MF.save(fig, "figkappacontrols")


if __name__ == "__main__":
    for fn in (fig_leakage_gap_cr, MF.fig_doseresponse, MF.fig_reid, MF.fig_frugality,
               MF.fig_confusion_and_roc, fig_bound_and_oracle_cr, fig_idonly_bars_cr,
               MF.fig_cnn, MF.fig_kappa_sweep, fig_kappa_controls):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print("  ERROR in", fn.__name__, "->", repr(e))
    print("camera-ready figures ->", OUTDIR)
