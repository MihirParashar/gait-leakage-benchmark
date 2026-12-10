"""One-command reproduction of the whole study.

    python run_all.py

Downloads the data (if absent), runs every experiment, then regenerates all
tables, numbers and figures.

All steps are CPU-only and complete in well under an hour on a commodity desktop,
with two exceptions that need PyTorch: exp9 (a small 1D-CNN, tolerable on CPU) and
exp12 (the El Maachi replication, ~1 h on an RTX 2060 and slow on CPU). Both are
skipped gracefully if torch is absent -- the paper still compiles, with the
corresponding numbers rendered as "(pending)".
"""
import os, sys, subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
STEPS = [
    ("scripts/download_data.py",        "Download gait datasets"),
    ("scripts/download_har.py",         "Download UCI-HAR (cross-domain)"),
    ("scripts/download_voice.py",       "Download Oxford PD voice (cross-domain)"),
    ("scripts/download_eeg.py",         "Download UCI EEG (out-of-sample test, ~800 MB)"),
    ("scripts/exp1_leakage_gap.py",     "Exp 1: leakage gap"),
    ("scripts/exp2_doseresponse.py",    "Exp 2: dose-response"),
    ("scripts/exp3_reidentification.py","Exp 3: subject re-identification"),
    ("scripts/exp4_honest_benchmark.py","Exp 4: honest benchmark"),
    ("scripts/exp5_frugality.py",       "Exp 5: sensor/feature frugality"),
    ("scripts/exp6_crossdomain.py",     "Exp 6: cross-domain audit (UCI-HAR, IMU)"),
    ("scripts/exp7_crossdomain_voice.py","Exp 7: cross-domain audit (PD voice)"),
    ("scripts/exp8_identity_oracle.py", "Exp 8: identity-only classifier (Prop. 1)"),
    ("scripts/exp9_cnn.py",             "Exp 9: 1D-CNN on raw signal (needs torch)"),
    ("scripts/exp10_stats.py",          "Exp 10: corrected tests + subject bootstrap"),
    ("scripts/exp11_mitigation.py",     "Exp 11: per-subject normalization ablation"),
    ("scripts/exp12_elmaachi.py",       "Exp 12: replicating El Maachi et al. (needs torch; GPU advised)"),
    ("scripts/exp13_kappa_sweep.py",    "Exp 13: controlled kappa sweep (dial kappa, hold rho fixed)"),
    ("scripts/exp14_permutation.py",    "Exp 14: permutation baseline (Chaibub Neto et al., KDD'19)"),
    ("scripts/exp15_eeg.py",            "Exp 15: UCI EEG -- the theory's out-of-sample test"),
    ("scripts/exp16_site.py",           "Exp 16: collection site as a second grouping variable"),
    ("scripts/exp17_overlap.py",        "Exp 17: non-overlap control (rules out near-duplicate memorization)"),
    ("scripts/exp18_rebuttal.py",       "Exp 18: probe sweep, subject bootstrap, ICC, permutation tests (EEG, voice)"),
    ("scripts/exp18_elmaachi_filewise.py --part identity", "Exp 18b: identity channel under El Maachi file-wise folds"),
    ("scripts/make_tables.py",          "Generate LaTeX tables + numbers"),
    ("scripts/make_figures.py",         "Generate figures"),
    ("scripts/exp18_numbers.py",        "Generate camera-ready numbers and tables"),
    ("scripts/exp18_figures.py",        "Generate camera-ready figures"),
    ("scripts/verify_claims.py",        "Verify every numeric claim in the paper's prose"),
]


def main():
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    failures = []
    for script, desc in STEPS:
        print(f"\n{'='*70}\n>>> {desc}\n{'='*70}", flush=True)
        parts = script.split()
        r = subprocess.run([PY, "-u", os.path.join(ROOT, parts[0])] + parts[1:], env=env)
        if r.returncode != 0:
            print(f"!! step failed (continuing): {script}", file=sys.stderr)
            failures.append(script)
    if failures:
        print("\nCompleted with failures in:", ", ".join(failures))
    else:
        print("\nAll steps succeeded.")
    print("Build the paper with: python paper/build.py")


if __name__ == "__main__":
    main()
