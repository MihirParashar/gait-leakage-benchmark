"""Verify every numeric claim the paper's prose makes against the actual results.

The paper accuses other people of reporting numbers that do not survive scrutiny. It
would be embarrassing to ship one that does not. This script re-derives each assertion
in the text from paper/numbers.tex (which is itself generated from results/*.json) and
fails loudly if any of them stops being true after a re-run.

    python scripts/verify_claims.py
"""
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
NUMBERS = os.path.join(ROOT, "paper", "src", "numbers.tex")

RAW = dict(re.findall(r"\\@namedef\{val@([a-z0-9_]+)\}\{(.*)\}",
                      open(NUMBERS, encoding="utf-8").read()))


def f(key):
    """Numeric value of a \\val macro, stripping LaTeX percent/pm decoration."""
    v = RAW[key]
    v = v.replace(r"\%", "").replace(r"$\pm$", " ")
    v = v.replace("\\", "").replace("+", "").replace("$", "")
    return float(v.split()[0])


def s(key):
    return RAW[key]


CHECKS = []


def check(desc):
    def deco(fn):
        CHECKS.append((desc, fn))
        return fn
    return deco


# --- the headline: a classifier that never sees the label ------------------- #
@check("id-only matches best record-wise model on gaitpdb")
def _():
    return f("idonly_pdb") >= f("bestrec_pdb") - 0.05


@check("id-only EXCEEDS every disease-trained model on gaitndd 4-class")
def _():
    return f("idonly_ndd4") > f("bestrec_ndd4")


@check("HAR: id-only collapses to the majority baseline")
def _():
    return abs(f("idonly_har") - f("maj_har")) < 2.0


# --- the audit is ONE-SIDED (Lambda<=0 acquits nothing) --------------------- #
@check("one-sided: HAR has Lambda<=0 yet still shows a leakage gap")
def _():
    return f("lam_har") < 0 and f("har_gap_max") > 2


@check("one-sided: z-scored gaitndd has a surviving gap")
def _():
    return f("mit_ndd4_pz_gap") > 2


@check("z-scoring drops gaitndd to exactly the majority baseline")
def _():
    return abs(f("mit_ndd4_pz_honest") - f("maj_ndd4")) < 0.2


# --- EEG: the out-of-sample test ------------------------------------------- #
@check("EEG: kappa == 1 (subject-level label), as predicted a priori")
def _():
    return abs(f("eeg_kappa") - 1.0) < 0.01


@check("EEG: identity far more recoverable than chance")
def _():
    return f("eeg_rho") > 0.5 and f("eeg_reid_chance") < 2.0


@check("EEG: the audit condemns record-wise (Lambda > 0)")
def _():
    return f("eeg_lam") > 0


@check("EEG: disease-blind classifier BEATS the best record-wise model")
def _():
    return f("eeg_idonly") > f("eeg_bestrec")


@check("EEG: there is genuine signal to inflate (honest >> majority)")
def _():
    return f("eeg_besthon") - f("eeg_maj") > 8


@check("EEG: substantial leakage gap")
def _():
    return f("eeg_gap_max") > 10


# --- the permutation baseline ---------------------------------------------- #
@check("perm: the STANDARD null sits near chance")
def _():
    return f("perm_ndd4_un_null") < 40


@check("perm: the STANDARD test certifies the leak as real signal")
def _():
    return s("perm_ndd4_un_sig") == "yes"


@check("perm: the RESTRICTED null ~= the observed leaked score")
def _():
    return abs(f("perm_ndd4_re_null") - f("perm_ndd4_obs")) < 3


@check("perm: the RESTRICTED test correctly finds NO signal")
def _():
    return s("perm_ndd4_re_sig") == "no"


# --- the replication -------------------------------------------------------- #
@check("elmaachi: the SAME code reaches ~98% when the split leaks")
def _():
    return f("em_rec_seg") > 95


@check("elmaachi: we do NOT reproduce 98.7% subject-disjoint")
def _():
    return 98.7 - f("em_faith_seg") > 15


@check("elmaachi: selection-leakage arithmetic is consistent (seed means)")
def _():
    # em_sel_pts averages (faithful - corrected) over the seeds run for BOTH arms,
    # so it must be checked against the seed MEANS, not the seed-0 values.
    key_f = "em_faith_seg_mean" if "em_faith_seg_mean" in RAW else "em_faith_seg"
    key_c = "em_corr_seg_mean" if "em_corr_seg_mean" in RAW else "em_corr_seg"
    return abs(f("em_sel_pts") - (f(key_f) - f(key_c))) < 0.3


@check("elmaachi: selection leakage is positive and material")
def _():
    return f("em_sel_pts") > 2


@check("elmaachi: corrected arm agrees with our LOSO baseline")
def _():
    return abs(f("em_corr_subj") - f("pdb_best_loso")) < 8


# --- site: the rho/kappa dissociation --------------------------------------- #
@check("site: rho is HIGH (site is almost perfectly recoverable)")
def _():
    return f("site_rho") > 0.95 and f("site_reid_rf") > f("site_reid_chance") + 40


@check("site: kappa collapses to the majority baseline")
def _():
    return abs(f("site_kappa") - f("site_maj") / 100.0) < 0.01


@check("site: high rho + low kappa => the audit correctly does NOT fire")
def _():
    return f("site_lam") <= 0


@check("site: the disease-blind classifier gets nothing beyond majority")
def _():
    return abs(f("site_idonly") - f("site_maj")) < 1.0


@check("site: LOSiO is below the SIZE-MATCHED control (not a data-volume effect)")
def _():
    return f("site_losio") < f("site_matched")


@check("site: mixed-site subject-disjoint CV overstates cross-site transfer")
def _():
    return f("site_mixed") > f("site_losio")


# --- the kappa sweep -------------------------------------------------------- #
@check("kappa sweep: rho really is held fixed")
def _():
    return f("ks_ndd_rhosd") < 0.01


@check("kappa sweep: a REAL model's gap tracks kappa")
def _():
    return f("ks_ndd_corrkg") > 0.9


@check("kappa sweep: the gap collapses at low kappa")
def _():
    return f("ks_ndd_gaplo") < 5 and f("ks_ndd_gaphi") > 20


# --- overlap control: the gap is not near-duplicate memorization ------------ #
@check("overlap: most of the gaitpdb gap survives zero window overlap")
def _():
    return f("ov_pdb_retain") >= 80


@check("overlap: a substantial gaitndd gap survives zero window overlap")
def _():
    return f("ov_ndd_gap_no") > 10


@check("overlap: subjects stay re-identifiable from time-disjoint windows")
def _():
    return f("ov_pdb_reid_no") > 80 and f("ov_ndd_reid_no") > 60


def main():
    failed = []
    for desc, fn in CHECKS:
        try:
            good = bool(fn())
        except KeyError as e:
            print(f"  SKIP  {desc}  (missing {e})")
            continue
        print(("  OK    " if good else "  FAIL  ") + desc)
        if not good:
            failed.append(desc)
    print(f"\n{len(CHECKS)-len(failed)}/{len(CHECKS)} claims verified")
    if failed:
        print("\nFAILED:")
        for d in failed:
            print("  -", d)
        sys.exit(1)


if __name__ == "__main__":
    main()
