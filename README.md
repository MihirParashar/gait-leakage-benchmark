# Identity leakage in repeated-measurement machine learning

Code, results and paper source for *Quantifying Identity Leakage in
Repeated-Measurement Machine Learning* (Mihir Parashar and Aarya Bajaj, AAAI-27).
The extended version of the paper, with the technical appendix, is
[`leakage_extended.pdf`](leakage_extended.pdf).

Many medical and sensor datasets have dozens of recordings per person. If those
recordings are cut into windows and the windows are split into folds at random, a
model can score well by recognizing the person instead of learning the task. This
repository measures that effect (identity leakage) and provides an audit you can run
on your own data before training the model you care about.

## Running the audit on your own data

```python
from leakaudit import audit          # src/leakaudit.py, numpy + scikit-learn only
report = audit(X, subjects, labels)
print(report)
```

`Lambda > 0` means record-wise accuracy is not evidence about the task. `Lambda <= 0`
does not rule leakage out, so use a subject-disjoint protocol either way. The default
probe is a random forest; pass `model_fn` to use another.

## Setup

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py      # gaitndd + gaitpdb (PhysioNet)
python scripts/download_har.py       # UCI-HAR
python scripts/download_voice.py     # Oxford PD voice
python scripts/download_eeg.py       # UCI EEG (about 800 MB)
```

Raw data are not redistributed; the download scripts place them in `data/raw/`.
Everything except `exp9_cnn.py`, `exp12_elmaachi.py` and
`exp18_elmaachi_filewise.py` runs on a CPU without PyTorch.

## Reproducing each table

`python run_all.py` downloads the data and runs every experiment. Individually:

| Paper item | Script | Result file |
|---|---|---|
| Table 1 (identity-only classifier, ρ̃, κ, Λ) | `scripts/exp8_identity_oracle.py`; EEG row also `exp15_eeg.py` | `results/exp8_identity_oracle.json`, `results/exp15_eeg.json` |
| Table 1 bootstrap intervals, P(Λ>0) | `scripts/exp18_rebuttal.py --parts probes boot` | `results/exp18_rebuttal.json` (`bootstrap`) |
| Figure 1, Table A1 (leakage gap) | `scripts/exp1_leakage_gap.py`, `exp10_stats.py` | `results/exp1_leakage.json`, `results/exp10_stats.json` |
| Figure 2 (identity-only vs subject-disjoint) | `scripts/exp8_identity_oracle.py`, `exp1`, `exp6`, `exp7`, `exp15` | as above |
| Figure 3 (κ sweep with site and HAR controls), Appendix H | `scripts/exp13_kappa_sweep.py`, `exp16_site.py`, `exp8_identity_oracle.py`, `exp6_crossdomain.py` | `results/exp13_kappa_sweep.json`, `results/exp16_site.json`, `results/exp8_identity_oracle.json`, `results/exp6_crossdomain.json` |
| Table 2 (El Maachi et al. reimplementation, main text) | `scripts/exp12_elmaachi.py`; `scripts/exp18_elmaachi_filewise.py --part cnn` then `--part merge`, and `--part identity` | `results/exp12_elmaachi.json`, `results/exp18_elmaachi.json` |
| Site grouping (Appendix G, Table A7) | `scripts/exp16_site.py` | `results/exp16_site.json` |
| Table A2 (cross-domain audit) | `scripts/exp6_crossdomain.py`, `exp7_crossdomain_voice.py`, `exp15_eeg.py` | `results/exp6_*.json`, `results/exp7_*.json`, `results/exp15_eeg.json` |
| Tables A4, A5 (re-identification, LOSO) | `scripts/exp3_reidentification.py`, `exp4_honest_benchmark.py` | `results/exp3_reid.json`, `results/exp4_honest.json` |
| Table A6 (El Maachi reimplementation) | `scripts/exp12_elmaachi.py` (submitted arms); `scripts/exp18_elmaachi_filewise.py` (file-wise folds) | `results/exp12_elmaachi.json`, `results/exp18_elmaachi.json` |
| Table A8 (permutation tests) | `scripts/exp14_permutation.py` (gait); `scripts/exp18_rebuttal.py --parts perm` (EEG, voice) | `results/exp14_permutation.json`, `results/exp18_rebuttal.json` |
| Table A9 (1D-CNN) | `scripts/exp9_cnn.py` | `results/exp9_cnn.json` |
| Table A10 (per-subject normalization) | `scripts/exp11_mitigation.py` | `results/exp11_mitigation.json` |
| Table A11, inflation vs windows | `scripts/exp5_frugality.py`, `exp2_doseresponse.py` | `results/exp5_frugality.json`, `results/exp2_doseresponse.json` |
| Non-overlapping windows (Section 6.1) | `scripts/exp17_overlap.py` | `results/exp17_overlap.json` |
| Tables A12 to A14 (probe sweep, nested bootstrap, error decomposition) | `scripts/exp18_rebuttal.py --parts probes boot` | `results/exp18_rebuttal.json` |
| Table A15 (per-feature ICC) | `scripts/exp18_rebuttal.py --parts icc` | `results/exp18_rebuttal.json` (`icc`) |
| EEG with all 122 subjects (Appendix J) | `scripts/exp18_rebuttal.py --parts eeg122` | `results/exp18_rebuttal.json` |

Then regenerate the paper's numbers, tables and figures and build the PDFs:

```bash
python scripts/make_tables.py        # paper/src/numbers.tex + paper/src/tables/
python scripts/exp18_numbers.py      # paper/src/numbers_cr.tex + new tables
python scripts/exp18_figures.py      # paper/figures/
python scripts/verify_claims.py      # re-checks numeric claims against numbers.tex
python paper/build.py                # proceedings PDF, extended PDF, source zip
```

`exp12_elmaachi.py` and `exp18_elmaachi_filewise.py` train an 18-branch CNN on about
66k segments; the first was run on an RTX 2060 (about 1 hour per arm), the second on a
CPU (several hours per arm and seed).

## Data

gaitndd and gaitpdb are openly available from PhysioNet; please cite the dataset papers
and PhysioNet (Goldberger et al., *Circulation*, 2000). UCI-HAR, the Oxford PD voice
data and the UCI EEG data keep their own licenses.

## License

Code is MIT licensed. The datasets keep their original licenses. The AAAI style files in
`paper/` are distributed by AAAI for authors.
