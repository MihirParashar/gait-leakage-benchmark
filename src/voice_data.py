"""Loader for the Oxford Parkinson's voice dataset (Little et al., 2007; UCI 174).

A second *subject-level-label* repeated-measurement dataset (distinct modality:
sustained-phonation acoustics), used to test whether the large leakage gap seen
on gait replicates outside gait when labels ARE subject-level.

31/32 subjects, ~6 sustained-vowel recordings each (195 recordings total), 22
acoustic features (MDVP jitter/shimmer, HNR, RPDE, DFA, PPE, ...). Each subject
has a single status (Parkinson's vs healthy), i.e. y = l(s): the regime in which
identity leakage is most damaging. The subject id is encoded in the recording
name, e.g. ``phon_R01_S07_3`` -> subject ``S07``.
"""

from __future__ import annotations

import os, re
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "raw", "pdvoice", "parkinsons.data")


def voice_dataset():
    """Return (X, y, groups, feature_names).

    X      : (195, 22) acoustic features
    y      : (195,) 'pd' / 'control'  (subject-level status)
    groups : (195,) subject id (e.g. 'S07')
    """
    lines = open(DATA).read().splitlines()
    header = lines[0].split(",")
    status_idx = header.index("status")
    feat_idx = [i for i, h in enumerate(header) if i != 0 and h != "status"]
    names = [header[i] for i in feat_idx]
    X, y, g = [], [], []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        parts = ln.split(",")
        g.append(re.search(r"S\d+", parts[0]).group())
        y.append("pd" if int(float(parts[status_idx])) == 1 else "control")
        X.append([float(parts[i]) for i in feat_idx])
    return np.array(X, float), np.array(y), np.array(g), names


if __name__ == "__main__":
    X, y, g, names = voice_dataset()
    import collections
    print(f"voice: X={X.shape} subjects={len(set(g))} feats={len(names)}")
    # recordings per subject and class balance (subject-level)
    persub = collections.Counter(g)
    print("recordings/subject: min=%d max=%d mean=%.1f" % (
        min(persub.values()), max(persub.values()),
        sum(persub.values())/len(persub)))
    subj_label = {s: y[list(g).index(s)] for s in set(g)}
    print("subjects by class:", collections.Counter(subj_label.values()))
