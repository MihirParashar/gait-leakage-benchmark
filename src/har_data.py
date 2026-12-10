"""Loader for the UCI Human Activity Recognition Using Smartphones dataset.

This is a *second, different-modality* repeated-measurement dataset used to test
that the leakage audit (within-class subject re-identification -> Identity-Leakage
Index -> protocol recommendation) generalizes beyond gait force sensors.

Structure of the released dataset (already windowed and featurized by the dataset
authors): 561 features per 2.56 s inertial window, 30 subjects, 6 activities.
We pool the provided train/test partitions into one array because we impose our
own subject-disjoint / record-wise cross-validation splits.

Note on label structure. Unlike the gait datasets (where each subject has a
single, subject-level diagnostic label, y = l(s)), here each subject performs
*all* activities, so the label is not a property of the subject. This makes HAR a
useful stress test: the audit depends only on (observation, subject_id) and so
should still apply, and record-wise leakage still arises because the model keys on
subject-specific motion style within an activity (the classic Saeb et al. effect).
"""

from __future__ import annotations

import os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE = os.path.join(ROOT, "data", "raw", "ucihar", "UCI HAR Dataset")

ACTIVITY = {1: "walking", 2: "walking_upstairs", 3: "walking_downstairs",
            4: "sitting", 5: "standing", 6: "laying"}


def _load_split(split):
    X = np.loadtxt(os.path.join(BASE, split, f"X_{split}.txt"))
    y = np.loadtxt(os.path.join(BASE, split, f"y_{split}.txt")).astype(int)
    s = np.loadtxt(os.path.join(BASE, split, f"subject_{split}.txt")).astype(int)
    return X, y, s


def har_dataset():
    """Return (X, y, groups, feature_names) with train+test pooled.

    X       : (N, 561) float features
    y       : (N,) activity names (str)
    groups  : (N,) subject ids (int, 1..30)
    """
    Xtr, ytr, str_ = _load_split("train")
    Xte, yte, ste = _load_split("test")
    X = np.vstack([Xtr, Xte])
    yi = np.concatenate([ytr, yte])
    g = np.concatenate([str_, ste])
    y = np.array([ACTIVITY[v] for v in yi])
    names = [ln.split(maxsplit=1)[1].strip()
             for ln in open(os.path.join(BASE, "features.txt"))]
    return X, y, g, names


if __name__ == "__main__":
    X, y, g, names = har_dataset()
    print(f"HAR: X={X.shape} subjects={len(set(g))} "
          f"activities={sorted(set(y))} feats={len(names)}")
