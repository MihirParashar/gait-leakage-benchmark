"""Named classification tasks -> (X, y, groups, feature_names).

Centralises how each dataset/task is turned into a windowed feature matrix so
that every experiment script uses identical, auditable construction. Loaded
recordings are cached so repeated calls are cheap.
"""

from __future__ import annotations
import numpy as np
import gait_data as gd

# --------------------------------------------------------------------------- #
# Cached raw recordings
# --------------------------------------------------------------------------- #
_NDD = None
_PDB: dict = {}


def ndd_recordings():
    global _NDD
    if _NDD is None:
        _NDD = gd.load_gaitndd()
    return _NDD


def pdb_recordings(walks=("01",)):
    if walks not in _PDB:
        _PDB[walks] = gd.load_gaitpdb(walks=walks)
    return _PDB[walks]


# --------------------------------------------------------------------------- #
# gaitndd tasks
# --------------------------------------------------------------------------- #
def ndd_dataset(classes=None, win=20, step=10):
    recs = ndd_recordings()
    if classes is not None:
        recs = [r for r in recs if r.label in classes]
    return gd.build_windowed_dataset(
        recs, win=win, step=step, asym_pairs=gd.NDD_ASYM_PAIRS)


# --------------------------------------------------------------------------- #
# gaitpdb tasks (with optional sensor subsetting for the frugality study)
# --------------------------------------------------------------------------- #
def _restrict_channels(recs, keep_idx):
    """Return new Recordings keeping only the channel indices in ``keep_idx``."""
    keep_idx = list(keep_idx)
    names = [gd.GAITPDB_CHANNELS[i] for i in keep_idx]
    out = []
    for r in recs:
        out.append(gd.Recording(
            subject_id=r.subject_id, label=r.label,
            signal=r.signal[:, keep_idx], channel_names=names, meta=r.meta))
    return out, names


# Named sensor configurations for the accessibility / frugality experiment.
# Indices: 0-7 = left sensors L1..L8, 8-15 = right R1..R8, 16 = Ltotal, 17 = Rtotal.
PDB_SENSOR_SETS = {
    "all16+totals": list(range(18)),
    "all16":        list(range(16)),
    "totals_only":  [16, 17],
    "4perfoot":     [0, 2, 5, 7, 8, 10, 13, 15],   # heel+midfoot+two forefoot
    "2perfoot":     [0, 5, 8, 13],                  # heel + forefoot
    "1perfoot":     [5, 13],                        # one forefoot sensor each
    "1sensor":      [5],                            # single forefoot sensor
}


def pdb_dataset(win=500, step=250, walks=("01",), max_w=None,
                sensor_set="all16+totals", seed=0):
    recs = pdb_recordings(walks)
    keep = PDB_SENSOR_SETS[sensor_set] if isinstance(sensor_set, str) else list(sensor_set)
    recs2, names = _restrict_channels(recs, keep)
    # spectral + asymmetry only on total-force channels if they are present
    present = set(keep)
    spectral_idx = [names.index(gd.GAITPDB_CHANNELS[i])
                    for i in (16, 17) if i in present]
    asym = []
    if 16 in present and 17 in present:
        asym = [(names.index("Ltotal"), names.index("Rtotal"))]
    return gd.build_windowed_dataset(
        recs2, win=win, step=step, asym_pairs=asym or None,
        spectral_idx=spectral_idx or None, fs=gd.GAITPDB_FS,
        max_windows_per_subject=max_w, seed=seed)
