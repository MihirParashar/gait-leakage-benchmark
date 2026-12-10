"""Download and extract the UCI EEG Database (alcoholic vs. control) into data/raw/.

122 subjects (77 alcoholic, 45 control), 64-channel scalp EEG at 256 Hz, dozens of
one-second trials each. Subject-level labels, so kappa = 1: this is the paper's
out-of-sample test of the rho*kappa prediction (exp15).

The archive is ~800 MB and ships as a tarball of per-subject tarballs; we only
unpack the outer layer here, and `src/eeg_data.py` extracts each subject on the fly.
"""
import os
import sys
import tarfile
import urllib.request
import zipfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")
DST = os.path.join(RAW, "eeg")
URL = "https://archive.ics.uci.edu/static/public/121/eeg+database.zip"


def _progress(block, bsize, total):
    if total > 0:
        pct = min(100, 100 * block * bsize / total)
        sys.stdout.write(f"\r    {pct:5.1f}%")
        sys.stdout.flush()


def main():
    os.makedirs(RAW, exist_ok=True)
    full = os.path.join(DST, "eeg_full")
    if os.path.isdir(full) and len(os.listdir(full)) > 100:
        print(f"[eeg] already extracted ({len(os.listdir(full))} subjects), skipping")
        return

    zpath = os.path.join(RAW, "eeg.zip")
    if not os.path.exists(zpath):
        print(f"[eeg] downloading {URL}  (~800 MB)")
        urllib.request.urlretrieve(URL, zpath, _progress)
        print()

    print(f"[eeg] extracting -> {DST}")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DST)

    # the payload is eeg_full.tar, a tarball of one .tar.gz per subject
    outer = os.path.join(DST, "eeg_full.tar")
    if os.path.exists(outer) and not os.path.isdir(full):
        print("[eeg] unpacking eeg_full.tar")
        with tarfile.open(outer) as t:
            t.extractall(DST)

    n = len(os.listdir(full)) if os.path.isdir(full) else 0
    print(f"[eeg] done -> {full}  ({n} subject archives)")
    if n < 100:
        print("[eeg] WARNING: expected ~122 subject archives", file=sys.stderr)


if __name__ == "__main__":
    main()
