"""Download and extract the UCI Human Activity Recognition Using Smartphones
dataset into data/raw/ucihar/ for the cross-domain audit (Experiment 6).

The UCI archive ships a double-zipped file: the outer zip contains
'UCI HAR Dataset.zip', which in turn contains the data. No credentials required.
"""
import os, sys, zipfile, urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")
DST = os.path.join(RAW, "ucihar")
URL = ("https://archive.ics.uci.edu/static/public/240/"
       "human+activity+recognition+using+smartphones.zip")


def main():
    base = os.path.join(DST, "UCI HAR Dataset")
    if os.path.isdir(base) and os.path.exists(os.path.join(base, "train", "X_train.txt")):
        print("[ucihar] already extracted, skipping")
        return
    os.makedirs(DST, exist_ok=True)
    outer = os.path.join(RAW, "ucihar_outer.zip")
    if not os.path.exists(outer):
        print(f"[ucihar] downloading {URL}")
        urllib.request.urlretrieve(URL, outer)
    print("[ucihar] extracting inner archive")
    with zipfile.ZipFile(outer) as z:
        z.extract("UCI HAR Dataset.zip", DST)
    with zipfile.ZipFile(os.path.join(DST, "UCI HAR Dataset.zip")) as z:
        z.extractall(DST)
    ok = os.path.exists(os.path.join(base, "train", "X_train.txt"))
    print(f"[ucihar] done -> {base}" if ok else "[ucihar] FAILED", file=sys.stderr if not ok else sys.stdout)


if __name__ == "__main__":
    main()
