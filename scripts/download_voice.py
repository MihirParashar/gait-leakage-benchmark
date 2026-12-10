"""Download and extract the Oxford Parkinson's voice dataset (UCI 174) into
data/raw/pdvoice/ for the subject-level-label cross-domain check (Experiment 7).
Plain CSV; no credentials required."""
import os, sys, zipfile, urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")
DST = os.path.join(RAW, "pdvoice")
URL = "https://archive.ics.uci.edu/static/public/174/parkinsons.zip"


def main():
    data = os.path.join(DST, "parkinsons.data")
    if os.path.exists(data):
        print("[pdvoice] already extracted, skipping")
        return
    os.makedirs(DST, exist_ok=True)
    zp = os.path.join(RAW, "parkinsons.zip")
    if not os.path.exists(zp):
        print(f"[pdvoice] downloading {URL}")
        urllib.request.urlretrieve(URL, zp)
    with zipfile.ZipFile(zp) as z:
        z.extractall(DST)
    ok = os.path.exists(data)
    print(f"[pdvoice] done -> {data}" if ok else "[pdvoice] FAILED",
          file=sys.stdout if ok else sys.stderr)


if __name__ == "__main__":
    main()
