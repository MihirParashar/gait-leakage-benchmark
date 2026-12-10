"""Download and extract the two open PhysioNet gait datasets into data/raw/.
No credentialed access is required. Cross-platform (urllib + zipfile)."""
import os, sys, zipfile, urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")
os.makedirs(RAW, exist_ok=True)

DATASETS = {
    "gaitndd": "https://physionet.org/static/published-projects/gaitndd/"
               "gait-in-neurodegenerative-disease-database-1.0.0.zip",
    "gaitpdb": "https://physionet.org/static/published-projects/gaitpdb/"
               "gait-in-parkinsons-disease-1.0.0.zip",
}


def _progress(block, bsize, total):
    if total > 0:
        pct = min(100, 100 * block * bsize / total)
        sys.stdout.write(f"\r    {pct:5.1f}%")
        sys.stdout.flush()


def main():
    for name, url in DATASETS.items():
        zpath = os.path.join(RAW, name + ".zip")
        dst = os.path.join(RAW, name)
        if os.path.isdir(dst) and os.listdir(dst):
            print(f"[{name}] already extracted, skipping")
            continue
        print(f"[{name}] downloading {url}")
        urllib.request.urlretrieve(url, zpath, _progress)
        print(f"\n[{name}] extracting -> {dst}")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(dst)
        print(f"[{name}] done")
    print("All datasets ready under data/raw/")


if __name__ == "__main__":
    main()
