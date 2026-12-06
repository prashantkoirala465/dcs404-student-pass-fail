"""Download and freeze UCI Student Performance (#320) into data/raw/student_performance.csv."""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_PATH = PROJECT_ROOT / "data" / "raw" / "student_performance.csv"

ZIP_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
FALLBACK_CSV_URL = "https://archive.ics.uci.edu/static/public/320/data.csv"


def _extract_csvs_from_zip(zip_bytes: bytes) -> dict[str, bytes]:
    """Extract student-mat.csv and student-por.csv, handling UCI's nested student.zip."""
    found = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            lower = name.lower()
            if lower.endswith("student-mat.csv") or lower.endswith("student-por.csv"):
                found[Path(name).name] = zf.read(name)
            elif lower.endswith(".zip"):
                found.update(_extract_csvs_from_zip(zf.read(name)))
    return found


def download_dataset(force: bool = False) -> Path:
    TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
    if TARGET_PATH.exists() and not force:
        print(f"Dataset already frozen at {TARGET_PATH} ({TARGET_PATH.stat().st_size:,} bytes).")
        return TARGET_PATH

    print(f"Downloading UCI Student Performance (#320) from {ZIP_URL} ...")
    try:
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            zip_bytes = resp.read()

        csv_map = _extract_csvs_from_zip(zip_bytes)
        frames = []
        for filename, raw_bytes in sorted(csv_map.items()):
            df = pd.read_csv(io.BytesIO(raw_bytes), sep=";")
            df["subject"] = "math" if "mat" in filename else "portuguese"
            frames.append(df)

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            combined.to_csv(TARGET_PATH, index=False)
            print(f"Saved frozen dataset ({len(combined)} rows) to {TARGET_PATH}")
            return TARGET_PATH
    except Exception as err:
        print(f"ZIP download failed ({err}). Trying direct CSV fallback...")

    req = urllib.request.Request(FALLBACK_CSV_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        csv_bytes = resp.read()
    TARGET_PATH.write_bytes(csv_bytes)
    print(f"Saved fallback dataset to {TARGET_PATH} ({len(csv_bytes):,} bytes).")
    return TARGET_PATH


if __name__ == "__main__":
    download_dataset(force="--force" in sys.argv)
