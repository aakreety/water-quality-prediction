"""Download the UCI Water Quality Prediction dataset (water_dataset.mat).

python -m src.download_data

Source: Zhao, L. (2019). Water Quality Prediction [Dataset]. UCI Machine Learning Repository.
https://archive.ics.uci.edu/dataset/733/water+quality+prediction-1 (CC BY 4.0)
"""

import argparse
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASET_PAGE = "https://archive.ics.uci.edu/dataset/733/water+quality+prediction-1"
DEFAULT_URLS = [
    "https://archive.ics.uci.edu/static/public/733/water+quality+prediction-1.zip",
    "https://archive.ics.uci.edu/static/public/733/water+quality+prediction.zip",
]
FILE_NAME = "water_dataset.mat"


def candidate_urls():
    """WATER_DATA_URL overrides the UCI links (useful for mirrors and tests)."""
    override = os.environ.get("WATER_DATA_URL")
    return [override] if override else DEFAULT_URLS


def extract_mat(payload: bytes, dest: Path) -> Path:
    """Accepts either the UCI zip or a raw .mat file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(io.BytesIO(payload)):
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            names = [n for n in zf.namelist()
                     if n.endswith(FILE_NAME) and not n.startswith("__MACOSX")]
            if not names:
                raise ValueError(f"{FILE_NAME} not found in the downloaded zip")
            dest.write_bytes(zf.read(names[0]))
    else:
        dest.write_bytes(payload)
    return dest


def download(dest="data/water_dataset.mat", force=False) -> Path:
    dest = Path(dest)
    if dest.exists() and not force:
        print(f"{dest} already exists")
        return dest

    errors = []
    for url in candidate_urls():
        try:
            print(f"Downloading {url} ...")
            with urllib.request.urlopen(url, timeout=60) as resp:
                payload = resp.read()
            extract_mat(payload, dest)
            print(f"Saved {dest} ({dest.stat().st_size / 1024:.0f} KB)")
            return dest
        except Exception as exc:  # try the next link
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "Could not download the dataset.\n  " + "\n  ".join(errors)
        + f"\nDownload it by hand from {DATASET_PAGE} and put {FILE_NAME} in {dest.parent}/"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", default="data/water_dataset.mat")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        download(args.dest, args.force)
    except RuntimeError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
