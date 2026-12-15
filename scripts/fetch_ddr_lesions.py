"""Fetch DDR's lesion segmentation subset (757 images, 4 lesion masks each).

    .venv-train/Scripts/python.exe scripts/fetch_ddr_lesions.py

Source: the Kaggle copy mdfahimhabibalvee/ddr-lession-segmentation, one 640 MB
archive in DDR's official layout (train 383 / valid 149 / test 225; MA, HE, EX,
SE). It was checked against the larger DDR mirror the grader trains on: every
image present in both is byte-identical. Another copy (sunfish141) adds optic-
disc masks that the official release does not have; they are not used, since
nothing says how they were made.

Fetching single files from the 14 GB mirror instead was throttled by Kaggle to
a few files a minute, so this takes the archive whole.

The archive goes to `local-data/ddr-lesions-dl/` and is extracted, verified,
into `local-data/ddr-lesions/`. The archive is kept; delete it by hand once
the counts below check out.
"""

import sys
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
DATASET = "mdfahimhabibalvee/ddr-lession-segmentation"
ARCHIVE_DIR = ROOT / "local-data" / "ddr-lesions-dl"
DEST = ROOT / "local-data" / "ddr-lesions"
EXPECTED = {"train": 383, "valid": 149, "test": 225}
LABEL_DIR = {"train": "label", "valid": "segmentation label", "test": "label"}


def main() -> int:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive = ARCHIVE_DIR / "ddr-lession-segmentation.zip"
    if not archive.exists():
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(DATASET, path=str(ARCHIVE_DIR), quiet=False, unzip=False)
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            sys.exit(f"corrupt member in archive: {bad}")
        z.extractall(DEST)

    root = DEST / "lesion_segmentation"
    ok = True
    for split, n in EXPECTED.items():
        images = len(list((root / split / "image").glob("*.jpg")))
        masks = {c: len(list((root / split / LABEL_DIR[split] / c).glob("*.tif")))
                 for c in ("MA", "HE", "EX", "SE")}
        good = images == n and all(v == n for v in masks.values())
        ok &= good
        print(f"{split}: {images} images, masks {masks} {'ok' if good else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
