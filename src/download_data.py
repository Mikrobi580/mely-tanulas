"""A nyilvános dataset letöltése Kaggle-ről.

Előfeltétel: Kaggle API kulcs (kaggle.com -> Settings -> API -> Create New Token),
a kaggle.json a ~/.kaggle/ mappában, vagy KAGGLE_USERNAME / KAGGLE_KEY környezeti változók.

Futtatás:  python src/download_data.py
"""
import shutil
import subprocess
import zipfile

from config import RAW_DIR

DATASET = "sriramr/fruits-fresh-and-rotten-for-classification"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Letöltés: {DATASET} -> {RAW_DIR}")
    subprocess.run(
        [shutil.which("kaggle") or "kaggle", "datasets", "download", "-d", DATASET, "-p", str(RAW_DIR)],
        check=True,
    )
    for z in RAW_DIR.glob("*.zip"):
        print(f"Kicsomagolás: {z.name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(RAW_DIR)
        z.unlink()
    print("Kész. Következő lépés: python src/prepare_data.py")


if __name__ == "__main__":
    main()
