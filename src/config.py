"""Közös beállítások: útvonalak, osztályok, képméret, seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # ide kerül a Kaggle dataset kicsomagolva
OWN_DIR = DATA_DIR / "own"          # saját fotók: data/own/<osztály>/*.jpg
SPLITS_CSV = DATA_DIR / "splits.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

# 6 osztály: 3 gyümölcs x friss/romlott
CLASSES = [
    "fresh_apple", "fresh_banana", "fresh_orange",
    "rotten_apple", "rotten_banana", "rotten_orange",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42

# Felosztás aránya (a csoportos felosztás miatt csak közelítőleg teljesül)
VAL_FRAC = 0.15
TEST_FRAC = 0.15


def folder_to_class(name: str):
    """Kaggle mappanév (pl. 'freshapples', 'rottenbanana') -> egységes osztálynév."""
    n = name.lower()
    state = "fresh" if "fresh" in n else "rotten" if "rotten" in n else None
    fruit = next((f for f in ("apple", "banana", "orange") if f in n), None)
    if state and fruit:
        return f"{state}_{fruit}"
    return None


def is_rotten(class_name: str) -> bool:
    return class_name.startswith("rotten")
