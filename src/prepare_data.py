"""Adattisztítás és train / validation / test felosztás.

Lépések:
1. Minden kép beolvasása a data/raw alól, a sérült / nem olvasható képek kiszűrése.
2. Pontos duplikátumok (azonos MD5) eltávolítása.
3. Közel-duplikátumok csoportosítása perceptual hash-sel. A hash forgatás- és
   tükrözés-invariáns (a 8 elforgatott/tükrözött változat minimuma), mert a Kaggle
   datasetben sok kép ugyanannak a fotónak elforgatott, augmentált másolata.
   Ha ezek szétszóródnának a train és a test között, az adatszivárgás lenne.
4. Csoportos, rétegzett felosztás (StratifiedGroupKFold): egy csoport minden képe
   ugyanabba a halmazba kerül.
5. A saját fotók (data/own/<osztály>/) külön 'own_test' halmazt kapnak, ezeket
   semmilyen döntéshez nem használjuk, csak a végső értékeléshez.
6. Minden kép egységes, IMG_SIZE x IMG_SIZE méretű JPEG másolata a data/processed
   mappába kerül (EXIF-forgatás alkalmazva, RGB), így a tanítás gyorsabb és a
   telefonos fotók sem állnak oldalra.

Kimenet: data/splits.csv és results/data_report.md + ábra.

Futtatás:  python src/prepare_data.py [--hamming 2]
"""
import argparse
import hashlib
import re
import shutil
from pathlib import Path

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

from config import (CLASSES, DATA_DIR, IMG_SIZE, OWN_DIR, RAW_DIR, RESULTS_DIR, ROOT, SEED, SPLITS_CSV,
                    TEST_FRAC, VAL_FRAC, folder_to_class)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DIHEDRAL = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270,
            Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
            Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE]


def scan(root, own=False):
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        label = p.parent.name if own else folder_to_class(p.parent.name)
        if label not in CLASSES:
            continue
        rows.append({"path": p.relative_to(ROOT).as_posix(), "label": label, "source": "own" if own else "public"})
    return rows


def inspect(row):
    """Megnyitja a képet; visszaadja a méretet, MD5-öt és a forgatás-invariáns pHash-t."""
    p = ROOT / row["path"]
    try:
        raw = p.read_bytes()
        img = Image.open(p)
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as e:  # sérült fájl
        return {**row, "ok": False, "error": str(e)}
    w, h = img.size
    small = img.resize((64, 64))
    hashes = [int(str(imagehash.phash(small if t is None else small.transpose(t))), 16) for t in DIHEDRAL]
    return {**row, "ok": True, "width": w, "height": h,
            "md5": hashlib.md5(raw).hexdigest(), "phash": min(hashes)}


def save_processed(row):
    src = ROOT / row["path"]
    dst = DATA_DIR / "processed" / row["split"] / row["label"] / (Path(row["path"]).stem + f"_{row.name}.jpg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    img.save(dst, quality=92)
    return dst.relative_to(ROOT).as_posix()


AUG_PREFIX = re.compile(r"^((rotated_by_\d+|saltandpepper|vertical_flip|translation)_)+", re.IGNORECASE)


def base_photo(path):
    """A Kaggle-fájlnévből az eredeti fotó azonosítója.
    Pl. 'rotated_by_30_Screen Shot 2018-06-08 at 5.07.05 PM.png' -> 'screen shot 2018-06-08 at 5.07.05 pm'.
    A datasetben a képek nagy része ugyanannak a fotónak elforgatott (30/60 fok), zajosított,
    tükrözött vagy eltolt változata; ezeket a pHash 30/60 fokos forgatásnál nem ismeri fel."""
    stem = Path(path).stem
    return AUG_PREFIX.sub("", stem).strip().lower()


def merge_groups(groups, keys):
    """Két kép egy csoportba kerül, ha a pHash-csoportjuk VAGY az alapfotó-azonosítójuk közös."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g, k in zip(groups, keys):
        ra, rb = find(("g", g)), find(("k", k))
        if ra != rb:
            parent[rb] = ra
    roots = [find(("g", g)) for g in groups]
    ids = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


def group_near_duplicates(hashes, max_dist):
    """Union-find: két kép egy csoport, ha a pHash Hamming-távolsága <= max_dist."""
    n = len(hashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    h = np.array(hashes, dtype=np.uint64)
    hb = h.view(np.uint8).reshape(n, 8)
    chunk = 512
    for s in range(0, n, chunk):
        x = hb[s:s + chunk, None, :] ^ hb[None, :, :]           # (c, n, 8)
        dist = np.unpackbits(x, axis=2).sum(axis=2)             # Hamming-távolság
        ii, jj = np.nonzero(dist <= max_dist)
        for i, j in zip(ii + s, jj):
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def grouped_split(df):
    """~70/15/15 felosztás, csoportokat egyben tartva, osztályarányokat megőrizve."""
    df = df.copy()
    n_test = max(2, round(1 / TEST_FRAC))
    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=SEED)
    rest_idx, test_idx = next(sgkf.split(df, df["label"], df["group"]))
    df.loc[df.index[test_idx], "split"] = "test"
    rest = df.iloc[rest_idx]
    n_val = max(2, round((1 - TEST_FRAC) / VAL_FRAC))
    sgkf = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=SEED)
    tr_idx, va_idx = next(sgkf.split(rest, rest["label"], rest["group"]))
    df.loc[rest.index[tr_idx], "split"] = "train"
    df.loc[rest.index[va_idx], "split"] = "val"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamming", type=int, default=2, help="pHash távolság küszöb a közel-duplikátumokhoz")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    rows = scan(RAW_DIR) + (scan(OWN_DIR, own=True) if OWN_DIR.exists() else [])
    if not rows:
        raise SystemExit(f"Nem találtam képet itt: {RAW_DIR}. Futtasd előbb: python src/download_data.py")
    print(f"{len(rows)} kép beolvasása...")
    info = pd.DataFrame([inspect(r) for r in rows])

    report = ["# Adatkészlet riport", ""]
    bad = info[~info["ok"]]
    report.append(f"- Összes talált kép: {len(info)}")
    report.append(f"- Sérült / nem olvasható: {len(bad)}")
    df = info[info["ok"]].drop(columns=["ok", "error"], errors="ignore").reset_index(drop=True)

    # 1) pontos duplikátumok
    n_before = len(df)
    df = df.drop_duplicates(subset="md5", keep="first").reset_index(drop=True)
    report.append(f"- Pontos duplikátum (azonos MD5) eltávolítva: {n_before - len(df)}")

    pub = df[df["source"] == "public"].reset_index(drop=True)
    own = df[df["source"] == "own"].reset_index(drop=True)

    # 2) közel-duplikátum csoportok; vegyes címkéjű csoport = lehetséges hibás címke
    ph_groups = group_near_duplicates(pub["phash"].tolist(), args.hamming)
    report.append(f"- pHash-csoportok (forgatás-invariáns, távolság <= {args.hamming}): {len(set(ph_groups))} csoport")
    pub["base"] = pub["path"].map(base_photo)
    pub["group"] = merge_groups(ph_groups, pub["base"])
    report.append(f"- Különböző alapfotó a fájlnevek alapján: {pub['base'].nunique()} "
                  f"(átlagosan {len(pub) / pub['base'].nunique():.1f} változat fotónként: eredeti, 30/60 fokos forgatás, "
                  f"só-bors zaj, tükrözés, eltolás)")
    multi = pub.groupby("base")["label"].nunique()
    report.append(f"- Alapfotó több osztályban (hibás címke vagy névütközés): {(multi > 1).sum()}")
    sizes = pub["group"].value_counts()
    mixed = pub.groupby("group")["label"].nunique()
    report.append(f"- Végső csoportok (pHash + alapfotó): "
                  f"{len(sizes)} csoport {len(pub)} képből; legnagyobb csoport: {sizes.max()} kép; "
                  f"{(sizes > 1).sum()} csoportban van több kép")
    if sizes.max() > 0.05 * len(pub):
        report.append(f"  - FIGYELEM: a legnagyobb csoport az adat >5%-a; a láncolódás miatt valószínűleg "
                      f"különböző képek is összekerültek. Próbáld kisebb küszöbbel: --hamming {max(0, args.hamming - 2)}")
    report.append(f"- Vegyes címkéjű csoportok (lehetséges hibás címke): {(mixed > 1).sum()}")
    if (mixed > 1).any():
        sus = pub[pub["group"].isin(mixed[mixed > 1].index)].sort_values("group")
        sus[["path", "label", "group"]].to_csv(RESULTS_DIR / "suspicious_labels.csv", index=False)
        report.append("  - listájuk: results/suspicious_labels.csv (érdemes kézzel átnézni)")

    pub = grouped_split(pub)
    if len(own):
        own["group"] = -1 - np.arange(len(own))
        own["split"] = "own_test"

        # szivárgás-ellenőrzés: egy saját fotó se legyen közel-duplikátuma nyilvános képnek
        ph = np.array(pub["phash"].tolist(), dtype=np.uint64).view(np.uint8).reshape(-1, 8)
        oh = np.array(own["phash"].tolist(), dtype=np.uint64).view(np.uint8).reshape(-1, 8)
        dmin = np.unpackbits(oh[:, None, :] ^ ph[None, :, :], axis=2).sum(axis=2).min(axis=1)
        report.append(f"- Saját fotók: {len(own)}; ebből nyilvános kép közel-duplikátuma: {(dmin <= args.hamming).sum()}")

    out = pd.concat([pub, own], ignore_index=True)
    print("Egységes méretű másolatok mentése a data/processed mappába...")
    shutil.rmtree(DATA_DIR / "processed", ignore_errors=True)
    out["orig_path"] = out["path"]
    out["path"] = out.apply(save_processed, axis=1)
    out[["path", "orig_path", "label", "source", "split", "group", "width", "height"]].to_csv(SPLITS_CSV, index=False)

    tab = pd.crosstab(out["label"], out["split"]).reindex(CLASSES).fillna(0).astype(int)
    report += ["", "## Képek száma osztályonként és halmazonként", "", "```", tab.to_string(), "```", ""]
    report.append(f"- Képméretek (szélesség): medián {int(out['width'].median())} px, "
                  f"min {int(out['width'].min())}, max {int(out['width'].max())}")
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "data_report.md").write_text("\n".join(report), encoding="utf-8")

    tab.plot(kind="bar", figsize=(9, 4))
    plt.title("Osztályeloszlás halmazonként")
    plt.ylabel("képek száma")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=150)
    print("\n".join(report))
    print(f"\nMentve: {SPLITS_CSV}")


if __name__ == "__main__":
    main()
