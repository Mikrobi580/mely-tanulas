"""A saját fotók kicsinyítése (hosszabbik oldal max 1024 px), helyben felülírva, EXIF-forgatással.

Futtatás:  python src/resize_own.py
"""
from PIL import Image, ImageOps

from config import OWN_DIR

MAX = 1024
for p in sorted(OWN_DIR.rglob("*")):
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        continue
    img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    if max(img.size) > MAX:
        img.thumbnail((MAX, MAX), Image.LANCZOS)
    out = p.with_suffix(".jpg")
    img.save(out, quality=90)
    if out != p:
        p.unlink()
    print(f"{out.relative_to(OWN_DIR)}  {img.size}")
