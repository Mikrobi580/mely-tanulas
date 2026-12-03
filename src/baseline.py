"""Egyszerű, nem mélytanulásos baseline: kézi jellemzők + logisztikus regresszió.

Jellemzők: HSV színhisztogram (a rothadás főleg szín- és foltváltozás) + HOG (alak, textúra).
Futtatás:  python src/baseline.py
"""
import time

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CLASS_TO_IDX, MODELS_DIR, RESULTS_DIR, ROOT
from datasets import load_split_df


def features(path):
    img = Image.open(ROOT / path).convert("RGB")
    hsv = np.asarray(img.convert("HSV").resize((64, 64)))
    hist, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(8, 4, 4), range=((0, 256),) * 3)
    hist = hist.ravel() / hist.sum()
    gray = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32) / 255
    h = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    return np.concatenate([hist, h])


def xy(split):
    df = load_split_df(split)
    X = np.stack([features(p) for p in df["path"]])
    y = df["label"].map(CLASS_TO_IDX).values
    return X, y, df


def main():
    t0 = time.time()
    Xtr, ytr, _ = xy("train")
    Xva, yva, _ = xy("val")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xva)
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(clf, MODELS_DIR / "baseline.joblib")
    row = {"name": "baseline", "model": "logreg(HSV+HOG)", "mode": "-", "optimizer": "lbfgs", "lr": "-",
           "augment": False, "batchnorm": "-", "class_weight": False, "epochs_run": "-",
           "params_total": int(clf[-1].coef_.size + clf[-1].intercept_.size),
           "train_time_s": round(time.time() - t0, 1),
           "val_accuracy": round(accuracy_score(yva, pred), 4),
           "val_macro_f1": round(f1_score(yva, pred, average="macro"), 4)}
    RESULTS_DIR.mkdir(exist_ok=True)
    exp = RESULTS_DIR / "experiments.csv"
    df = pd.read_csv(exp) if exp.exists() else pd.DataFrame()
    if len(df):
        df = df[df["name"] != "baseline"]
    pd.concat([df, pd.DataFrame([row])]).to_csv(exp, index=False)
    print(row)


if __name__ == "__main__":
    main()
