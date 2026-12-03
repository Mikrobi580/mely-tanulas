"""Végső kiértékelés a test és a saját fotós (own_test) halmazon.

Csak a modellválasztás UTÁN futtasd. A test eredmények alapján már nem szabad
modellt vagy hiperparamétert módosítani.

Futtatás:
  python src/evaluate.py                                   # minden mentett modell
  python src/evaluate.py --models baseline cnn efficientnet_finetune
"""
import argparse

import joblib
import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from baseline import features
from config import CLASSES, CLASS_TO_IDX, MODELS_DIR, RESULTS_DIR, ROOT, is_rotten
from datasets import load_split_df, make_dataset


def predict(name, split):
    df = load_split_df(split)
    if name == "baseline":
        clf = joblib.load(MODELS_DIR / "baseline.joblib")
        X = np.stack([features(p) for p in df["path"]])
        probs = clf.predict_proba(X)
    else:
        model = keras.models.load_model(MODELS_DIR / f"{name}.keras")
        ds, _ = make_dataset(split)
        probs = model.predict(ds, verbose=0)
    return df, probs


def plot_confusion(y, p, title, out):
    cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, vmin=0, vmax=1)
    plt.xlabel("jósolt")
    plt.ylabel("valós")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()


def plot_errors(df, y, p, probs, out, n=16):
    """A legmagabiztosabb tévesztések: ezekből derül ki leginkább, mit tanult rosszul a modell."""
    wrong = np.where(y != p)[0]
    if len(wrong) == 0:
        return
    wrong = wrong[np.argsort(-probs[wrong].max(1))][:n]
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).flat, wrong):
        ax.imshow(Image.open(ROOT / df.loc[i, "path"]))
        ax.set_title(f"valós: {CLASSES[y[i]]}\njósolt: {CLASSES[p[i]]} ({probs[i].max():.0%})", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def metrics(y, p, probs):
    rot_true = np.array([is_rotten(CLASSES[i]) for i in y])
    rot_pred = np.array([is_rotten(CLASSES[i]) for i in p])
    m = {"accuracy": accuracy_score(y, p),
         "macro_precision": precision_score(y, p, average="macro", zero_division=0),
         "macro_recall": recall_score(y, p, average="macro", zero_division=0),
         "macro_f1": f1_score(y, p, average="macro", zero_division=0),
         # a gyakorlatban a fő kérdés: friss vagy romlott (a gyümölcsfaj tévesztése kevésbé súlyos)
         "fresh_vs_rotten_acc": accuracy_score(rot_true, rot_pred),
         "rotten_recall": recall_score(rot_true, rot_pred, zero_division=0),
         "rotten_precision": precision_score(rot_true, rot_pred, zero_division=0)}
    present = np.unique(y)
    if len(present) == len(CLASSES):
        m["roc_auc_ovr"] = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    return {k: round(float(v), 4) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--splits", nargs="*", default=["test", "own_test"])
    args = ap.parse_args()
    names = args.models or sorted([p.stem for p in MODELS_DIR.glob("*.keras")] +
                                  (["baseline"] if (MODELS_DIR / "baseline.joblib").exists() else []))
    all_splits = set(pd.read_csv(ROOT / "data" / "splits.csv")["split"])

    for split in args.splits:
        if split not in all_splits:
            print(f"[{split}] nincs ilyen halmaz (saját fotók még nincsenek?), kihagyva.")
            continue
        rows = []
        for name in names:
            df, probs = predict(name, split)
            y = df["label"].map(CLASS_TO_IDX).values
            p = probs.argmax(1)
            out = RESULTS_DIR / "eval" / split / name
            out.mkdir(parents=True, exist_ok=True)
            m = metrics(y, p, probs)
            rows.append({"name": name, "n": len(df), **m})
            (out / "classification_report.txt").write_text(
                classification_report(y, p, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
            plot_confusion(y, p, f"{name} — {split}", out / "confusion_matrix.png")
            plot_errors(df, y, p, probs, out / "worst_errors.png")
            pd.DataFrame({"path": df["path"], "true": df["label"], "pred": [CLASSES[i] for i in p],
                          "confidence": probs.max(1).round(4)}).to_csv(out / "predictions.csv", index=False)
            print(f"[{split}] {name}: {m}")
        summary = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
        summary.to_csv(RESULTS_DIR / f"summary_{split}.csv", index=False)
        print(f"\n=== {split} ===\n{summary.to_string(index=False)}\n")

    # nyilvános test vs saját fotók összevetése: mennyit romlik az általánosítás
    t, o = RESULTS_DIR / "summary_test.csv", RESULTS_DIR / "summary_own_test.csv"
    if t.exists() and o.exists():
        cmp = pd.read_csv(t)[["name", "macro_f1"]].merge(pd.read_csv(o)[["name", "macro_f1"]],
                                                          on="name", suffixes=("_test", "_own"))
        cmp["drop"] = (cmp["macro_f1_test"] - cmp["macro_f1_own"]).round(4)
        cmp.to_csv(RESULTS_DIR / "generalization_gap.csv", index=False)
        ax = cmp.set_index("name")[["macro_f1_test", "macro_f1_own"]].plot(kind="bar", figsize=(8, 4))
        ax.set_ylabel("macro F1")
        ax.set_title("Nyilvános test vs. saját fotók")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "generalization_gap.png", dpi=150)
        print(cmp.to_string(index=False))


if __name__ == "__main__":
    main()
