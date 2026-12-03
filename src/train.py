"""Modellek tanítása. Csak a train és a val halmazt használja, a test halmazhoz nem nyúl.

Példák:
  python src/train.py --model cnn
  python src/train.py --model cnn --no-augment --name cnn_noaug          # augmentation hatása
  python src/train.py --model cnn --optimizer sgd --lr 0.01 --name cnn_sgd
  python src/train.py --model efficientnet --mode frozen                  # feature extraction
  python src/train.py --model efficientnet --mode finetune                # + fine-tuning
  python src/train.py --model mobilenet --mode finetune

Minden futás eredménye: models/<név>.keras, results/runs/<név>/ (history, görbék, beállítások),
és egy sor a results/experiments.csv-ben (validációs eredmények).
"""
import argparse
import json
import time

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from config import CLASSES, CLASS_TO_IDX, MODELS_DIR, RESULTS_DIR, SEED
from datasets import make_dataset
from models import custom_cnn, transfer_model, unfreeze_top


def make_optimizer(name, lr):
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    return keras.optimizers.Adam(learning_rate=lr)


def callbacks(args, log_path):
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
          keras.callbacks.CSVLogger(log_path, append=True)]
    if args.lr_schedule:
        cb.append(keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6))
    return cb


def plot_history(hist, out_png, title, ft_start=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, a in (("loss", ax[0]), ("accuracy", ax[1])):
        a.plot(hist[k], label="train")
        a.plot(hist[f"val_{k}"], label="validation")
        if ft_start is not None:
            a.axvline(ft_start - 0.5, color="gray", ls="--", label="fine-tuning kezdete")
        a.set_xlabel("epoch")
        a.set_title(k)
        a.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "efficientnet", "mobilenet"], default="cnn")
    ap.add_argument("--mode", choices=["frozen", "finetune"], default="finetune",
                    help="transfer modelleknél: csak fej tanítása, vagy utána fine-tuning is")
    ap.add_argument("--name", help="futás neve (alapértelmezés: modell_mód)")
    ap.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    ap.add_argument("--lr", type=float, default=None, help="learning rate (alap: cnn 1e-3, transfer fej 1e-3)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--ft-epochs", type=int, default=15)
    ap.add_argument("--ft-lr", type=float, default=1e-5)
    ap.add_argument("--unfreeze", type=int, default=40, help="fine-tuningnál ennyi felső réteg tanítható")
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-batchnorm", action="store_true", help="csak a saját CNN-nél")
    ap.add_argument("--class-weight", action="store_true", help="osztálysúlyozás kiegyensúlyozatlan adatra")
    ap.add_argument("--lr-schedule", action="store_true", help="ReduceLROnPlateau")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-pretrained", action="store_true", help="csak teszteléshez: ImageNet súlyok nélkül")
    args = ap.parse_args()

    keras.utils.set_random_seed(SEED)
    name = args.name or (args.model if args.model == "cnn" else f"{args.model}_{args.mode}")
    run_dir = RESULTS_DIR / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    log_path = run_dir / "history.csv"
    log_path.unlink(missing_ok=True)

    train_ds, train_df = make_dataset("train", shuffle=True, batch_size=args.batch_size)
    val_ds, val_df = make_dataset("val", batch_size=args.batch_size)
    print(f"train: {len(train_df)} kép, val: {len(val_df)} kép")

    cw = None
    if args.class_weight:
        y = train_df["label"].map(CLASS_TO_IDX).values
        w = compute_class_weight("balanced", classes=np.unique(y), y=y)
        cw = dict(zip(np.unique(y).tolist(), w.tolist()))

    lr = args.lr or 1e-3
    if args.model == "cnn":
        model = custom_cnn(len(CLASSES), augment=not args.no_augment, batchnorm=not args.no_batchnorm,
                           dropout=args.dropout if args.dropout is not None else 0.4)
    else:
        model = transfer_model(len(CLASSES), backbone=args.model, augment=not args.no_augment,
                               dropout=args.dropout if args.dropout is not None else 0.3,
                               pretrained=not args.no_pretrained)
    model.compile(optimizer=make_optimizer(args.optimizer, lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    trainable = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    total = model.count_params()
    print(f"Paraméterek: {total:,} összes, ebből tanítható: {trainable:,}")

    t0 = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                   callbacks=callbacks(args, log_path), class_weight=cw)
    ft_start = None
    if args.model != "cnn" and args.mode == "finetune":
        ft_start = len(h1.history["loss"])
        unfreeze_top(model, args.unfreeze)
        model.compile(optimizer=make_optimizer(args.optimizer, args.ft_lr),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        print(f"Fine-tuning: felső {args.unfreeze} réteg, lr={args.ft_lr}")
        model.fit(train_ds, validation_data=val_ds, epochs=ft_start + args.ft_epochs, initial_epoch=ft_start,
                  callbacks=callbacks(args, log_path), class_weight=cw)
    train_time = time.time() - t0

    model.save(MODELS_DIR / f"{name}.keras")
    hist = pd.read_csv(log_path)
    plot_history(hist, run_dir / "learning_curves.png", name, ft_start)

    # validációs értékelés (modellválasztáshoz ezt használjuk, nem a testet)
    y_true = val_df["label"].map(CLASS_TO_IDX).values
    y_pred = model.predict(val_ds, verbose=0).argmax(1)
    row = {"name": name, "model": args.model, "mode": args.mode if args.model != "cnn" else "-",
           "optimizer": args.optimizer, "lr": lr, "augment": not args.no_augment,
           "batchnorm": not args.no_batchnorm if args.model == "cnn" else "-",
           "class_weight": args.class_weight, "epochs_run": len(hist),
           "params_total": total, "train_time_s": round(train_time, 1),
           "val_accuracy": round(accuracy_score(y_true, y_pred), 4),
           "val_macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4)}
    (run_dir / "config.json").write_text(json.dumps({**vars(args), **row}, indent=2, default=str))
    exp = RESULTS_DIR / "experiments.csv"
    df = pd.read_csv(exp) if exp.exists() else pd.DataFrame()
    if len(df):
        df = df[df["name"] != name]
    pd.concat([df, pd.DataFrame([row])]).to_csv(exp, index=False)
    print(json.dumps(row, indent=2, default=str))


if __name__ == "__main__":
    main()
