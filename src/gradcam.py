"""Grad-CAM: hová néz a modell a döntésnél?

Futtatás:
  python src/gradcam.py --model efficientnet_finetune --split own_test --n 12
  python src/gradcam.py --model cnn --split test --errors      # csak a tévesztett képek
"""
import argparse

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

from config import CLASSES, IMG_SIZE, MODELS_DIR, RESULTS_DIR, ROOT, SEED
from datasets import load_split_df


def _feature_layer_index(model):
    """Az utolsó térbeli (4D kimenetű) réteg: transfer modellnél a backbone, saját CNN-nél az utolsó ReLU."""
    for i in range(len(model.layers) - 1, -1, -1):
        layer = model.layers[i]
        if layer.name == "augmentation" or isinstance(layer, keras.layers.InputLayer):
            continue
        if len(layer.output.shape) == 4 and not isinstance(layer, keras.layers.MaxPooling2D):
            return i
    raise ValueError("Nem található konvolúciós réteg")


def gradcam(model, img, class_idx=None):
    """img: (H, W, 3) 0..255. Visszaad: (hőtérkép 0..1 IMG_SIZE-ben, valószínűségek)."""
    # mindkét modelltípus lineáris rétegsor, ezért a rétegeket egyenként alkalmazzuk:
    # bemenet -> ... -> utolsó konvolúciós térkép (feat) -> ... -> valószínűségek
    i = _feature_layer_index(model)
    feat = tf.convert_to_tensor(img[None].astype("float32"))
    for layer in model.layers[:i + 1]:
        if not isinstance(layer, keras.layers.InputLayer):
            feat = layer(feat, training=False)
    with tf.GradientTape() as tape:
        tape.watch(feat)
        y = feat
        for layer in model.layers[i + 1:]:
            y = layer(y, training=False)
        probs = y
        if class_idx is None:
            class_idx = int(tf.argmax(probs[0]))
        score = probs[:, class_idx]
    grads = tape.gradient(score, feat)
    weights = tf.reduce_mean(grads, axis=(1, 2))                       # csatornánkénti fontosság
    cam = tf.nn.relu(tf.reduce_sum(feat * weights[:, None, None, :], axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)) / 255
    return cam, probs[0].numpy()


def overlay(img, cam, alpha=0.45):
    heat = cm.jet(cam)[..., :3] * 255
    return np.uint8((1 - alpha) * img + alpha * heat)


def load_img(path):
    return np.asarray(Image.open(ROOT / path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="models/<név>.keras")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--errors", action="store_true", help="csak a rosszul osztályozott képek")
    args = ap.parse_args()

    model = keras.models.load_model(MODELS_DIR / f"{args.model}.keras")
    df = load_split_df(args.split).sample(frac=1, random_state=SEED)
    picked = []
    for _, r in df.iterrows():
        img = load_img(r["path"])
        cam, probs = gradcam(model, img)
        pred = CLASSES[int(probs.argmax())]
        if args.errors and pred == r["label"]:
            continue
        picked.append((img, cam, r["label"], pred, probs.max()))
        if len(picked) >= args.n:
            break
    if not picked:
        print("Nincs megjeleníthető kép.")
        return
    cols = 4
    rows = int(np.ceil(len(picked) / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 5, rows * 2.7))
    axes = np.atleast_2d(axes)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
    for k, (img, cam, true, pred, conf) in enumerate(picked):
        r, c = divmod(k, cols)
        axes[r, 2 * c].imshow(np.uint8(img))
        axes[r, 2 * c].set_title(f"valós: {true}", fontsize=8)
        axes[r, 2 * c + 1].imshow(overlay(img, cam))
        axes[r, 2 * c + 1].set_title(f"jósolt: {pred} ({conf:.0%})", fontsize=8,
                                     color="green" if true == pred else "red")
    fig.tight_layout()
    out = RESULTS_DIR / "gradcam" / f"{args.model}_{args.split}{'_errors' if args.errors else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Mentve: {out}")


if __name__ == "__main__":
    main()
