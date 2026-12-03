"""Gradio demó: fotó feltöltése vagy webkamera -> friss / romlott + Grad-CAM.

Futtatás:  python app/app.py [--model efficientnet_finetune] [--share]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr
import keras
import numpy as np
from PIL import Image, ImageOps

from config import CLASSES, IMG_SIZE, MODELS_DIR, is_rotten
from gradcam import gradcam, overlay

HU = {"fresh_apple": "friss alma", "fresh_banana": "friss banán", "fresh_orange": "friss narancs",
      "rotten_apple": "romlott alma", "rotten_banana": "romlott banán", "rotten_orange": "romlott narancs"}
UNSURE = 0.6   # e alatti magabiztosságnál nem mondunk biztos ítéletet


def build(model_name):
    model = keras.models.load_model(MODELS_DIR / f"{model_name}.keras")

    def predict(pil):
        if pil is None:
            return None, None, ""
        img = np.asarray(ImageOps.exif_transpose(pil).convert("RGB").resize((IMG_SIZE, IMG_SIZE)),
                         dtype=np.float32)
        cam, probs = gradcam(model, img)
        best = int(probs.argmax())
        verdict = "ROMLOTT" if is_rotten(CLASSES[best]) else "FRISS"
        text = f"## {verdict} — {HU[CLASSES[best]]} ({probs[best]:.0%})"
        if probs[best] < UNSURE:
            text += "\n\nA modell bizonytalan. Lehet, hogy nem alma, banán vagy narancs van a képen, " \
                    "vagy határeset (enyhén foltos)."
        return {HU[c]: float(p) for c, p in zip(CLASSES, probs)}, Image.fromarray(overlay(img, cam)), text

    with gr.Blocks(title="Friss vagy romlott?") as demo:
        gr.Markdown(f"# Friss vagy romlott gyümölcs?\nModell: `{model_name}` · alma, banán, narancs")
        with gr.Row():
            inp = gr.Image(type="pil", sources=["upload", "webcam"], label="Fotó")
            with gr.Column():
                verdict = gr.Markdown()
                label = gr.Label(num_top_classes=3, label="Valószínűségek")
                cam = gr.Image(label="Grad-CAM: erre figyelt a modell")
        inp.change(predict, inp, [label, cam, verdict])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_finetune")
    ap.add_argument("--share", action="store_true", help="nyilvános link (pl. Colabból)")
    a = ap.parse_args()
    build(a.model).launch(share=a.share)
