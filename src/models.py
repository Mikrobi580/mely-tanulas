"""Modellek: saját CNN és előre tanított hálók (transfer learning)."""
import keras
from keras import layers

from config import IMG_SIZE


def augmentation():
    """Data augmentation; csak tanítás közben aktív (Keras automatikusan kikapcsolja kiértékeléskor)."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.15, value_range=(0, 255)),
    ], name="augmentation")


def custom_cnn(num_classes, augment=True, batchnorm=True, dropout=0.4):
    """4 konvolúciós blokkból álló, nulláról tanított CNN."""
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augmentation()(inp) if augment else inp
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=not batchnorm,
                          kernel_initializer="he_normal")(x)
        if batchnorm:
            x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="custom_cnn")


BACKBONES = {
    # mindkettő 0..255 bemenetet vár, a skálázás a modellen belül történik
    "efficientnet": lambda w: keras.applications.EfficientNetB0(include_top=False, weights=w,
                                                                input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    "mobilenet": lambda w: keras.applications.MobileNetV3Small(include_top=False, weights=w,
                                                               input_shape=(IMG_SIZE, IMG_SIZE, 3),
                                                               include_preprocessing=True),
}


def transfer_model(num_classes, backbone="efficientnet", augment=True, dropout=0.3, pretrained=True):
    """Előre tanított háló + új osztályozó fej. Kezdetben a backbone teljesen be van fagyasztva
    (feature extraction); a fine-tuninghoz lásd unfreeze_top()."""
    base = BACKBONES[backbone]("imagenet" if pretrained else None)
    base.trainable = False
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augmentation()(inp) if augment else inp
    x = base(x, training=False)   # a BatchNorm rétegek inferencia módban maradnak fine-tuning alatt is
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inp, out, name=f"{backbone}_transfer")


def get_backbone(model):
    return next(l for l in model.layers if isinstance(l, keras.Model) and l.name != "augmentation")


def unfreeze_top(model, n_layers):
    """Fine-tuning: a backbone utolsó n_layers rétegét tanítható állapotba teszi (BatchNorm kivételével)."""
    base = get_backbone(model)
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
