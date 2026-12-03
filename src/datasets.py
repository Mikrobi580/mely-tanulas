"""tf.data betöltők a data/splits.csv alapján."""
import pandas as pd
import tensorflow as tf

from config import BATCH_SIZE, CLASS_TO_IDX, IMG_SIZE, ROOT, SEED, SPLITS_CSV


def load_split_df(split):
    df = pd.read_csv(SPLITS_CSV)
    return df[df["split"] == split].reset_index(drop=True)


def _load(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))   # a processed képek már ekkorák
    return tf.cast(img, tf.float32), label             # 0..255 tartomány, a modell skáláz


def make_dataset(split, shuffle=False, batch_size=BATCH_SIZE):
    df = load_split_df(split)
    paths = [str(ROOT / p) for p in df["path"]]
    labels = [CLASS_TO_IDX[c] for c in df["label"]]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), df
