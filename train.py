"""Train a new classifier on explicitly separated, labelled image folders."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from evaluate import summarize

LABELS = ["no_spill", "spill"]


def load_split(root, split):
    folder = root / split
    if {p.name for p in folder.iterdir() if p.is_dir()} != set(LABELS):
        raise ValueError(f"{folder} must contain exactly {LABELS}")
    ds = keras.utils.image_dataset_from_directory(
        folder, class_names=LABELS, image_size=(200, 200), batch_size=None,
        shuffle=False, label_mode="int"
    )
    counts = [sum(Path(p).relative_to(folder).parts[0] == name
                  for p in ds.file_paths) for name in LABELS]
    if min(counts) == 0:
        raise ValueError(f"Missing images for a class in {folder}")
    if split == "train":
        ds = ds.shuffle(min(sum(counts), 256), seed=101)
    return ds.batch(32), counts


def build_model():
    return keras.Sequential([
        keras.Input(shape=(200, 200, 3)),
        layers.Rescaling(1 / 255.0),
        layers.RandomFlip("horizontal"),
        layers.RandomZoom(0.2),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(2, activation="softmax"),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("runs/model"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    keras.utils.set_random_seed(101)
    train, counts = load_split(args.data, "train")
    validation, _ = load_split(args.data, "validation")
    test, _ = load_split(args.data, "test")
    args.output.mkdir(parents=True, exist_ok=False)
    model = build_model()
    model.compile(optimizer="sgd", loss="sparse_categorical_crossentropy")
    weights = {i: sum(counts) / (2 * n) for i, n in enumerate(counts)}
    model.fit(train, validation_data=validation, epochs=args.epochs,
              class_weight=weights, shuffle=False, callbacks=[
                  keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                restore_best_weights=True),
                  keras.callbacks.CSVLogger(str(args.output / "history.csv")),
              ])
    model.save(args.output / "model.keras")
    matrix = np.zeros((2, 2), dtype=int)
    for images, labels in test:
        predictions = np.argmax(model(images, training=False).numpy(), axis=1)
        np.add.at(matrix, (labels.numpy(), predictions), 1)
    results = {"labels": LABELS, **summarize(*matrix.ravel().tolist())}
    report = json.dumps(results, indent=2)
    (args.output / "test.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
