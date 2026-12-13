import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix


SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description="Train a PlantVillage disease classifier.")
    parser.add_argument("--data-dir", default="plantvillage dataset/color")
    parser.add_argument("--output-dir", default="model")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--fine-tune-layers", type=int, default=40)
    return parser.parse_args()


def make_datasets(dataset_dir, image_size, batch_size):
    common = dict(
        validation_split=0.30,
        seed=SEED,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="categorical",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir, subset="training", **common
    )
    remaining_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir, subset="validation", **common
    )
    class_names = train_ds.class_names

    remaining_cardinality = remaining_ds.cardinality().numpy()
    val_batches = max(1, remaining_cardinality // 2)
    val_ds = remaining_ds.take(val_batches)
    test_ds = remaining_ds.skip(val_batches)
    return train_ds, val_ds, test_ds, class_names


def main():
    args = parse_args()
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Use --data-dir to point to the PlantVillage color directory."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, test_ds, class_names = make_datasets(
        data_dir, args.image_size, args.batch_size
    )
    num_classes = len(class_names)
    print(f"Found {num_classes} classes")

    with (output_dir / "class_names.json").open("w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.12),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )
    inputs = tf.keras.Input(shape=(args.image_size, args.image_size, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(args.image_size, args.image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)

    checkpoint = output_dir / "plant_disease.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
    ]

    print("\nPhase 1: training the classification head")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.head_epochs,
        callbacks=callbacks,
    )

    print("\nPhase 2: fine-tuning the top MobileNetV2 layers")
    base_model.trainable = True
    fine_tune_count = min(args.fine_tune_layers, len(base_model.layers))
    for layer in base_model.layers[:-fine_tune_count]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=args.fine_tune_learning_rate
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        callbacks=callbacks,
    )

    model.save(checkpoint)
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    print(f"\nTest accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    y_true = []
    y_pred = []
    for images, labels in test_ds:
        probabilities = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(probabilities, axis=1))

    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    print("\nConfusion matrix:")
    print(matrix)
    np.savetxt(output_dir / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_path = output_dir / "plant_disease.tflite"
    tflite_path.write_bytes(converter.convert())
    print(f"\nSaved Keras model: {checkpoint}")
    print(f"Saved TFLite model: {tflite_path}")


if __name__ == "__main__":
    main()
