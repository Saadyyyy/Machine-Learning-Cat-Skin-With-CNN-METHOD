import os
import argparse
import json
from datetime import datetime

import numpy as np
import tensorflow as tf

# Konstanta untuk default jumlah epoch
DEFAULT_EPOCHS = 50


def parse_args():
    parser = argparse.ArgumentParser(description="Train CNN classifier for cat skin diseases")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/Users/laodesaady/Documents/project-butuhsolusi.com/MachineLearning/Jerry-stti/Program/CAT SKIN DISEASE/",
        help="Path ke folder dataset yang berisi subfolder kelas",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models",
        help="Folder untuk menyimpan model dan artefak training",
    )
    parser.add_argument("--image_size", type=int, default=224, help="Ukuran sisi gambar (H=W)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size untuk training")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Jumlah epoch untuk training")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate Adam")
    parser.add_argument(
        "--validation_split",
        type=float,
        default=0.2,
        help="Proporsi data untuk validation (0-1)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed untuk reproducibility")
    parser.add_argument(
        "--model_type",
        type=str,
        default="custom",
        choices=["custom", "mobilenetv2"],
        help="Jenis model yang digunakan",
    )
    parser.add_argument(
        "--augmentation",
        action="store_true",
        help="Aktifkan augmentasi data (flip/rotate/zoom/contrast)",
    )
    parser.add_argument(
        "--no-augmentation",
        dest="augmentation",
        action="store_false",
        help="Nonaktifkan augmentasi data",
    )
    parser.set_defaults(augmentation=True)
    parser.add_argument(
        "--class_weight",
        action="store_true",
        help="Gunakan class weights untuk menangani ketidakseimbangan kelas",
    )
    parser.add_argument(
        "--no-class_weight",
        dest="class_weight",
        action="store_false",
        help="Jangan gunakan class weights",
    )
    parser.set_defaults(class_weight=True)
    # Callback dan penjadwalan
    parser.add_argument(
        "--monitor_metric",
        type=str,
        default="val_accuracy",
        choices=["val_accuracy", "val_loss"],
        help="Metric untuk monitoring EarlyStopping/Checkpoint",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=15,
        help="Patience untuk EarlyStopping",
    )
    parser.add_argument(
        "--lr_schedule",
        action="store_true",
        help="Aktifkan ReduceLROnPlateau",
    )
    parser.add_argument(
        "--no-lr_schedule",
        dest="lr_schedule",
        action="store_false",
        help="Nonaktifkan ReduceLROnPlateau",
    )
    parser.set_defaults(lr_schedule=True)
    parser.add_argument(
        "--cache_dataset",
        action="store_true",
        help="Cache dataset (hati-hati penggunaan RAM)",
    )
    # Fine-tuning untuk MobileNetV2
    parser.add_argument(
        "--fine_tune",
        action="store_true",
        help="Aktifkan fine-tuning untuk MobileNetV2",
    )
    parser.add_argument(
        "--unfreeze_top_n",
        type=int,
        default=40,
        help="Jumlah layer teratas yang di-unfreeze saat fine-tuning",
    )
    parser.add_argument(
        "--freeze_bn",
        action="store_true",
        help="Bekukan BatchNorm saat fine-tuning",
    )
    parser.add_argument(
        "--no-freeze_bn",
        dest="freeze_bn",
        action="store_false",
        help="Jangan bekukan BatchNorm saat fine-tuning",
    )
    parser.set_defaults(freeze_bn=True)
    parser.add_argument(
        "--finetune_learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate untuk fine-tuning",
    )
    parser.add_argument(
        "--finetune_epochs",
        type=int,
        default=10,
        help="Epoch tambahan untuk fine-tuning",
    )
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=0.0,
        help="Nilai label smoothing untuk loss (mis. 0.1)",
    )
    return parser.parse_args()


def create_datasets(data_dir, image_size, batch_size, validation_split, seed, cache_dataset=False):
    """Buat train/val dataset.
    - Jika di dalam data_dir ada subfolder 'train' dan 'valid', gunakan itu.
    - Jika tidak, gunakan validation_split dari satu direktori dengan subfolder kelas.
    """
    train_dir = os.path.join(data_dir, "train")
    valid_dir = os.path.join(data_dir, "valid")

    if os.path.isdir(train_dir) and os.path.isdir(valid_dir):
        # Struktur dataset sudah dibagi
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            batch_size=batch_size,
            image_size=(image_size, image_size),
            seed=seed,
            shuffle=True,
            interpolation="bilinear",
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            valid_dir,
            labels="inferred",
            label_mode="int",
            batch_size=batch_size,
            image_size=(image_size, image_size),
            seed=seed,
            shuffle=False,
            interpolation="bilinear",
        )
        class_names = train_ds.class_names
        # Pastikan konsistensi kelas antara train dan valid
        if val_ds.class_names != class_names:
            print("Peringatan: class_names pada valid tidak identik dengan train.")
            print("Train classes:", class_names)
            print("Valid classes:", val_ds.class_names)
    else:
        # Struktur dataset tunggal, gunakan validation_split
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="int",
            batch_size=batch_size,
            image_size=(image_size, image_size),
            seed=seed,
            validation_split=validation_split,
            subset="training",
            interpolation="bilinear",
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="int",
            batch_size=batch_size,
            image_size=(image_size, image_size),
            seed=seed,
            validation_split=validation_split,
            subset="validation",
            interpolation="bilinear",
        )
        class_names = train_ds.class_names

    autotune = tf.data.AUTOTUNE
    # Opsional cache dataset untuk mempercepat I/O
    train_ds = train_ds.cache() if cache_dataset else train_ds
    val_ds = val_ds.cache() if cache_dataset else val_ds
    train_ds = train_ds.shuffle(1000).prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    return train_ds, val_ds, class_names


def build_model(model_type, input_shape, num_classes, augmentation, learning_rate, label_smoothing=0.0):
    inputs = tf.keras.Input(shape=input_shape)
    x = inputs

    if augmentation is not None:
        x = augmentation(x)

    if model_type == "mobilenetv2":
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=input_shape, name="mobilenetv2_base"
        )
        base.trainable = False
        x = base(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs, name="mobilenetv2_classifier")
    else:
        x = tf.keras.layers.Rescaling(1.0 / 255)(x)
        x = tf.keras.layers.Conv2D(32, 3, padding="same", activation=None)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)

        x = tf.keras.layers.Conv2D(64, 3, padding="same", activation=None)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)

        x = tf.keras.layers.Conv2D(128, 3, padding="same", activation=None)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)

        x = tf.keras.layers.Conv2D(256, 3, padding="same", activation=None)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs, name="custom_cnn_classifier")

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    # Kompatibilitas TF: tidak semua versi mendukung label_smoothing di SparseCategoricalCrossentropy
    try:
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(label_smoothing=label_smoothing)
    except TypeError:
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return (model, base) if model_type == "mobilenetv2" else (model, None)


def make_augmentation(image_size, enabled=True):
    if not enabled:
        return None
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
        ],
        name="augmentation",
    )


def compute_class_weights(train_ds, num_classes):
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, y in train_ds.unbatch():
        counts[int(y.numpy())] += 1
    total = counts.sum()
    class_weights = {}
    for i in range(num_classes):
        if counts[i] > 0:
            class_weights[i] = float(total) / (num_classes * float(counts[i]))
        else:
            class_weights[i] = 1.0
    return class_weights, counts


def save_confusion_matrix(model, val_ds, num_classes, out_path):
    y_true = []
    y_pred = []
    for x_batch, y_batch in val_ds:
        preds = model.predict(x_batch, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(y_batch.numpy())
    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=num_classes).numpy()
    np.savetxt(out_path, cm, fmt="%d", delimiter=",")
    return cm


def main():
    args = parse_args()

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"Data dir tidak ditemukan: {args.data_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    train_ds, val_ds, class_names = create_datasets(
        args.data_dir, args.image_size, args.batch_size, args.validation_split, args.seed, cache_dataset=args.cache_dataset
    )
    num_classes = len(class_names)

    augmentation = make_augmentation(args.image_size, enabled=args.augmentation)
    model, base_model = build_model(
        args.model_type,
        input_shape=(args.image_size, args.image_size, 3),
        num_classes=num_classes,
        augmentation=augmentation,
        learning_rate=args.learning_rate,
        label_smoothing=args.label_smoothing,
    )

    monitor_metric = args.monitor_metric
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor_metric, patience=args.early_stopping_patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(args.output_dir, f"{run_id}_best.keras"),
            monitor=monitor_metric,
            save_best_only=True,
            save_weights_only=False,
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(args.output_dir, f"{run_id}_log.csv")),
    ]
    if args.lr_schedule:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if monitor_metric != "val_loss" else monitor_metric,
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1,
            )
        )

    class_weights = None
    if args.class_weight:
        class_weights, counts = compute_class_weights(train_ds, num_classes)
        print("Class counts:", dict(zip(class_names, counts.tolist())))
        print("Class weights:", class_weights)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    # Fine-tuning opsional untuk MobileNetV2
    combined_history = {k: list(v) for k, v in history.history.items()}
    if args.fine_tune and base_model is not None:
        base_model.trainable = True
        unfreeze_top_n = int(args.unfreeze_top_n)
        for i, layer in enumerate(base_model.layers):
            if i < len(base_model.layers) - unfreeze_top_n:
                layer.trainable = False
            else:
                if args.freeze_bn and isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
                else:
                    layer.trainable = True

        try:
            ft_loss = tf.keras.losses.SparseCategoricalCrossentropy(label_smoothing=args.label_smoothing)
        except TypeError:
            ft_loss = tf.keras.losses.SparseCategoricalCrossentropy()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.finetune_learning_rate),
            loss=ft_loss,
            metrics=["accuracy"],
        )

        ft_callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=args.early_stopping_patience,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(args.output_dir, f"{run_id}_best.keras"),
                monitor=monitor_metric,
                save_best_only=True,
                save_weights_only=False,
            ),
        ]
        if args.lr_schedule:
            ft_callbacks.append(
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss" if monitor_metric != "val_loss" else monitor_metric,
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6,
                    verbose=1,
                )
            )

        history_ft = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=int(args.finetune_epochs),
            callbacks=ft_callbacks,
            class_weight=class_weights,
        )
        for k, v in history_ft.history.items():
            combined_history.setdefault(k, []).extend(list(v))

    final_model_path = os.path.join(args.output_dir, f"{run_id}_final.keras")
    model.save(final_model_path)

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"Validation — loss: {val_loss:.4f}, acc: {val_acc:.4f}")

    labels_path = os.path.join(args.output_dir, f"{run_id}_labels.json")
    with open(labels_path, "w") as f:
        json.dump({i: name for i, name in enumerate(class_names)}, f, indent=2)

    hist_path = os.path.join(args.output_dir, f"{run_id}_history.json")
    with open(hist_path, "w") as f:
        json.dump(combined_history, f, indent=2)

    cm_path = os.path.join(args.output_dir, f"{run_id}_confusion_matrix.csv")
    cm = save_confusion_matrix(model, val_ds, num_classes, cm_path)
    print("Confusion matrix disimpan ke:", cm_path)
    print(cm)

    print("Model final:", final_model_path)
    print("Model terbaik (checkpoint):", os.path.join(args.output_dir, f"{run_id}_best.keras"))
    print("Labels map:", labels_path)
    print("Training log:", os.path.join(args.output_dir, f"{run_id}_log.csv"))

    # Ekspor model terbaik ke nama tetap catskin.keras
    try:
        best_path = os.path.join(args.output_dir, f"{run_id}_best.keras")
        export_path = os.path.join(args.output_dir, "catskin.keras")
        if os.path.exists(best_path):
            best_model = tf.keras.models.load_model(best_path)
            best_model.save(export_path)
            print("Model diekspor ke:", export_path, "(berdasarkan val_accuracy terbaik)")
        else:
            # Fallback bila checkpoint terbaik tidak ada, simpan model saat ini
            model.save(export_path)
            print("Checkpoint terbaik tidak ditemukan. Mengekspor model saat ini ke:", export_path)
    except Exception as e:
        print("Gagal mengekspor ke catskin.keras:", e)


if __name__ == "__main__":
    main()