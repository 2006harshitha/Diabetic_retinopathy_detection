"""
End-to-end Diabetic Retinopathy pipeline for IDRiD.

Features:
- Data loading from IDRiD disease grading CSVs and image folders
- Preprocessing (resize, normalization, CLAHE, Gaussian blur)
- Augmentation (flip, rotation, zoom)
- Multi-output transfer learning model (DR grade + macular edema risk)
- Training + evaluation metrics + confusion matrices + sample predictions
- Optional Grad-CAM visualizations
"""

from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


@dataclass
class PipelineConfig:
    dataset_root: str = "IDRiD_dataset"
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 8
    epochs: int = 20
    val_size: float = 0.2
    learning_rate: float = 1e-4
    backbone: str = "resnet50"  # resnet50 or vgg16
    use_clahe: bool = True
    use_blur: bool = True
    run_gradcam: bool = True
    output_dir: str = "outputs"
    seed: int = 42


class IDRiDDataLoader:
    def __init__(self, dataset_root: str):
        self.root = Path(dataset_root)

        # Primary paths (as requested in prompt)
        self.seg_train_dir = self.root / "A. Segmentation" / "1. Original Images" / "a. Training Set"
        self.seg_test_dir = self.root / "A. Segmentation" / "1. Original Images" / "b. Testing Set"

        # Disease grading paths (official labels used for DR + edema targets)
        self.grading_train_dir = self.root / "B. Disease Grading" / "1. Original Images" / "a. Training Set"
        self.grading_test_dir = self.root / "B. Disease Grading" / "1. Original Images" / "b. Testing Set"
        self.gt_dir = self.root / "B. Disease Grading" / "2. Groundtruths"

    @staticmethod
    def _find_csv(gt_dir: Path, key: str) -> Path:
        matches = sorted([p for p in gt_dir.glob("*.csv") if key.lower() in p.name.lower()])
        if not matches:
            raise FileNotFoundError(f"Could not find CSV containing '{key}' in {gt_dir}")
        return matches[0]

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = {c: " ".join(c.strip().lower().split()) for c in df.columns}
        df = df.rename(columns=cleaned)
        col_map = {}
        for c in df.columns:
            if "image" in c and "name" in c:
                col_map[c] = "image_name"
            elif "retinopathy" in c and "grade" in c:
                col_map[c] = "dr_grade"
            elif "macular" in c and "edema" in c:
                col_map[c] = "dme_risk"
        df = df.rename(columns=col_map)
        required = {"image_name", "dr_grade", "dme_risk"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Missing expected columns: {missing}. CSV columns were: {list(df.columns)}")
        return df[["image_name", "dr_grade", "dme_risk"]]

    @staticmethod
    def _collect_images(directory: Path) -> Dict[str, Path]:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        files = [p for p in directory.glob("*") if p.suffix.lower() in exts and p.is_file()]
        return {p.stem: p for p in sorted(files)}

    def load_labels(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        train_csv = self._find_csv(self.gt_dir, "training")
        test_csv = self._find_csv(self.gt_dir, "testing")
        train_df = self._normalize_columns(pd.read_csv(train_csv))
        test_df = self._normalize_columns(pd.read_csv(test_csv))
        return train_df, test_df

    def build_splits(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        train_labels, test_labels = self.load_labels()

        # Prefer disease grading image folders for label alignment; fallback to segmentation.
        train_img_map = self._collect_images(self.grading_train_dir)
        test_img_map = self._collect_images(self.grading_test_dir)
        if len(train_img_map) == 0 or len(test_img_map) == 0:
            train_img_map = self._collect_images(self.seg_train_dir)
            test_img_map = self._collect_images(self.seg_test_dir)

        if len(train_img_map) == 0 or len(test_img_map) == 0:
            raise FileNotFoundError(
                "No images found in IDRiD train/test folders. "
                "Please extract image files under either:\n"
                "- B. Disease Grading/1. Original Images/a. Training Set and b. Testing Set\n"
                "- or A. Segmentation/1. Original Images/a. Training Set and b. Testing Set"
            )

        train_df = train_labels.copy()
        test_df = test_labels.copy()
        train_df["image_path"] = train_df["image_name"].map(lambda x: str(train_img_map.get(str(x), "")))
        test_df["image_path"] = test_df["image_name"].map(lambda x: str(test_img_map.get(str(x), "")))

        train_df = train_df[train_df["image_path"] != ""].reset_index(drop=True)
        test_df = test_df[test_df["image_path"] != ""].reset_index(drop=True)

        for df in (train_df, test_df):
            df["dr_grade"] = df["dr_grade"].astype(int)
            df["dme_risk"] = df["dme_risk"].astype(int)

        if train_df.empty or test_df.empty:
            raise RuntimeError("After matching labels to images, train or test set is empty.")

        return train_df, test_df


def preprocess_image_np(
    image_path: str,
    image_size: Tuple[int, int],
    use_clahe: bool,
    use_blur: bool,
) -> np.ndarray:
    if isinstance(image_path, bytes):
        image_path = image_path.decode("utf-8")
    elif isinstance(image_path, np.ndarray):
        # tf.numpy_function can pass scalar numpy arrays for strings.
        image_path = image_path.item()
        if isinstance(image_path, bytes):
            image_path = image_path.decode("utf-8")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if use_clahe:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_chan = clahe.apply(l_chan)
        image = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2RGB)

    if use_blur:
        image = cv2.GaussianBlur(image, (3, 3), 0)

    image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    return image


def build_augmenter() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )


def build_tf_dataset(
    df: pd.DataFrame,
    cfg: PipelineConfig,
    training: bool,
) -> tf.data.Dataset:
    image_paths = df["image_path"].values
    dr_labels = df["dr_grade"].values.astype(np.int32)
    edema_labels = df["dme_risk"].values.astype(np.int32)

    ds = tf.data.Dataset.from_tensor_slices((image_paths, dr_labels, edema_labels))

    if training:
        ds = ds.shuffle(buffer_size=len(df), seed=cfg.seed, reshuffle_each_iteration=True)

    def _map_fn(path, dr, edema):
        img = tf.numpy_function(
            preprocess_image_np,
            [path, cfg.image_size, cfg.use_clahe, cfg.use_blur],
            Tout=tf.float32,
        )
        img.set_shape((cfg.image_size[1], cfg.image_size[0], 3))
        targets = {"dr_output": dr, "dme_output": edema}
        return img, targets

    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        augmenter = build_augmenter()
        ds = ds.map(
            lambda x, y: (augmenter(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(cfg: PipelineConfig) -> Model:
    input_tensor = layers.Input(shape=(cfg.image_size[1], cfg.image_size[0], 3), name="input_image")

    if cfg.backbone.lower() == "vgg16":
        base = VGG16(weights="imagenet", include_top=False, input_tensor=input_tensor)
        last_conv_name = "block5_conv3"
    else:
        base = ResNet50(weights="imagenet", include_top=False, input_tensor=input_tensor)
        last_conv_name = "conv5_block3_out"

    base.trainable = False

    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)

    dr_out = layers.Dense(5, activation="softmax", name="dr_output")(x)
    dme_out = layers.Dense(3, activation="softmax", name="dme_output")(x)

    model = Model(inputs=input_tensor, outputs=[dr_out, dme_out], name=f"idrid_{cfg.backbone.lower()}_multioutput")

    # Calculate class weights for DR to handle imbalance
    dr_class_weights = compute_class_weight(
        'balanced',
        classes=np.array([0, 1, 2, 3, 4]),
        y=train_df["dr_grade"].values
    )
    dr_class_weights_dict = {i: float(weight) for i, weight in enumerate(dr_class_weights)}
    
    # Calculate class weights for DME to handle imbalance
    dme_class_weights = compute_class_weight(
        'balanced',
        classes=np.array([0, 1, 2]),
        y=train_df["dme_risk"].values
    )
    dme_class_weights_dict = {i: float(weight) for i, weight in enumerate(dme_class_weights)}
    
    print(f"DR Class Weights: {dr_class_weights_dict}")
    print(f"DME Class Weights: {dme_class_weights_dict}")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss={
            "dr_output": "sparse_categorical_crossentropy",
            "dme_output": "sparse_categorical_crossentropy",
        },
        metrics={
            "dr_output": ["accuracy"],
            "dme_output": ["accuracy"],
        },
        loss_weights={
            "dr_output": 1.0,
            "dme_output": 1.0,
        },
    )

    model.last_conv_name = last_conv_name  # type: ignore[attr-defined]
    return model


def plot_history(history: tf.keras.callbacks.History, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history.history.get("dr_output_accuracy", []), label="Train")
    axes[0, 0].plot(history.history.get("val_dr_output_accuracy", []), label="Val")
    axes[0, 0].set_title("DR Accuracy")
    axes[0, 0].legend()

    axes[0, 1].plot(history.history.get("dme_output_accuracy", []), label="Train")
    axes[0, 1].plot(history.history.get("val_dme_output_accuracy", []), label="Val")
    axes[0, 1].set_title("DME Accuracy")
    axes[0, 1].legend()

    axes[1, 0].plot(history.history.get("loss", []), label="Train")
    axes[1, 0].plot(history.history.get("val_loss", []), label="Val")
    axes[1, 0].set_title("Total Loss")
    axes[1, 0].legend()

    axes[1, 1].plot(history.history.get("dr_output_loss", []), label="DR Loss")
    axes[1, 1].plot(history.history.get("dme_output_loss", []), label="DME Loss")
    axes[1, 1].set_title("Per-output Training Loss")
    axes[1, 1].legend()

    for ax in axes.ravel():
        ax.grid(alpha=0.3)
        ax.set_xlabel("Epoch")

    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_name: str,
    output_dir: Path,
    n_classes: int,
) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n{label_name} Metrics")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{label_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    if "DR" in label_name:
        save_name = "confusion_matrix_dr.png"
    elif "DME" in label_name or "Macular" in label_name:
        save_name = "confusion_matrix_dme.png"
    else:
        save_name = f"{label_name.lower().replace(' ', '_')}_confusion_matrix.png"
    plt.savefig(output_dir / save_name, dpi=300, bbox_inches="tight")
    plt.close()

    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def print_sample_predictions(
    test_df: pd.DataFrame,
    dr_pred: np.ndarray,
    dme_pred: np.ndarray,
    n: int = 10,
) -> None:
    print("\nSample predictions (Pred vs Actual)")
    print("-" * 80)
    show_n = min(n, len(test_df))
    for i in range(show_n):
        row = test_df.iloc[i]
        image_name = row["image_name"]
        print(
            f"{image_name:<12} | DR: {dr_pred[i]} vs {int(row['dr_grade'])} | "
            f"DME: {dme_pred[i]} vs {int(row['dme_risk'])}"
        )


def make_gradcam_heatmap(model: Model, image_tensor: tf.Tensor, output_idx: int) -> np.ndarray:
    last_conv_name = getattr(model, "last_conv_name", "conv5_block3_out")
    last_conv_layer = model.get_layer(last_conv_name)
    grad_model = Model([model.inputs], [last_conv_layer.output, model.outputs[output_idx]])

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(image_tensor)
        class_idx = tf.argmax(preds[0])
        class_score = preds[:, class_idx]

    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def save_gradcam_examples(
    model: Model,
    test_df: pd.DataFrame,
    cfg: PipelineConfig,
    output_dir: Path,
    max_images: int = 3,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    subset = test_df.head(max_images)

    for i, row in subset.iterrows():
        image_path = str(row["image_path"])
        rgb = preprocess_image_np(image_path, cfg.image_size, cfg.use_clahe, cfg.use_blur)
        input_tensor = tf.convert_to_tensor(np.expand_dims(rgb, axis=0), dtype=tf.float32)

        dr_heat = make_gradcam_heatmap(model, input_tensor, output_idx=0)
        dme_heat = make_gradcam_heatmap(model, input_tensor, output_idx=1)

        dr_heat = cv2.resize(dr_heat, cfg.image_size)
        dme_heat = cv2.resize(dme_heat, cfg.image_size)
        base_img = (rgb * 255).astype(np.uint8)

        def overlay(heat: np.ndarray) -> np.ndarray:
            heat_uint8 = np.uint8(255 * heat)
            cmap = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
            cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
            return cv2.addWeighted(base_img, 0.6, cmap, 0.4, 0)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].imshow(base_img)
        axes[0].set_title("Original")
        axes[0].axis("off")
        axes[1].imshow(overlay(dr_heat))
        axes[1].set_title("Grad-CAM DR")
        axes[1].axis("off")
        axes[2].imshow(overlay(dme_heat))
        axes[2].set_title("Grad-CAM DME")
        axes[2].axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / f"gradcam_{row['image_name']}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main(cfg: PipelineConfig) -> None:
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("IDRiD DIABETIC RETINOPATHY MULTI-OUTPUT PIPELINE")
    print("=" * 70)
    print(f"TensorFlow: {tf.__version__}")
    print(f"Dataset root: {cfg.dataset_root}")

    loader = IDRiDDataLoader(cfg.dataset_root)
    train_df, test_df = loader.build_splits()

    train_df, val_df = train_test_split(
        train_df,
        test_size=cfg.val_size,
        random_state=cfg.seed,
        stratify=train_df["dr_grade"].values,
    )

    print(f"Train samples: {len(train_df)}")
    print(f"Val samples  : {len(val_df)}")
    print(f"Test samples : {len(test_df)}")

    train_ds = build_tf_dataset(train_df, cfg, training=True)
    val_ds = build_tf_dataset(val_df, cfg, training=False)
    test_ds = build_tf_dataset(test_df, cfg, training=False)

    model = build_model(cfg)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(
            filepath=str(out_dir / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # Prepare class weights for training
    class_weights = {
        "dr_output": dr_class_weights_dict,
        "dme_output": dme_class_weights_dict,
    }
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg.epochs,
        callbacks=callbacks,
        verbose=1,
        class_weight=class_weights,
    )

    plot_history(history, out_dir)

    print("\nEvaluating on testing dataset...")
    eval_dict = model.evaluate(test_ds, return_dict=True, verbose=1)
    print(f"Raw Keras evaluation: {eval_dict}")

    pred_dr_probs, pred_dme_probs = model.predict(test_ds, verbose=1)
    dr_pred = np.argmax(pred_dr_probs, axis=1)
    dme_pred = np.argmax(pred_dme_probs, axis=1)

    dr_true = test_df["dr_grade"].values
    dme_true = test_df["dme_risk"].values

    dr_metrics = evaluate_predictions(dr_true, dr_pred, "DR Grading", out_dir, n_classes=5)
    dme_metrics = evaluate_predictions(dme_true, dme_pred, "Macular Edema Risk", out_dir, n_classes=3)

    print_sample_predictions(test_df.reset_index(drop=True), dr_pred, dme_pred, n=10)

    print("\nExtracting deep CNN features (representing Microaneurysms, Hemorrhages, etc.)...")
    feature_extractor = Model(inputs=model.inputs, outputs=model.get_layer("gap").output)
    extracted_features = feature_extractor.predict(test_ds, verbose=1)
    
    features_df = pd.DataFrame(extracted_features)
    features_df.columns = [f"feature_{i}" for i in range(extracted_features.shape[1])]
    features_df.insert(0, "image_name", test_df["image_name"].values)
    features_df.insert(1, "dr_pred", dr_pred)
    features_df.insert(2, "dme_pred", dme_pred)
    
    features_csv_path = out_dir / "extracted_features.csv"
    features_df.to_csv(features_csv_path, index=False)
    print(f"\n✓ Successfully stored {extracted_features.shape[1]} extracted features for {len(test_df)} images to: {features_csv_path}")
    print("Sample of extracted features:")
    print(features_df.head(2).iloc[:, :8]) # Show just first 8 columns to keep it concise

    if cfg.run_gradcam:
        print("\nGenerating Grad-CAM visualizations...")
        save_gradcam_examples(model, test_df.reset_index(drop=True), cfg, out_dir / "gradcam")

    print("\n" + "=" * 70)
    print("FINAL ACCURACY")
    print(f"DR grading accuracy         : {dr_metrics['accuracy']:.4f}")
    print(f"Macular edema risk accuracy : {dme_metrics['accuracy']:.4f}")
    print("=" * 70)
    print(f"Outputs saved to: {out_dir.resolve()}")


def parse_args() -> PipelineConfig:
    parser = argparse.ArgumentParser(description="IDRiD DR + Macular Edema multi-output training pipeline")
    parser.add_argument("--dataset-root", type=str, default="IDRiD_dataset")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)  # Default to 1 for quick execution in testing
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["resnet50", "vgg16"])
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--no-blur", action="store_true")
    parser.add_argument("--no-gradcam", action="store_true")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    return PipelineConfig(
        dataset_root=args.dataset_root,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        epochs=args.epochs,
        val_size=args.val_size,
        learning_rate=args.lr,
        backbone=args.backbone,
        use_clahe=not args.no_clahe,
        use_blur=not args.no_blur,
        run_gradcam=not args.no_gradcam,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    config = parse_args()
    main(config)
