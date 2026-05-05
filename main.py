"""
End-to-end Diabetic Retinopathy + Macular Edema multi-output pipeline on IDRiD.

Requirements covered:
- Data loading from CSV labels and image folders
- Preprocessing: resize, normalization, CLAHE, Gaussian blur
- Augmentation: flip, rotation, zoom
- Transfer learning backbone (ResNet50 or VGG16)
- Multi-output model:
  - DR severity (0-4)
  - Macular edema risk (0-2)
- Training, validation, evaluation, confusion matrices, precision/recall/F1
- Training curves and sample predictions
- Optional Grad-CAM visualization
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence, to_categorical


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)


@dataclass
class Config:
    dataset_root: str = "IDRiD_dataset"
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 16
    epochs: int = 25
    learning_rate: float = 1e-4
    val_size: float = 0.2
    backbone: str = "resnet50"  # choices: resnet50, vgg16
    use_gradcam: bool = True
    output_dir: str = "outputs"
    seed: int = 42


def _find_existing_path(candidates: List[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"None of these paths exist: {[str(c) for c in candidates]}")


def resolve_dataset_paths(dataset_root: Path) -> Dict[str, Path]:
    """
    Resolve IDRiD paths robustly because folders can vary across mirrors.
    """
    disease_grading_root = dataset_root / "B. Disease Grading"
    train_csv = disease_grading_root / "2. Groundtruths" / "a. IDRiD_Disease Grading_Training Labels.csv"
    test_csv = disease_grading_root / "2. Groundtruths" / "b. IDRiD_Disease Grading_Testing Labels.csv"

    # Strictly use Disease Grading folders as requested.
    train_img_dir = disease_grading_root / "1. Original Images" / "a. Training Set"
    test_img_dir = disease_grading_root / "1. Original Images" / "b. Testing Set"

    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError("Disease grading CSV files not found in expected location.")
    if not train_img_dir.exists() or not test_img_dir.exists():
        raise FileNotFoundError("Disease grading image folders not found in expected location.")

    return {
        "train_csv": train_csv,
        "test_csv": test_csv,
        "train_img_dir": train_img_dir,
        "test_img_dir": test_img_dir,
    }


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    fixed = df.copy()
    fixed.columns = [c.strip() for c in fixed.columns]
    rename_map = {
        "Image name": "image_name",
        "Retinopathy grade": "dr_grade",
        "Risk of macular edema": "dme_risk",
    }
    fixed = fixed.rename(columns=rename_map)
    # Handle occasional trailing-space column name variants
    if "Risk of macular edema" not in df.columns and "Risk of macular edema " in df.columns:
        fixed = fixed.rename(columns={"Risk of macular edema": "dme_risk"})
    required = ["image_name", "dr_grade", "dme_risk"]
    missing = [c for c in required if c not in fixed.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")
    return fixed[required]


def build_image_map(image_dir: Path) -> Dict[str, Path]:
    image_map: Dict[str, Path] = {}
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for p in image_dir.iterdir():
        if p.is_file() and p.suffix.lower() in exts:
            image_map[p.stem] = p
    return image_map


def load_split_dataframe(csv_path: Path, image_dir: Path) -> pd.DataFrame:
    df = standardize_columns(pd.read_csv(csv_path))
    image_map = build_image_map(image_dir)

    paths: List[Optional[str]] = []
    for image_name in df["image_name"].astype(str):
        img_path = image_map.get(image_name)
        paths.append(str(img_path) if img_path else None)

    df["image_path"] = paths
    df = df.dropna(subset=["image_path"]).reset_index(drop=True)
    df["dr_grade"] = df["dr_grade"].astype(int)
    df["dme_risk"] = df["dme_risk"].astype(int)
    return df


def preprocess_retina_image(image_bgr: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    """
    Apply enhancement + resize + normalization.
    - CLAHE (contrast enhancement) on LAB-L channel
    - Gaussian blur (noise reduction)
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.GaussianBlur(image_rgb, (5, 5), 0)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

    resized = cv2.resize(enhanced, image_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


def apply_augmentation(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Augment image with random flip, rotation, and zoom.
    """
    x = image.copy()

    # Random horizontal/vertical flips
    if rng.random() < 0.5:
        x = np.fliplr(x)
    if rng.random() < 0.2:
        x = np.flipud(x)

    # Random rotation
    angle = rng.uniform(-20.0, 20.0)
    h, w = x.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    x = cv2.warpAffine(x, rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Random zoom (crop and resize back)
    zoom_factor = rng.uniform(0.9, 1.1)
    if zoom_factor > 1.0:
        new_h = int(h / zoom_factor)
        new_w = int(w / zoom_factor)
        top = (h - new_h) // 2
        left = (w - new_w) // 2
        x = x[top : top + new_h, left : left + new_w]
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    elif zoom_factor < 1.0:
        new_h = int(h * zoom_factor)
        new_w = int(w * zoom_factor)
        small = cv2.resize(x, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros_like(x)
        top = (h - new_h) // 2
        left = (w - new_w) // 2
        canvas[top : top + new_h, left : left + new_w] = small
        x = canvas

    return np.clip(x, 0.0, 1.0).astype(np.float32)


class MultiTaskDataGenerator(Sequence):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_size: Tuple[int, int],
        batch_size: int,
        n_dr: int,
        n_dme: int,
        augment: bool,
        shuffle: bool,
        seed: int = 42,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.image_size = image_size
        self.batch_size = batch_size
        self.n_dr = n_dr
        self.n_dme = n_dme
        self.augment = augment
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.df))
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(np.ceil(len(self.df) / self.batch_size))

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __getitem__(self, idx: int):
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        batch = self.df.iloc[batch_idx]

        images = []
        dr_labels = []
        dme_labels = []
        for _, row in batch.iterrows():
            image = cv2.imread(row["image_path"])
            if image is None:
                raise ValueError(f"Failed to read image: {row['image_path']}")
            image = preprocess_retina_image(image, self.image_size)
            if self.augment:
                image = apply_augmentation(image, self.rng)
            images.append(image)
            dr_labels.append(int(row["dr_grade"]))
            dme_labels.append(int(row["dme_risk"]))

        x = np.asarray(images, dtype=np.float32)
        y_dr = to_categorical(np.asarray(dr_labels), num_classes=self.n_dr)
        y_dme = to_categorical(np.asarray(dme_labels), num_classes=self.n_dme)
        return x, {"dr_output": y_dr, "dme_output": y_dme}


def build_multitask_model(
    image_size: Tuple[int, int], backbone_name: str, n_dr: int = 5, n_dme: int = 3
) -> Model:
    inputs = layers.Input(shape=(image_size[0], image_size[1], 3), name="retina_input")

    if backbone_name.lower() == "resnet50":
        backbone = ResNet50(weights="imagenet", include_top=False, input_tensor=inputs)
    elif backbone_name.lower() == "vgg16":
        backbone = VGG16(weights="imagenet", include_top=False, input_tensor=inputs)
    else:
        raise ValueError("Unsupported backbone. Use 'resnet50' or 'vgg16'.")

    backbone.trainable = False

    features = layers.GlobalAveragePooling2D(name="global_avg_pool")(backbone.output)
    features = layers.Dropout(0.4, name="shared_dropout")(features)
    features = layers.Dense(256, activation="relu", name="shared_dense")(features)

    dr_head = layers.Dropout(0.3, name="dr_dropout")(features)
    dr_head = layers.Dense(128, activation="relu", name="dr_dense")(dr_head)
    dr_output = layers.Dense(n_dr, activation="softmax", name="dr_output")(dr_head)

    dme_head = layers.Dropout(0.3, name="dme_dropout")(features)
    dme_head = layers.Dense(128, activation="relu", name="dme_dense")(dme_head)
    dme_output = layers.Dense(n_dme, activation="softmax", name="dme_output")(dme_head)

    model = Model(inputs=inputs, outputs=[dr_output, dme_output], name="idrid_multitask_model")
    return model


def compile_model(model: Model, learning_rate: float) -> None:
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss={
            "dr_output": "categorical_crossentropy",
            "dme_output": "categorical_crossentropy",
        },
        metrics={
            "dr_output": ["accuracy"],
            "dme_output": ["accuracy"],
        },
    )


def plot_training_curves(history: tf.keras.callbacks.History, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(history.history["dr_output_accuracy"], label="train")
    axes[0, 0].plot(history.history["val_dr_output_accuracy"], label="val")
    axes[0, 0].set_title("DR Accuracy")
    axes[0, 0].legend()

    axes[0, 1].plot(history.history["dme_output_accuracy"], label="train")
    axes[0, 1].plot(history.history["val_dme_output_accuracy"], label="val")
    axes[0, 1].set_title("DME Accuracy")
    axes[0, 1].legend()

    axes[1, 0].plot(history.history["dr_output_loss"], label="train")
    axes[1, 0].plot(history.history["val_dr_output_loss"], label="val")
    axes[1, 0].set_title("DR Loss")
    axes[1, 0].legend()

    axes[1, 1].plot(history.history["dme_output_loss"], label="train")
    axes[1, 1].plot(history.history["val_dme_output_loss"], label="val")
    axes[1, 1].set_title("DME Loss")
    axes[1, 1].legend()

    for ax in axes.ravel():
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def evaluate_and_report(
    model: Model,
    test_df: pd.DataFrame,
    image_size: Tuple[int, int],
    output_dir: Path,
) -> Dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)

    images = []
    y_dr_true = test_df["dr_grade"].to_numpy(dtype=int)
    y_dme_true = test_df["dme_risk"].to_numpy(dtype=int)
    for img_path in test_df["image_path"].tolist():
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Failed to read image: {img_path}")
        images.append(preprocess_retina_image(image, image_size))
    x_test = np.asarray(images, dtype=np.float32)

    dr_prob, dme_prob = model.predict(x_test, verbose=0)
    y_dr_pred = np.argmax(dr_prob, axis=1)
    y_dme_pred = np.argmax(dme_prob, axis=1)

    dr_acc = accuracy_score(y_dr_true, y_dr_pred)
    dme_acc = accuracy_score(y_dme_true, y_dme_pred)

    dr_cm = confusion_matrix(y_dr_true, y_dr_pred)
    dme_cm = confusion_matrix(y_dme_true, y_dme_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(dr_cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix - DR Severity")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_dr.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(dme_cm, annot=True, fmt="d", cmap="Greens")
    plt.title("Confusion Matrix - DME Risk")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_dme.png", dpi=150)
    plt.close()

    dr_report = classification_report(
        y_dr_true, y_dr_pred, labels=list(range(5)), target_names=[f"DR_{i}" for i in range(5)], zero_division=0
    )
    dme_report = classification_report(
        y_dme_true, y_dme_pred, labels=list(range(3)), target_names=[f"DME_{i}" for i in range(3)], zero_division=0
    )

    with open(output_dir / "classification_report_dr.txt", "w", encoding="utf-8") as f:
        f.write(dr_report)
    with open(output_dir / "classification_report_dme.txt", "w", encoding="utf-8") as f:
        f.write(dme_report)

    print("\nFinal Test Accuracy")
    print(f"DR Severity Accuracy      : {dr_acc:.4f}")
    print(f"Macular Edema Risk Accuracy: {dme_acc:.4f}")

    print("\nSample predictions vs actual (first 10 test samples):")
    for i in range(min(10, len(test_df))):
        image_name = test_df.iloc[i]["image_name"]
        print(
            f"{image_name} | DR: pred={y_dr_pred[i]} true={y_dr_true[i]} | "
            f"DME: pred={y_dme_pred[i]} true={y_dme_true[i]}"
        )

    return {
        "dr_acc": dr_acc,
        "dme_acc": dme_acc,
        "x_test": x_test,
        "y_dr_pred": y_dr_pred,
        "y_dme_pred": y_dme_pred,
    }


def export_features_per_image(
    dataframe: pd.DataFrame,
    output_dir: Path,
    split_name: str,
) -> None:
    """
    Save lesion-oriented feature maps as images for each retinal input.
    The 4 saved maps are clinically interpretable proxies:
    - Microaneurysms
    - Hemorrhages
    - Hard Exudates
    - Soft Exudates
    """
    feature_dir = output_dir / "extracted_features_images" / split_name
    feature_dir.mkdir(parents=True, exist_ok=True)
    lesion_names = ["Microaneurysms", "Haemorrhages", "Hard_Exudates", "Soft_Exudates"]
    for lesion in lesion_names:
        (feature_dir / lesion).mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []

    def lesion_masks_from_image(image_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        green = rgb[:, :, 1]

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        green_eq = clahe.apply(green)
        gray_eq = clahe.apply(gray)

        # Dark tiny lesions
        ma_blackhat = cv2.morphologyEx(green_eq, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        _, ma_mask = cv2.threshold(ma_blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Dark larger lesions
        he_blackhat = cv2.morphologyEx(green_eq, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        _, he_mask = cv2.threshold(he_blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Bright sharp lesions
        hard_tophat = cv2.morphologyEx(gray_eq, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        _, hard_mask = cv2.threshold(hard_tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Bright diffuse lesions
        blur = cv2.GaussianBlur(gray_eq, (21, 21), 0)
        soft_resp = cv2.subtract(gray_eq, blur)
        _, soft_mask = cv2.threshold(soft_resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        return {
            "Microaneurysms": ma_mask,
            "Haemorrhages": he_mask,
            "Hard_Exudates": hard_mask,
            "Soft_Exudates": soft_mask,
        }

    for _, row in dataframe.iterrows():
        img_path = str(row["image_path"])
        image_name = str(row["image_name"])
        image = cv2.imread(img_path)
        if image is None:
            continue

        safe_name = image_name.replace(" ", "_")
        masks = lesion_masks_from_image(image)
        for lesion, mask in masks.items():
            cv2.imwrite(str(feature_dir / lesion / f"{safe_name}.png"), mask)

        records.append(
            {
                "image_name": image_name,
                "image_path": img_path,
                "dr_grade": int(row["dr_grade"]),
                "dme_risk": int(row["dme_risk"]),
            }
        )

    manifest = pd.DataFrame(records)
    manifest.to_csv(output_dir / f"labels_used_{split_name}.csv", index=False)
    print(f"Saved lesion feature images for {len(records)} images to: {feature_dir}")


def cleanup_legacy_outputs(output_dir: Path) -> None:
    """
    Remove old outputs that are no longer needed in the final workflow.
    """
    legacy_files = [
        output_dir / "extracted_features.csv",
        output_dir / "dr_grading_confusion_matrix.png",
        output_dir / "macular_edema_risk_confusion_matrix.png",
        output_dir / "feature_manifest_train.csv",
        output_dir / "feature_manifest_test.csv",
        output_dir / "best_model.keras",
    ]
    legacy_dirs = [
        output_dir / "extracted_features_per_image",
    ]

    for fp in legacy_files:
        if fp.exists():
            fp.unlink()
    for dp in legacy_dirs:
        if dp.exists():
            for root, dirs, files in os.walk(dp, topdown=False):
                for name in files:
                    Path(root, name).unlink()
                for name in dirs:
                    Path(root, name).rmdir()
            dp.rmdir()


def make_gradcam(
    model: Model,
    image_tensor: np.ndarray,
    output_index: int,
    class_index: int,
    conv_layer_name: Optional[str] = None,
) -> np.ndarray:
    """
    Compute Grad-CAM heatmap for one output head.
    output_index: 0 for DR head, 1 for DME head
    """
    if conv_layer_name is None:
        # Pick last 4D layer from the model
        conv_layer_name = None
        for layer in reversed(model.layers):
            if len(layer.output.shape) == 4:
                conv_layer_name = layer.name
                break
        if conv_layer_name is None:
            raise ValueError("No 4D convolutional layer found for Grad-CAM.")

    conv_layer = model.get_layer(conv_layer_name)
    grad_model = Model(inputs=model.inputs, outputs=[conv_layer.output, model.outputs[output_index]])

    with tf.GradientTape() as tape:
        conv_output, preds = grad_model(image_tensor)
        class_channel = preds[:, class_index]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def save_gradcam_visuals(
    model: Model,
    sample_image: np.ndarray,
    pred_dr: int,
    pred_dme: int,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_batch = np.expand_dims(sample_image, axis=0)

    dr_heatmap = make_gradcam(model, image_batch, output_index=0, class_index=int(pred_dr))
    dme_heatmap = make_gradcam(model, image_batch, output_index=1, class_index=int(pred_dme))

    def overlay_heatmap(base_img: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
        heatmap_resized = cv2.resize(heatmap, (base_img.shape[1], base_img.shape[0]))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        base_bgr = cv2.cvtColor((base_img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        overlaid = cv2.addWeighted(base_bgr, 0.6, heatmap_color, 0.4, 0)
        return cv2.cvtColor(overlaid, cv2.COLOR_BGR2RGB)

    dr_overlay = overlay_heatmap(sample_image, dr_heatmap)
    dme_overlay = overlay_heatmap(sample_image, dme_heatmap)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(sample_image)
    plt.title("Input Retina")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(dr_overlay)
    plt.title(f"Grad-CAM DR (class {pred_dr})")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(dme_overlay)
    plt.title(f"Grad-CAM DME (class {pred_dme})")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "gradcam_sample.png", dpi=150, bbox_inches="tight")
    plt.close()


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="IDRiD multi-output DR + DME training pipeline")
    parser.add_argument("--dataset_root", type=str, default="IDRiD_dataset")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--backbone", type=str, choices=["resnet50", "vgg16"], default="resnet50")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_gradcam", action="store_true")
    args = parser.parse_args()

    return Config(
        dataset_root=args.dataset_root,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        val_size=args.val_size,
        backbone=args.backbone,
        use_gradcam=not args.no_gradcam,
        output_dir=args.output_dir,
        seed=args.seed,
    )


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = Path(cfg.dataset_root)
    paths = resolve_dataset_paths(dataset_root)

    print("Loading labels and mapping images...")
    train_df = load_split_dataframe(paths["train_csv"], paths["train_img_dir"])
    test_df = load_split_dataframe(paths["test_csv"], paths["test_img_dir"])
    print(f"Train samples mapped: {len(train_df)}")
    print(f"Test samples mapped : {len(test_df)}")

    # Stratify primarily on DR grade; this preserves class balance reasonably for DR head.
    train_part, val_part = train_test_split(
        train_df,
        test_size=cfg.val_size,
        random_state=cfg.seed,
        stratify=train_df["dr_grade"],
    )

    print(f"Train split: {len(train_part)}")
    print(f"Val split  : {len(val_part)}")

    train_gen = MultiTaskDataGenerator(
        dataframe=train_part,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        n_dr=5,
        n_dme=3,
        augment=True,
        shuffle=True,
        seed=cfg.seed,
    )
    val_gen = MultiTaskDataGenerator(
        dataframe=val_part,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        n_dr=5,
        n_dme=3,
        augment=False,
        shuffle=False,
        seed=cfg.seed,
    )

    print(f"Building model with backbone: {cfg.backbone}")
    model = build_multitask_model(cfg.image_size, cfg.backbone, n_dr=5, n_dme=3)
    compile_model(model, cfg.learning_rate)
    model.summary()

    # Calculate class weights for DR to handle imbalance
    dr_class_weights = compute_class_weight(
        'balanced',
        classes=np.array([0, 1, 2, 3, 4]),
        y=train_part["dr_grade"].values
    )
    dr_class_weights_dict = {i: float(weight) for i, weight in enumerate(dr_class_weights)}
    
    # Calculate class weights for DME to handle imbalance
    dme_class_weights = compute_class_weight(
        'balanced',
        classes=np.array([0, 1, 2]),
        y=train_part["dme_risk"].values
    )
    dme_class_weights_dict = {i: float(weight) for i, weight in enumerate(dme_class_weights)}
    
    print(f"DR Class Weights: {dr_class_weights_dict}")
    print(f"DME Class Weights: {dme_class_weights_dict}")

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7),
    ]

    # Prepare class weights for training (need to match generator output format)
    class_weights = {
        "dr_output": dr_class_weights_dict,
        "dme_output": dme_class_weights_dict,
    }

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=cfg.epochs,
        callbacks=callbacks,
        verbose=1,
        class_weight=class_weights,
    )
    model.save(output_dir / "idrid_multitask_model.keras")

    plot_training_curves(history, output_dir)
    eval_results = evaluate_and_report(model, test_df, cfg.image_size, output_dir)
    export_features_per_image(train_df, output_dir, split_name="train")
    export_features_per_image(test_df, output_dir, split_name="test")
    cleanup_legacy_outputs(output_dir)

    if cfg.use_gradcam and len(eval_results["x_test"]) > 0:
        sample_idx = 0
        save_gradcam_visuals(
            model=model,
            sample_image=eval_results["x_test"][sample_idx],
            pred_dr=int(eval_results["y_dr_pred"][sample_idx]),
            pred_dme=int(eval_results["y_dme_pred"][sample_idx]),
            output_dir=output_dir,
        )
        print(f"Grad-CAM saved at: {output_dir / 'gradcam_sample.png'}")

    print("\nArtifacts saved in:", output_dir.resolve())
    print("- idrid_multitask_model.keras")
    print("- training_curves.png")
    print("- confusion_matrix_dr.png")
    print("- confusion_matrix_dme.png")
    print("- classification_report_dr.txt")
    print("- classification_report_dme.txt")
    print("- extracted_features_images/train/<lesion>/*.png")
    print("- extracted_features_images/test/<lesion>/*.png")
    print("- labels_used_train.csv")
    print("- labels_used_test.csv")
    if cfg.use_gradcam:
        print("- gradcam_sample.png")


if __name__ == "__main__":
    main()
