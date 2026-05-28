"""
Stage 2.4: Word Image Augmentation

Expands the word training dataset through data augmentation techniques:
- Random rotations
- Elastic deformations
- Noise injection
- Brightness/contrast adjustments
- Shearing and scaling
- Padding variations

Configuration is stored in JSON manifests alongside augmented images to track
which original image and parameters were used for reproducibility.

Usage:
    python src/ocr_model/stage24_augment_words.py \
        data/words \
        data/augmented \
        --train-manifest data/labels/word_train_manifest.csv \
        --output-manifest data/labels/word_train_manifest_augmented.csv \
        --manifests-dir data/augmented_manifests \
        --multiplier 5 \
        --seed 42
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
import random
import csv

import cv2
import numpy as np


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AugmentationConfig:
    """Configuration for word image augmentation."""
    
    # Rotation
    rotation_range: tuple[float, float] = (-15, 15)
    rotation_prob: float = 0.6
    
    # Elastic deformation
    elastic_alpha_range: tuple[float, float] = (30, 70)
    elastic_sigma: float = 3.0
    elastic_prob: float = 0.5
    
    # Noise
    noise_std: float = 10.0
    noise_prob: float = 0.4
    
    # Brightness/Contrast
    brightness_range: tuple[float, float] = (-30, 30)
    contrast_range: tuple[float, float] = (0.7, 1.3)
    brightness_contrast_prob: float = 0.5
    
    # Shear
    shear_range: tuple[float, float] = (-0.2, 0.2)
    shear_prob: float = 0.4
    
    # Scale
    scale_range: tuple[float, float] = (0.9, 1.1)
    scale_prob: float = 0.3
    
    # Gaussian blur
    blur_kernel_range: tuple[int, int] = (1, 3)
    blur_prob: float = 0.3
    
    multiplier: int = 5


@dataclass(slots=True)
class AugmentationRecord:
    """Record of augmentation applied to an image."""
    
    original_filename: str
    augmentation_index: int
    applied_transforms: list[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    seed: int = 0


def apply_rotation(image: np.ndarray, angle_range: tuple[float, float]) -> tuple[np.ndarray, str]:
    """Apply random rotation to image."""
    angle = np.random.uniform(angle_range[0], angle_range[1])
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return rotated, f"rotate({angle:.1f}°)"


def apply_elastic_deformation(image: np.ndarray, alpha_range: tuple[float, float], sigma: float) -> tuple[np.ndarray, str]:
    """Apply elastic deformation to image."""
    alpha = np.random.uniform(alpha_range[0], alpha_range[1])
    h, w = image.shape[:2]
    
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    
    # Generate random displacement fields
    dx = np.random.randn(h, w) * sigma
    dy = np.random.randn(h, w) * sigma
    
    # Apply Gaussian smoothing to displacements
    dx = cv2.GaussianBlur(dx, (5, 5), 0) * (alpha / 100.0)
    dy = cv2.GaussianBlur(dy, (5, 5), 0) * (alpha / 100.0)
    
    # Create coordinate map
    x_map = (x + dx).astype(np.float32)
    y_map = (y + dy).astype(np.float32)
    
    # Remap image
    deformed = cv2.remap(image, x_map, y_map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    
    return deformed, f"elastic(α={alpha:.1f})"


def apply_noise(image: np.ndarray, std: float) -> tuple[np.ndarray, str]:
    """Add Gaussian noise to image."""
    noise = np.random.normal(0, std, image.shape).astype(np.float32)
    noisy = cv2.add(image.astype(np.float32), noise)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy, f"noise(σ={std:.1f})"


def apply_brightness_contrast(image: np.ndarray, brightness_range: tuple[float, float], 
                              contrast_range: tuple[float, float]) -> tuple[np.ndarray, str]:
    """Apply brightness and contrast adjustments."""
    brightness = np.random.uniform(brightness_range[0], brightness_range[1])
    contrast = np.random.uniform(contrast_range[0], contrast_range[1])
    
    adjusted = cv2.convertScaleAbs(image.astype(np.float32), alpha=contrast, beta=brightness)
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    
    return adjusted, f"brightness_contrast(B={brightness:.1f},C={contrast:.2f})"


def apply_shear(image: np.ndarray, shear_range: tuple[float, float]) -> tuple[np.ndarray, str]:
    """Apply shear transformation."""
    shear_factor = np.random.uniform(shear_range[0], shear_range[1])
    h, w = image.shape[:2]
    
    pts1 = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
    pts2 = np.float32([[0, 0], [w - 1, shear_factor * (h - 1)], [0, h - 1]])
    
    mat = cv2.getAffineTransform(pts1, pts2)
    sheared = cv2.warpAffine(image, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    
    return sheared, f"shear({shear_factor:.2f})"


def apply_scale(image: np.ndarray, scale_range: tuple[float, float]) -> tuple[np.ndarray, str]:
    """Apply scaling with padding."""
    scale = np.random.uniform(scale_range[0], scale_range[1])
    h, w = image.shape[:2]
    
    new_h, new_w = int(h * scale), int(w * scale)
    scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Pad or crop back to original size
    if scale < 1.0:
        pad_h = (h - new_h) // 2
        pad_w = (w - new_w) // 2
        result = cv2.copyMakeBorder(scaled, pad_h, h - new_h - pad_h, pad_w, w - new_w - pad_w,
                                   cv2.BORDER_REPLICATE)
    else:
        crop_h = (new_h - h) // 2
        crop_w = (new_w - w) // 2
        result = scaled[crop_h:crop_h + h, crop_w:crop_w + w]
    
    return result, f"scale({scale:.2f})"


def apply_blur(image: np.ndarray, kernel_range: tuple[int, int]) -> tuple[np.ndarray, str]:
    """Apply Gaussian blur."""
    kernel_size = np.random.choice(range(kernel_range[0], kernel_range[1] + 1)) * 2 + 1
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    return blurred, f"blur(k={kernel_size})"


def augment_image(image: np.ndarray, config: AugmentationConfig) -> tuple[np.ndarray, list[str]]:
    """Apply random augmentations to image."""
    augmented = image.copy()
    transforms_applied = []
    
    # Rotation
    if np.random.random() < config.rotation_prob:
        augmented, transform = apply_rotation(augmented, config.rotation_range)
        transforms_applied.append(transform)
    
    # Elastic deformation
    if np.random.random() < config.elastic_prob:
        augmented, transform = apply_elastic_deformation(augmented, config.elastic_alpha_range, config.elastic_sigma)
        transforms_applied.append(transform)
    
    # Noise
    if np.random.random() < config.noise_prob:
        augmented, transform = apply_noise(augmented, config.noise_std)
        transforms_applied.append(transform)
    
    # Brightness/Contrast
    if np.random.random() < config.brightness_contrast_prob:
        augmented, transform = apply_brightness_contrast(augmented, config.brightness_range, config.contrast_range)
        transforms_applied.append(transform)
    
    # Shear
    if np.random.random() < config.shear_prob:
        augmented, transform = apply_shear(augmented, config.shear_range)
        transforms_applied.append(transform)
    
    # Scale
    if np.random.random() < config.scale_prob:
        augmented, transform = apply_scale(augmented, config.scale_range)
        transforms_applied.append(transform)
    
    # Blur
    if np.random.random() < config.blur_prob:
        augmented, transform = apply_blur(augmented, config.blur_kernel_range)
        transforms_applied.append(transform)
    
    return augmented, transforms_applied


def _read_manifest_samples(manifest_path: Path, min_transcription_length: int) -> list[dict]:
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        first = fh.readline()
        fh.seek(0)
        delimiter = "," if first.count(",") >= first.count(";") else ";"
        reader = csv.DictReader(fh, delimiter=delimiter)

        required = {"image_path", "transcription"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"Manifest must contain columns {sorted(required)}. "
                f"Found: {reader.fieldnames}"
            )

        samples: list[dict] = []
        for i, row in enumerate(reader, start=1):
            image_path = (row.get("image_path") or "").strip()
            transcription = (row.get("transcription") or "").strip()
            sample_id = (row.get("sample_id") or f"sample_{i}").strip()
            if not image_path or not transcription:
                continue
            if len(transcription) < min_transcription_length:
                continue
            samples.append(
                {
                    "sample_id": sample_id,
                    "image_path": image_path,
                    "transcription": transcription,
                }
            )
    return samples


def _write_augmented_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["sample_id", "image_path", "transcription", "source"],
            delimiter=",",
        )
        writer.writeheader()
        writer.writerows(rows)


def augment_dataset(
    words_dir: Path,
    output_dir: Path,
    manifests_dir: Path,
    config: AugmentationConfig,
    seed: int = 42,
    train_manifest: Path | None = None,
    output_manifest: Path | None = None,
    min_transcription_length: int = 1,
):
    """Augment word images in the dataset."""
    random.seed(seed)
    np.random.seed(seed)
    
    words_dir = Path(words_dir)
    output_dir = Path(output_dir)
    manifests_dir = Path(manifests_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_samples: list[dict] = []
    word_images: list[Path] = []
    if train_manifest is not None:
        manifest_samples = _read_manifest_samples(train_manifest, min_transcription_length)
        if not manifest_samples:
            logger.warning(f"No samples found in manifest {train_manifest}")
            return
        logger.info(f"Loaded {len(manifest_samples)} samples from {train_manifest}")
    else:
        word_images = sorted(words_dir.glob("*.png")) + sorted(words_dir.glob("*.jpg"))
        if not word_images:
            logger.warning(f"No word images found in {words_dir}")
            return
        logger.info(f"Found {len(word_images)} word images")
    
    augmentation_count = 0
    
    augmented_rows: list[dict] = []

    if manifest_samples:
        samples = manifest_samples
    else:
        samples = [
            {
                "sample_id": img_path.stem,
                "image_path": str(img_path.resolve()),
                "transcription": img_path.stem,
            }
            for img_path in word_images
        ]

    for sample in samples:
        word_path = Path(sample["image_path"])
        image = cv2.imread(str(word_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            logger.warning(f"Could not read {word_path}")
            continue

        stem = word_path.stem
        manifests = []
        
        for aug_idx in range(config.multiplier):
            # Generate augmented image
            aug_image, transforms = augment_image(image, config)
            
            # Save augmented image
            aug_filename = f"{stem}_aug_{aug_idx:03d}.png"
            aug_path = output_dir / aug_filename
            cv2.imwrite(str(aug_path), aug_image)

            augmented_rows.append(
                {
                    "sample_id": f"{sample['sample_id']}_aug_{aug_idx:03d}",
                    "image_path": str(aug_path.resolve()),
                    "transcription": sample["transcription"],
                    "source": "augmented",
                }
            )
            
            # Create record
            record = AugmentationRecord(
                original_filename=word_path.name,
                augmentation_index=aug_idx,
                applied_transforms=transforms,
                config=asdict(config),
                seed=seed,
            )
            manifests.append(record)
            augmentation_count += 1
        
        # Save manifest
        manifest_filename = f"{stem}_augmentations.json"
        manifest_path = manifests_dir / manifest_filename
        
        manifest_data = {
            "original_file": word_path.name,
            "augmentations": [
                {
                    "augmented_filename": f"{stem}_aug_{i:03d}.png",
                    "transforms": manifests[i].applied_transforms,
                    "seed": seed,
                }
                for i in range(len(manifests))
            ],
            "config": asdict(config),
        }
        
        with open(manifest_path, "w") as f:
            json.dump(manifest_data, f, indent=2)
        
        logger.info(f"Augmented {word_path.name}: {config.multiplier} variations created")
    
    logger.info(f"Augmentation complete: {augmentation_count} images generated")

    if output_manifest is not None:
        _write_augmented_manifest(output_manifest, augmented_rows)
        logger.info(f"Augmented manifest saved to {output_manifest}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Augment word images for training")
    parser.add_argument("words_dir", type=Path, help="Directory containing word images")
    parser.add_argument("output_dir", type=Path, help="Directory to save augmented images")
    parser.add_argument("--train-manifest", type=Path, default=None, help="Training manifest CSV with labels")
    parser.add_argument("--output-manifest", type=Path, default=None, help="Output augmented manifest CSV")
    parser.add_argument("--min-transcription-length", type=int, default=1)
    parser.add_argument("--manifests-dir", type=Path, default=None, help="Directory for augmentation manifests")
    parser.add_argument("--multiplier", type=int, default=5, help="Augmentation multiplier per image")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--rotation-range", type=float, nargs=2, default=[-15, 15], help="Rotation range in degrees")
    parser.add_argument("--elastic-alpha", type=float, nargs=2, default=[30, 70], help="Elastic deformation alpha range")
    parser.add_argument("--noise-std", type=float, default=10.0, help="Gaussian noise standard deviation")
    parser.add_argument("--brightness-range", type=float, nargs=2, default=[-30, 30], help="Brightness adjustment range")
    parser.add_argument("--contrast-range", type=float, nargs=2, default=[0.7, 1.3], help="Contrast adjustment range")
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    # Use output_dir for manifests if not specified
    manifests_dir = args.manifests_dir or args.output_dir.parent / f"{args.output_dir.name}_manifests"
    
    # Create config
    config = AugmentationConfig(
        rotation_range=tuple(args.rotation_range),
        elastic_alpha_range=tuple(args.elastic_alpha),
        noise_std=args.noise_std,
        brightness_range=tuple(args.brightness_range),
        contrast_range=tuple(args.contrast_range),
        multiplier=args.multiplier,
    )
    
    # Run augmentation
    augment_dataset(
        args.words_dir,
        args.output_dir,
        manifests_dir,
        config,
        seed=args.seed,
        train_manifest=args.train_manifest,
        output_manifest=args.output_manifest,
        min_transcription_length=args.min_transcription_length,
    )
