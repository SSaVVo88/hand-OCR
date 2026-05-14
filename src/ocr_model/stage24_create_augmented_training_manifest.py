"""
Helper script to create training manifests that combine original and augmented word images.

Usage:
    python src/ocr_model/stage24_create_augmented_training_manifest.py \
        data/words \
        data/augmented \
        data/words_manifests \
        data/augmented_manifests \
        output_manifest.json \
        --augmented-weight 0.8
"""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrainingSample:
    """Single training sample."""
    image_path: str
    label: str
    source_type: str  # "original" or "augmented"
    weight: float = 1.0


def create_augmented_training_manifest(
    original_words_dir: Path,
    augmented_words_dir: Path,
    original_manifests_dir: Optional[Path],
    augmented_manifests_dir: Optional[Path],
    output_manifest_path: Path,
    augmented_weight: float = 0.8,
    original_weight: float = 1.0,
    seed: int = 42,
):
    """
    Create training manifest combining original and augmented words.
    
    Args:
        original_words_dir: Directory with original word images
        augmented_words_dir: Directory with augmented word images
        original_manifests_dir: Optional directory with original image manifests
        augmented_manifests_dir: Optional directory with augmentation manifests
        output_manifest_path: Path to save combined training manifest
        augmented_weight: Weight for augmented samples during training (0.0-1.0)
        original_weight: Weight for original samples (default 1.0)
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)
    
    original_words_dir = Path(original_words_dir)
    augmented_words_dir = Path(augmented_words_dir)
    output_manifest_path = Path(output_manifest_path)
    
    samples = []
    
    # Load original images
    logger.info("Loading original word images...")
    original_images = sorted(original_words_dir.glob("*.png")) + sorted(original_words_dir.glob("*.jpg"))
    
    for img_path in original_images:
        samples.append({
            "image": str(img_path.relative_to(original_words_dir.parent.parent)),
            "label": img_path.stem,
            "source_type": "original",
            "weight": original_weight,
        })
    
    logger.info(f"Loaded {len(original_images)} original images")
    
    # Load augmented images
    logger.info("Loading augmented word images...")
    augmented_images = sorted(augmented_words_dir.glob("*.png")) + sorted(augmented_words_dir.glob("*.jpg"))
    
    for img_path in augmented_images:
        samples.append({
            "image": str(img_path.relative_to(augmented_words_dir.parent.parent)),
            "label": img_path.stem,
            "source_type": "augmented",
            "weight": augmented_weight,
        })
    
    logger.info(f"Loaded {len(augmented_images)} augmented images")
    
    # Shuffle samples
    np.random.shuffle(samples)
    
    # Create manifest
    manifest = {
        "total_samples": len(samples),
        "original_samples": len(original_images),
        "augmented_samples": len(augmented_images),
        "augmented_weight": augmented_weight,
        "original_weight": original_weight,
        "seed": seed,
        "samples": samples,
    }
    
    # Save manifest
    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    
    logger.info(f"Training manifest saved to {output_manifest_path}")
    logger.info(f"Total samples: {len(samples)} (original: {len(original_images)}, augmented: {len(augmented_images)})")
    logger.info(f"Augmentation multiplier: {len(augmented_images) / len(original_images):.1f}x")
    
    return manifest


def load_training_manifest(manifest_path: Path) -> dict:
    """Load training manifest from JSON."""
    with open(manifest_path, "r") as f:
        return json.load(f)


def split_manifest(manifest: dict, train_ratio: float = 0.8, seed: int = 42) -> tuple[dict, dict]:
    """
    Split manifest into train and validation sets.
    
    Returns:
        Tuple of (train_manifest, val_manifest)
    """
    np.random.seed(seed)
    
    samples = manifest["samples"]
    n_train = int(len(samples) * train_ratio)
    
    indices = np.random.permutation(len(samples))
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]
    
    train_samples = [samples[i] for i in train_indices]
    val_samples = [samples[i] for i in val_indices]
    
    train_manifest = {
        **manifest,
        "split": "train",
        "total_samples": len(train_samples),
        "samples": train_samples,
    }
    
    val_manifest = {
        **manifest,
        "split": "val",
        "total_samples": len(val_samples),
        "samples": val_samples,
    }
    
    return train_manifest, val_manifest


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create training manifest with augmented data")
    parser.add_argument("original_dir", type=Path, help="Directory with original word images")
    parser.add_argument("augmented_dir", type=Path, help="Directory with augmented word images")
    parser.add_argument("output_manifest", type=Path, help="Output training manifest path")
    parser.add_argument("--original-manifests", type=Path, default=None, help="Directory with original manifests")
    parser.add_argument("--augmented-manifests", type=Path, default=None, help="Directory with augmentation manifests")
    parser.add_argument("--augmented-weight", type=float, default=0.8, help="Weight for augmented samples (0.0-1.0)")
    parser.add_argument("--original-weight", type=float, default=1.0, help="Weight for original samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--split", type=float, default=None, help="Train/val split ratio (if specified, creates separate files)")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    manifest = create_augmented_training_manifest(
        args.original_dir,
        args.augmented_dir,
        args.original_manifests,
        args.augmented_manifests,
        args.output_manifest,
        augmented_weight=args.augmented_weight,
        original_weight=args.original_weight,
        seed=args.seed,
    )
    
    # Optionally split into train/val
    if args.split:
        train_manifest, val_manifest = split_manifest(manifest, train_ratio=args.split, seed=args.seed)
        
        train_path = args.output_manifest.parent / f"{args.output_manifest.stem}_train.json"
        val_path = args.output_manifest.parent / f"{args.output_manifest.stem}_val.json"
        
        with open(train_path, "w") as f:
            json.dump(train_manifest, f, indent=2)
        with open(val_path, "w") as f:
            json.dump(val_manifest, f, indent=2)
        
        logger.info(f"Train manifest: {train_path} ({len(train_manifest['samples'])} samples)")
        logger.info(f"Val manifest: {val_path} ({len(val_manifest['samples'])} samples)")
