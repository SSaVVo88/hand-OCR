"""
Helper script to merge original and augmented word training manifests.

Usage:
    python src/ocr_model/stage24_create_augmented_training_manifest.py \
        data/labels/word_train_manifest.csv \
        data/labels/word_train_manifest_augmented.csv \
        data/labels/word_train_manifest_merged.csv
"""

import csv
import logging
from pathlib import Path

import numpy as np


logger = logging.getLogger(__name__)


def _read_manifest_csv(path: Path, default_source: str) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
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

        rows: list[dict] = []
        for i, row in enumerate(reader, start=1):
            image_path = (row.get("image_path") or "").strip()
            transcription = (row.get("transcription") or "").strip()
            sample_id = (row.get("sample_id") or f"sample_{i}").strip()
            if not image_path or not transcription:
                continue
            rows.append(
                {
                    "sample_id": sample_id,
                    "image_path": image_path,
                    "transcription": transcription,
                    "source": (row.get("source") or default_source).strip(),
                }
            )
    return rows


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["sample_id", "image_path", "transcription", "source"],
            delimiter=",",
        )
        writer.writeheader()
        writer.writerows(rows)


def create_augmented_training_manifest(
    original_manifest: Path,
    augmented_manifest: Path,
    output_manifest_path: Path,
    seed: int = 42,
    shuffle: bool = True,
):
    np.random.seed(seed)

    original_rows = _read_manifest_csv(original_manifest, default_source="original")
    augmented_rows = _read_manifest_csv(augmented_manifest, default_source="augmented")

    samples = original_rows + augmented_rows
    if shuffle:
        np.random.shuffle(samples)

    _write_manifest(output_manifest_path, samples)

    logger.info(f"Merged manifest saved to {output_manifest_path}")
    logger.info(f"Total samples: {len(samples)} (original: {len(original_rows)}, augmented: {len(augmented_rows)})")

    return samples


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Merge original and augmented training manifests")
    parser.add_argument("original_manifest", type=Path, help="Original training manifest CSV")
    parser.add_argument("augmented_manifest", type=Path, help="Augmented training manifest CSV")
    parser.add_argument("output_manifest", type=Path, help="Output merged training manifest CSV")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-shuffle", action="store_true", help="Disable shuffling")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    create_augmented_training_manifest(
        args.original_manifest,
        args.augmented_manifest,
        args.output_manifest,
        seed=args.seed,
        shuffle=not args.no_shuffle,
    )
