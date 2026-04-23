"""
Stage 2.3
Word Segmentation From Line Crops

This stage takes line crops, preferably normalized line images, and splits
them into word crops. The implementation uses a handwriting-friendly
connected-component approach:

1. Load a grayscale line crop.
2. Build a binary ink mask.
3. Remove tiny speckles.
4. Dilate horizontally to join letters that belong to the same word.
5. Extract connected components as candidate words.
6. Refine and save each word crop with metadata.

The output structure mirrors the line dataset:

- data/words/<line_parent>/<line_stem>/word_###.png
- optional JSON metadata per source line
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import json
import numpy as np


@dataclass(slots=True)
class WordSegmentationConfig:
    threshold_mode: str = "otsu"  # "otsu" or "adaptive"
    adaptive_block_size: int = 25
    adaptive_c: int = 12
    min_component_area: int = 12
    min_word_width: int = 32
    min_word_height: int = 18
    min_word_area: int = 300
    min_ink_ratio: float = 0.01
    horizontal_join_px: Optional[int] = 18
    horizontal_join_ratio: float = 0.16
    vertical_join_px: Optional[int] = 6
    vertical_join_ratio: float = 0.08
    pad_x: int = 12
    pad_y: int = 10
    output_grayscale: bool = True
    debug: bool = False


def _load_grayscale(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read line image: {path}")
    return image


def _binarize(gray: np.ndarray, config: WordSegmentationConfig) -> np.ndarray:
    if config.threshold_mode == "adaptive":
        block = config.adaptive_block_size
        if block % 2 == 0:
            block += 1
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            config.adaptive_c,
        )
    else:
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
    return binary


def _remove_small_components(binary: np.ndarray, config: WordSegmentationConfig) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= config.min_component_area:
            cleaned[labels == label] = 255
    return cleaned


def _join_components(binary: np.ndarray, config: WordSegmentationConfig) -> np.ndarray:
    h, _ = binary.shape
    join_x = config.horizontal_join_px or max(3, int(round(h * config.horizontal_join_ratio)))
    join_y = config.vertical_join_px or max(1, int(round(h * config.vertical_join_ratio)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (join_x, join_y))
    return cv2.dilate(binary, kernel, iterations=1)


def _component_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(cnt) for cnt in contours]
    return sorted(boxes, key=lambda box: box[0])


def _refine_box(original_binary: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = box
    roi = original_binary[y : y + h, x : x + w]
    if roi.size == 0 or np.count_nonzero(roi) == 0:
        return box

    coords = cv2.findNonZero(roi)
    rx, ry, rw, rh = cv2.boundingRect(coords)
    return (x + rx, y + ry, rw, rh)


def _expand_box(
    box: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    config: WordSegmentationConfig,
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    img_h, img_w = image_shape
    x0 = max(0, x - config.pad_x)
    y0 = max(0, y - config.pad_y)
    x1 = min(img_w, x + w + config.pad_x)
    y1 = min(img_h, y + h + config.pad_y)
    return (x0, y0, x1 - x0, y1 - y0)


def _crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return image[y : y + h, x : x + w]


def _ink_ratio(binary_crop: np.ndarray) -> float:
    return float(np.count_nonzero(binary_crop)) / float(binary_crop.size + 1e-6)


def _save_word_crop(word_img: np.ndarray, output_dir: Path, index: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"word_{index:03d}.png"
    cv2.imwrite(str(out_path), word_img)
    return out_path


def segment_words_from_line(
    line_path: Path | str,
    output_root: Path | str,
    config: WordSegmentationConfig | None = None,
    metadata_path: Path | None = None,
) -> dict:
    config = config or WordSegmentationConfig()
    line_path = Path(line_path)
    output_root = Path(output_root)

    gray = _load_grayscale(line_path)
    binary = _binarize(gray, config)
    cleaned = _remove_small_components(binary, config)
    grouped = _join_components(cleaned, config)
    raw_boxes = _component_boxes(grouped)

    line_parent = line_path.parent.name
    line_stem = line_path.stem
    word_dir = output_root / line_parent / line_stem

    words = []
    skipped = []

    for box in raw_boxes:
        refined = _refine_box(cleaned, box)
        expanded = _expand_box(refined, gray.shape, config)
        x, y, w, h = expanded

        if w < config.min_word_width or h < config.min_word_height:
            skipped.append({"box": {"x": x, "y": y, "w": w, "h": h}, "reason": "too_small"})
            continue

        area = w * h
        if area < config.min_word_area:
            skipped.append({"box": {"x": x, "y": y, "w": w, "h": h}, "reason": "low_area"})
            continue

        binary_crop = _crop(cleaned, expanded)
        ink_ratio = _ink_ratio(binary_crop)
        if ink_ratio < config.min_ink_ratio:
            skipped.append(
                {
                    "box": {"x": x, "y": y, "w": w, "h": h},
                    "reason": "low_ink",
                    "ink_ratio": round(ink_ratio, 4),
                }
            )
            continue

        output_img = _crop(gray, expanded) if config.output_grayscale else _crop(binary, expanded)
        word_index = len(words) + 1
        output_path = _save_word_crop(output_img, word_dir, word_index)
        words.append(
            {
                "index": word_index,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "area": area,
                "ink_ratio": round(ink_ratio, 4),
                "path": str(output_path.resolve()),
            }
        )

    metadata = {
        "line": str(line_path.resolve()),
        "line_parent": line_parent,
        "line_stem": line_stem,
        "config": asdict(config),
        "words": words,
        "skipped": skipped,
        "stats": {
            "candidates": len(raw_boxes),
            "exported_words": len(words),
            "skipped": len(skipped),
        },
    }

    if metadata_path is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

    return metadata


def batch_segment_words(
    input_root: Path | str,
    output_root: Path | str,
    pattern: str = "**/*.png",
    config: WordSegmentationConfig | None = None,
    manifests_dir: Path | None = None,
) -> Iterator[dict]:
    input_root = Path(input_root)
    if not input_root.exists():
        raise FileNotFoundError(f"Input directory missing: {input_root}")

    output_root = Path(output_root)
    config = config or WordSegmentationConfig()
    manifests_dir = Path(manifests_dir) if manifests_dir else None
    if manifests_dir:
        manifests_dir.mkdir(parents=True, exist_ok=True)

    for line_path in sorted(input_root.glob(pattern)):
        if line_path.is_dir():
            continue
        metadata_path = None
        if manifests_dir:
            metadata_path = manifests_dir / line_path.parent.name / f"{line_path.stem}_words.json"
        yield segment_words_from_line(
            line_path=line_path,
            output_root=output_root,
            config=config,
            metadata_path=metadata_path,
        )


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Stage 2.3 word segmentation from line crops")
    parser.add_argument("input_root", type=Path, help="Directory with line crops (preferably data/lines_normalized)")
    parser.add_argument("output_root", type=Path, help="Destination root for word crops (e.g., data/words)")
    parser.add_argument("--pattern", default="**/*.png", help="Glob to select subset of line images")
    parser.add_argument("--manifests-dir", type=Path, help="Optional directory for per-line word metadata JSON files")
    parser.add_argument("--threshold-mode", choices=["otsu", "adaptive"], default="otsu")
    parser.add_argument("--adaptive-block-size", type=int, help="Adaptive threshold block size")
    parser.add_argument("--adaptive-c", type=int, help="Adaptive threshold C value")
    parser.add_argument("--min-component-area", type=int, help="Minimum binary component area")
    parser.add_argument("--min-word-width", type=int, help="Minimum exported word width in pixels")
    parser.add_argument("--min-word-height", type=int, help="Minimum exported word height in pixels")
    parser.add_argument("--min-word-area", type=int, help="Minimum exported word area in pixels")
    parser.add_argument("--min-ink-ratio", type=float, help="Minimum ink ratio inside candidate crop")
    parser.add_argument("--horizontal-join-px", type=int, help="Horizontal dilation size in pixels")
    parser.add_argument("--vertical-join-px", type=int, help="Vertical dilation size in pixels")
    parser.add_argument("--pad-x", type=int, help="Horizontal crop padding")
    parser.add_argument("--pad-y", type=int, help="Vertical crop padding")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = _parse_args()
    config_kwargs = {
        "threshold_mode": args.threshold_mode,
        "adaptive_block_size": args.adaptive_block_size,
        "adaptive_c": args.adaptive_c,
        "min_component_area": args.min_component_area,
        "min_word_width": args.min_word_width,
        "min_word_height": args.min_word_height,
        "min_word_area": args.min_word_area,
        "min_ink_ratio": args.min_ink_ratio,
        "horizontal_join_px": args.horizontal_join_px,
        "vertical_join_px": args.vertical_join_px,
        "pad_x": args.pad_x,
        "pad_y": args.pad_y,
    }
    config_kwargs = {k: v for k, v in config_kwargs.items() if v is not None}
    config = WordSegmentationConfig(**config_kwargs)

    for meta in batch_segment_words(
        input_root=args.input_root,
        output_root=args.output_root,
        pattern=args.pattern,
        config=config,
        manifests_dir=args.manifests_dir,
    ):
        stats = meta["stats"]
        print(
            f"[STAGE 2.3] {meta['line_stem']} -> {stats['exported_words']} words "
            f"(candidates: {stats['candidates']}, skipped: {stats['skipped']})"
        )
