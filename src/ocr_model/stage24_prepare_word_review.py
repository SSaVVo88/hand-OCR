"""
Stage 2.4
Prepare Manual Review For Word Crops

This helper does not modify OCR data. It prepares a manual-review workspace
for exported word crops by generating:

1. A CSV manifest with empty review and transcription columns.
2. A lightweight paginated HTML gallery sorted by heuristic usefulness.

The goal is to make manual filtering and labeling faster after imperfect
automatic word segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import os
from pathlib import Path
from typing import Iterable, Iterator, Optional

import csv
import math

import cv2
import numpy as np


@dataclass(slots=True)
class ReviewConfig:
    page_size: int = 250
    threshold_mode: str = "otsu"
    adaptive_block_size: int = 25
    adaptive_c: int = 12


def _load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return image


def _binarize(gray: np.ndarray, config: ReviewConfig) -> np.ndarray:
    if config.threshold_mode == "adaptive":
        block = config.adaptive_block_size
        if block % 2 == 0:
            block += 1
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            config.adaptive_c,
        )
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _extract_word_index(path: Path) -> int:
    try:
        return int(path.stem.split("_")[-1])
    except ValueError:
        return -1


def _line_sort_key(path: Path) -> tuple[str, str, int]:
    return (path.parent.parent.name, path.parent.name, _extract_word_index(path))


def _heuristic_score(width: int, height: int, area: int, ink_ratio: float, aspect_ratio: float) -> tuple[int, str]:
    score = 0

    if width >= 40:
        score += 2
    elif width >= 28:
        score += 1
    else:
        score -= 2

    if 20 <= height <= 90:
        score += 1
    else:
        score -= 1

    if area >= 1200:
        score += 2
    elif area >= 700:
        score += 1
    else:
        score -= 1

    if 0.03 <= ink_ratio <= 0.35:
        score += 2
    elif 0.015 <= ink_ratio <= 0.45:
        score += 1
    else:
        score -= 2

    if 0.7 <= aspect_ratio <= 12:
        score += 1
    else:
        score -= 1

    if width < 24 and area < 500:
        score -= 2

    if score >= 5:
        label = "candidate"
    elif score >= 2:
        label = "borderline"
    else:
        label = "likely_noise"

    return score, label


def _collect_records(words_root: Path, lines_root: Optional[Path], config: ReviewConfig) -> list[dict]:
    records = []

    for word_path in sorted(words_root.glob("**/*.png"), key=_line_sort_key):
        gray = _load_gray(word_path)
        binary = _binarize(gray, config)

        height, width = gray.shape
        area = int(width * height)
        ink_ratio = float(np.count_nonzero(binary)) / float(binary.size + 1e-6)
        aspect_ratio = round(width / max(height, 1), 3)
        score, label = _heuristic_score(width, height, area, ink_ratio, aspect_ratio)

        line_parent = word_path.parent.parent.name
        line_stem = word_path.parent.name
        line_path = None
        if lines_root:
            candidate = lines_root / line_parent / f"{line_stem}.png"
            if candidate.exists():
                line_path = candidate

        records.append(
            {
                "word_id": f"{line_parent}/{line_stem}/{word_path.name}",
                "image_path": str(word_path.as_posix()),
                "line_path": str(line_path.as_posix()) if line_path else "",
                "line_parent": line_parent,
                "line_stem": line_stem,
                "word_name": word_path.name,
                "word_index": _extract_word_index(word_path),
                "width": width,
                "height": height,
                "area": area,
                "aspect_ratio": aspect_ratio,
                "ink_ratio": round(ink_ratio, 4),
                "heuristic_score": score,
                "heuristic_label": label,
                "review_status": "",
                "transcription": "",
                "notes": "",
            }
        )

    records.sort(
        key=lambda r: (
            {"candidate": 0, "borderline": 1, "likely_noise": 2}[r["heuristic_label"]],
            -r["heuristic_score"],
            r["line_parent"],
            r["line_stem"],
            r["word_index"],
        )
    )
    return records


def _write_csv(records: list[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "word_id",
        "image_path",
        "line_path",
        "line_parent",
        "line_stem",
        "word_name",
        "word_index",
        "width",
        "height",
        "area",
        "aspect_ratio",
        "ink_ratio",
        "heuristic_score",
        "heuristic_label",
        "review_status",
        "transcription",
        "notes",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _group_counts(records: list[dict]) -> dict[str, int]:
    counts = {"candidate": 0, "borderline": 0, "likely_noise": 0}
    for record in records:
        counts[record["heuristic_label"]] += 1
    return counts


def _render_card(record: dict, page_path: Path) -> str:
    image_rel = os.path.relpath(record["image_path"], page_path.parent)
    line_html = ""
    if record["line_path"]:
        line_rel = os.path.relpath(record["line_path"], page_path.parent)
        line_html = (
            f'<div class="line-preview"><div class="label">Source line</div>'
            f'<img loading="lazy" src="{escape(line_rel)}" alt="source line"></div>'
        )

    return f"""
    <article class="card {escape(record['heuristic_label'])}">
      <div class="word-preview">
        <img loading="lazy" src="{escape(image_rel)}" alt="{escape(record['word_id'])}">
      </div>
      {line_html}
      <div class="meta">
        <div><strong>{escape(record['word_id'])}</strong></div>
        <div>score={record['heuristic_score']} · {escape(record['heuristic_label'])}</div>
        <div>{record['width']}x{record['height']} · ink={record['ink_ratio']} · aspect={record['aspect_ratio']}</div>
      </div>
    </article>
    """


def _write_html(records: list[dict], out_dir: Path, csv_path: Path, config: ReviewConfig) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = _group_counts(records)
    total_pages = max(1, math.ceil(len(records) / config.page_size))

    page_names = [f"page_{idx:03d}.html" for idx in range(1, total_pages + 1)]
    nav_links = " ".join(
        f'<a href="{name}">{name.replace(".html", "")}</a>' for name in page_names
    )

    summary = (
        f"total={len(records)} · candidate={counts['candidate']} · "
        f"borderline={counts['borderline']} · likely_noise={counts['likely_noise']}"
    )

    css = """
    body { font-family: Helvetica, Arial, sans-serif; margin: 24px; background: #f4f1ea; color: #1f1d1a; }
    h1, h2 { margin: 0 0 12px 0; }
    p, li { line-height: 1.4; }
    a { color: #224b6b; text-decoration: none; }
    .nav { margin: 12px 0 24px; display: flex; gap: 12px; flex-wrap: wrap; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 16px; }
    .card { background: white; border-radius: 12px; padding: 14px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }
    .card.candidate { border-top: 5px solid #2f6f4f; }
    .card.borderline { border-top: 5px solid #c28b27; }
    .card.likely_noise { border-top: 5px solid #9b4d4d; }
    .word-preview, .line-preview { background: #faf8f3; border: 1px solid #e8e1d3; border-radius: 8px; padding: 8px; margin-bottom: 10px; }
    .word-preview img { width: 100%; max-height: 96px; object-fit: contain; image-rendering: auto; }
    .line-preview img { width: 100%; max-height: 64px; object-fit: contain; }
    .label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: #776b58; margin-bottom: 4px; }
    .meta { font-size: 14px; display: grid; gap: 4px; }
    .instructions { background: white; border-radius: 12px; padding: 16px 18px; margin-bottom: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }
    code { background: #efe7da; padding: 2px 6px; border-radius: 6px; }
    """

    index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Word Review</title>
  <style>{css}</style>
</head>
<body>
  <h1>Word Review Workspace</h1>
  <div class="instructions">
    <p><strong>Summary:</strong> {escape(summary)}</p>
    <p>Primary labeling file: <code>{escape(csv_path.name)}</code></p>
    <p>Suggested workflow:</p>
    <ol>
      <li>Open the gallery pages and focus on items marked <code>candidate</code> first.</li>
      <li>Fill <code>review_status</code> in the CSV with values like <code>keep</code>, <code>drop</code>, or <code>unclear</code>.</li>
      <li>For kept crops, fill <code>transcription</code>.</li>
    </ol>
  </div>
  <div class="nav">{nav_links}</div>
</body>
</html>
"""
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")

    for page_idx in range(total_pages):
        page_path = out_dir / page_names[page_idx]
        chunk = records[page_idx * config.page_size : (page_idx + 1) * config.page_size]
        cards = "\n".join(_render_card(record, page_path) for record in chunk)
        html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Word Review {page_idx + 1}</title>
  <style>{css}</style>
</head>
<body>
  <h1>Word Review Page {page_idx + 1} / {total_pages}</h1>
  <p>{escape(summary)}</p>
  <div class="nav"><a href="index.html">index</a> {nav_links}</div>
  <div class="grid">
    {cards}
  </div>
</body>
</html>
"""
        page_path.write_text(html, encoding="utf-8")


def prepare_word_review(
    words_root: Path | str,
    output_dir: Path | str,
    lines_root: Path | str | None = None,
    config: ReviewConfig | None = None,
) -> dict:
    config = config or ReviewConfig()
    words_root = Path(words_root)
    output_dir = Path(output_dir)
    lines_root = Path(lines_root) if lines_root else None

    if not words_root.exists():
        raise FileNotFoundError(f"Words directory missing: {words_root}")

    records = _collect_records(words_root, lines_root, config)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "word_review_manifest.csv"
    gallery_dir = output_dir / "gallery"

    _write_csv(records, csv_path)
    _write_html(records, gallery_dir, csv_path, config)

    counts = _group_counts(records)
    return {
        "words_root": str(words_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "csv": str(csv_path.resolve()),
        "gallery_index": str((gallery_dir / "index.html").resolve()),
        "stats": {
            "total_words": len(records),
            "candidate": counts["candidate"],
            "borderline": counts["borderline"],
            "likely_noise": counts["likely_noise"],
            "page_size": config.page_size,
            "pages": max(1, math.ceil(len(records) / config.page_size)),
        },
    }


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Prepare CSV and HTML gallery for manual word review")
    parser.add_argument("words_root", type=Path, help="Directory with exported word crops, e.g. data/words")
    parser.add_argument("output_dir", type=Path, help="Output directory for review workspace")
    parser.add_argument("--lines-root", type=Path, help="Optional directory with source line images, e.g. data/lines_normalized")
    parser.add_argument("--page-size", type=int, default=250, help="Number of words per HTML gallery page")
    parser.add_argument("--threshold-mode", choices=["otsu", "adaptive"], default="otsu")
    parser.add_argument("--adaptive-block-size", type=int, default=25)
    parser.add_argument("--adaptive-c", type=int, default=12)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    config = ReviewConfig(
        page_size=args.page_size,
        threshold_mode=args.threshold_mode,
        adaptive_block_size=args.adaptive_block_size,
        adaptive_c=args.adaptive_c,
    )
    result = prepare_word_review(
        words_root=args.words_root,
        output_dir=args.output_dir,
        lines_root=args.lines_root,
        config=config,
    )
    stats = result["stats"]
    print(
        f"[STAGE 2.4] Prepared review workspace with {stats['total_words']} words "
        f"({stats['candidate']} candidate, {stats['borderline']} borderline, "
        f"{stats['likely_noise']} likely_noise) across {stats['pages']} pages"
    )
    print(f"[STAGE 2.4] CSV: {result['csv']}")
    print(f"[STAGE 2.4] Gallery: {result['gallery_index']}")
