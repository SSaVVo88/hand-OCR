"""
Stage 2.5
Prepare Word-Level Training Manifest

Builds a single training CSV from one or more label CSVs and optional review CSV.
Also supports generating a pruned TODO list and optional deletion list for unusable words.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import argparse
import csv
import re


WORD_NAME_RE = re.compile(
    r"^(skan_\d{3}_page_\d{3}_preproc)_(line_\d{3}_norm)_(word_\d{3}\.png)$"
)


@dataclass(slots=True)
class RowSource:
    key: str
    transcription: str
    source_file: str


def _open_csv_with_fallback(path: Path):
    encodings = ("utf-8", "cp1250", "latin-1")
    last_error: Exception | None = None
    for enc in encodings:
        try:
            fh = path.open("r", encoding=enc, newline="")
            first = fh.readline()
            fh.seek(0)
            delimiter = ";" if first.count(";") > first.count(",") else ","
            reader = csv.DictReader(fh, delimiter=delimiter)
            return fh, reader, enc, delimiter
        except Exception as exc:  # pragma: no cover - defensive fallback
            last_error = exc
    raise RuntimeError(f"Unable to read CSV {path}: {last_error}")


def _word_id_to_word_image(word_id: str) -> str:
    # word_id format: skan_xxx.../line_xxx_norm/word_xxx.png
    parts = [p.strip() for p in word_id.split("/") if p.strip()]
    if len(parts) == 3:
        return f"{parts[0]}_{parts[1]}_{parts[2]}"
    return word_id.strip()


def _resolve_image_path(word_image: str, words_root: Path, konrad_images_root: Path | None) -> Path | None:
    m = WORD_NAME_RE.match(word_image)
    if not m:
        return None
    page, line, word = m.groups()
    candidates = [words_root / page / line / word]
    if konrad_images_root is not None:
        candidates.append(konrad_images_root / page / line / word)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _normalize_text(text: str) -> str:
    return (text or "").strip()


def _is_drop_status(status: str) -> bool:
    value = (status or "").strip().lower()
    return value in {"drop", "dropped", "reject", "rejected", "unclear", "noise", "delete", "bad"}


def _read_label_csv(path: Path) -> list[RowSource]:
    fh, reader, _, _ = _open_csv_with_fallback(path)
    rows: list[RowSource] = []
    try:
        fields = reader.fieldnames or []
        if "word_image" in fields:
            image_col = "word_image"
        elif "word_id" in fields:
            image_col = "word_id"
        else:
            image_col = fields[0] if fields else ""

        if "transcription" in fields:
            text_col = "transcription"
        else:
            text_col = fields[1] if len(fields) > 1 else ""

        for row in reader:
            raw_key = (row.get(image_col) or "").strip() if image_col else ""
            if not raw_key:
                continue
            key = _word_id_to_word_image(raw_key)
            text = _normalize_text((row.get(text_col) or "") if text_col else "")
            if not text:
                continue
            rows.append(RowSource(key=key, transcription=text, source_file=path.name))
    finally:
        fh.close()
    return rows


def _read_review_csv(
    path: Path,
    include_likely_noise: bool,
) -> tuple[list[RowSource], list[str], list[str]]:
    """
    Returns:
    - labeled rows to include in training
    - todo keys (still unlabeled and not dropped)
    - dropped keys (explicitly dropped, or likely_noise if not included)
    """
    fh, reader, _, _ = _open_csv_with_fallback(path)
    included: list[RowSource] = []
    todo: list[str] = []
    dropped: list[str] = []
    try:
        for row in reader:
            word_id = (row.get("word_id") or "").strip()
            if not word_id:
                continue
            key = _word_id_to_word_image(word_id)
            text = _normalize_text(row.get("transcription") or "")
            status = (row.get("review_status") or "").strip()
            heuristic_label = (row.get("heuristic_label") or "").strip().lower()

            is_dropped = _is_drop_status(status) or (
                (heuristic_label == "likely_noise") and (not include_likely_noise)
            )

            if is_dropped:
                dropped.append(key)
                continue

            if text:
                included.append(RowSource(key=key, transcription=text, source_file=path.name))
            else:
                todo.append(key)
    finally:
        fh.close()
    return included, sorted(set(todo)), sorted(set(dropped))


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


def _write_simple_csv(path: Path, header: list[str], rows: Iterable[list[str]], delimiter: str = ";") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter=delimiter)
        writer.writerow(header)
        writer.writerows(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build final word training manifest from multiple label CSVs")
    parser.add_argument(
        "--labels-csv",
        nargs="+",
        required=True,
        help="One or more CSV files with columns like word_image;transcription",
    )
    parser.add_argument(
        "--review-csv",
        type=Path,
        help="Optional review CSV (e.g., data/labels/review_077_092.csv)",
    )
    parser.add_argument(
        "--words-root",
        type=Path,
        default=Path("data/words"),
        help="Root directory with segmented word images",
    )
    parser.add_argument(
        "--konrad-images-root",
        type=Path,
        default=Path("data/Konrad/images"),
        help="Fallback root for imported word images",
    )
    parser.add_argument(
        "--include-likely-noise",
        action="store_true",
        help="If set, likely_noise rows from review are not auto-dropped",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=Path("data/labels/word_train_manifest.csv"),
        help="Output merged training manifest CSV",
    )
    parser.add_argument(
        "--out-todo",
        type=Path,
        default=Path("data/labels/todo_words_from_review.csv"),
        help="Output TODO CSV derived from review rows still missing transcription",
    )
    parser.add_argument(
        "--out-drop-list",
        type=Path,
        default=Path("data/labels/dropped_words_from_review.csv"),
        help="Output CSV with dropped/unusable word keys",
    )
    parser.add_argument(
        "--delete-dropped-images",
        action="store_true",
        help="Delete dropped images from words roots when they exist",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    words_root = args.words_root
    konrad_root = args.konrad_images_root if args.konrad_images_root.exists() else None

    merged: dict[str, RowSource] = {}
    conflicts: list[tuple[str, str, str]] = []

    for csv_path_str in args.labels_csv:
        csv_path = Path(csv_path_str)
        for row in _read_label_csv(csv_path):
            existing = merged.get(row.key)
            if existing and existing.transcription != row.transcription:
                conflicts.append((row.key, existing.transcription, row.transcription))
            merged[row.key] = row

    todo: list[str] = []
    dropped: list[str] = []
    if args.review_csv:
        review_rows, todo, dropped = _read_review_csv(args.review_csv, args.include_likely_noise)
        for row in review_rows:
            existing = merged.get(row.key)
            if existing and existing.transcription != row.transcription:
                conflicts.append((row.key, existing.transcription, row.transcription))
            merged[row.key] = row

    manifest_rows: list[dict] = []
    missing_images = 0
    for key in sorted(merged.keys()):
        row = merged[key]
        image_path = _resolve_image_path(key, words_root, konrad_root)
        if image_path is None:
            missing_images += 1
            continue
        manifest_rows.append(
            {
                "sample_id": key,
                "image_path": str(image_path.resolve()),
                "transcription": row.transcription,
                "source": row.source_file,
            }
        )

    _write_manifest(args.out_manifest, manifest_rows)
    _write_simple_csv(args.out_todo, ["word_image", "transcription"], [[key, ""] for key in todo])
    _write_simple_csv(args.out_drop_list, ["word_image"], [[key] for key in dropped])

    deleted = 0
    if args.delete_dropped_images and dropped:
        for key in dropped:
            image_path = _resolve_image_path(key, words_root, konrad_root)
            if image_path and image_path.exists():
                image_path.unlink()
                deleted += 1

    print(f"[STAGE 2.5] merged_labeled_rows={len(merged)}")
    print(f"[STAGE 2.5] manifest_rows_with_existing_images={len(manifest_rows)}")
    print(f"[STAGE 2.5] missing_images_skipped={missing_images}")
    print(f"[STAGE 2.5] review_todo_rows={len(todo)}")
    print(f"[STAGE 2.5] review_dropped_rows={len(dropped)}")
    print(f"[STAGE 2.5] conflicts={len(conflicts)}")
    if conflicts:
        print("[STAGE 2.5] conflict policy: last CSV wins")
    if args.delete_dropped_images:
        print(f"[STAGE 2.5] deleted_dropped_images={deleted}")
    print(f"[STAGE 2.5] manifest={args.out_manifest}")
    print(f"[STAGE 2.5] todo={args.out_todo}")
    print(f"[STAGE 2.5] drop_list={args.out_drop_list}")


if __name__ == "__main__":
    main()
