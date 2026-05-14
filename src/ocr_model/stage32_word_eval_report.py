"""
Stage 3.2
Word OCR Evaluation Report

Evaluate a trained TrOCR model on a manifest and export:
- per-sample prediction CSV
- summary JSON with aggregate metrics

This makes word-level quality inspection easier than looking only at loss.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            ins = curr[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            curr.append(min(ins, delete, sub))
        prev = curr
    return prev[-1]


def _cer(pred: str, ref: str) -> float:
    if not ref:
        return 0.0 if not pred else 1.0
    return _levenshtein(pred, ref) / max(1, len(ref))


def _load_manifest(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            image_path = (row.get("image_path") or "").strip()
            text = (row.get("transcription") or "").strip()
            sample_id = (row.get("sample_id") or "").strip()
            if not image_path or not text:
                continue
            if not Path(image_path).exists():
                continue
            rows.append(
                {
                    "sample_id": sample_id or Path(image_path).stem,
                    "image_path": image_path,
                    "transcription": text,
                }
            )
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a word-level TrOCR model and export report files")
    parser.add_argument("model_dir", type=Path, help="Path to trained model directory")
    parser.add_argument("manifest_csv", type=Path, help="CSV with sample_id,image_path,transcription")
    parser.add_argument("output_dir", type=Path, help="Where to write report CSV/JSON")
    parser.add_argument("--max-samples", type=int, default=500, help="Max samples to evaluate (0 = all)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample selection")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    rows = _load_manifest(args.manifest_csv)
    if not rows:
        raise RuntimeError("No valid rows found in manifest")

    random.seed(args.seed)
    random.shuffle(rows)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    processor = TrOCRProcessor.from_pretrained(args.model_dir)
    model = VisionEncoderDecoderModel.from_pretrained(args.model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    results: list[dict] = []

    for idx, row in enumerate(rows, start=1):
        image = Image.open(row["image_path"]).convert("RGB")
        pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_new_tokens=args.max_new_tokens)

        pred = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        ref = row["transcription"].strip()
        cer = _cer(pred, ref)

        results.append(
            {
                "sample_id": row["sample_id"],
                "image_path": row["image_path"],
                "reference": ref,
                "prediction": pred,
                "exact_match": int(pred == ref),
                "cer": round(cer, 6),
                "ref_len": len(ref),
                "pred_len": len(pred),
            }
        )

        if idx % 100 == 0:
            print(f"[STAGE 3.2] processed={idx}/{len(rows)}")

    total = len(results)
    exact = sum(r["exact_match"] for r in results)
    avg_cer = sum(r["cer"] for r in results) / max(1, total)

    sorted_by_cer = sorted(results, key=lambda r: r["cer"], reverse=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.output_dir / "word_eval_predictions.csv"
    out_json = args.output_dir / "word_eval_summary.json"

    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "sample_id",
                "image_path",
                "reference",
                "prediction",
                "exact_match",
                "cer",
                "ref_len",
                "pred_len",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "model_dir": str(args.model_dir.resolve()),
        "manifest_csv": str(args.manifest_csv.resolve()),
        "evaluated_samples": total,
        "exact_match": exact / max(1, total),
        "avg_cer": avg_cer,
        "worst_20": sorted_by_cer[:20],
    }

    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f"[STAGE 3.2] evaluated_samples={total}")
    print(f"[STAGE 3.2] exact_match={summary['exact_match']:.4f}")
    print(f"[STAGE 3.2] avg_cer={summary['avg_cer']:.4f}")
    print(f"[STAGE 3.2] predictions_csv={out_csv}")
    print(f"[STAGE 3.2] summary_json={out_json}")


if __name__ == "__main__":
    main()
