"""
Stage 3.1
Quick Word-Level TrOCR Training

Minimal fine-tuning script for fast experiments on word crops.
Uses a simple train/validation split and reports loss + basic text metrics.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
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
            dele = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            curr.append(min(ins, dele, sub))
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
            if not image_path or not text:
                continue
            if not Path(image_path).exists():
                continue
            rows.append({"image_path": image_path, "transcription": text})
    return rows


class WordDataset(Dataset):
    def __init__(self, rows: list[dict], processor: TrOCRProcessor, max_target_length: int):
        self.rows = rows
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            row["transcription"],
            padding=False,
            truncation=True,
            max_length=self.max_target_length,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "transcription": row["transcription"],
        }


@dataclass(slots=True)
class Batch:
    pixel_values: torch.Tensor
    labels: torch.Tensor
    refs: list[str]


def _collate_fn(items: list[dict], pad_token_id: int) -> Batch:
    pixel_values = torch.stack([item["pixel_values"] for item in items])
    refs = [item["transcription"] for item in items]

    max_len = max(int(item["labels"].shape[0]) for item in items)
    padded = torch.full((len(items), max_len), pad_token_id, dtype=torch.long)
    for i, item in enumerate(items):
        labels = item["labels"]
        padded[i, : labels.shape[0]] = labels

    labels_for_loss = padded.clone()
    labels_for_loss[labels_for_loss == pad_token_id] = -100

    return Batch(pixel_values=pixel_values, labels=labels_for_loss, refs=refs)


def _evaluate(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    loader: DataLoader,
    device: torch.device,
    max_new_tokens: int,
) -> dict:
    model.eval()
    losses: list[float] = []
    total_exact = 0
    total = 0
    cer_sum = 0.0
    sample_preds: list[tuple[str, str]] = []

    with torch.no_grad():
        for batch in loader:
            outputs = model(
                pixel_values=batch.pixel_values.to(device),
                labels=batch.labels.to(device),
            )
            losses.append(float(outputs.loss.item()))

            generated_ids = model.generate(
                batch.pixel_values.to(device),
                max_new_tokens=max_new_tokens,
            )
            preds = processor.batch_decode(generated_ids, skip_special_tokens=True)

            for pred, ref in zip(preds, batch.refs):
                pred_clean = pred.strip()
                ref_clean = ref.strip()
                total += 1
                total_exact += int(pred_clean == ref_clean)
                cer_sum += _cer(pred_clean, ref_clean)
                if len(sample_preds) < 12:
                    sample_preds.append((pred_clean, ref_clean))

    return {
        "val_loss": sum(losses) / max(1, len(losses)),
        "exact_match": total_exact / max(1, total),
        "cer": cer_sum / max(1, total),
        "samples": sample_preds,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quick TrOCR fine-tuning for word-level OCR")
    parser.add_argument("manifest_csv", type=Path, help="CSV with columns: image_path, transcription")
    parser.add_argument("output_dir", type=Path, help="Where to save model and processor")
    parser.add_argument("--model-name", default="microsoft/trocr-small-handwritten")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-train-samples", type=int, default=0, help="0 means all")
    parser.add_argument("--max-val-samples", type=int, default=200)
    parser.add_argument("--max-target-length", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = _load_manifest(args.manifest_csv)
    if not rows:
        raise RuntimeError("Manifest is empty or contains no valid image/text pairs")

    random.shuffle(rows)
    if args.max_train_samples > 0:
        rows = rows[: args.max_train_samples]

    val_size = max(1, int(len(rows) * args.val_ratio))
    val_rows = rows[:val_size]
    train_rows = rows[val_size:]

    if args.max_val_samples > 0:
        val_rows = val_rows[: args.max_val_samples]

    if len(train_rows) == 0:
        raise RuntimeError("No training samples after split")

    processor = TrOCRProcessor.from_pretrained(args.model_name)
    model = VisionEncoderDecoderModel.from_pretrained(args.model_name)

    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_ds = WordDataset(train_rows, processor, max_target_length=args.max_target_length)
    val_ds = WordDataset(val_rows, processor, max_target_length=args.max_target_length)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda items: _collate_fn(items, processor.tokenizer.pad_token_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda items: _collate_fn(items, processor.tokenizer.pad_token_id),
    )

    optimizer = AdamW(model.parameters(), lr=args.lr)

    print(f"[STAGE 3.1] device={device}")
    print(f"[STAGE 3.1] train_samples={len(train_ds)} val_samples={len(val_ds)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            outputs = model(
                pixel_values=batch.pixel_values.to(device),
                labels=batch.labels.to(device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

            if step % 25 == 0:
                print(
                    f"[STAGE 3.1] epoch={epoch} step={step}/{len(train_loader)} "
                    f"loss={running_loss / step:.4f}"
                )

        train_loss = running_loss / max(1, len(train_loader))
        metrics = _evaluate(model, processor, val_loader, device, max_new_tokens=args.max_new_tokens)

        print(
            f"[STAGE 3.1] epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={metrics['val_loss']:.4f} exact_match={metrics['exact_match']:.4f} "
            f"cer={metrics['cer']:.4f}"
        )

        for pred, ref in metrics["samples"][:6]:
            print(f"[SAMPLE] pred='{pred}' | ref='{ref}'")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"[STAGE 3.1] saved_model={args.output_dir}")


if __name__ == "__main__":
    main()
