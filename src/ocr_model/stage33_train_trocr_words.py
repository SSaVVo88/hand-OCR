"""
Stage 3.3
TrOCR Fine-tuning For Word-Level OCR

This keeps the training style from the older branch (Trainer-based) but switches
input from line CSVs to a word manifest produced by Stage 2.5.

Expected manifest columns:
- sample_id
- image_path
- transcription
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
    default_data_collator,
)


@dataclass(slots=True)
class Sample:
    sample_id: str
    image_path: str
    transcription: str


class WordAugmentor:
    """Light image augmentation for handwriting robustness."""

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.prob:
            return image

        if random.random() < 0.5:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.5:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.25:
            image = image.filter(ImageFilter.GaussianBlur(radius=0.4))
        if random.random() < 0.3:
            angle = random.uniform(-2.0, 2.0)
            image = image.rotate(angle, fillcolor=(255, 255, 255), expand=False)

        return image


class WordOCRDataset(Dataset):
    def __init__(
        self,
        samples: List[Sample],
        processor: TrOCRProcessor,
        max_target_length: int,
        augmentor: WordAugmentor | None = None,
    ):
        self.samples = samples
        self.processor = processor
        self.max_target_length = max_target_length
        self.augmentor = augmentor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        image = Image.open(sample.image_path).convert("RGB")
        if self.augmentor is not None:
            image = self.augmentor(image)

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)

        labels = self.processor.tokenizer(
            sample.transcription,
            padding="max_length",
            truncation=True,
            max_length=self.max_target_length,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "labels": labels,
        }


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


def _compute_metrics_factory(processor: TrOCRProcessor):
    def compute_metrics(pred):
        labels_ids = pred.label_ids
        pred_ids = pred.predictions

        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        pred_ids = np.where(pred_ids < 0, processor.tokenizer.pad_token_id, pred_ids)
        labels_ids = np.where(labels_ids == -100, processor.tokenizer.pad_token_id, labels_ids)

        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)

        exact = 0
        cer_sum = 0.0
        for p, l in zip(pred_str, label_str):
            p = p.strip()
            l = l.strip()
            exact += int(p == l)
            cer_sum += _cer(p, l)

        n = max(1, len(pred_str))
        return {
            "exact_match": exact / n,
            "cer": cer_sum / n,
        }

    return compute_metrics


def _load_manifest(manifest_csv: Path) -> List[Sample]:
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_csv}")

    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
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

        samples: List[Sample] = []
        skipped = 0
        for i, row in enumerate(reader, start=1):
            image_path = (row.get("image_path") or "").strip()
            text = (row.get("transcription") or "").strip()
            sample_id = (row.get("sample_id") or f"sample_{i}").strip()

            if not image_path or not text:
                skipped += 1
                continue
            if not Path(image_path).exists():
                skipped += 1
                continue

            samples.append(Sample(sample_id=sample_id, image_path=image_path, transcription=text))

    print(f"[STAGE 3.3] loaded_samples={len(samples)} skipped={skipped}")
    return samples


def _save_eval_preview(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    eval_samples: List[Sample],
    out_path: Path,
    max_items: int,
) -> None:
    if not eval_samples:
        return

    device = next(model.parameters()).device
    rows = []

    model.eval()
    with torch.no_grad():
        for sample in eval_samples[:max_items]:
            image = Image.open(sample.image_path).convert("RGB")
            pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
            gen_ids = model.generate(pixel_values, max_new_tokens=64)
            pred = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            ref = sample.transcription.strip()
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "image_path": sample.image_path,
                    "reference": ref,
                    "prediction": pred,
                    "cer": round(_cer(pred, ref), 6),
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)

    print(f"[STAGE 3.3] eval_preview={out_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TrOCR on word-level manifest")
    parser.add_argument("manifest_csv", type=Path, help="CSV with sample_id,image_path,transcription")
    parser.add_argument("output_dir", type=Path, help="Model output directory")

    parser.add_argument("--model-name", default="microsoft/trocr-small-handwritten")
    parser.add_argument("--train-split", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--num-train-epochs", type=int, default=12)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)

    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=3)

    parser.add_argument("--max-target-length", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = use all rows")

    parser.add_argument("--augmentation", action="store_true", help="Enable light image augmentation")
    parser.add_argument("--augmentation-prob", type=float, default=0.5)

    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")

    parser.add_argument("--preview-samples", type=int, default=20)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=3,
        help="Stop after this many evals without improvement in metric_for_best_model (0 disables)",
    )
    parser.add_argument(
        "--early-stopping-threshold",
        type=float,
        default=0.0,
        help="Minimum metric improvement required to reset patience",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples = _load_manifest(args.manifest_csv)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
        print(f"[STAGE 3.3] max_samples_applied={len(samples)}")

    if len(samples) < 20:
        raise RuntimeError("Not enough samples for training. Need at least ~20 labeled words.")

    random.shuffle(samples)
    split_idx = max(1, int(len(samples) * args.train_split))
    train_samples = samples[:split_idx]
    eval_samples = samples[split_idx:] if split_idx < len(samples) else samples[: max(1, len(samples) // 10)]

    print(f"[STAGE 3.3] train_samples={len(train_samples)} eval_samples={len(eval_samples)}")

    processor = TrOCRProcessor.from_pretrained(args.model_name)
    model = VisionEncoderDecoderModel.from_pretrained(args.model_name)

    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.max_length = args.max_target_length

    augmentor = WordAugmentor(prob=args.augmentation_prob) if args.augmentation else None

    train_dataset = WordOCRDataset(
        train_samples,
        processor,
        max_target_length=args.max_target_length,
        augmentor=augmentor,
    )
    eval_dataset = WordOCRDataset(
        eval_samples,
        processor,
        max_target_length=args.max_target_length,
        augmentor=None,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        predict_with_generate=True,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        save_total_limit=args.save_total_limit,
        lr_scheduler_type="cosine",
        report_to="none",
        fp16=args.fp16,
        bf16=args.bf16,
        dataloader_num_workers=2,
    )

    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        )
        print(
            "[STAGE 3.3] early_stopping enabled "
            f"patience={args.early_stopping_patience} "
            f"threshold={args.early_stopping_threshold}"
        )
    else:
        print("[STAGE 3.3] early_stopping disabled")

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=processor.tokenizer,
        data_collator=default_data_collator,
        compute_metrics=_compute_metrics_factory(processor),
        callbacks=callbacks,
    )

    print(f"[STAGE 3.3] output_dir={args.output_dir}")
    trainer.train()

    eval_metrics = trainer.evaluate()
    print(f"[STAGE 3.3] final_eval={eval_metrics}")

    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))

    _save_eval_preview(
        model=trainer.model,
        processor=processor,
        eval_samples=eval_samples,
        out_path=args.output_dir / "eval_preview.json",
        max_items=args.preview_samples,
    )

    print(f"[STAGE 3.3] training_done model_saved={args.output_dir}")


if __name__ == "__main__":
    main()
