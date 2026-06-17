"""
Stage 3: TrOCR Fine-tuning for Polish Handwriting (V2)

Improvements over v1:
- Uses normalized line images (consistent height/baseline)
- Data augmentation (brightness, contrast, slight rotation)
- Better hyperparameters (cosine LR schedule, gradient accumulation)
- Training history tracking for comparison
- Saves comparison results for frontend display
"""

import csv
import json
import random
import time
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import List, Tuple, Optional, Dict
from datetime import datetime

import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance, ImageFilter
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
    get_cosine_schedule_with_warmup,
)
from datasets import Dataset as HFDataset


@dataclass
class TrainingConfigV2:
    """Improved configuration for TrOCR fine-tuning."""
    model_name: str = "microsoft/trocr-small-handwritten"
    output_dir: str = "models/trocr-polish-handwriting-v2"
    
    # Use normalized images
    use_normalized: bool = True
    
    # Training hyperparameters (improved)
    num_train_epochs: int = 100  # More epochs
    per_device_train_batch_size: int = 16  # Larger batch
    per_device_eval_batch_size: int = 16
    learning_rate: float = 4e-5  # Slightly lower LR
    warmup_ratio: float = 0.1  # Use ratio instead of steps
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 2  # Effective batch = 16
    
    # Data augmentation
    augmentation_enabled: bool = True
    augmentation_prob: float = 0.5
    
    # Data split
    train_split: float = 0.85
    
    # Saving & logging
    save_steps: int = 100
    eval_steps: int = 100
    logging_steps: int = 25
    save_total_limit: int = 3  # Keep only last 3 checkpoints
    
    # Device
    fp16: bool = False
    
    # Seed for reproducibility
    seed: int = 42
    
    # Tracking
    track_samples: int = 5  # Number of samples to track for comparison


class ImageAugmentor:
    """Apply random augmentations to line images."""
    
    def __init__(self, prob: float = 0.5):
        self.prob = prob
    
    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.prob:
            return image
        
        # Random brightness (0.8 to 1.2)
        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Brightness(image).enhance(factor)
        
        # Random contrast (0.8 to 1.2)
        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Contrast(image).enhance(factor)
        
        # Slight blur (simulates focus variation)
        if random.random() < 0.2:
            image = image.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # Random small rotation (-2 to 2 degrees)
        if random.random() < 0.3:
            angle = random.uniform(-2, 2)
            image = image.rotate(angle, fillcolor=(255, 255, 255), expand=False)
        
        return image


def load_labeled_data_v2(
    csv_path: Path, 
    lines_dir: Path,
    normalized_dir: Optional[Path] = None,
    use_normalized: bool = True
) -> List[Tuple[str, str]]:
    """Load labeled data from CSV, with option for normalized images."""
    data = []
    missing = 0
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
            img_name = row['image_name']
            transcription = row['transcription'].strip()
            
            # Parse image name: skan_026_page_001_preproc_line_001.png
            base_name = img_name.replace('.png', '')
            
            if '_line_' not in base_name:
                continue
            
            parts = base_name.rsplit('_line_', 1)
            folder = parts[0]
            line_num = parts[1]
            
            # Try normalized first if enabled
            if use_normalized and normalized_dir:
                norm_path = normalized_dir / folder / f'line_{line_num}_norm.png'
                if norm_path.exists() and transcription:
                    data.append((str(norm_path), transcription))
                    continue
            
            # Fallback to original
            img_path = lines_dir / folder / f'line_{line_num}.png'
            if img_path.exists() and transcription:
                data.append((str(img_path), transcription))
            else:
                missing += 1
    
    print(f"Loaded {len(data)} labeled samples ({missing} missing/invalid)")
    if use_normalized:
        print(f"Using normalized images from: {normalized_dir}")
    return data


def create_dataset_v2(
    data: List[Tuple[str, str]],
    processor: TrOCRProcessor,
    augmentor: Optional[ImageAugmentor] = None,
    max_target_length: int = 128
) -> HFDataset:
    """Create HuggingFace dataset with optional augmentation."""
    
    def process_example(example):
        # Load image
        image = Image.open(example['image_path']).convert('RGB')
        
        # Apply augmentation if available
        if augmentor:
            image = augmentor(image)
        
        # Process image
        pixel_values = processor(image, return_tensors='pt').pixel_values.squeeze()
        
        # Tokenize text
        labels = processor.tokenizer(
            example['text'],
            padding='max_length',
            max_length=max_target_length,
            truncation=True,
            return_tensors='pt'
        ).input_ids.squeeze()
        
        # Replace padding token id with -100 for loss calculation
        labels[labels == processor.tokenizer.pad_token_id] = -100
        
        return {
            'pixel_values': pixel_values,
            'labels': labels,
        }
    
    dataset_dict = {
        'image_path': [d[0] for d in data],
        'text': [d[1] for d in data],
    }
    
    dataset = HFDataset.from_dict(dataset_dict)
    dataset = dataset.map(process_example, remove_columns=['image_path', 'text'])
    
    return dataset


def compute_cer(pred_str: str, label_str: str) -> float:
    """Compute Character Error Rate between two strings."""
    # Simple edit distance approximation
    total_chars = len(label_str)
    if total_chars == 0:
        return 0.0 if len(pred_str) == 0 else 1.0
    
    errors = 0
    for p, l in zip(pred_str, label_str):
        if p != l:
            errors += 1
    errors += abs(len(pred_str) - len(label_str))
    
    return errors / total_chars


def compute_metrics(pred, processor):
    """Compute Character Error Rate (CER) metric."""
    labels_ids = pred.label_ids
    pred_ids = pred.predictions
    
    if isinstance(pred_ids, tuple):
        pred_ids = pred_ids[0]
    
    pred_ids = np.where(pred_ids < 0, processor.tokenizer.pad_token_id, pred_ids)
    labels_ids = np.where(labels_ids == -100, processor.tokenizer.pad_token_id, labels_ids)
    
    try:
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)
    except Exception as e:
        print(f"Warning: decode error: {e}")
        return {'cer': 1.0}
    
    total_cer = sum(compute_cer(p, l) for p, l in zip(pred_str, label_str))
    avg_cer = total_cer / len(pred_str) if pred_str else 1.0
    
    return {'cer': avg_cer}


def run_inference_comparison(
    model, 
    processor, 
    samples: List[Tuple[str, str]], 
    device: torch.device
) -> List[Dict]:
    """Run inference on samples and compare with ground truth."""
    results = []
    model.eval()
    
    for img_path, ground_truth in samples:
        image = Image.open(img_path).convert('RGB')
        pixel_values = processor(image, return_tensors='pt').pixel_values.to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_length=128)
        
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        cer = compute_cer(prediction, ground_truth)
        
        results.append({
            'image': Path(img_path).name,
            'ground_truth': ground_truth,
            'prediction': prediction,
            'cer': round(cer, 4)
        })
    
    return results


def main():
    config = TrainingConfigV2()
    
    # Set seeds
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Paths
    project_root = Path(__file__).resolve().parents[2]
    csv_path = project_root / 'data' / 'lines.csv'
    lines_dir = project_root / 'data' / 'lines'
    normalized_dir = project_root / 'data' / 'lines_normalized'
    output_dir = project_root / config.output_dir
    
    print("=" * 60)
    print("TrOCR Fine-tuning V2 - Polish Handwriting")
    print("=" * 60)
    print(f"Normalized images: {config.use_normalized}")
    print(f"Augmentation: {config.augmentation_enabled}")
    print(f"Epochs: {config.num_train_epochs}")
    print(f"Batch size: {config.per_device_train_batch_size} x {config.gradient_accumulation_steps} = {config.per_device_train_batch_size * config.gradient_accumulation_steps}")
    
    # Load data
    print("\n[1/6] Loading labeled data...")
    all_data = load_labeled_data_v2(
        csv_path, 
        lines_dir,
        normalized_dir if config.use_normalized else None,
        config.use_normalized
    )
    
    if len(all_data) < 10:
        print("ERROR: Not enough labeled data for training!")
        return
    
    # Shuffle and split
    random.shuffle(all_data)
    split_idx = int(len(all_data) * config.train_split)
    train_data = all_data[:split_idx]
    eval_data = all_data[split_idx:]
    
    # Select tracking samples from eval set
    track_samples = eval_data[:config.track_samples]
    
    print(f"Train samples: {len(train_data)}")
    print(f"Eval samples: {len(eval_data)}")
    print(f"Tracking samples: {len(track_samples)}")
    
    # Load processor and model
    print(f"\n[2/6] Loading model: {config.model_name}")
    processor = TrOCRProcessor.from_pretrained(config.model_name)
    model = VisionEncoderDecoderModel.from_pretrained(config.model_name)
    
    # Configure model
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.max_length = 128
    model.config.early_stopping = True
    model.config.no_repeat_ngram_size = 3
    model.config.length_penalty = 2.0
    model.config.num_beams = 4
    
    # Set device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")
    
    # Get base model comparison (before training)
    print("\n[3/6] Running base model comparison...")
    model.to(device)
    base_comparison = run_inference_comparison(model, processor, track_samples, device)
    base_avg_cer = sum(r['cer'] for r in base_comparison) / len(base_comparison)
    print(f"Base model average CER: {base_avg_cer:.4f}")
    
    # Create datasets with augmentation
    print("\n[4/6] Preparing datasets...")
    augmentor = ImageAugmentor(config.augmentation_prob) if config.augmentation_enabled else None
    train_dataset = create_dataset_v2(train_data, processor, augmentor)
    eval_dataset = create_dataset_v2(eval_data, processor, None)  # No augmentation for eval
    
    # Training arguments
    print("\n[5/6] Setting up training...")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=config.save_total_limit,
        predict_with_generate=True,
        fp16=config.fp16,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        push_to_hub=False,
        report_to="none",
        lr_scheduler_type="cosine",  # Cosine annealing
    )
    
    # Create trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=processor.tokenizer,
        data_collator=default_data_collator,
        compute_metrics=lambda pred: compute_metrics(pred, processor),
    )
    
    # Train
    print("\n[6/6] Starting training...")
    start_time = time.time()
    trainer.train()
    training_time = time.time() - start_time
    
    # Save final model
    print("\n[DONE] Saving final model...")
    final_dir = output_dir / 'final'
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))
    
    # Get fine-tuned model comparison
    print("\nRunning fine-tuned model comparison...")
    finetuned_comparison = run_inference_comparison(model, processor, track_samples, device)
    finetuned_avg_cer = sum(r['cer'] for r in finetuned_comparison) / len(finetuned_comparison)
    print(f"Fine-tuned model average CER: {finetuned_avg_cer:.4f}")
    
    # Calculate improvement
    improvement = (base_avg_cer - finetuned_avg_cer) / base_avg_cer * 100 if base_avg_cer > 0 else 0
    
    # Save comprehensive comparison results
    comparison_results = {
        'timestamp': datetime.now().isoformat(),
        'training_time_seconds': round(training_time, 2),
        'config': asdict(config),
        'metrics': {
            'base_model_cer': round(base_avg_cer, 4),
            'finetuned_cer': round(finetuned_avg_cer, 4),
            'improvement_percent': round(improvement, 2),
        },
        'samples': {
            'base_model': base_comparison,
            'finetuned': finetuned_comparison,
        }
    }
    
    comparison_path = output_dir / 'comparison_results.json'
    with open(comparison_path, 'w', encoding='utf-8') as f:
        json.dump(comparison_results, f, indent=2, ensure_ascii=False)
    
    # Also save to models root for easy frontend access
    models_comparison = project_root / 'models' / 'latest_comparison.json'
    models_comparison.parent.mkdir(parents=True, exist_ok=True)
    with open(models_comparison, 'w', encoding='utf-8') as f:
        json.dump(comparison_results, f, indent=2, ensure_ascii=False)
    
    # Print summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Training time: {training_time/60:.1f} minutes")
    print(f"\nBase model CER:      {base_avg_cer:.4f}")
    print(f"Fine-tuned CER:      {finetuned_avg_cer:.4f}")
    print(f"Improvement:         {improvement:.1f}%")
    print(f"\nModel saved to: {final_dir}")
    print(f"Comparison saved to: {comparison_path}")
    
    # Print sample comparisons
    print("\n" + "-" * 60)
    print("SAMPLE COMPARISONS")
    print("-" * 60)
    for i, (base, finetuned) in enumerate(zip(base_comparison, finetuned_comparison)):
        print(f"\nSample {i+1}: {base['image']}")
        print(f"  Ground truth: {base['ground_truth'][:60]}...")
        print(f"  Base model:   {base['prediction'][:60]}... (CER: {base['cer']:.2f})")
        print(f"  Fine-tuned:   {finetuned['prediction'][:60]}... (CER: {finetuned['cer']:.2f})")


if __name__ == "__main__":
    main()
