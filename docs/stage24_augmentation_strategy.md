# Word Dataset Augmentation Strategy

## Problem Statement
Training parameters alone are not sufficient to improve TrOCR word recognition. The current word dataset is too small, leading to overfitting and limited generalization. Dataset augmentation is a more effective approach to increase training data diversity.

## Solution: Multi-Technique Augmentation

The new `stage24_augment_words.py` script applies realistic augmentations that simulate:
- **Handwriting variations**: rotation, shear, elastic deformations
- **Scanner/camera artifacts**: noise, blur, brightness/contrast variations
- **Natural document variations**: scaling, padding changes

## Augmentation Techniques

### 1. **Rotation** (±15°)
- Simulates images scanned at slight angles
- Probability: 60%

### 2. **Elastic Deformation** (α=30-70)
- Simulates organic handwriting distortions
- Applied with Gaussian smoothing for realism
- Probability: 50%

### 3. **Gaussian Noise** (σ=10)
- Simulates scanner noise and paper texture
- Probability: 40%

### 4. **Brightness/Contrast Adjustments**
- Brightness range: ±30
- Contrast range: 0.7-1.3
- Probability: 50%

### 5. **Shear Transformation** (±0.2)
- Simulates non-perpendicular scanning angles
- Probability: 40%

### 6. **Scaling** (0.9-1.1x)
- Simulates varying word sizes
- Probability: 30%

### 7. **Gaussian Blur** (kernel 1-3)
- Simulates motion blur and focus variations
- Probability: 30%

## Usage

### Basic usage (5x augmentation):
```bash
python src/ocr_model/stage24_augment_words.py \
    data/words \
    data/augmented \
    --manifests-dir data/augmented_manifests \
    --multiplier 5 \
    --seed 42
```

### Aggressive augmentation (10x multiplier):
```bash
python src/ocr_model/stage24_augment_words.py \
    data/words \
    data/augmented \
    --manifests-dir data/augmented_manifests \
    --multiplier 10 \
    --seed 42
```

### Custom parameters:
```bash
python src/ocr_model/stage24_augment_words.py \
    data/words \
    data/augmented \
    --multiplier 5 \
    --rotation-range -20 20 \
    --noise-std 15 \
    --brightness-range -50 50 \
    --seed 42
```

## Output Structure

```
data/augmented/
    word_001_aug_000.png      # Original word, first augmentation variant
    word_001_aug_001.png      # Original word, second augmentation variant
    word_001_aug_002.png      # ...
    ...

data/augmented_manifests/
    word_001_augmentations.json
    word_002_augmentations.json
    ...
```

## Manifest Format

Each manifest JSON contains:
- Original filename reference
- List of augmented filenames with applied transforms
- Augmentation config used
- Random seed for reproducibility

Example:
```json
{
  "original_file": "word_001.png",
  "augmentations": [
    {
      "augmented_filename": "word_001_aug_000.png",
      "transforms": ["rotate(-3.5°)", "noise(σ=10.0)", "shear(0.12)"]
    },
    {
      "augmented_filename": "word_001_aug_001.png",
      "transforms": ["elastic(α=45.3)", "brightness_contrast(B=10.5,C=0.95)"]
    }
  ],
  "config": { ... }
}
```

## Integration with Training

After augmentation, the training script (`stage33_train_trocr_words.py`) should:
1. Load images from both `data/words/` (original) and `data/augmented/` (augmented)
2. Shuffle them together during training
3. Optionally weight augmented samples differently if needed

Suggested training manifest structure:
```
{
  "samples": [
    {"image": "data/words/word_001.png", "label": "original", "weight": 1.0},
    {"image": "data/augmented/word_001_aug_000.png", "label": "augmented", "weight": 0.8},
    {"image": "data/augmented/word_001_aug_001.png", "label": "augmented", "weight": 0.8},
    ...
  ]
}
```

## Expected Improvements

- **Dataset size**: 5x-10x expansion
- **Diversity**: Multiple realistic variations per original word
- **Generalization**: Better performance on test data with similar augmentations
- **Robustness**: Model learns to handle scanning/writing variations

## Hyperparameter Tuning

If augmentation doesn't improve performance:
1. **Reduce intensity**: Lower σ for noise, smaller rotation range
2. **Increase diversity**: Higher multiplier (8-10 augmentations per word)
3. **Selective augmentation**: Disable transforms that hurt performance
4. **Different seed**: Try `--seed 123` for alternative variations

## Next Steps

1. Run augmentation on current word dataset
2. Update training script to use augmented images
3. Compare training curves (augmented vs. original-only)
4. Monitor validation accuracy and generalization
5. Adjust augmentation parameters based on results
