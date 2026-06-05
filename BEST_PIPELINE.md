# Best Pipeline: House Recognition (Binary Image Classification)

**Task:** Binary classification of Bangkok street-view house images  
**Best Single-Model Score:** 95.43% OOF Accuracy | Submission score indicator: **0.99090**  
**Best Model:** `tf_efficientnetv2_s`

---

## Overview

```
Raw Images
    │
    ▼
Data Validation & Label Preparation
    │
    ▼
5-Fold Stratified Cross-Validation
    │
    ├── Fold 0 ─┐
    ├── Fold 1  │
    ├── Fold 2  ├──► Training (Warmup → Finetune) ──► best.pt
    ├── Fold 3  │
    └── Fold 4 ─┘
                │
                ▼
        OOF Probability Aggregation
                │
                ▼
        Threshold Optimization (grid search)
                │
                ▼
        Test Inference + 4-Variant TTA
                │
                ▼
        Submission CSV (id, answer)
```

---

## 1. Dataset

| Item | Details |
|------|---------|
| Train images | 2,953 Bangkok street-view JPGs |
| Test images | 1,550 unlabeled images |
| Binary labels | 0 = non-target house, 1 = target house |
| Auxiliary labels | 6-class fine-grained labels (used as regularization) |
| Class balance | ~51.5% class 0 / ~48.5% class 1 (after binary conversion) |
| Validation strategy | Stratified 5-fold CV (seed=42) |

---

## 2. Best Model: `tf_efficientnetv2_s`

| Parameter | Value |
|-----------|-------|
| Backbone | `tf_efficientnetv2_s.in21k_ft_in1k` (ImageNet-21k pretrained) |
| Input size | 384 × 384 |
| Dropout | 0.2 |
| Batch size | 8 |
| Learning rate | 2e-4 |
| Weight decay | 1e-4 |

### Dual-Head Architecture

```
Image (384×384×3)
      │
      ▼
EfficientNetV2-S Backbone (pretrained, in21k_ft_in1k)
      │
      ├──► Dropout(0.2)
      │         │
      │         ├──► Binary Head  (Linear → 1 output)   ← Main task
      │         └──► Auxiliary Head (Linear → 6 outputs) ← Regularization
      │
      └── Loss = BCE_binary + 0.2 × CrossEntropy_aux
```

The auxiliary 6-class head acts as a regularizer, forcing the backbone to learn richer features beyond a simple binary split.

---

## 3. Training Pipeline

### Phase 1 — Warmup (1 epoch)

- Backbone **frozen** (only heads trainable)
- Learning rate: `3 × base_lr = 6e-4`
- Purpose: stabilize new classification heads before full fine-tuning

### Phase 2 — Fine-tune (up to 20 epochs)

- **All layers trainable**
- Optimizer: AdamW
- Scheduler: Cosine Annealing (`T_max = 20`)
- Early stopping: patience = 5 epochs (monitors val accuracy)
- Gradient clipping: max norm = 1.0
- Mixed precision (AMP): enabled on CUDA

### Loss Function

```
Binary Loss   = BCEWithLogitsLoss(pred_binary, smoothed_label)
Auxiliary Loss = CrossEntropyLoss(pred_aux, aux_label, label_smoothing=0.03)

Total Loss = Binary Loss + 0.2 × Auxiliary Loss

Label smoothing: target = target × (1 - 0.03) + 0.5 × 0.03
```

---

## 4. Data Augmentation

### Training Transforms

```
1. Resize(384 × 1.15, BICUBIC)             → 442×442
2. RandomResizedCrop(384, scale=[0.72,1.0], ratio=[0.9,1.1])
3. RandomHorizontalFlip(p=0.5)
4. ColorJitter(brightness=0.18, contrast=0.18, saturation=0.08, hue=0.02)
5. RandomRotation(7°)
6. ToTensor() → [0, 1]
7. Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
```

### Evaluation / TTA Transforms

```
Variant A (no crop):    Resize(384, BICUBIC)     + Normalize
Variant B (center crop): Resize(442, BICUBIC) → CenterCrop(384) + Normalize
Variant C (hflip):       Variant A + HorizontalFlip
Variant D (crop+hflip):  Variant B + HorizontalFlip
```

---

## 5. Test-Time Augmentation (TTA)

At inference, each test image is passed through **4 augmentation variants**. The sigmoid probabilities are averaged:

```python
probs = mean([
    sigmoid(model(transform_A(img))),   # original
    sigmoid(model(transform_B(img))),   # center crop
    sigmoid(model(transform_C(img))),   # hflip
    sigmoid(model(transform_D(img))),   # crop + hflip
])
```

TTA reduces prediction variance and consistently improves final accuracy.

---

## 6. Threshold Optimization

Rather than using a fixed 0.5 threshold, the optimal threshold is found by grid search on the out-of-fold (OOF) probabilities:

```python
thresholds = linspace(0.01, 0.99, 981)
scores = [accuracy(y_true, oof_probs >= t) for t in thresholds]
best_threshold = thresholds[argmax(scores)]
# Tie-break: prefer threshold closest to 0.5
```

**Best threshold found:** `0.379`  
This is applied to both OOF evaluation and final test set prediction.

---

## 7. Results

### OOF Performance (tf_efficientnetv2_s, 5 folds)

| Metric | Value |
|--------|-------|
| OOF Accuracy | **95.43%** |
| Macro F1 | **95.43%** |
| Best Threshold | 0.379 |

### Confusion Matrix (OOF)

```
                   Predicted 0   Predicted 1
Actual 0              1447           73
Actual 1                62          1371
```

### Per-Class Metrics

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| 0 | 95.89% | 95.20% | 95.54% |
| 1 | 94.94% | 95.67% | 95.31% |

### Best Submission

```
outputs/house_cuda_run/current_best_submission_0.99090_tf_efficientnetv2_s.csv
```

---

## 8. Ensemble Strategy (Optional Upgrade)

If multiple models are fully trained, soft-voting ensemble can be applied:

```python
ens_oof  = mean([efficientnetv2_s_oof, convnext_tiny_oof, efficientnet_b3_oof], axis=0)
ens_test = mean([efficientnetv2_s_test, convnext_tiny_test, efficientnet_b3_test], axis=0)

best_threshold = optimize_threshold(ens_oof, y_true)
predictions = (ens_test >= best_threshold).astype(int)
```

Models planned for ensemble:

| Model | Status | Notes |
|-------|--------|-------|
| `tf_efficientnetv2_s` | Complete (5/5 folds) | Best single model |
| `convnext_tiny` | Partial (4/5 folds) | ~95.9% on completed folds |
| `efficientnet_b3` | Not started | Planned third model |

---

## 9. Running the Pipeline

```bash
# 1. Validate data
python house_pipeline.py validate-data

# 2. Quick smoke test (optional)
python house_pipeline.py smoke-overfit --model smoke_efficientnet_b0 --epochs 3

# 3. Train best model (5-fold)
python house_pipeline.py train --model tf_efficientnetv2_s --output-dir outputs/house_cuda_run

# 4. Make submission from single model
python house_pipeline.py make-submission \
  --model-dirs outputs/house_cuda_run/tf_efficientnetv2_s \
  --output-dir outputs/house_cuda_run

# 5. (Optional) Ensemble multiple models
python house_pipeline.py ensemble \
  --model-dirs outputs/house_cuda_run/tf_efficientnetv2_s outputs/house_cuda_run/convnext_tiny \
  --output-dir outputs/house_cuda_run
```

---

## 10. Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| ImageNet-21k pretrained backbone | Much stronger initialization than ImageNet-1k for fine-grained visual tasks |
| 384px input size | EfficientNetV2-S is optimized for this resolution; larger inputs capture more detail |
| Auxiliary 6-class head | Prevents the backbone from collapsing features to a trivial binary split |
| Label smoothing (0.03) | Reduces overconfident predictions, improves generalization |
| Warmup phase | Stabilizes randomly-initialized heads before unfreezing the backbone |
| TTA (4 variants) | ~0.5-1% accuracy gain with no additional training cost |
| Threshold tuning | Optimal threshold shifts from 0.5 due to subtle class imbalance |
| Early stopping (patience=5) | Prevents overfitting; most folds converge within 2-7 epochs |
| AMP (mixed precision) | ~2× speedup on CUDA with negligible accuracy loss |
