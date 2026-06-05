# House Recognition Hackathon — Full Pipeline Plan

## Problem Summary

| Item | Detail |
|------|--------|
| Task | Multi-class Image Classification (6 classes: 0–5) |
| Source | Street View images in Bangkok (ChokChai4, MrtSutthisan, etc.) |
| Train set | ~2,953 images + labels |
| Test set | 1,550 images (no labels) |
| Output | `submission.csv` → `id,answer` |
| Metric | Accuracy (assumed — typical for Kaggle classification) |

### Class Distribution (Severe Imbalance)

| Class | Count | % |
|-------|-------|---|
| 0 | 1,520 | 51.5% |
| 4 | 632 | 21.4% |
| 5 | 347 | 11.7% |
| 3 | 318 | 10.8% |
| 2 | 97 | 3.3% |
| 1 | 39 | 1.3% |

---

## Phase 1 — EDA & Data Understanding

### 1.1 Visualize sample images per class
- [ ] แสดงตัวอย่างรูป 5–10 รูปต่อ class เพื่อเข้าใจว่า class หมายถึงอะไร
- [ ] ตรวจสอบว่า class แทนความหมายอะไร (จำนวนชั้น? สไตล์บ้าน? ประเภทอาคาร?)

### 1.2 Image metadata analysis
- [ ] ขนาดรูปภาพ (width × height) — uniform หรือ variable?
- [ ] ตรวจสอบ corrupt/unreadable images
- [ ] วิเคราะห์ชื่อไฟล์: มุมกล้อง `s90`/`s270` (heading), `y0`/`y75` (pitch), `f90` (FOV) — อาจ augment ได้

### 1.3 Filename metadata extraction (optional feature)
```python
# ชื่อไฟล์มีข้อมูลซ่อนอยู่ เช่น:
# ChokChai4_img_13-7956791_100-6031267_a187_s90_y0_f90_1.jpg
# s90  = heading (0/90/180/270 degrees)
# y0   = pitch
# f90  = field of view
# อาจใช้เป็น metadata feature เสริม
```

---

## Phase 2 — Baseline Model

### 2.1 Environment setup
```bash
pip install torch torchvision timm pandas numpy scikit-learn matplotlib seaborn tqdm pillow
```

### 2.2 Data pipeline
```python
# train/val split: stratified 80/20
from sklearn.model_selection import train_test_split

# ImageDataset class
# - อ่านชื่อไฟล์จาก .csv
# - อ่านรูปจาก train/train/
# - return (image_tensor, label)
```

### 2.3 Baseline augmentation (train)
```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

### 2.4 Model: EfficientNet-B0 (baseline)
```python
import timm
model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=6)
```

### 2.5 Training config
| Param | Value |
|-------|-------|
| Epochs | 20 |
| Optimizer | AdamW |
| LR | 1e-4 |
| Scheduler | CosineAnnealing |
| Batch size | 32 |
| Loss | CrossEntropyLoss (with class weights) |

### 2.6 Handle class imbalance
```python
# Option A: Weighted CrossEntropy
class_weights = 1.0 / class_counts  # inverse frequency
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

# Option B: Oversampling (WeightedRandomSampler)
sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
```

---

## Phase 3 — Improve Model

### 3.1 Try stronger backbones
| Model | Params | Notes |
|-------|--------|-------|
| `efficientnet_b0` | 5.3M | Baseline — fast |
| `efficientnet_b3` | 12M | Better accuracy |
| `convnext_small` | 50M | Strong on street view |
| `vit_base_patch16_224` | 86M | Transformer — ลอง |
| `swin_base_patch4_window7_224` | 88M | Swin Transformer |

### 3.2 Advanced augmentation
```python
import albumentations as A

train_transform = A.Compose([
    A.RandomResizedCrop(224, 224, scale=(0.7, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(p=0.3),
    A.RandomBrightnessContrast(p=0.3),
    A.HueSaturationValue(p=0.2),
    A.GaussNoise(p=0.1),
    A.Normalize(...),
])
```

### 3.3 Training tricks
- [ ] **Mixup / CutMix** — ช่วย class imbalance
- [ ] **Label Smoothing** (`label_smoothing=0.1` ใน CrossEntropy)
- [ ] **Freeze backbone → unfreeze** (2-stage training)
- [ ] **Gradient Clipping** (`clip_grad_norm_`)
- [ ] **Early Stopping** (patience=5 บน val accuracy)

### 3.4 Learning rate strategy
```python
# Warmup + Cosine Decay
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-3, steps_per_epoch=len(train_loader), epochs=30
)
```

---

## Phase 4 — Validation Strategy

### 4.1 Stratified K-Fold (5-fold)
```python
from sklearn.model_selection import StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```
- Train 5 models แยกกัน
- Ensemble ตอน inference

### 4.2 Metrics to track
- **Accuracy** (primary — submission metric)
- **Macro F1-score** (เฉลี่ยทุก class เท่ากัน — ดีสำหรับ imbalanced)
- **Confusion Matrix** — ดูว่า class ไหน confuse กัน

### 4.3 Per-class accuracy
```python
from sklearn.metrics import classification_report
print(classification_report(y_true, y_pred))
```

---

## Phase 5 — Ensemble & Post-processing

### 5.1 Ensemble strategies
```python
# A: Majority voting (ง่าย)
final_pred = mode([model1_pred, model2_pred, model3_pred])

# B: Soft voting (ดีกว่า — average probabilities)
avg_probs = (probs1 + probs2 + probs3) / 3
final_pred = argmax(avg_probs)
```

### 5.2 Test-Time Augmentation (TTA)
```python
# Predict หลาย crops/flips แล้ว average
tta_predictions = []
for transform in [original, hflip, crop1, crop2]:
    pred = model(transform(image))
    tta_predictions.append(softmax(pred))
final = mean(tta_predictions).argmax()
```

### 5.3 Threshold tuning
- ถ้า metric ไม่ใช่ accuracy อาจต้อง tune threshold per-class
- ใช้ val set สำหรับ calibration

---

## Phase 6 — Submission

### 6.1 Generate submission
```python
import pandas as pd

sample_sub = pd.read_csv('sample_submission.csv')
# map test image id → predicted class
sample_sub['answer'] = predictions
sample_sub.to_csv('submission.csv', index=False)
```

### 6.2 Sanity checks before submit
- [ ] ไม่มี row ที่ `answer` เป็น empty
- [ ] `id` ครบทุก row (1,550 rows)
- [ ] Class อยู่ในช่วง 0–5 เท่านั้น
- [ ] Format ตรงกับ `sample_submission.csv`

---

## Execution Timeline

```
Day 1 (4h)
├── Phase 1: EDA + visualize classes (1h)
├── Phase 2: Baseline EfficientNet-B0 (3h)
└── → Submit baseline score

Day 2 (4h)
├── Phase 3: Try B3 / ConvNeXt + advanced augment (3h)
└── Phase 4: 5-Fold CV (1h)

Day 3 (2h)
├── Phase 5: Ensemble + TTA (1.5h)
└── Phase 6: Final submission (0.5h)
```

---

## Quick Start Code

```python
# run_baseline.py
import os, torch, timm, pandas as pd
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

TRAIN_DIR = "train/train"
TRAIN_CSV = "train/train/.csv"
TEST_DIR  = "test/test"
SUB_CSV   = "sample_submission.csv"
NUM_CLASSES = 6
EPOCHS = 20
BATCH = 32
LR = 1e-4

class HouseDataset(Dataset):
    def __init__(self, df, img_dir, transform=None, is_test=False):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fname = row['image_name'] if not self.is_test else row['id'] + '.jpg'
        img = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
        if self.transform:
            img = self.transform(img)
        if self.is_test:
            return img
        return img, int(row['class'])

# ... (training loop, inference loop)
```

---

## Key Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Class 1 มีแค่ 39 ตัวอย่าง | Oversample + class weights + augmentation |
| Test images อาจมาจาก location ใหม่ | ใช้ pretrained backbone ที่ generalize ดี |
| Overfitting จาก small dataset | Dropout, weight decay, strong augmentation |
| Train/test distribution shift | TTA + ensemble หลาย model |
