# House Recognition Pipeline

This workspace is treated as binary classification only. Use `train.csv` as the
label source and submit only `0` or `1` in `answer`.

## Environment

```powershell
conda env create -f environment-house-cuda.yml
conda run -n house_cuda python -m pip install -r requirements-house-cuda.txt
conda run -n house_cuda python house_pipeline.py env-check --require-cuda
```

If CUDA wheels are already installed elsewhere, run the same `env-check` command
from that environment before training.

## Validation and Smoke Test

```powershell
conda run -n house_cuda python house_pipeline.py validate-data
conda run -n house_cuda python house_pipeline.py smoke-overfit --require-cuda --workers 0
```

## Full Training

Train the three planned backbones sequentially with 5 folds and TTA:

```powershell
conda run -n house_cuda python house_pipeline.py train --require-cuda --model-key all --folds 5 --epochs 20 --warmup-epochs 1 --patience 5 --tta --workers 0
```

Outputs are written under `outputs/house_cuda_run/`. Each model directory
contains checkpoints, OOF probabilities, test probabilities, metrics, and a
single-model submission.

## Ensemble Submission

```powershell
conda run -n house_cuda python house_pipeline.py ensemble --run-dir outputs/house_cuda_run --model-keys tf_efficientnetv2_s,convnext_tiny
conda run -n house_cuda python house_pipeline.py ensemble --run-dir outputs/house_cuda_run --model-keys tf_efficientnetv2_s,convnext_tiny,efficientnet_b3
```

Submit in this order:

1. Best single model submission from its model directory.
2. Two-model ensemble.
3. Three-model ensemble.

Before submitting, verify the generated CSV has 1,550 rows and binary answers:

```powershell
python -c "import pandas as pd; s=pd.read_csv('outputs/house_cuda_run/ensemble_tf_efficientnetv2_s_convnext_tiny_efficientnet_b3/submission_ensemble_tf_efficientnetv2_s_convnext_tiny_efficientnet_b3.csv'); print(len(s), s.answer.isna().sum(), sorted(s.answer.unique()))"
```
