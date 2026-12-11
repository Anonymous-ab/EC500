# Multi-Source Covid-19 Detection Using 3D CT Scans

This repository provides inference test-only evaluation for the three proposed model of the project, baseline ResNet50-GRU, DINOv3 backbone + attention, and MedicalNet3d + attention. It loads **five separately trained fold checkpoints** per model, obtains one COVID probability per scan, and averages the five probabilities for the final prediction. 

## Contents

- `model_dinov3.py`: DINOv3 ViT-B/16 slice encoder with within-scan attention pooling.
- `model_resnet50_gru.py`: ResNet50 slice feature extractor + GRU.
- `model_medicalnet_3d.py`: MedicalNet-style 3D ResNet with spatial attention pooling.
- `test_models.py`: loads five checkpoints sequentially, predicts the same 30 scans, and ensembles probabilities.
- `requirements.txt`: Python dependencies.


## Installation

Python 3.10 or 3.11 is recommended:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Expected data layout

```text
DATA_ROOT/
  val/
    validation_covid.csv
    validation_non_covid.csv
    covid/
      <ct_scan_name>/
        slice_*.jpg
    non-covid/
      <ct_scan_name>/
        slice_*.jpg
```

## Five-checkpoint ensemble: 

For every scan $i$, each fold model returns a softmax COVID probability $p_{i,k}$. The script computes:

$$
\bar p_i = \frac{1}{5}\sum_{k=1}^{5}p_{i,k}
$$

The final class is COVID when \(\bar p_i \geq 0.5\), otherwise non-COVID. All main metrics (accuracy, balanced accuracy, precision, recall, F1, sensitivity, specificity, AUC, loss, confusion matrix, per-center metrics, and center-macro averages) are calculated from the **ensemble probability**. Checkpoints are loaded and evaluated one at a time to avoid holding five large models in GPU memory simultaneously. The CSV output also includes each fold's individual probability.

## Run test

Use five checkpoint paths in fold order. The examples below assume the checkpoint files are named `fold_1/best_model.pt` through `fold_5/best_model.pt`.

### ResNet50 + GRU baseline

```bash
python test_models.py --model resnet50_gru \\
  --data-root /path/to/DATA_ROOT \\
  --val-covid-csv /path/to/DATA_ROOT/val/validation_covid.csv \\
  --val-non-covid-csv /path/to/DATA_ROOT/val/validation_non_covid.csv \\
  --sample-json test_samples_30.json \\
  --checkpoints /path/to/resnet50_gru/fold_1/best_model.pt /path/to/resnet50_gru/fold_2/best_model.pt /path/to/resnet50_gru/fold_3/best_model.pt /path/to/resnet50_gru/fold_4/best_model.pt /path/to/resnet50_gru/fold_5/best_model.pt \\
  --output-dir outputs/resnet50_gru --batch-size 1
```

### DINOv3 + slice attention

```bash
python test_models.py --model dinov3 \\
  --data-root /path/to/DATA_ROOT \\
  --val-covid-csv /path/to/DATA_ROOT/val/validation_covid.csv \\
  --val-non-covid-csv /path/to/DATA_ROOT/val/validation_non_covid.csv \\
  --sample-json test_samples_30.json \\
  --checkpoints /path/to/dinov3/fold_1/best_model.pt /path/to/dinov3/fold_2/best_model.pt /path/to/dinov3/fold_3/best_model.pt /path/to/dinov3/fold_4/best_model.pt /path/to/dinov3/fold_5/best_model.pt \\
  --dino-pretrained-dir /path/to/dinov3 \\
  --output-dir outputs/dinov3 --batch-size 1
```

### MedicalNet 3D ResNet + spatial attention

```bash
python test_models.py --model medicalnet3d \\
  --data-root /path/to/DATA_ROOT \\
  --val-covid-csv /path/to/DATA_ROOT/val/validation_covid.csv \\
  --val-non-covid-csv /path/to/DATA_ROOT/val/validation_non_covid.csv \\
  --sample-json test_samples_30.json \\
  --checkpoints /path/to/medicalnet3d/fold_1/best_model.pt /path/to/medicalnet3d/fold_2/best_model.pt /path/to/medicalnet3d/fold_3/best_model.pt /path/to/medicalnet3d/fold_4/best_model.pt /path/to/medicalnet3d/fold_5/best_model.pt \\
  --output-dir outputs/medicalnet3d --batch-size 1
```

Add `--amp` for CUDA automatic mixed precision. `--num-workers` controls data-loader workers. `--dino-pretrained-dir` loads the DINOv3 ViT-B/16 architecture configuration and weights (provided in the dinov3 folder in the Google Drive link); it is not a pretrained weight checkpoint.

## Outputs

- `test_predictions.csv` and `heldout_val_test_predictions.csv`: ground truth, ensemble prediction, ensemble COVID probability, and all five fold-specific COVID probabilities.
- `test_metrics.json` and `heldout_val_test_metrics.json`: ensemble pooled metrics, per-center metrics, and center-macro averages.
- `heldout_test_auc_by_center.png`, `heldout_test_loss_by_center.png`, `heldout_test_macro_f1_by_center.png`, `heldout_test_accuracy_by_center.png`: center comparison plots.

## Data and Model weights

Please refer to the Google Drive link: https://drive.google.com/drive/folders/10E7aFOeH3v7rjAD7w7J8nmnumNMHM6Mb?dmr=1&ec=wgc-drive-%5Bmodule%5D-goto for each model's fold-wise checkpoints, 30 test samples (stratified by center and class), and the pretrained weight and configurations for running the DINOv3-based model.
