# Flower Species Classification Service

A deep learning-based web application for classifying flower species from images, developed as a semester project for the Deep Learning course (ІПЗ-43).

🌐 Live Demo: https://flower-classifier-ipz43.streamlit.app/

---

## Project Overview

This project implements an end-to-end computer vision pipeline for 5-class flower species classification: exploratory data analysis (EDA) with MD5 deduplication, reproducible stratified splits, training and evaluating both a **custom CNN built from scratch** (`CustomFlowerCNN`) and a **pretrained Transfer Learning model** (`MobileNetV2`), modular Python inference scripts, and an interactive **Streamlit** prototype with live model comparison.

Target flower categories:
1. Daisy (`daisy`)
2. Dandelion (`dandelion`)
3. Roses (`roses`)
4. Sunflowers (`sunflowers`)
5. Tulips (`tulips`)

---

## Dataset & Reproducible Splits

The project uses the [Flowers Dataset from Kaggle](https://www.kaggle.com/datasets/rahmasleam/flowers-dataset) containing **3,670** valid RGB images across the 5 classes with 0 corrupted files. Exact MD5 deduplication removes 2 within-class duplicates (`sunflowers`) and 1 cross-class conflicting duplicate (`roses` / `tulips`), leaving **3,666** unique images with zero leakage across splits.

To regenerate splits locally after placing class folders under `data/<class_name>/`:

```bash
python -m src.make_splits
```

This creates a deterministic stratified split (`train` / `val` / `test` = `2566` / `550` / `550`, `random_state=42`). All images are resized to `224x224` with ImageNet normalization; training data additionally uses `RandomHorizontalFlip`, `RandomRotation(15)`, and `ColorJitter`.

---

## Model Comparison (Test Set, 550 Images)

Both models were trained and evaluated on the exact same deduplicated splits using `src/evaluate.py`:

| Model | Approach | Test Accuracy | Test Macro F1 | Test Loss | Errors (of 550) | Parameters | Weight Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CustomFlowerCNN** | 4-block CNN trained from scratch (15 epochs) | 72.36% | 72.05% | 0.7135 | 152 | 422,437 | 1.62 MB |
| **MobileNetV2** | Transfer Learning (5 freeze + 10 fine-tune epochs) | **95.82%** | **95.78%** | **0.1112** | **23** | 2,230,277 | 8.74 MB |

Key findings:
- Transfer Learning with `MobileNetV2` improved Test Accuracy by **+23.46 percentage points** and reduced test errors nearly **7×** (from 152 down to 23).
- The hardest class pair for both models is `roses` vs `tulips`, where `MobileNetV2` reduced confusion errors from 44 down to 10.
- Full serialized evaluation metrics are stored in `reports/custom_cnn_metrics.json` and `reports/pretrained_metrics.json`.

---

## Project Structure

```text
flower_app/
├── app.py                                           # Streamlit web app (single & side-by-side comparison)
├── models/
│   ├── custom_cnn_best.pth                          # Trained CustomFlowerCNN weights (1.62 MB)
│   └── pretrained_best.pth                          # Trained MobileNetV2 weights (8.74 MB)
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb               # EDA, duplicate analysis, splits & augmentations
│   ├── 02_custom_cnn_baseline.ipynb                 # CustomFlowerCNN training, evaluation & error analysis
│   └── 03_transfer_learning_and_comparison.ipynb    # MobileNetV2 fine-tuning & model comparison
├── reports/
│   ├── custom_cnn_metrics.json                      # CustomFlowerCNN test evaluation report
│   └── pretrained_metrics.json                      # MobileNetV2 test evaluation report
├── sample_images/                                   # 5 test sample images for quick live demo
├── src/
│   ├── __init__.py
│   ├── transforms.py                                # Input constants and train/eval transforms
│   ├── dataset.py                                   # Dataset and DataLoader utilities
│   ├── make_splits.py                               # Deduplicated stratified split generator
│   ├── models.py                                    # CustomFlowerCNN and MobileNetV2 builders
│   ├── evaluate.py                                  # Unified evaluation, JSON reporting & Confusion Matrix
│   └── predict.py                                   # Modular deployment inference utilities
├── requirements.txt
└── README.md
```

---

## Setup & Running the Prototype

1. Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

2. Run the Streamlit web application (both trained model checkpoints are included in `models/`):

```bash
streamlit run app.py
```

3. Features available in the web prototype:
   - Upload any flower photo (`JPG`, `PNG`, `WEBP`) or test instantly with 5 built-in sample buttons.
   - Switch between **MobileNetV2**, **CustomFlowerCNN**, or **Side-by-Side Comparison Mode**.
   - Inspect per-class probability bar charts, low-confidence warnings (`< 60%`), and the overall model comparison dashboard.
