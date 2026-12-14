# Flower Species Classification Service

A deep learning-based web application for classifying flower species from images, developed as a semester project for the Deep Learning course.

---

## Project Overview

This project implements an end-to-end machine learning pipeline for flower image classification. The workflow covers exploratory data analysis (EDA), data preprocessing and augmentation, neural network training and evaluation, modular Python inference scripts, and an interactive web prototype built with Streamlit.

The classifier targets 5 flower categories:
1. Daisy (`daisy`)
2. Dandelion (`dandelion`)
3. Roses (`roses`)
4. Sunflowers (`sunflowers`)
5. Tulips (`tulips`)

---

## Dataset & Reproducible Splits

The project uses the [Flowers Dataset from Kaggle](https://www.kaggle.com/datasets/rahmasleam/flowers-dataset) containing **3,670** valid RGB images across the 5 classes with 0 corrupted files. Exact MD5 deduplication removes 2 within-class duplicates (`sunflowers`) and 1 cross-class conflicting duplicate (`roses` / `tulips`), leaving **3,666** unique images with zero leakage across splits.

Place class folders under `data/<class_name>/` (local `data/` files and generated splits are ignored by Git), then generate the deduplicated stratified split (`train` / `val` / `test` = `2566` / `550` / `550` with `random_state=42`):

```bash
python -m src.make_splits
```

Standardized preprocessing targets `224x224` input resolution with ImageNet normalization, applying light augmentations (`RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`) on the training set and deterministic resize + normalization on validation and test sets.

---

## Project Structure

```text
flower_app/
├── data/
│   └── splits.csv                  # Generated locally (gitignored)
├── notebooks/
│   └── 01_eda_and_preprocessing.ipynb
├── src/
│   ├── __init__.py
│   ├── transforms.py               # Input constants and train/eval transforms
│   ├── dataset.py                  # Dataset and DataLoader utilities
│   └── make_splits.py              # Reproducible stratified split generator
├── requirements.txt
└── README.md
```

---

## Setup & Usage

Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

Verify data loading and batch shapes:

```bash
python -c "from src.dataset import create_dataloaders; tr, va, te = create_dataloaders(batch_size=8); x, y = next(iter(tr)); print(x.shape, y.shape)"
```

Run the Streamlit prototype once the trained model weights and inference module are ready:

```bash
streamlit run app.py
```