# Tropical Cyclone Intensity Prediction using CapsNet + SVR

## Overview
An end-to-end Machine Learning pipeline to predict Tropical Cyclone wind speed (Vmax in knots) from INSAT-3D infrared satellite imagery.

## Pipeline
```
Raw Images → Gaussian Filter → CapsNet (Feature Extraction) → GridSearchCV → SVR → Vmax Prediction
```

## Results
| Metric | Our Model | Paper (BBN) |
|--------|-----------|-------------|
| RMSE   | ~6.2744 knots | 5.89 knots |
| MAE    | ~4.25 knots  | 3.94 knots |
| R²     | 0.9500      | —          |

## Dataset
- **TCIR Dataset** — INSAT-3D Infrared Cyclone Images (2013–2021)
- 47,381 images | 64×64×1 | Pixel range: 0–345.83 K
- Labels: Vmax (wind speed in knots)

## Project Structure
```
tropical-cyclone-intensity-prediction/
│
├── 1_data_loading.py        — Load dataset, stratified sampling (10k)
├── 2_gaussian_filter.py     — Gaussian filter + normalize [0,1]
├── 3_capsnet.py             — CapsNet feature extraction (dual loss)
├── 4_grid_search.py         — Grid search SVR hyperparameter tuning
├── 5_svr.py                 — Final SVR model + evaluation + plots
│
├── outputs/                 — Plots and result files
├── models/                  — Saved model files (.keras, .pkl)
│
├── README.md
└── requirements.txt
```

## How to Run (Google Colab)
1. Upload `combined_raw_dataset.npz` and `cyclone_labels.csv` to Google Drive
2. Run `1_data_loading.py` → generates `images_ready.npy`, `labels_ready.npy`
3. Run `2_gaussian_filter.py` → generates `images_filtered.npy`
4. Run `3_capsnet.py` → generates `capsnet_features.npy`, `capsnet_model.keras`
5. Run `4_grid_search.py` → finds best SVR hyperparameters
6. Run `5_svr.py` → final model + evaluation metrics + plots

## Architecture (Base Paper: BMLMPA-TCIP, Ain Shams 2025)
- **Conv1**: 9×9, 256 filters, stride=1, ReLU
- **PrimaryCaps**: 3 networks, 6 members, dim=8
- **DigitCaps**: 32 capsules, dim=16, routing=3 → 512-D feature vector
- **Loss**: 0.3 × Margin Loss (Eq.7) + 0.7 × Regression MSE
- **SVR**: kernel=rbf, C=150, epsilon=1.0, gamma=0.0005

## Technologies
Python, TensorFlow, CapsNet, SVR, GridSearchCV, scipy, scikit-learn, NumPy, Matplotlib

## Team
- Kappala Lalith Kumar
- Pokuru Satheesh
- Napa Hari Teja
- Guide: Rajesh
