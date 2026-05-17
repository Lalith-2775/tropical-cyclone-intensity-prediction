"""
Step 5: Final SVR — Best Parameters + Evaluation + Plots
=========================================================
Uses best params from Grid Search: C=150, epsilon=1.0, gamma=0.0005

Loads from Drive → MyDrive/project10k/:
  capsnet_features.npy
  labels_10k.npy

Saves to Drive → MyDrive/project10k/:
  svr_model.pkl
  svr_scaler.pkl
  svr_predictions.npy
  svr_true_labels.npy
"""

from google.colab import drive
drive.mount('/content/drive')

import numpy as np, os, pickle
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
DATA_DIR = '/content/drive/MyDrive/project/project10k'
FEATURES_PATH = os.path.join(DATA_DIR, 'capsnet_features.npy')
LABELS_PATH   = os.path.join(DATA_DIR, 'labels_10k.npy')

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
features = np.load(FEATURES_PATH)
labels   = np.load(LABELS_PATH).astype(np.float32)

print("Features:", features.shape)
print("Labels:", labels.shape)

# ─────────────────────────────────────────────
# TRAIN TEST SPLIT
# ─────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    features, labels, test_size=0.2, random_state=42)

# ─────────────────────────────────────────────
# SCALING
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

# ─────────────────────────────────────────────
# MODEL (BEST PARAMS)
# ─────────────────────────────────────────────
svr = SVR(kernel='rbf', C=150, epsilon=1.0, gamma=0.0005)

print("\nTraining SVR...")
svr.fit(X_tr, y_tr)

# ─────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────
y_pred = svr.predict(X_te)

# ─────────────────────────────────────────────
# EVALUATION METRICS
# ─────────────────────────────────────────────
mse  = mean_squared_error(y_te, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_te, y_pred)
r2   = r2_score(y_te, y_pred)

# Custom metrics
residuals = y_pred - y_te
within5 = np.sum(np.abs(residuals) <= 5.0)
accuracy = (within5 / len(y_te)) * 100
mape = np.mean(np.abs(residuals / (y_te + 1e-8)) * 100)

# ─────────────────────────────────────────────
# PRINT RESULTS
# ─────────────────────────────────────────────
print("\n" + "="*50)
print("        FINAL EVALUATION METRICS")
print("="*50)

print(f"RMSE       : {rmse:.4f} knots")
print(f"MAE        : {mae:.4f} knots")
print(f"MSE        : {mse:.4f}")
print(f"R² Score   : {r2:.4f}")

print("="*50)

# ─────────────────────────────────────────────
# ACTUAL vs PREDICTED TABLE
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("        ACTUAL vs PREDICTED VALUES")
print("="*60)

print(f"{'Index':<8}{'Actual':<12}{'Predicted':<12}{'Error':<10}")

for i in range(50):
    actual = y_te[i]
    pred   = y_pred[i]
    error  = pred - actual
    print(f"{i:<8}{actual:<12.2f}{pred:<12.2f}{error:<10.2f}")

print("="*60)

# ─────────────────────────────────────────────
# PREDICTION CURVE — 100 SAMPLES
# ─────────────────────────────────────────────
plt.figure(figsize=(14,6))
n = 100
plt.plot(y_te[:n], label="Actual", linewidth=2)
plt.plot(y_pred[:n], label="Predicted", linewidth=2)
plt.xlabel("Samples", fontsize=12)
plt.ylabel("Cyclone Intensity", fontsize=12)
plt.title("Prediction Curve (100 Samples)", fontsize=14)
plt.legend(fontsize=12)
plt.grid()
plt.show()

# ─────────────────────────────────────────────
# PREDICTION CURVE — 1000 SAMPLES
# ─────────────────────────────────────────────
plt.figure(figsize=(14,6))
n = 1000
plt.plot(y_te[:n], label="Actual", linewidth=2)
plt.plot(y_pred[:n], label="Predicted", linewidth=2)
plt.xlabel("Samples", fontsize=12)
plt.ylabel("Cyclone Intensity", fontsize=12)
plt.title("Prediction Curve (1000 Samples)", fontsize=14)
plt.legend(fontsize=12)
plt.grid()
plt.show()

# ─────────────────────────────────────────────
# SAVE MODEL
# ─────────────────────────────────────────────
with open(os.path.join(DATA_DIR, 'svr_model.pkl'), 'wb') as f:
    pickle.dump(svr, f)

with open(os.path.join(DATA_DIR, 'svr_scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

np.save(os.path.join(DATA_DIR, 'svr_predictions.npy'), y_pred)
np.save(os.path.join(DATA_DIR, 'svr_true_labels.npy'), y_te)

print("\nModel and results saved successfully!")
print(f"  svr_model.pkl   → C=150, epsilon=1.0, gamma=0.0005")
print(f"  svr_scaler.pkl  → StandardScaler")
print(f"  svr_predictions.npy")
print(f"  svr_true_labels.npy")
