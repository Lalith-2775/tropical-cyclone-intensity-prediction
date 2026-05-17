"""
Step 1: Load & Prepare Dataset (FIXED FOR 10k + CORRECT ORDER)
===============================================================
Fixes applied:
  1. SUBSET_SIZE increased to 10000 (was 10000)
  2. Normalization REMOVED from Step 1 — moved to Step 2
     Paper order: Load raw → GF on raw → normalize
     Previous wrong order: Load raw → normalize → GF
  3. Saves RAW (unnormalized) images_ready.npy
  4. Labels saved as raw Vmax knots (correct — no change)
  5. Stratified sampling kept — ensures all intensity ranges covered

Upload to Colab sidebar before running:
  combined_raw_dataset.npz  — full 47k dataset
  cyclone_labels.csv        — Vmax labels

Outputs saved to Drive → MyDrive/project/pipeline_output/:
  images_ready.npy   — (10000, 64, 64, 1) RAW pixel values
  labels_ready.npy   — (10000,) Vmax in knots
"""

# ── Mount Drive ───────────────────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR = '/content/drive/MyDrive/project'
NPZ_PATH = os.path.join(DATA_DIR, 'combined_raw_dataset.npz')
CSV_PATH = os.path.join(DATA_DIR, 'cyclone_labels.csv')
OUT_DIR  = os.path.join(DATA_DIR, 'pipeline_output')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Settings ──────────────────────────────────────────────────────────────────
SUBSET_SIZE = 10000
RANDOM_SEED = 42

# ════════════════════════════════════════════════════════════════════════════
# STEP 1a: Load images
# ════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  STEP 1a: Loading images from NPZ")
print("=" * 60)

npz    = np.load(NPZ_PATH)
images = npz['X']                              # (47381, 64, 64, 1)

print(f"  Full images shape : {images.shape}")
print(f"  Pixel range       : {images.min():.2f} – {images.max():.2f}")
print(f"  dtype             : {images.dtype}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1b: Load labels
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 1b: Loading Vmax labels from CSV")
print("=" * 60)

df     = pd.read_csv(CSV_PATH)
labels = df['Vmax'].values.astype(np.float32)

print(f"  Full labels shape : {labels.shape}")
print(f"  Vmax range        : {labels.min():.1f} – {labels.max():.1f} knots")
print(f"  Vmax mean         : {labels.mean():.1f} knots")

# Alignment check
if len(images) != len(labels):
    raise ValueError(f"Mismatch: {len(images)} images vs {len(labels)} labels")
print(f"  Alignment check   : PASSED ({len(images)} rows match)")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1c: Stratified sampling — 10k balanced across intensity ranges
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"  STEP 1c: Stratified sampling ({SUBSET_SIZE} samples)")
print("=" * 60)

# Bin labels into 8 intensity ranges for stratification
# More bins = better coverage of all TC intensities
bins          = np.linspace(labels.min(), labels.max(), 9)
labels_binned = np.digitize(labels, bins, right=True)

print(f"  Stratification bins: {np.round(bins).astype(int).tolist()}")
print(f"  Bin counts (full dataset):")
for b in range(1, 9):
    count = np.sum(labels_binned == b)
    pct   = count / len(labels) * 100
    print(f"    Bin {b} ({bins[b-1]:.0f}–{bins[b]:.0f} kts): {count} samples ({pct:.1f}%)")

images_subset, _, labels_subset, _ = train_test_split(
    images, labels,
    train_size  = SUBSET_SIZE,
    stratify    = labels_binned,
    random_state= RANDOM_SEED
)

print(f"\n  Subset images shape : {images_subset.shape}")
print(f"  Subset labels shape : {labels_subset.shape}")
print(f"  Subset Vmax range   : {labels_subset.min():.1f} – {labels_subset.max():.1f} knots")
print(f"  Subset Vmax mean    : {labels_subset.mean():.1f} knots")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1d: Save RAW images (NO normalization here)
# FIX: Normalization moved to Step 2, AFTER Gaussian filter
# Paper order: raw images → GF → normalize → CapsNet
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 1d: Saving RAW images and labels")
print("  NOTE: Normalization is done in Step 2, after Gaussian filter")
print("        Paper order: raw → GF → normalize → CapsNet")
print("=" * 60)

images_path = os.path.join(OUT_DIR, 'images_ready.npy')
labels_path = os.path.join(OUT_DIR, 'labels_ready.npy')

np.save(images_path, images_subset.astype(np.float32))
np.save(labels_path, labels_subset)

print(f"  Saved images : {images_path}")
print(f"    shape = {images_subset.shape}")
print(f"    pixel range = {images_subset.min():.2f} – {images_subset.max():.2f} (raw, not normalized)")
print(f"  Saved labels : {labels_path}")
print(f"    shape = {labels_subset.shape}")
print(f"    Vmax range = {labels_subset.min():.1f} – {labels_subset.max():.1f} knots")

# ════════════════════════════════════════════════════════════════════════════
# STEP 1e: Visualization
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 1e: Visualization")
print("=" * 60)

# Show sample images
fig, axes = plt.subplots(1, 5, figsize=(15, 3))
for i, ax in enumerate(axes):
    idx = i * 2000
    ax.imshow(images_subset[idx, :, :, 0], cmap='gray')
    ax.set_title(f"{labels_subset[idx]:.0f} kts")
    ax.axis('off')

# Label distribution
plt.figure(figsize=(10, 4))
plt.hist(labels_subset, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
plt.title(f'Subset Label Distribution (n={SUBSET_SIZE})')
plt.xlabel('Vmax (knots)')
plt.ylabel('Count')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("  STEP 1 COMPLETE!")
print("=" * 60)
print(f"  Subset size  : {SUBSET_SIZE} samples")
print(f"  Images saved : images_ready.npy  {images_subset.shape}  (RAW pixels)")
print(f"  Labels saved : labels_ready.npy  {labels_subset.shape}  (raw Vmax knots)")
print()
print("  Next: Run Step 2 — Gaussian filter + normalize")
print("=" * 60)
