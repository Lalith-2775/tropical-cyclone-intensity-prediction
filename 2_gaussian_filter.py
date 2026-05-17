"""
Step 2: Gaussian Filter + Normalize (FIXED ORDER)
==================================================
Fixes applied:
  1. Gaussian filter applied to RAW images first
  2. Normalization applied AFTER Gaussian filter
     Paper order: raw → GF → normalize → CapsNet
     Previous wrong order: normalize → GF → CapsNet
  3. PIXEL_MAX = 345.83 (actual max of raw TCIR data)
  4. Visual comparison shows raw → GF → normalized side by side

Loads from Drive:
  pipeline_output/images_ready.npy  — RAW images from Step 1

Saves to Drive:
  pipeline_output/images_filtered.npy  — GF applied + normalized (0–1)
"""

# ── Mount Drive ───────────────────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

import numpy as np
import os
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = '/content/drive/MyDrive/project'
OUT_DIR     = os.path.join(DATA_DIR, 'pipeline_output')
IMAGES_PATH = os.path.join(OUT_DIR, 'images_ready.npy')
OUT_PATH    = os.path.join(OUT_DIR, 'images_filtered.npy')

# ── Settings ──────────────────────────────────────────────────────────────────
SIGMA     = 1.0      # Gaussian filter sigma — paper uses sigma=1
PIXEL_MAX = 345.83   # actual max pixel value of TCIR raw data

# ════════════════════════════════════════════════════════════════════════════
# STEP 2a: Load RAW images from Step 1
# ════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  STEP 2a: Loading images_ready.npy (RAW)")
print("=" * 60)

images = np.load(IMAGES_PATH)

print(f"  Loaded images shape : {images.shape}")
print(f"  Pixel range (raw)   : {images.min():.4f} – {images.max():.4f}")
print(f"  dtype               : {images.dtype}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2b: Apply Gaussian filter to RAW images
# FIX: GF applied BEFORE normalization — correct paper order
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"  STEP 2b: Applying Gaussian Filter to RAW images (sigma={SIGMA})")
print(f"  Paper order: raw images → GF → normalize")
print("=" * 60)

images_gf = np.zeros_like(images, dtype=np.float32)

for i in range(len(images)):
    images_gf[i, :, :, 0] = gaussian_filter(
        images[i, :, :, 0],
        sigma=SIGMA
    )
    if i % 2000 == 0:
        print(f"  Processed {i}/{len(images)} ...", flush=True)

print(f"\n  GF complete!")
print(f"  After GF (raw)      : {images_gf.min():.4f} – {images_gf.max():.4f}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2c: Normalize AFTER Gaussian filter
# FIX: normalize here, not in Step 1
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 2c: Normalizing to [0, 1] AFTER Gaussian filter")
print(f"  Dividing by PIXEL_MAX = {PIXEL_MAX}")
print("=" * 60)

images_filtered = images_gf / PIXEL_MAX

# Clip to [0,1] to handle any edge values
images_filtered = np.clip(images_filtered, 0.0, 1.0)

print(f"  After normalize     : {images_filtered.min():.4f} – {images_filtered.max():.4f}")
print(f"  Shape               : {images_filtered.shape}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2d: Save
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 2d: Saving images_filtered.npy")
print("=" * 60)

np.save(OUT_PATH, images_filtered)
print(f"  Saved : {OUT_PATH}")
print(f"  Shape : {images_filtered.shape}")
print(f"  Range : {images_filtered.min():.4f} – {images_filtered.max():.4f}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2e: Visual comparison — raw vs GF vs normalized
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 2e: Visual comparison")
print("=" * 60)

fig, axes = plt.subplots(3, 5, figsize=(15, 9))

for i in range(5):
    idx = i * 2000

    axes[0, i].imshow(images[idx, :, :, 0], cmap='gray')
    axes[0, i].set_title(f"Raw [{idx}]")
    axes[0, i].axis('off')

    axes[1, i].imshow(images_gf[idx, :, :, 0], cmap='gray')
    axes[1, i].set_title(f"After GF [{idx}]")
    axes[1, i].axis('off')

    axes[2, i].imshow(images_filtered[idx, :, :, 0], cmap='gray')
    axes[2, i].set_title(f"Normalized [{idx}]")
    axes[2, i].axis('off')

axes[0, 0].set_ylabel("Raw", fontsize=10)
axes[1, 0].set_ylabel("After GF", fontsize=10)
axes[2, 0].set_ylabel("Normalized", fontsize=10)

plt.suptitle('Step 2: Raw → Gaussian Filter → Normalize (correct paper order)',
             fontsize=11)
plt.tight_layout()
plt.show()

# Pixel distribution comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].hist(images[:5000, :, :, 0].flatten(),
             bins=50, color='steelblue', alpha=0.8)
axes[0].set_title('Raw pixel distribution')
axes[0].set_xlabel('Pixel value')

axes[1].hist(images_gf[:5000, :, :, 0].flatten(),
             bins=50, color='darkorange', alpha=0.8)
axes[1].set_title('After Gaussian filter (raw)')
axes[1].set_xlabel('Pixel value')

axes[2].hist(images_filtered[:5000, :, :, 0].flatten(),
             bins=50, color='green', alpha=0.8)
axes[2].set_title('After normalize [0,1]')
axes[2].set_xlabel('Pixel value')

plt.suptitle('Pixel value distributions at each stage', fontsize=11)
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("  STEP 2 COMPLETE!")
print("=" * 60)
print(f"  images_filtered.npy : {images_filtered.shape}")
print(f"  Pixel range         : {images_filtered.min():.4f} – {images_filtered.max():.4f}")
print(f"  Processing order    : raw → GF (sigma=1) → normalize ÷{PIXEL_MAX}")
print()
print("  Next: Run Cell 4 — CapsNet feature extraction")
print("  Upload images_filtered.npy + labels_ready.npy to Colab sidebar")
print("=" * 60)
