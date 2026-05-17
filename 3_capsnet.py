"""
Cell 4 — CapsNet Feature Extraction (REWRITTEN — Pure Feature Extractor)
=========================================================================
KEY CHANGE FROM PREVIOUS VERSION:
  BEFORE: CapsNet trained as CLASSIFIER with margin loss (32 Vmax bins)
          → capsule norms encode "probability of class k" not regression signal
          → SVR receives classification-tuned features → RMSE = 9.74

  NOW:    CapsNet trained as PURE FEATURE EXTRACTOR with DUAL LOSS:
            1. Margin loss  (Eq.7 — keeps paper-exact CapsNet math)   weight=0.3
            2. Regression loss (MSE on Vmax directly from features)   weight=0.7
          → capsule features are aligned to predict actual Vmax values
          → SVR receives regression-aligned features → RMSE closer to 5.89

WHY DUAL LOSS (not pure regression only):
  • Margin loss preserves the exact CapsNet paper architecture (Eq.7)
  • Regression head directly aligns 512-D features with Vmax scale
  • Combined loss forces both structural learning + value prediction
  • This matches the paper's intent: CapsNet extracts features,
    BBN/SVR predicts intensity — CapsNet must produce regression-useful features

Architecture (unchanged — paper-exact):
  Input(64×64×1)
  → Conv1(9×9, 256 filters, stride=1, ReLU)
  → MaxPool(2×2)
  → PrimaryCapsule(3 networks, 6 members, 9×9 stride=2, dim=8)
  → DigitCapsule(32 capsules, dim=16, routing=3)    → (B, 32, 16)
  → Flatten                                          → (B, 512)
  → Dense(1, linear)                                 → (B, 1)  [regression head]

Training:
  loss = 0.3 × margin_loss(caps_out, onehot) + 0.7 × mse_loss(vmax_pred, vmax_true)
  Optimizer: Adam, lr=0.0005, clipnorm=1.0
  Epochs: 60, batch=16, patience=10

Feature extraction:
  Features = DigitCapsule output → flatten → (512,)  [NOT regression head]
  This 512-D vector is fed to StandardScaler → SVR

Upload to Colab sidebar before running:
  images_filtered.npy  — from Step 2 (GF + normalized, 64×64×1)
  labels_ready.npy     — from Step 1 (raw Vmax knots)

Outputs saved to Drive → MyDrive/project10k/:
  capsnet_features.npy   — (10000, 512) regression-aligned features
  labels_10k.npy         — (10000,) matching Vmax labels
  capsnet_model.keras    — feature extractor model (UI loads this)
"""

# ── Mount Drive ───────────────────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

import numpy as np
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

# ── Paths ─────────────────────────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

import os

# ============================================================
# ORIGINAL DATA (ALREADY EXISTS)
# ============================================================
DATA_DIR = '/content/drive/MyDrive/project'

RAW_IMAGES_PATH = '/content/drive/MyDrive/project/combined_raw_dataset.npz'
LABELS_PATH     = '/content/drive/MyDrive/project/cyclone_labels.csv'

# ============================================================
# BASE_DIR (FOR PROCESSED + MODEL FILES)
# ============================================================
BASE_DIR = '/content/drive/MyDrive/project/project10k'
os.makedirs(BASE_DIR, exist_ok=True)

# ============================================================
# INPUT FILES (AFTER PREPROCESSING)
# ============================================================
FILTERED_PATH = '/content/drive/MyDrive/project/project10k/images_filtered.npy'
LABELS_PATH   = '/content/drive/MyDrive/project/project10k/labels_ready.npy'
# ============================================================
# OUTPUT FILES
# ============================================================
FEATURES_PATH = '/content/drive/MyDrive/project/project10k/capsnet_features.npy'
LABELS_OUT    = '/content/drive/MyDrive/project/project10k/labels_10k.npy'
MODEL_PATH    = '/content/drive/MyDrive/project/project10k/capsnet_model.keras'

# ── Settings ──────────────────────────────────────────────────────────────────
NUM_SAMPLES  = 10000
BATCH_SIZE   = 16
EPOCHS       = 60        # more epochs since dual loss converges differently
NUM_CLASSES  = 32        # kept for margin loss — paper uses 32 Vmax bins
CAPS_DIM     = 16        # capsule dimension — paper value
ROUTING_ITER = 3         # dynamic routing iterations — paper value
CLIP_NORM    = 1.0       # gradient clipping

# Margin loss constants — paper Eq.7 (unchanged)
M_PLUS  = 0.9
M_MINUS = 0.1
LAMBDA  = 0.5

# Dual loss weights
MARGIN_LOSS_WEIGHT     = 0.3   # keeps CapsNet paper structure
REGRESSION_LOSS_WEIGHT = 0.7   # aligns features with Vmax scale

PIXEL_MAX = 345.83   # for UI preprocessing
VMAX_MIN  = 10.0
VMAX_MAX  = 185.0

# Bins for margin loss (one-hot encoding of Vmax)
GLOBAL_BINS        = np.linspace(VMAX_MIN, VMAX_MAX, NUM_CLASSES + 1)
GLOBAL_BIN_CENTERS = (GLOBAL_BINS[:-1] + GLOBAL_BINS[1:]) / 2.0

np.random.seed(42)
tf.random.set_seed(42)


def encode_labels(labels):
    """Convert Vmax knots → one-hot (32,) for margin loss."""
    classes = np.clip(np.digitize(labels, GLOBAL_BINS) - 1, 0, NUM_CLASSES - 1)
    return tf.keras.utils.to_categorical(classes, NUM_CLASSES).astype(np.float32)


def normalize_vmax(labels):
    """
    Normalize Vmax to [0,1] for regression head MSE loss.
    Keeps loss scale stable during training.
    """
    return ((labels - VMAX_MIN) / (VMAX_MAX - VMAX_MIN)).astype(np.float32)


def denormalize_vmax(pred_norm):
    """Convert regression head output [0,1] → Vmax knots."""
    return pred_norm * (VMAX_MAX - VMAX_MIN) + VMAX_MIN


# ════════════════════════════════════════════════════════════════════════════
# SQUASH — Eq.4 (unchanged from paper)
# ════════════════════════════════════════════════════════════════════════════
def squash(vectors, axis=-1):
    """
    Non-linear squashing activation — CapsNet Eq.4.
    Ensures short vectors → ~0, long vectors → length < 1.
    """
    s_sq  = tf.reduce_sum(tf.square(vectors), axis=axis, keepdims=True)
    scale = s_sq / (1.0 + s_sq) / tf.sqrt(s_sq + 1e-8)
    return scale * vectors


# ════════════════════════════════════════════════════════════════════════════
# PRIMARY CAPSULE — paper: 3 networks, 6 members, 9×9 stride=2, dim=8
# UNCHANGED from paper architecture
# ════════════════════════════════════════════════════════════════════════════
class PrimaryCapsule(layers.Layer):
    """
    Primary Capsule Layer.
    Converts Conv feature maps into a set of low-level capsules.
    3 parallel Conv2D networks, each producing 6-member capsules of dim=8.
    Total primary capsules: 3 × (spatial_size × 6) capsules of dim=8.
    """
    def __init__(self, num_capsules=3, capsule_members=6,
                 dim_capsule=8, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules    = num_capsules
        self.capsule_members = capsule_members
        self.dim_capsule     = dim_capsule
        self.conv_caps = [
            layers.Conv2D(
                filters            = capsule_members * dim_capsule,
                kernel_size        = 9,
                strides            = 2,
                padding            = 'valid',
                activation         = None,
                kernel_initializer = 'he_normal',
                name               = f'primary_conv_{k}'
            )
            for k in range(num_capsules)
        ]
        self.pool = layers.MaxPooling2D(pool_size=2, strides=2)

    def call(self, inputs, training=False):
        outputs = []
        for conv in self.conv_caps:
            x          = self.pool(inputs)
            x          = conv(x)
            batch_size = tf.shape(x)[0]
            h          = x.shape[1] or tf.shape(x)[1]
            w          = x.shape[2] or tf.shape(x)[2]
            x          = tf.reshape(x, [batch_size,
                                        h * w * self.capsule_members,
                                        self.dim_capsule])
            outputs.append(x)
        combined = tf.concat(outputs, axis=1)
        return squash(combined)

    def get_config(self):
        config = super().get_config()
        config.update({
            'num_capsules'    : self.num_capsules,
            'capsule_members' : self.capsule_members,
            'dim_capsule'     : self.dim_capsule,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# ════════════════════════════════════════════════════════════════════════════
# DIGIT CAPSULE — Eqs.3,5,6 dynamic routing
# UNCHANGED from paper architecture
# ════════════════════════════════════════════════════════════════════════════
class DigitCapsule(layers.Layer):
    """
    Digit Capsule Layer with dynamic routing.
    32 capsules of dim=16 → output shape (B, 32, 16).
    Flattened → (B, 512) = feature vector for SVR.
    Routing equations: Eq.3 (u_hat), Eq.5 (weighted sum), Eq.6 (softmax c_ij).
    """
    def __init__(self, num_capsules=32, dim_capsule=16,
                 routing_iter=3, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules = num_capsules
        self.dim_capsule  = dim_capsule
        self.routing_iter = routing_iter

    def build(self, input_shape):
        self.input_num_caps = input_shape[1]
        self.input_dim_caps = input_shape[2]
        self.W = self.add_weight(
            name        = 'routing_weights',
            shape       = (1, self.input_num_caps, self.num_capsules,
                           self.dim_capsule, self.input_dim_caps),
            initializer = 'glorot_uniform',
            trainable   = True
        )

    def call(self, inputs, training=False):
        batch_size    = tf.shape(inputs)[0]
        inputs_expand = tf.expand_dims(tf.expand_dims(inputs, 2), 4)
        W_tiled       = tf.tile(self.W, [batch_size, 1, 1, 1, 1])
        # Eq.3: prediction vectors u_hat_j|i = W_ij * u_i
        u_hat = tf.squeeze(tf.matmul(W_tiled, inputs_expand), axis=4)
        b = tf.zeros([batch_size, self.input_num_caps, self.num_capsules, 1])
        for iteration in range(self.routing_iter):
            c = tf.nn.softmax(b, axis=2)          # Eq.6: coupling coefficients
            s = tf.reduce_sum(c * u_hat, axis=1)  # Eq.5: weighted sum
            v = squash(s)                          # Eq.4: squash
            if iteration < self.routing_iter - 1:
                v_expand  = tf.expand_dims(v, 1)
                agreement = tf.reduce_sum(u_hat * v_expand,
                                          axis=3, keepdims=True)
                b = b + agreement
        return v   # (B, 32, 16)

    def get_config(self):
        config = super().get_config()
        config.update({
            'num_capsules' : self.num_capsules,
            'dim_capsule'  : self.dim_capsule,
            'routing_iter' : self.routing_iter,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


# ════════════════════════════════════════════════════════════════════════════
# MARGIN LOSS — Eq.7 (unchanged from paper)
# ════════════════════════════════════════════════════════════════════════════
def margin_loss(capsule_output, labels_onehot):
    """
    CapsNet margin loss — Eq.7.
    Ensures correct capsule has large norm, wrong capsules have small norm.
    m+ = 0.9, m- = 0.1, lambda = 0.5
    """
    v_norm  = tf.sqrt(
        tf.reduce_sum(tf.square(capsule_output), axis=-1) + 1e-8)
    present = tf.square(tf.maximum(0.0, M_PLUS  - v_norm))
    absent  = tf.square(tf.maximum(0.0, v_norm  - M_MINUS))
    loss    = labels_onehot * present + LAMBDA * (1.0 - labels_onehot) * absent
    result  = tf.reduce_mean(tf.reduce_sum(loss, axis=1))
    return tf.where(tf.math.is_nan(result), tf.constant(10.0), result)


# ════════════════════════════════════════════════════════════════════════════
# BUILD CAPSNET — paper-exact backbone + regression head
# ════════════════════════════════════════════════════════════════════════════
def build_capsnet_dual(input_shape=(64, 64, 1)):
    """
    CapsNet with dual output:
      1. DigitCapsule output (32,16) → margin loss (preserves paper math)
      2. Regression head Dense(1)    → MSE loss on Vmax (aligns features)

    The FEATURE EXTRACTOR is the intermediate 512-D DigitCapsule output.
    The regression head only guides training — it is NOT used at inference.
    """
    inp = keras.Input(shape=input_shape, name='image_input')

    # ── Paper-exact backbone ───────────────────────────────────────────────
    x = layers.Conv2D(
        256, kernel_size=9, strides=1, padding='valid',
        activation='relu', kernel_initializer='he_normal',
        name='conv1'
    )(inp)
    x = layers.MaxPooling2D(pool_size=2, name='pool1')(x)

    primary = PrimaryCapsule(3, 6, 8, name='primary_caps')(x)

    digit = DigitCapsule(NUM_CLASSES, CAPS_DIM, ROUTING_ITER,
                         name='digit_caps')(primary)

    # ── Regression alignment head (NEW) ───────────────────────────────────
    flat = layers.Flatten(name='feature_flatten')(digit)   # (B, 512)

    reg  = layers.Dense(128, activation='relu',
                        kernel_initializer='he_normal',
                        name='reg_dense1')(flat)
    reg  = layers.Dropout(0.3, name='reg_dropout')(reg)
    vmax_out = layers.Dense(1, activation='linear',
                            name='vmax_output')(reg)        # (B, 1) normalized

    model = keras.Model(
        inputs  = inp,
        outputs = [digit, vmax_out],
        name    = 'CapsNet_DualLoss'
    )
    return model


def build_feature_extractor(full_model):
    """
    Create a feature-extraction-only model from the trained dual model.
    Input : (B, 64, 64, 1)
    Output: (B, 32, 16) — same as DigitCapsule output
    """
    return keras.Model(
        inputs  = full_model.input,
        outputs = full_model.get_layer('digit_caps').output,
        name    = 'CapsNet'
    )


# ════════════════════════════════════════════════════════════════════════════
# DUAL LOSS FUNCTION
# ════════════════════════════════════════════════════════════════════════════
def dual_loss(caps_out, vmax_pred_norm, labels_onehot, labels_norm):
    """
    Combined loss for regression-aligned CapsNet training.
    """
    m_loss = margin_loss(caps_out, labels_onehot)

    r_loss = tf.reduce_mean(
        tf.square(tf.squeeze(vmax_pred_norm, axis=1) - labels_norm)
    )
    r_loss = tf.where(tf.math.is_nan(r_loss), tf.constant(1.0), r_loss)

    total = MARGIN_LOSS_WEIGHT * m_loss + REGRESSION_LOSS_WEIGHT * r_loss
    return total, m_loss, r_loss


# ════════════════════════════════════════════════════════════════════════════
# UI HELPER FUNCTIONS (unchanged — kept identical to original)
# ════════════════════════════════════════════════════════════════════════════

def preprocess_for_ui(raw_image_array, sigma=1.0, pixel_max=345.83):
    """
    Preprocess a raw cyclone image for CapsNet input.
    """
    import cv2
    img = np.array(raw_image_array, dtype=np.float32)

    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    elif img.ndim == 3:
        if img.shape[2] >= 3:
            img = 0.2989*img[:,:,0] + 0.5870*img[:,:,1] + 0.1140*img[:,:,2]
        else:
            img = img[:, :, 0]

    if img.shape != (64, 64):
        img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_LINEAR)

    img = gaussian_filter(img, sigma=sigma)
    img = np.clip(img / pixel_max, 0.0, 1.0)

    return img[:, :, np.newaxis].astype(np.float32)  # (64,64,1)


def predict_single_image(capsnet_model, image_array):
    """
    Extract 512-dim features from a preprocessed image.
    """
    img = np.array(image_array, dtype=np.float32)
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    if img.shape != (64, 64, 1):
        raise ValueError(f"Expected (64,64,1), got {img.shape}. "
                         f"Call preprocess_for_ui() first.")
    caps_out = capsnet_model(img[np.newaxis, ...], training=False).numpy()
    return caps_out.reshape(-1)  # (512,)


def predict_vmax(capsnet_model, svr_model, scaler, image_array, is_raw=True):
    """
    Full end-to-end: image → Vmax (knots) + TC category.
    """
    if is_raw:
        img = preprocess_for_ui(image_array)
    else:
        img = np.array(image_array, dtype=np.float32)
        if img.ndim == 2:
            img = img[:, :, np.newaxis]

    features        = predict_single_image(capsnet_model, img)
    features_scaled = scaler.transform(features.reshape(1, -1))
    vmax_pred       = float(svr_model.predict(features_scaled)[0])
    vmax_pred       = max(10.0, min(185.0, vmax_pred))

    if   vmax_pred < 34:  category = "TD (Tropical Depression)"
    elif vmax_pred < 64:  category = "TS (Tropical Storm)"
    elif vmax_pred < 83:  category = "Category 1 Hurricane"
    elif vmax_pred < 96:  category = "Category 2 Hurricane"
    elif vmax_pred < 113: category = "Category 3 Hurricane"
    elif vmax_pred < 137: category = "Category 4 Hurricane"
    else:                 category = "Category 5 Hurricane"

    return vmax_pred, category


# ════════════════════════════════════════════════════════════════════════════
# STEP 3a: Load data
# ════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  STEP 3a: Loading filtered images and labels")
print("=" * 60)

all_images = np.load(FILTERED_PATH)
all_labels = np.load(LABELS_PATH)

print(f"  Full dataset   : {all_images.shape}")
print(f"  Full labels    : {all_labels.shape}")
print(f"  Vmax range     : {all_labels.min():.1f} – {all_labels.max():.1f} knots")

if len(all_images) > NUM_SAMPLES:
    idx             = np.random.choice(len(all_images), NUM_SAMPLES, replace=False)
    images_filtered = all_images[idx]
    labels          = all_labels[idx]
    print(f"\n  Selected {NUM_SAMPLES} from {len(all_images)} total")
else:
    images_filtered = all_images
    labels          = all_labels
    print(f"\n  Using all {len(all_images)} samples")

print(f"  Working images : {images_filtered.shape}")
print(f"  Working labels : {labels.shape}")
print(f"  Vmax range     : {labels.min():.1f} – {labels.max():.1f} knots")

labels_onehot = encode_labels(labels)
labels_norm   = normalize_vmax(labels)

print(f"\n  Label formats prepared:")
print(f"    One-hot (margin loss) : {labels_onehot.shape}")
print(f"    Normalized [0,1] (MSE): {labels_norm.shape}  "
      f"range [{labels_norm.min():.3f}, {labels_norm.max():.3f}]")


# ════════════════════════════════════════════════════════════════════════════
# STEP 3b: Build CapsNet with dual loss
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 3b: Building CapsNet — dual loss architecture")
print("=" * 60)

full_model = build_capsnet_dual(input_shape=(64, 64, 1))
optimizer  = keras.optimizers.Adam(learning_rate=0.0005, clipnorm=CLIP_NORM)
full_model.summary()


# ════════════════════════════════════════════════════════════════════════════
# STEP 3c: Train with dual loss + early stopping
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"  STEP 3c: Training CapsNet — dual loss")
print(f"  Epochs: {EPOCHS}  Batch: {BATCH_SIZE}  LR: 0.0005  Patience: 10")
print("=" * 60)

dataset = tf.data.Dataset.from_tensor_slices((
    images_filtered.astype(np.float32),
    labels_onehot,
    labels_norm
)).shuffle(5000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

best_loss       = float('inf')
patience        = 10
no_improve      = 0
best_weights    = None
history_total   = []
history_margin  = []
history_reg     = []

for epoch in range(EPOCHS):
    epoch_total, epoch_margin, epoch_reg = 0.0, 0.0, 0.0
    num_batches = 0
    nan_count   = 0

    for batch_imgs, batch_onehot, batch_norm in dataset:
        with tf.GradientTape() as tape:
            caps_out, vmax_pred_norm = full_model(batch_imgs, training=True)
            total, m_loss, r_loss = dual_loss(
                caps_out, vmax_pred_norm, batch_onehot, batch_norm
            )

        grads, _ = tf.clip_by_global_norm(
            tape.gradient(total, full_model.trainable_variables), CLIP_NORM
        )
        optimizer.apply_gradients(zip(grads, full_model.trainable_variables))

        if tf.math.is_nan(total):
            nan_count += 1
        else:
            epoch_total  += total.numpy()
            epoch_margin += m_loss.numpy()
            epoch_reg    += r_loss.numpy()
            num_batches  += 1

    avg_total  = epoch_total  / max(num_batches, 1)
    avg_margin = epoch_margin / max(num_batches, 1)
    avg_reg    = epoch_reg    / max(num_batches, 1)

    history_total.append(avg_total)
    history_margin.append(avg_margin)
    history_reg.append(avg_reg)

    if avg_total < best_loss:
        best_loss    = avg_total
        best_weights = full_model.get_weights()
        no_improve   = 0
        marker       = " ← best"
    else:
        no_improve += 1
        marker      = f"  (no improve {no_improve}/{patience})"

    nan_str = f"  NaN:{nan_count}" if nan_count > 0 else ""
    print(f"  Epoch {epoch+1:02d}/{EPOCHS}"
          f"  Total:{avg_total:.4f}"
          f"  Margin:{avg_margin:.4f}"
          f"  Reg:{avg_reg:.4f}"
          f"{nan_str}{marker}",
          flush=True)

    if no_improve >= patience:
        print(f"  Early stopping at epoch {epoch+1} — restoring best weights")
        full_model.set_weights(best_weights)
        break

if best_weights is not None:
    full_model.set_weights(best_weights)
print(f"\n  Best dual loss : {best_loss:.4f}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 3d: Plot training curves
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
epochs_ran = range(1, len(history_total) + 1)

axes[0].plot(epochs_ran, history_total,  color='#00d4ff', linewidth=2)
axes[0].set_title('Total Loss (Dual)')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_ran, history_margin, color='#ffb347', linewidth=2)
axes[1].set_title('Margin Loss (CapsNet Eq.7)')
axes[1].set_xlabel('Epoch')
axes[1].grid(True, alpha=0.3)

axes[2].plot(epochs_ran, history_reg,    color='#00ffc8', linewidth=2)
axes[2].set_title('Regression MSE Loss (Vmax alignment)')
axes[2].set_xlabel('Epoch')
axes[2].grid(True, alpha=0.3)

plt.suptitle('CapsNet Dual Loss Training — Margin + Regression', fontsize=11)
plt.tight_layout()
plt.show()


# ════════════════════════════════════════════════════════════════════════════
# STEP 3e: Build pure feature extractor and extract (N, 512) features
# ════════════════════════════════════════════════════════════════════════════
capsnet = build_feature_extractor(full_model)

feat_dim         = NUM_CLASSES * CAPS_DIM   # 32 × 16 = 512
capsnet_features = np.zeros((len(images_filtered), feat_dim), dtype=np.float32)

for start in range(0, len(images_filtered), BATCH_SIZE):
    end   = min(start + BATCH_SIZE, len(images_filtered))
    batch = images_filtered[start:end].astype(np.float32)
    out   = capsnet(batch, training=False).numpy()
    capsnet_features[start:end] = out.reshape(len(out), -1)
    if start % 2000 == 0:
        print(f"  Extracted {end}/{len(images_filtered)} ...", flush=True)

print(f"\n  Features shape : {capsnet_features.shape}")
print(f"  Feature range  : {capsnet_features.min():.4f} – {capsnet_features.max():.4f}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 3f: Save features, labels, and feature extractor model
# ════════════════════════════════════════════════════════════════════════════
np.save(FEATURES_PATH, capsnet_features)
np.save(LABELS_OUT, labels)
capsnet.save(MODEL_PATH)

print(f"  capsnet_features.npy saved : {FEATURES_PATH}")
print(f"  labels_10k.npy saved       : {LABELS_OUT}")
print(f"  capsnet_model.keras saved  : {MODEL_PATH}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 3g: Quick regression check
# ════════════════════════════════════════════════════════════════════════════
from sklearn.preprocessing import StandardScaler as _SS
from sklearn.svm import SVR as _SVR
from sklearn.model_selection import train_test_split as _tts
from sklearn.metrics import mean_squared_error as _mse
import math

_X_tr, _X_te, _y_tr, _y_te = _tts(
    capsnet_features, labels, test_size=0.2, random_state=42)
_sc = _SS()
_X_tr = _sc.fit_transform(_X_tr)
_X_te = _sc.transform(_X_te)
_svr  = _SVR(kernel='rbf', C=100, epsilon=1.0, gamma=0.001)
_svr.fit(_X_tr, _y_tr)
_pred = _svr.predict(_X_te)
_rmse = math.sqrt(_mse(_y_te, _pred))
print(f"  Quick SVR RMSE on new features : {_rmse:.4f} knots")

print("\n" + "=" * 60)
print("  STEP 3 COMPLETE!")
print("=" * 60)
print(f"  Features    : {capsnet_features.shape}")
print("  Next: Run SVR Cell — train on new regression-aligned features")
print("=" * 60)
