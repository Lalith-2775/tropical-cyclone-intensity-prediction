"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  CYCLONE INTENSITY PREDICTION — CycloneVision AI                           ║
║                                                                              ║
║  MODEL DETAILS (from your training output):                                 ║
║    CapsNet  : Dual loss (0.3×margin + 0.7×regression), 60 epochs            ║
║    SVR      : C=100, epsilon=1.0, gamma=0.001, RBF kernel                   ║
║    RMSE     : 6.244 knots  |  R² : 0.95  |  Accuracy : 69.5% (±5 knots)     ║
║                                                                              ║
║  PREPROCESSING PIPELINE (exact match to training):                          ║
║    NPY  (raw TCIR) : GF(σ=1.0) → ÷ 345.83 → [0, ~0.94]                    ║
║    PNG/JPG         : GF(σ=1.0) → ÷ 255.0  → [0, 1.0]                      ║
║                                                                              ║
║  WHY DIFFERENT DIVISORS:                                                    ║
║    Training used TCIR pixels [0,345.83] ÷ 345.83 → [0,1]                  ║
║    PNG pixels are [0,255] — dividing by 345.83 gives wrong distribution     ║
║    Fix: PNG ÷ 255 puts them in same [0,1] space as training                 ║
║                                                                              ║
║  FILES NEEDED (same folder as this script):                                 ║
║    capsnet_model.keras   — feature extractor (DigitCaps output)             ║
║    svr_model.pkl         — trained SVR (C=100, eps=1, gamma=0.001)          ║
║    svr_scaler.pkl        — StandardScaler fitted on training features        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─── Silence TF before any import ────────────────────────────────────────────
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import io
import time
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as K_layers


# ═════════════════════════════════════════════════════════════════════════════
# CAPSNET CUSTOM LAYERS
# Exact copy from your Cell 4 training code — must match to load .keras file
# ═════════════════════════════════════════════════════════════════════════════

def squash(vectors, axis=-1):
    """CapsNet squashing — Eq.4: s²/(1+s²) × s/|s|"""
    s_sq  = tf.reduce_sum(tf.square(vectors), axis=axis, keepdims=True)
    scale = s_sq / (1.0 + s_sq) / tf.sqrt(s_sq + 1e-8)
    return scale * vectors


class PrimaryCapsule(K_layers.Layer):
    """3 Conv networks, 6 members, 9×9 stride=2, dim=8 — paper-exact."""
    def __init__(self, num_capsules=3, capsule_members=6,
                 dim_capsule=8, **kwargs):
        super(PrimaryCapsule, self).__init__(**kwargs)
        self.num_capsules    = num_capsules
        self.capsule_members = capsule_members
        self.dim_capsule     = dim_capsule
        self.conv_caps = [
            K_layers.Conv2D(
                filters=capsule_members * dim_capsule, kernel_size=9,
                strides=2, padding="valid", activation=None,
                kernel_initializer="he_normal",
                name=f"primary_conv_{k}",
            )
            for k in range(num_capsules)
        ]
        self.pool = K_layers.MaxPooling2D(pool_size=2, strides=2)

    def call(self, inputs, training=False):
        outputs = []
        for conv in self.conv_caps:
            x = self.pool(inputs)
            x = conv(x)
            batch_size = tf.shape(x)[0]
            h = x.shape[1] if x.shape[1] is not None else tf.shape(x)[1]
            w = x.shape[2] if x.shape[2] is not None else tf.shape(x)[2]
            x = tf.reshape(x, [batch_size,
                                h * w * self.capsule_members,
                                self.dim_capsule])
            outputs.append(x)
        return squash(tf.concat(outputs, axis=1))

    def get_config(self):
        cfg = super(PrimaryCapsule, self).get_config()
        cfg.update({"num_capsules": self.num_capsules,
                    "capsule_members": self.capsule_members,
                    "dim_capsule": self.dim_capsule})
        return cfg

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class DigitCapsule(K_layers.Layer):
    """32 capsules, dim=16, 3 routing iterations — paper-exact Eqs.3,5,6."""
    def __init__(self, num_capsules=32, dim_capsule=16,
                 routing_iter=3, **kwargs):
        super(DigitCapsule, self).__init__(**kwargs)
        self.num_capsules = num_capsules
        self.dim_capsule  = dim_capsule
        self.routing_iter = routing_iter

    def build(self, input_shape):
        self.input_num_caps = int(input_shape[1])
        self.input_dim_caps = int(input_shape[2])
        self.W = self.add_weight(
            name="routing_weights",
            shape=(1, self.input_num_caps, self.num_capsules,
                   self.dim_capsule, self.input_dim_caps),
            initializer="glorot_uniform", trainable=True,
        )
        super(DigitCapsule, self).build(input_shape)

    def call(self, inputs, training=False):
        batch_size    = tf.shape(inputs)[0]
        inputs_expand = tf.expand_dims(tf.expand_dims(inputs, 2), 4)
        W_tiled       = tf.tile(self.W, [batch_size, 1, 1, 1, 1])
        u_hat         = tf.squeeze(tf.matmul(W_tiled, inputs_expand), axis=4)
        b = tf.zeros([batch_size, self.input_num_caps, self.num_capsules, 1])
        for i in range(self.routing_iter):
            c = tf.nn.softmax(b, axis=2)
            s = tf.reduce_sum(c * u_hat, axis=1)
            v = squash(s)
            if i < self.routing_iter - 1:
                b = b + tf.reduce_sum(
                    u_hat * tf.expand_dims(v, 1), axis=3, keepdims=True)
        return v  # (B, 32, 16)

    def get_config(self):
        cfg = super(DigitCapsule, self).get_config()
        cfg.update({"num_capsules": self.num_capsules,
                    "dim_capsule": self.dim_capsule,
                    "routing_iter": self.routing_iter})
        return cfg

    @classmethod
    def from_config(cls, config):
        return cls(**config)


CUSTOM_OBJECTS = {
    "PrimaryCapsule": PrimaryCapsule,
    "DigitCapsule"  : DigitCapsule,
}

# ─────────────────────────────────────────────────────────────────────────────
# Page config — MUST be first st.* call
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CycloneVision",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants — match training exactly
# ─────────────────────────────────────────────────────────────────────────────
SIGMA        = 1.0      # Gaussian sigma used in training
PIXEL_MAX    = 345.83   # TCIR raw pixel maximum (for .npy files)
PIXEL_MAX_8B = 255.0    # Standard PNG/JPG 8-bit maximum
IMG_SIZE     = 64       # CapsNet input size

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono&family=Exo+2:wght@400;600;800&display=swap');
:root{
    --bg:#050c12; --bg2:#091520; --card:#0d1f2d;
    --cyan:#00d4ff; --teal:#00ffc8; --amber:#ffb347; --red:#ff4757;
    --txt:#d0eaf7; --muted:#5a8ba8; --border:#0e2d40; --bcyan:#00d4ff44;
    --fd:'Exo 2',sans-serif; --fm:'Share Tech Mono',monospace; --fu:'Rajdhani',sans-serif;
}
html,body,[class*="css"],.stApp{background:var(--bg)!important;color:var(--txt)!important;font-family:var(--fu)!important;}
[data-testid="stSidebar"]{background:var(--bg2)!important;border-right:1px solid var(--bcyan)!important;}
[data-testid="stSidebar"] *{color:var(--txt)!important;font-family:var(--fu)!important;}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding-top:1.2rem!important;max-width:1240px;}

.hero{background:linear-gradient(135deg,#060f1a,#091d2e,#050f1a);border:1px solid var(--bcyan);border-radius:16px;padding:1.8rem 2.5rem 1.6rem;margin-bottom:1.4rem;position:relative;overflow:hidden;box-shadow:0 0 20px #00d4ff44;}
.hero::before{content:'';position:absolute;top:-50%;left:-50%;width:200%;height:200%;background:radial-gradient(ellipse at 20% 30%,#00d4ff08,transparent 60%),radial-gradient(ellipse at 80% 70%,#00ffc806,transparent 60%);pointer-events:none;}
.badge{display:inline-block;background:#00d4ff15;border:1px solid var(--cyan);color:var(--cyan)!important;font-family:var(--fm)!important;font-size:.7rem;padding:3px 12px;border-radius:20px;letter-spacing:2px;text-transform:uppercase;margin-bottom:.7rem;}
.htitle{font-family:var(--fd)!important;font-size:2.4rem!important;font-weight:800!important;color:#fff!important;margin:0 0 .3rem!important;text-shadow:0 0 30px #00d4ff55;}
.htitle span{color:var(--cyan);}
.hsub{font-family:var(--fm)!important;font-size:.78rem!important;color:var(--muted)!important;letter-spacing:1.5px;text-transform:uppercase;}
.pipe{margin-top:1rem;display:flex;align-items:center;flex-wrap:wrap;gap:0;}
.ps{background:#0a1e2e;border:1px solid #0e2d40;color:var(--cyan)!important;font-family:var(--fm)!important;font-size:.68rem;padding:4px 10px;border-radius:4px;white-space:nowrap;}
.pa{color:var(--muted);font-size:.8rem;padding:0 3px;}

.metbox{display:flex;gap:8px;margin-bottom:1rem;}
.met{background:#091a26;border:1px solid #0e2d40;border-radius:8px;padding:.6rem .9rem;flex:1;text-align:center;}
.metk{font-family:var(--fm)!important;font-size:.58rem;color:var(--muted);letter-spacing:2px;text-transform:uppercase;}
.metv{font-family:var(--fd)!important;font-size:1.1rem;font-weight:700;color:var(--cyan);}

.panel{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:1.4rem 1.6rem;margin-bottom:1rem;position:relative;}
.panel::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,var(--cyan),transparent);border-radius:12px 12px 0 0;opacity:.5;}
.ptitle{font-family:var(--fm)!important;font-size:.7rem!important;color:var(--cyan)!important;letter-spacing:3px;text-transform:uppercase;margin-bottom:.9rem!important;}
.ptitle::before{content:'▶ ';font-size:.55rem;}

.rcard{border-radius:14px;padding:1.8rem 2rem 1.4rem;text-align:center;}
.rlow {background:linear-gradient(145deg,#0d2a1a,#091f14);border:2px solid #00ffc855;box-shadow:0 0 20px #00ffc844;}
.rmod {background:linear-gradient(145deg,#2a1e0d,#1f1509);border:2px solid #ffb34777;box-shadow:0 0 20px #ffb34744;}
.rsev {background:linear-gradient(145deg,#2a0d0d,#1f0909);border:2px solid #ff475777;box-shadow:0 0 20px #ff475744;}
.rlabel{font-family:var(--fm)!important;font-size:.7rem;letter-spacing:3px;text-transform:uppercase;opacity:.75;margin-bottom:.5rem;}
.rknots{font-family:var(--fd)!important;font-weight:800!important;font-size:4.5rem!important;line-height:1!important;letter-spacing:-2px;margin:.2rem 0 0!important;}
.runit{font-family:var(--fm)!important;font-size:.95rem;opacity:.6;letter-spacing:3px;}
.rcat{font-family:var(--fd)!important;font-size:1.2rem!important;font-weight:600!important;margin-top:.7rem!important;}
.clow{color:#00ffc8;} .cmod{color:#ffb347;} .csev{color:#ff4757;}

.gw{margin:1rem auto 0;max-width:300px;}
.gt{height:8px;background:#1a3040;border-radius:10px;overflow:hidden;margin-bottom:5px;}
.gf{height:100%;border-radius:10px;}
.gl{display:flex;justify-content:space-between;font-family:var(--fm);font-size:.6rem;color:var(--muted);}

.sbox{background:#091a26;border:1px solid #0e2d40;border-radius:8px;padding:.65rem 1rem;margin-bottom:.5rem;}
.sk{font-family:var(--fm)!important;font-size:.6rem!important;color:var(--muted)!important;letter-spacing:2px;text-transform:uppercase;margin-bottom:2px;}
.sv{font-family:var(--fd)!important;font-size:1rem!important;font-weight:600!important;color:var(--cyan)!important;}

.warn-box{background:#1a1000;border:1px solid #ffb34766;border-radius:8px;padding:.8rem 1rem;margin-bottom:.7rem;}
.warn-t{font-family:var(--fm)!important;font-size:.66rem;color:#ffb347;letter-spacing:2px;text-transform:uppercase;margin-bottom:.3rem;}
.warn-b{font-family:var(--fu)!important;font-size:.82rem;color:#d0c080;line-height:1.5;}
.info-box{background:#0a1a10;border:1px solid #00ffc844;border-radius:8px;padding:.8rem 1rem;margin-bottom:.7rem;}
.info-t{font-family:var(--fm)!important;font-size:.66rem;color:#00ffc8;letter-spacing:2px;text-transform:uppercase;margin-bottom:.3rem;}
.info-b{font-family:var(--fu)!important;font-size:.82rem;color:#90d0a0;line-height:1.5;}

.sbsec{font-family:var(--fm)!important;font-size:.66rem!important;color:var(--cyan)!important;letter-spacing:2.5px;text-transform:uppercase;padding:.5rem 0 .3rem;border-bottom:1px solid #1a3040;margin-bottom:.6rem;}
.sbrow{display:flex;justify-content:space-between;font-family:var(--fu)!important;font-size:.82rem!important;padding:2px 0;}
.sbv{color:var(--teal)!important;font-weight:600;}
.slbl{font-family:var(--fm)!important;font-size:.66rem!important;color:var(--muted)!important;text-align:center;letter-spacing:1.5px;text-transform:uppercase;margin-top:4px;}

.stButton>button{background:transparent!important;border:1px solid var(--cyan)!important;color:var(--cyan)!important;font-family:var(--fm)!important;font-size:.76rem!important;letter-spacing:2px!important;text-transform:uppercase!important;border-radius:6px!important;padding:.5rem 1.5rem!important;}
.stButton>button:hover{background:var(--cyan)!important;color:var(--bg)!important;box-shadow:0 0 20px #00d4ff44!important;}
::-webkit-scrollbar{width:5px;} ::-webkit-scrollbar-track{background:var(--bg);} ::-webkit-scrollbar-thumb{background:#1a3a50;border-radius:10px;}
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# MODEL LOADING — cached, runs once per session
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_models():
    """Load CapsNet (feature extractor), SVR, and StandardScaler."""
    missing = [f for f in ["capsnet_model.keras","svr_model.pkl","svr_scaler.pkl"]
               if not os.path.exists(f)]
    if missing:
        raise RuntimeError(
            f"Missing model files: {missing}\n"
            f"Place all three files in the same folder as cyclone_app.py:\n"
            f"  capsnet_model.keras\n  svr_model.pkl\n  svr_scaler.pkl"
        )

    with open("svr_model.pkl",  "rb") as f: svr    = pickle.load(f)
    with open("svr_scaler.pkl", "rb") as f: scaler = pickle.load(f)

    # Two-strategy loading for CapsNet (handles TF version differences)
    capsnet, errs = None, []
    try:
        capsnet = keras.models.load_model(
            "capsnet_model.keras",
            custom_objects=CUSTOM_OBJECTS,
            compile=False,
        )
    except Exception as e:
        errs.append(str(e))

    if capsnet is None:
        try:
            capsnet = tf.saved_model.load("capsnet_model.keras")
        except Exception as e:
            errs.append(str(e))

    if capsnet is None:
        raise RuntimeError(
            "Cannot load capsnet_model.keras.\n" + "\n".join(errs)
        )
    return capsnet, svr, scaler


# ═════════════════════════════════════════════════════════════════════════════
# PREPROCESSING — matches training pipeline exactly
# ═════════════════════════════════════════════════════════════════════════════

def to_grayscale_2d(img: np.ndarray) -> np.ndarray:
    """Convert any shape to 2D float32 grayscale."""
    img = np.array(img, dtype=np.float32)
    if img.ndim == 3:
        nc = img.shape[2]
        if nc == 1:   img = img[:, :, 0]
        elif nc >= 3: img = 0.2989*img[:,:,0] + 0.5870*img[:,:,1] + 0.1140*img[:,:,2]
        else:         img = img[:, :, 0]
    elif img.ndim == 4:
        img = img[0, :, :, 0]
    return img


def preprocess_image(raw_img: np.ndarray, source: str):
    """
    FIXED preprocessing — divisor depends on image source:

    source='npy'     → TCIR raw pixels [0,~345] ÷ 345.83  (training-exact)
    source='png_jpg' → standard 8-bit  [0,255]  ÷ 255.0   (correct for PNG)

    Pipeline: raw → 2D grayscale → resize 64×64
             → Gaussian filter (σ=1.0, on raw pixels FIRST)
             → normalize by correct divisor
             → clip [0,1]

    Returns: (processed_64x64, raw_64x64, after_gf_64x64)
    """
    img = to_grayscale_2d(raw_img)

    if img.shape != (IMG_SIZE, IMG_SIZE):
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    raw_64   = img.copy()
    after_gf = gaussian_filter(img.astype(np.float32), sigma=SIGMA)

    # ── This is the critical fix for wrong predictions ────────────────────
    divisor  = PIXEL_MAX if source == "npy" else PIXEL_MAX_8B
    processed = np.clip(after_gf / divisor, 0.0, 1.0).astype(np.float32)

    return processed, raw_64, after_gf


def extract_features(capsnet_model, processed: np.ndarray) -> np.ndarray:
    """
    CapsNet forward pass.
    Input : (64,64) float32 normalized
    Output: (512,) float32  [32 caps × 16 dims, flattened]
    """
    img = processed.astype(np.float32)
    if img.ndim == 2:
        img = img[:, :, np.newaxis]
    batch = img[np.newaxis, ...]  # (1,64,64,1)
    try:
        out = capsnet_model(batch, training=False)
    except TypeError:
        out = capsnet_model(batch)
    return np.array(out).reshape(-1).astype(np.float32)  # (512,)


def scale_and_predict(scaler, svr_model, features: np.ndarray) -> float:
    """StandardScaler → SVR → Vmax, clamped to [10,185]."""
    scaled = scaler.transform(features.reshape(1, -1))
    raw    = float(svr_model.predict(scaled)[0])
    return max(10.0, min(185.0, raw))


def classify(vmax: float):
    """Returns (category_str, css_class, hex_color)"""
    if vmax < 34:   return "Tropical Depression",  "low",      "#00ffc8"
    elif vmax < 64: return "Tropical Storm",        "low",      "#00ffc8"
    elif vmax < 83: return "Category 1 Hurricane",  "moderate", "#ffb347"
    elif vmax < 96: return "Category 2 Hurricane",  "moderate", "#ffb347"
    elif vmax < 113:return "Category 3 Hurricane",  "severe",   "#ff4757"
    elif vmax < 137:return "Category 4 Hurricane",  "severe",   "#ff4757"
    else:           return "Category 5 Hurricane",  "severe",   "#ff4757"


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def render_stages(raw_64, after_gf, processed, source) -> bytes:
    norm_lbl = f"÷{PIXEL_MAX} (TCIR)" if source=="npy" else f"÷{PIXEL_MAX_8B:.0f} (PNG fix)"
    fig, axes = plt.subplots(1, 3, figsize=(9, 3),
                             facecolor="#0d1f2d", constrained_layout=True)
    for ax, img, title, cmap in zip(
        axes,
        [raw_64, after_gf, processed],
        ["① Raw Input", "② Gaussian Filtered (σ=1.0)", f"③ Normalized\n{norm_lbl}"],
        ["inferno", "inferno", "plasma"],
    ):
        ax.imshow(img, cmap=cmap, aspect="auto")
        ax.set_title(title, color="#00d4ff", fontsize=7.5,
                     fontfamily="monospace", pad=5)
        ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110,
                facecolor="#0d1f2d", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def gauge_html(vmax, severity):
    pct   = min(100, max(0, (vmax - 10) / 175 * 100))
    color = {"low":"#00ffc8","moderate":"#ffb347","severe":"#ff4757"}[severity]
    return (f'<div class="gw"><div class="gt"><div class="gf" style="width:{pct:.1f}%;'
            f'background:linear-gradient(90deg,{color}88,{color});"></div></div>'
            f'<div class="gl"><span>10 kts</span>'
            f'<span style="color:{color};font-weight:bold;">{vmax:.1f} kts</span>'
            f'<span>185 kts</span></div></div>')


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center;padding:1rem 0;'>
            <div style='font-size:2.2rem;'>🌀</div>
            <div style='font-size:1rem;font-weight:bold;color:white;'>
                Cyclone Prediction
            </div>
        </div>
        """, unsafe_allow_html=True)
        

        # Model metrics from your actual training
        st.markdown('<div class="sbsec">📊 MODEL PERFORMANCE</div>', unsafe_allow_html=True)
        for k, v in [("RMSE","6.2744 knots"),("MAE","4.25 knots"),
                     ("MSE","39.36"),("R² Score","0.9509"),
                     ("Accuracy","69.60% (±5 kts)"),("MAPE","10.24%")]:
            st.markdown(
                f'<div class="sbrow"><span>{k}</span>'
                f'<span class="sbv">{v}</span></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sbsec">⚙ PIPELINE</div>', unsafe_allow_html=True)
        for n, s in [("01","Upload image (NPY/PNG/JPG)"),
                     ("02","Convert to grayscale"),
                     ("03","Resize to 64×64"),
                     ("04","Gaussian Filter σ=1.0"),
                     ("05","Normalize [0,1] ← source-aware"),
                     ("06","CapsNet → 512-D features"),
                     ("07","StandardScaler"),
                     ("08","SVR → Vmax (knots)")]:
            st.markdown(
                f'<div class="sbrow"><span style="color:#5a8ba8;">[{n}]</span>'
                f'<span>{"<b>"+s+"</b>" if "source-aware" in s else s}</span></div>',
                unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sbsec">🤖 MODEL SPECS</div>', unsafe_allow_html=True)
        for k, v in [("CapsNet","Dual loss (0.3M + 0.7R)"),
                     ("Epochs","60  |  Patience: 10"),
                     ("SVR kernel","RBF"),
                     ("C / ε / γ","100 / 1.0 / 0.001"),
                     ("Feature dim","512  (32×16)"),
                     ("Training samples","10,000")]:
            st.markdown(
                f'<div class="sbrow"><span>{k}</span>'
                f'<span class="sbv">{v}</span></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sbsec">📋 SAFFIR–SIMPSON</div>', unsafe_allow_html=True)
        for rng, cat, col in [
            ("< 34 kts","Tropical Depression","#5a8ba8"),
            ("34–63 kts","Tropical Storm","#5a8ba8"),
            ("64–82 kts","Category 1","#00ffc8"),
            ("83–95 kts","Category 2","#7fff7f"),
            ("96–112 kts","Category 3","#ffb347"),
            ("113–136 kts","Category 4","#ff6b35"),
            ("≥ 137 kts","Category 5","#ff4757"),
        ]:
            st.markdown(
                f'<div class="sbrow" style="margin-bottom:2px;">'
                f'<span style="color:#5a8ba8;font-size:.73rem;">{rng}</span>'
                f'<span style="color:{col};font-weight:600;font-size:.76rem;">{cat}</span>'
                f'</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="sbsec">📋 HOW TO USE</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style='font-size:.8rem;color:#8ab5cc;line-height:1.6;'>
        <b style="color:#00ffc8;">Best accuracy:</b><br>
        Upload <b>.npy</b> file from TCIR dataset<br><br>
        <b style="color:#ffb347;">Also supported:</b><br>
        PNG/JPG cyclone satellite images<br>
        (auto-corrected normalization)<br><br>
        Click <b style='color:#00d4ff;'>Run Prediction</b>
        </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════
def main():
    render_sidebar()

    # Hero
    st.markdown("""
    <div class="hero">
        <div class="badge">🌀 CapsNet + SVR </div>
        <div class="htitle">Cyclone<span> Prediction</span></div>
        <div class="hsub">Tropical Cyclone Intensity Prediction</div>
        <div class="pipe">
            <span class="ps">Raw Image</span><span class="pa">→</span>
            <span class="ps">Grayscale</span><span class="pa">→</span>
            <span class="ps">64×64</span><span class="pa">→</span>
            <span class="ps">Gaussian Filter</span><span class="pa">→</span>
            <span class="ps" style="color:#ffb347;border-color:#ffb34755;">Normalize*</span>
            <span class="pa">→</span>
            <span class="ps">CapsNet 512-D</span><span class="pa">→</span>
            <span class="ps">StandardScaler</span><span class="pa">→</span>
            <span class="ps">SVR</span><span class="pa">→</span>
            <span class="ps" style="color:#00ffc8;border-color:#00ffc855;">Vmax (knots)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Model performance summary bar
    st.markdown("""
    <div class="metbox">
        <div class="met"><div class="metk">RMSE</div><div class="metv">6.2744 kts</div></div>
        <div class="met"><div class="metk">MAE</div><div class="metv">4.259 kts</div></div>
        <div class="met"><div class="metk">R² Score</div><div class="metv">0.9509</div></div>
        <div class="met"><div class="metk">Training samples</div><div class="metv">10,000</div></div>
    </div>
    """, unsafe_allow_html=True)

    # Load models
    with st.spinner("⚙ Loading models …"):
        try:
            capsnet, svr, scaler = load_models()
        except RuntimeError as e:
            st.error(f"🚫 {e}")
            st.stop()

    col_l, col_r = st.columns([1, 1.05], gap="medium")

    # ── LEFT: Upload ──────────────────────────────────────────────────────────
    with col_l:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="ptitle">Image Upload</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
            <div class="info-t">📡 Recommended — NPY file (raw TCIR data)</div>
            <div class="info-b">
                For highest accuracy, upload a <b>.npy</b> image extracted from
                <code>combined_raw_dataset.npz</code>. This matches the training
                data distribution exactly (pixels 0–345.83, ÷345.83 normalization).
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "", type=["png","jpg","jpeg","npy"],
            label_visibility="collapsed"
        )

        raw_img = None
        source  = None

        if uploaded is not None:
            fname = uploaded.name.lower()
            try:
                if fname.endswith(".npy"):
                    # ── NPY: raw TCIR IR data ──────────────────────────────
                    source = "npy"
                    arr    = np.load(uploaded, allow_pickle=False)
                    # Handle shapes: (64,64), (64,64,1), (1,64,64), (1,64,64,1)
                    if arr.ndim == 4: arr = arr[0]
                    if arr.ndim == 3 and arr.shape[0] == 1: arr = arr[0]
                    if arr.ndim == 3 and arr.shape[2] == 1: arr = arr[:,:,0]
                    raw_img = arr.astype(np.float32)
                    # Display: stretch to [0,255] for PIL
                    mn, mx   = raw_img.min(), raw_img.max()
                    disp     = ((raw_img-mn)/(mx-mn+1e-8)*255).astype(np.uint8)
                    pil_disp = Image.fromarray(disp).convert("L")

                else:
                    # ── PNG/JPG ───────────────────────────────────────────
                    source   = "png_jpg"
                    pil_img  = Image.open(uploaded).convert("L")
                    raw_img  = np.array(pil_img, dtype=np.float32)
                    pil_disp = pil_img

            except Exception as e:
                st.error(f"Could not read file: {e}")
                raw_img = None

            if raw_img is not None:
                st.image(pil_disp, caption="Uploaded satellite image",
                         use_container_width=True, channels="GRAY")

                # Source-specific info box
                if source == "npy":
                    st.markdown(f"""
                    <div class="info-box">
                        <div class="info-t">✅ NPY — TCIR Raw Data</div>
                        <div class="info-b">
                            Pixel range: <b>{raw_img.min():.1f} – {raw_img.max():.1f}</b><br>
                            Normalization: ÷ 345.83 — exact training match
                        </div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="warn-box">
                        <div class="warn-t">⚠ PNG/JPG — Auto-corrected</div>
                        <div class="warn-b">
                            Pixel range: <b>{raw_img.min():.0f} – {raw_img.max():.0f}</b><br>
                            Normalization: ÷ 255 (not ÷ 345.83 — this is the fix
                            that prevents the 30→49 prediction error).<br>
                            For best accuracy, use a <b>.npy</b> TCIR file.
                        </div>
                    </div>""", unsafe_allow_html=True)

                st.markdown(
                    f'<div class="sbox"><div class="sk">Image Size</div>'
                    f'<div class="sv">{raw_img.shape[1]} × {raw_img.shape[0]} px</div></div>',
                    unsafe_allow_html=True)

        else:
            st.markdown(
                '<div style="text-align:center;padding:2.5rem 1rem;color:#2a5a7a;">'
                '<div style="font-size:2.2rem;margin-bottom:.5rem;">🛰</div>'
                '<div style="font-family:\'Share Tech Mono\',monospace;font-size:.73rem;'
                'letter-spacing:2px;">AWAITING SATELLITE IMAGE</div>'
                '<div style="font-size:.76rem;color:#1a4060;margin-top:.4rem;">'
                'NPY (raw TCIR) · PNG · JPG</div></div>',
                unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        run = False
        if raw_img is not None:
            st.markdown("")
            run = st.button("🌀  Run Prediction", use_container_width=True)

    # ── RIGHT: Results ────────────────────────────────────────────────────────
    with col_r:

        if raw_img is None:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="ptitle">Prediction Output</div>', unsafe_allow_html=True)
            st.markdown("""
            <div style="text-align:center;padding:2.5rem 1rem;color:#2a5a7a;">
                <div style="font-size:2.2rem;margin-bottom:.5rem;">⚡</div>
                <div style="font-family:'Share Tech Mono',monospace;font-size:.73rem;letter-spacing:2px;">SYSTEM READY</div>
                <div style="font-size:.76rem;color:#1a4060;margin-top:.4rem;">Upload an image and click Run Prediction</div>
            </div>""", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        elif run:
            with st.spinner("⚡ Running inference …"):
                try:
                    t0 = time.perf_counter()

                    # 1. Preprocess — source-aware normalization
                    processed, raw_64, after_gf = preprocess_image(raw_img, source)

                    # 2. CapsNet feature extraction
                    features = extract_features(capsnet, processed)

                    # 3. Scale + SVR predict
                    vmax = scale_and_predict(scaler, svr, features)

                    elapsed            = time.perf_counter() - t0
                    category, severity, color = classify(vmax)

                except Exception as e:
                    st.error(f"🚫 Pipeline error: {e}")
                    st.exception(e)
                    st.stop()

            card_cls = {"low":"rlow","moderate":"rmod","severe":"rsev"}[severity]
            txt_cls  = {"low":"clow","moderate":"cmod","severe":"csev"}[severity]

            # Result card
            st.markdown(
                f'<div class="rcard {card_cls}">'
                f'<div class="rlabel {txt_cls}">Predicted Wind Intensity</div>'
                f'<div class="rknots {txt_cls}">{vmax:.1f}</div>'
                f'<div class="runit {txt_cls}">KNOTS</div>'
                f'<div class="rcat {txt_cls}">{category}</div>'
                f'{gauge_html(vmax, severity)}'
                f'<div style="margin-top:1rem;font-family:\'Share Tech Mono\',monospace;'
                f'font-size:.6rem;color:#2a5a7a;">'
                f'INFERENCE {elapsed*1000:.1f} ms &nbsp;|&nbsp; '
                f'INPUT: {"NPY/TCIR (÷345.83)" if source=="npy" else "PNG/JPG (÷255, corrected)"}'
                f'</div></div>',
                unsafe_allow_html=True)

            # Equivalents + feature info
            st.markdown(
                f'<div style="display:flex;gap:8px;margin-top:.7rem;">'
                f'<div class="sbox" style="flex:1;"><div class="sk">km/h</div>'
                f'<div class="sv">{vmax*1.852:.1f}</div></div>'
                f'<div class="sbox" style="flex:1;"><div class="sk">mph</div>'
                f'<div class="sv">{vmax*1.15078:.1f}</div></div>'
                f'<div class="sbox" style="flex:1;"><div class="sk">Feature dim</div>'
                f'<div class="sv">{features.shape[0]}</div></div>'
                f'</div>', unsafe_allow_html=True)

            # Normalization note
            if source == "png_jpg":
                st.markdown("""
                <div class="warn-box" style="margin-top:.7rem;">
                    <div class="warn-t">ℹ Normalization: PNG Fix Applied</div>
                    <div class="warn-b">
                        PNG pixels ÷ 255 → [0,1]. This corrects the previous bug
                        where ÷345.83 caused wrong predictions (e.g. 30→49 knots).
                        For most accurate results, use the raw <b>.npy</b> TCIR file.
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="info-box" style="margin-top:.7rem;">
                    <div class="info-t">✅ Normalization: TCIR Exact (÷345.83)</div>
                    <div class="info-b">
                        NPY raw pixels ÷ 345.83 — matches training pipeline exactly.
                        This gives the most accurate prediction.
                    </div>
                </div>""", unsafe_allow_html=True)

            # Preprocessing stages
            st.markdown("")
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="ptitle">Preprocessing Stages</div>',
                        unsafe_allow_html=True)
            st.image(render_stages(raw_64, after_gf, processed, source),
                     use_container_width=True)
            c1, c2, c3 = st.columns(3)
            for cw, lbl in zip([c1,c2,c3],
                                ["① Raw Input","② Gaussian Filtered","③ Normalized"]):
                cw.markdown(f'<div class="slbl">{lbl}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        else:
            # Uploaded but not yet run
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="ptitle">Prediction Output</div>', unsafe_allow_html=True)
            st.markdown(
                '<div style="text-align:center;padding:2.5rem 1rem;color:#2a5a7a;">'
                '<div style="font-size:2rem;margin-bottom:.5rem;">🌀</div>'
                '<div style="font-family:\'Share Tech Mono\',monospace;font-size:.73rem;'
                'letter-spacing:2px;">IMAGE LOADED</div>'
                '<div style="font-size:.76rem;color:#1a4060;margin-top:.4rem;">'
                'Click <b style="color:#00d4ff;">Run Prediction</b></div></div>',
                unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div style="text-align:center;margin-top:2rem;padding-top:.8rem;border-top:1px solid #0e2d40;">
        <span style="font-family:'Share Tech Mono',monospace;font-size:.6rem;color:#1a4060;letter-spacing:2px;">
             · CapsNet Dual Loss + SVR · INSAT-3D TCIR Dataset ·
        </span>
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
