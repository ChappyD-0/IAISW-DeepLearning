"""
Fruit Classifier — Streamlit web interface.
Run with:  streamlit run app.py
"""

import os
import numpy as np
from PIL import Image

import torch
import torchvision.transforms as T
import streamlit as st

from model import FruitCNN

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "fruit_classifier.pth")
IMG_SIZE   = (100, 100)
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_ICONS = {
    "Apple":      "🍎",
    "Banana":     "🍌",
    "Mango":      "🥭",
    "Orange":     "🍊",
    "Strawberry": "🍓",
}

# ── Model (cached so it loads only once per session) ──────────────────────────
@st.cache_resource
def load_model():
    if not os.path.isfile(MODEL_PATH):
        return None, None
    ckpt        = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    class_names = ckpt["class_names"]
    model       = FruitCNN(num_classes=ckpt["num_classes"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, class_names


# ── Inference ─────────────────────────────────────────────────────────────────
def predict(model, class_names, pil_image: Image.Image):
    img     = pil_image.convert("RGB").resize(IMG_SIZE)
    tensor  = T.ToTensor()(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze().cpu().numpy()
    order = np.argsort(probs)[::-1]   # sorted highest → lowest
    return [(class_names[i], float(probs[i])) for i in order]


# ── Page layout ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Fruit Classifier", page_icon="🍑", layout="centered")

st.title("🍑 Fruit Classifier")
st.caption("CNN trained on Fruits-360 — classes: Apple · Banana · Mango · Orange · Strawberry")
st.divider()

model, class_names = load_model()

if model is None:
    st.error(
        "**Model file not found.**  \n"
        f"Expected: `{MODEL_PATH}`  \n"
        "Run `python3 train.py` first to generate the trained model."
    )
    st.stop()

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Upload an image to get a prediction.")
    st.stop()

# ── Display image ─────────────────────────────────────────────────────────────
image = Image.open(uploaded)

col_img, col_result = st.columns([1, 1], gap="large")

with col_img:
    st.subheader("Uploaded image")
    st.image(image, use_container_width=True)

# ── Run model ─────────────────────────────────────────────────────────────────
with st.spinner("Running model…"):
    results = predict(model, class_names, image)

top_class, top_conf = results[0]
icon = CLASS_ICONS.get(top_class, "🍽️")

# ── Show results ──────────────────────────────────────────────────────────────
with col_result:
    st.subheader("Prediction")
    st.markdown(
        f"<h1 style='text-align:center; margin-top:0.5rem;'>{icon}</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<h2 style='text-align:center;'>{top_class}</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='text-align:center; font-size:1.2rem; color:gray;'>"
        f"Confidence: <b>{top_conf * 100:.1f}%</b></p>",
        unsafe_allow_html=True,
    )

st.divider()

# ── All class probabilities ───────────────────────────────────────────────────
st.subheader("All class probabilities")
for cls, prob in results:
    icon_s = CLASS_ICONS.get(cls, "")
    st.markdown(f"{icon_s} **{cls}**")
    st.progress(float(prob), text=f"{prob * 100:.1f}%")
