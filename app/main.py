"""app/main.py - main path for Streamlit app"""

import os
from PIL import Image
import torch
import streamlit as st
from dotenv import load_dotenv
from torchvision import transforms as T

from src.utils.inference_utils import (
    load_models,
    predict_pokemon_type,
    generate_caption,
)

# ===============================
# Setup
# ===============================
load_dotenv()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HF_USERNAME = os.getenv("HF_USERNAME")

st.set_page_config(
    page_title="Pokémon Captioning", page_icon="✨", layout="centered"
)
st.title("🟡 Pokémon Image Captioning")
st.markdown(
    "Upload a Pokémon image and I'll predict its"
    " **type** and generate a **caption**."
)

# Image preprocessing
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
transform = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


# ===============================
# Load models (cached)
# ===============================
@st.cache_resource
def load_all_models():
    """Load all models from Hugging Face Hub and cache them."""
    return load_models(hf_username=HF_USERNAME, device=DEVICE)


classifier, encoder, projector, decoder, ckpt, vocab, idx2type = (
    load_all_models()
)

# ===============================
# Streamlit UI
# ===============================
uploaded = st.file_uploader(
    "📸 Upload a Pokémon image", type=["png", "jpg", "jpeg"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Running inference..."):
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)

        # --- Pokémon type ---
        type_label, conf = predict_pokemon_type(
            classifier, img_tensor, DEVICE, idx2type
        )

        # --- Caption generation ---
        CAPTION = generate_caption(
            encoder,
            projector,
            decoder,
            img_tensor[0],
            ckpt,
            DEVICE,
            vocab=vocab,
        )

    st.subheader("🔮 Predictions")
    st.markdown(f"**Type:** {type_label} ({conf*100:.1f}% confidence)")
    st.markdown(f"**Caption:** {CAPTION}")

else:
    st.info("💡 Upload a Pokémon image to get predictions.")
