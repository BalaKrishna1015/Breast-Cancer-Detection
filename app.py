"""Streamlit GUI demo for breast thermography classification (CNN-QML and ViT)."""

import sys
import time
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).parent.resolve()
CNN_QML_WEIGHTS = PROJECT_ROOT / "results" / "qml_results" / "models" / "best_cnn_qml_model.pth"
VIT_WEIGHTS = PROJECT_ROOT / "results" / "models" / "best_vit_model.pth"

CLASS_NAMES = ["Benign", "Malignant"]
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def _load_state_dict(model, weights_path):
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model


@st.cache_resource(show_spinner=False)
def load_cnn_qml_model():
    """Load the trained Hybrid CNN-QML classifier."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.qml_model import HybridCNNQuantumClassifier

    model = HybridCNNQuantumClassifier(in_channels=3, n_qubits=4, n_layers=2, num_classes=2)
    return _load_state_dict(model, CNN_QML_WEIGHTS)


@st.cache_resource(show_spinner=False)
def load_vit_model():
    """Load the trained Vision Transformer (ViT-Base/16) classifier."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.model import BreastCancerViT

    model = BreastCancerViT(
        model_name="vit_base_patch16_224", pretrained=False, num_classes=2, drop_rate=0.1, freeze_backbone=False
    )
    return _load_state_dict(model, VIT_WEIGHTS)


@torch.no_grad()
def predict(model, image: Image.Image):
    """Run CPU inference on a single PIL image."""
    tensor = preprocess(image).unsqueeze(0)
    start = time.time()
    logits = model(tensor)
    elapsed = time.time() - start
    probs = F.softmax(logits, dim=1).squeeze()
    pred_idx = torch.argmax(probs).item()
    return CLASS_NAMES[pred_idx], probs[pred_idx].item(), probs.tolist(), elapsed


def main():
    st.set_page_config(page_title="Breast Cancer Detection", layout="centered")
    st.markdown(
        "<h1 style='text-align:center; color:#1B365D;'>Breast Cancer Detection</h1>"
        "<p style='text-align:center; color:#5A6978; font-size:1.1rem;'>"
        "Thermal Imaging Classification using Deep Learning</p><hr>",
        unsafe_allow_html=True,
    )

    st.sidebar.header("Settings")
    model_choice = st.sidebar.radio("Select Model", ["CNN-QML (Hybrid Quantum)", "ViT (Vision Transformer)"], index=0)
    is_qml = "CNN-QML" in model_choice

    if is_qml:
        st.sidebar.success(
            "**CNN-QML**\n\n- 102,310 parameters\n- 4-qubit variational quantum circuit\n"
            "- CNN feature extraction + quantum classification"
        )
    else:
        st.sidebar.info(
            "**Vision Transformer (ViT-Base/16)**\n\n- ~86M parameters\n"
            "- 12-layer transformer encoder\n- Self-attention over image patches"
        )

    weights_path = CNN_QML_WEIGHTS if is_qml else VIT_WEIGHTS
    if not weights_path.exists():
        st.warning(f"Checkpoint not found at `{weights_path}`. Train the model first or place the weights file there.")
        return

    with st.spinner(f"Loading {'CNN-QML' if is_qml else 'ViT'} model..."):
        model = load_cnn_qml_model() if is_qml else load_vit_model()

    st.markdown("### Upload a Breast Thermogram")
    uploaded = st.file_uploader(
        "Choose a thermal image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"],
        help="Upload a breast thermogram for classification.",
    )

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Uploaded Thermogram", use_container_width=True)

        with st.spinner("Analyzing..."):
            pred_class, confidence, probs, elapsed = predict(model, image)

        with col2:
            st.markdown("### Prediction Result")
            st.error(f"### {pred_class}") if pred_class == "Malignant" else st.success(f"### {pred_class}")
            st.metric("Confidence", f"{confidence * 100:.1f}%")
            st.caption(f"Inference time: {elapsed * 1000:.0f} ms")
            st.markdown("**Class Probabilities:**")
            st.progress(probs[0], text=f"Benign: {probs[0] * 100:.1f}%")
            st.progress(probs[1], text=f"Malignant: {probs[1] * 100:.1f}%")

        st.markdown("---")
        st.caption(
            "**Disclaimer:** This tool is a research prototype for academic purposes only. "
            "It is not a medical diagnostic device."
        )
    else:
        st.info("Upload a breast thermogram image to get started.")
        st.markdown(
            "---\n**How it works:**\n1. Upload a breast thermogram image\n"
            "2. The selected model processes the image\n"
            "3. Get instant classification: **Benign** or **Malignant**\n\n"
            "**Models available:**\n"
            "- **CNN-QML:** Lightweight CNN extracts features, then a 4-qubit quantum circuit classifies\n"
            "- **ViT:** Vision Transformer with self-attention over image patches"
        )


if __name__ == "__main__":
    main()
