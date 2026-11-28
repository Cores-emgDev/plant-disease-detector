
import os
import json
import urllib.request

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# ---------------- CONFIGURATION ----------------

MODEL_PATH = "best_plant_model.pth"

MODEL_URL = (
    "https://github.com/rashid-minhas123/"
    "plant-disease-detector/releases/download/v1.0/"
    "best_plant_model.pth"
)

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="centered"
)


# ---------------- DOWNLOAD MODEL ----------------

@st.cache_resource
def download_model_file():

    if not os.path.exists(MODEL_PATH):

        with st.spinner("Downloading trained model..."):

            urllib.request.urlretrieve(
                MODEL_URL,
                MODEL_PATH
            )

    return MODEL_PATH


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    download_model_file()

    with open("class_names.json", "r") as f:
        class_names = json.load(f)

    device = torch.device("cpu")

    model = models.resnet50(weights=None)

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(
            model.fc.in_features,
            len(class_names)
        )
    )

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    model.to(device)
    model.eval()

    return model, class_names, device


# ---------------- IMAGE TRANSFORMATION ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ---------------- DIAGNOSTIC REPORT ----------------

def generate_report(top_label, confidence):

    if confidence < 0.60:

        return (
            "⚠️ **Low Confidence Warning (< 60%)**\n\n"
            "The uploaded image does not clearly match "
            "any of the trained crop leaf categories, "
            "or the lighting/focus is unclear. "
            "Please upload a sharp, close-up photo "
            "of a single leaf."
        )

    if "healthy" in top_label.lower():

        return (
            f"✅ **Diagnosis: Healthy Leaf "
            f"({confidence*100:.2f}% confidence)**\n\n"
            "**Recommended Action:** No disease detected "
            "by the model. Maintain regular watering, "
            "balanced fertilization, and periodic scouting."
        )

    return (
        f"🚨 **Disease Detected: {top_label} "
        f"({confidence*100:.2f}% confidence)**\n\n"
        "**Recommended Action:**\n\n"
        "1. **Isolate & Prune:** Remove heavily infected "
        "leaves where appropriate.\n"
        "2. **Improve Airflow:** Avoid overhead watering "
        "so foliage stays dry.\n"
        "3. **Targeted Treatment:** Consult local "
        "agricultural guidance before applying "
        "crop-specific treatments."
    )


# ---------------- PREDICTION ----------------

def diagnose_leaf(image, model, class_names, device):

    img_tensor = transform(
        image.convert("RGB")
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        logits_orig = model(img_tensor)

        logits_flip = model(
            torch.flip(img_tensor, dims=[3])
        )

        probs = (
            torch.softmax(logits_orig, dim=1)
            + torch.softmax(logits_flip, dim=1)
        ) / 2.0

    k = min(5, len(class_names))

    top_probs, top_idxs = torch.topk(
        probs[0], k=k
    )

    predictions = []

    for prob, idx in zip(top_probs, top_idxs):

        label = class_names[idx.item()]

        clean_name = (
            label.replace("___", " — ")
            .replace("_", " ")
        )

        predictions.append({
            "Disease": clean_name,
            "Confidence": float(prob.item())
        })

    best_label = predictions[0]["Disease"]
    best_conf = predictions[0]["Confidence"]

    report = generate_report(
        best_label,
        best_conf
    )

    return predictions, report


# ---------------- WEB INTERFACE ----------------

st.title("🌿 AI Crop Disease Diagnostic System")

st.markdown(
    """
    Upload a leaf photograph to identify the most
    likely plant disease using a trained ResNet50 model.

    **38 trained crop leaf categories**
    """
)

st.info(
    "Predictions are model estimates, not confirmed "
    "agricultural diagnoses."
)

# Load model
try:

    model, CLASS_NAMES, device = load_model()

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# Image input
uploaded_file = st.file_uploader(
    "Upload or capture a leaf photograph",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        use_container_width=True
    )

    if st.button("🔍 Analyze Leaf", type="primary"):

        with st.spinner("Analyzing leaf..."):

            predictions, report = diagnose_leaf(
                image,
                model,
                CLASS_NAMES,
                device
            )

        st.subheader("📊 Top 5 Predictions")

        for item in predictions:

            st.write(
                f"**{item['Disease']}** — "
                f"{item['Confidence']*100:.2f}%"
            )

            st.progress(
                min(item["Confidence"], 1.0)
            )

        st.subheader("🌱 Agronomic Assessment")

        st.markdown(report)
