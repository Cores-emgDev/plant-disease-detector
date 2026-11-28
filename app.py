
import os
import json
import urllib.request

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="LeafLens AI | Plant Health",
    page_icon="🌿",
    layout="wide"
)


# =====================================================
# 2. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F8F4;
}

[data-testid="stSidebar"] {
    background-color: #E8F0E7;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(135deg, #143D2B, #286648);
    padding: 32px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
}

.hero p {
    color: #E0EEE5;
    font-size: 17px;
}

.result-card {
    background: white;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #E1E9E0;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #E1E9E0;
}

.section-title {
    color: #184A32;
    font-size: 24px;
    font-weight: 700;
}

div.stButton > button {
    background-color: #246344;
    color: white;
    border-radius: 12px;
    border: none;
    height: 48px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #174B31;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MODEL CONFIGURATION
# =====================================================

MODEL_PATH = "best_plant_model.pth"

MODEL_URL = (
    "https://github.com/rashid-minhas123/"
    "plant-disease-detector/releases/download/v1.0/"
    "best_plant_model.pth"
)


# =====================================================
# 4. MODEL DOWNLOAD
# =====================================================

@st.cache_resource
def download_model():

    if not os.path.exists(MODEL_PATH):

        urllib.request.urlretrieve(
            MODEL_URL,
            MODEL_PATH
        )

    return MODEL_PATH


# =====================================================
# 5. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():

    download_model()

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

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device
    )

    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    return model, class_names, device


# =====================================================
# 6. IMAGE PREPROCESSING
# =====================================================

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =====================================================
# 7. PREDICTION ENGINE
# =====================================================

def predict_leaf(image, model, class_names, device):

    img_tensor = transform(
        image.convert("RGB")
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        logits_original = model(img_tensor)

        logits_flipped = model(
            torch.flip(img_tensor, dims=[3])
        )

        probabilities = (

            torch.softmax(logits_original, dim=1)

            + torch.softmax(logits_flipped, dim=1)

        ) / 2

    k = min(5, len(class_names))

    top_probs, top_idxs = torch.topk(
        probabilities[0],
        k=k
    )

    results = []

    for prob, idx in zip(top_probs, top_idxs):

        original_name = class_names[idx.item()]

        clean_name = (
            original_name
            .replace("___", " — ")
            .replace("_", " ")
        )

        results.append({

            "label": clean_name,

            "confidence": float(prob.item())

        })

    return results


# =====================================================
# 8. DISEASE INFORMATION
# =====================================================

def generate_recommendations(label):

    label_lower = label.lower()

    if "healthy" in label_lower:

        return {

            "status": "Healthy",

            "message": (
                "The model classifies this leaf as healthy."
            ),

            "recommendations": [

                "Maintain consistent watering.",

                "Monitor leaves regularly.",

                "Maintain balanced soil nutrition.",

                "Continue preventive crop inspection."

            ]

        }

    return {

        "status": "Potential Disease Detected",

        "message": (
            "The model identified a disease-related category."
        ),

        "recommendations": [

            "Inspect other leaves and nearby plants.",

            "Avoid excessive leaf moisture.",

            "Remove severely affected material "
            "where appropriate.",

            "Seek local agricultural guidance "
            "before using chemical treatments."

        ]

    }


# =====================================================
# 9. HEADER
# =====================================================

st.markdown("""
<div class="hero">

<h1>🌿 LeafLens AI</h1>

<p>
Intelligent Plant Health Analysis powered by
Deep Learning and ResNet50.
</p>

<p>
Upload a leaf image to explore the model's
predictions and plant health insights.
</p>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 10. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🌱 LeafLens AI")

    st.markdown("---")

    st.markdown("### About the model")

    st.write(
        "Architecture: ResNet50"
    )

    st.write(
        "Framework: PyTorch"
    )

    st.write(
        "Classes: 38"
    )

    st.write(
        "Inference: CPU"
    )

    st.markdown("---")

    st.markdown("### How to use")

    st.markdown("""
    1. Upload a leaf photograph.
    2. Preview the image.
    3. Click Analyze Leaf.
    4. Review the predictions.
    5. Explore recommendations.
    """)

    st.markdown("---")

    st.caption(
        "AI-assisted plant screening. "
        "Predictions are not a substitute "
        "for expert agricultural diagnosis."
    )


# =====================================================
# 11. LOAD MODEL
# =====================================================

try:

    with st.spinner(
        "Initializing AI diagnostic engine..."
    ):

        model, CLASS_NAMES, device = load_model()

    st.success(
        "Diagnostic engine ready"
    )

except Exception as e:

    st.error(
        f"Unable to load the model: {e}"
    )

    st.stop()


# =====================================================
# 12. INPUT SECTION
# =====================================================

st.markdown(
    '<p class="section-title">🔬 Plant Analysis</p>',
    unsafe_allow_html=True
)

input_col, info_col = st.columns(
    [1.6, 1]
)

with input_col:

    input_mode = st.radio(
        "Choose image source",
        ["Upload Image", "Camera"],
        horizontal=True
    )

    uploaded_image = None

    if input_mode == "Upload Image":

        uploaded_file = st.file_uploader(
            "Upload a leaf photograph",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            uploaded_image = Image.open(
                uploaded_file
            ).convert("RGB")

    else:

        camera_file = st.camera_input(
            "Capture a leaf photograph"
        )

        if camera_file is not None:

            uploaded_image = Image.open(
                camera_file
            ).convert("RGB")


with info_col:

    st.markdown("""
    <div class="metric-card">

    <h3>📷 Image quality tips</h3>

    <ul>
    <li>Focus clearly on the leaf.</li>
    <li>Use natural or bright lighting.</li>
    <li>Avoid blurry images.</li>
    <li>Keep the leaf visible.</li>
    <li>Avoid multiple overlapping leaves.</li>
    </ul>

    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 13. IMAGE PREVIEW
# =====================================================

if uploaded_image is not None:

    st.markdown("---")

    preview_col, analysis_col = st.columns(
        [1, 1]
    )

    with preview_col:

        st.markdown("### Image Preview")

        st.image(
            uploaded_image,
            use_container_width=True
        )

    with analysis_col:

        st.markdown("### Ready for Analysis")

        st.write(
            "Your image has been loaded. "
            "Start the AI analysis to view "
            "the predicted plant category."
        )

        analyze = st.button(
            "🔍 Analyze Leaf",
            type="primary",
            use_container_width=True
        )

    # =================================================
    # 14. RUN ANALYSIS
    # =================================================

    if analyze:

        with st.spinner(
            "Analyzing image with ResNet50..."
        ):

            try:

                results = predict_leaf(
                    uploaded_image,
                    model,
                    CLASS_NAMES,
                    device
                )

            except Exception as e:

                st.error(
                    f"Prediction failed: {e}"
                )

                st.stop()

        # Save result for reruns
        st.session_state["results"] = results

        st.session_state["analyzed_image"] = (
            uploaded_image
        )


# =====================================================
# 15. DISPLAY RESULTS
# =====================================================

if "results" in st.session_state:

    results = st.session_state["results"]

    best_prediction = results[0]

    best_label = best_prediction["label"]

    confidence = best_prediction["confidence"]

    report = generate_recommendations(
        best_label
    )

    st.markdown("---")

    st.markdown(
        '<p class="section-title">'
        '📊 Diagnostic Results</p>',
        unsafe_allow_html=True
    )

    # -----------------------------------------------
    # STATUS
    # -----------------------------------------------

    if confidence < 0.60:

        st.warning(
            "Low-confidence prediction. "
            "The model's result should be "
            "interpreted cautiously."
        )

    elif "healthy" in best_label.lower():

        st.success(
            "🌿 Model Prediction: Healthy"
        )

    else:

        st.warning(
            "🦠 Model Prediction: "
            "Disease-related category"
        )

    # -----------------------------------------------
    # METRICS
    # -----------------------------------------------

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Top Prediction",
            best_label
        )

    with metric2:

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

    with metric3:

        st.metric(
            "Categories",
            len(CLASS_NAMES)
        )

    # -----------------------------------------------
    # REPORT
    # -----------------------------------------------

    st.markdown("### 🌱 Assessment")

    st.markdown(
        f"**{report['status']}**"
    )

    st.write(
        report["message"]
    )

    # -----------------------------------------------
    # RECOMMENDATIONS
    # -----------------------------------------------

    st.markdown(
        "### 🧑‍🌾 Recommended Actions"
    )

    for recommendation in report[
        "recommendations"
    ]:

        st.markdown(
            f"- {recommendation}"
        )

    # -----------------------------------------------
    # TOP 5
    # -----------------------------------------------

    st.markdown("---")

    st.markdown(
        "### 🏆 Top Predictions"
    )

    for item in results:

        st.markdown(
            f"**{item['label']}**"
        )

        st.progress(
            item["confidence"],
            text=(
                f"{item['confidence'] * 100:.2f}%"
            )
        )

    # -----------------------------------------------
    # DISCLAIMER
    # -----------------------------------------------

    st.markdown("---")

    st.info(
        "This system provides AI-generated "
        "classification estimates. Confidence "
        "scores are not probabilities of a "
        "confirmed diagnosis. Verify results "
        "through agricultural expertise."
    )

    # -----------------------------------------------
    # RESET
    # -----------------------------------------------

    if st.button("🔄 Clear Results"):

        del st.session_state["results"]

        del st.session_state["analyzed_image"]

        st.rerun()


# =====================================================
# 16. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#64786A;">

    <p>
    🌿 LeafLens AI |
    Deep Learning Plant Health Screening
    </p>

    <p>
    Powered by PyTorch & ResNet50
    </p>

    </div>
    """,
    unsafe_allow_html=True
)
