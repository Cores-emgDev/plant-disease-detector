import os
import json
import urllib.request
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import gradio as gr

MODEL_PATH = "best_plant_model.pth"
MODEL_URL = "MODEL_URL = "https://github.com/rashid-minhas123/plant-disease-detector/releases/download/v1.0/best_plant_model.pthhttps://github.com/rashid-minhas123/plant-disease-detector/releases/download/v1.0/best_plant_model.pth"

if not os.path.exists(MODEL_PATH):
    print("Downloading model weights...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

with open("class_names.json", "r") as f:
    CLASS_NAMES = json.load(f)

device = torch.device("cpu")

model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.fc.in_features, len(CLASS_NAMES))
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def generate_report(top_label: str, confidence: float) -> str:
    if confidence < 0.60:
        return (
            "⚠️ **Low Confidence Warning (< 60%)**\n\n"
            "The uploaded image does not clearly match any of the 38 trained crop leaf categories, "
            "or the lighting/focus is unclear. Please upload a sharp, close-up photo of a single leaf."
        )
    if "healthy" in top_label.lower():
        return (
            f"✅ **Diagnosis: Healthy Leaf ({confidence*100:.2f}% confidence)**\n\n"
            "**Recommended Action:** No disease detected. Maintain regular watering, balanced fertilization, "
            "and periodic scouting to prevent fungal or bacterial outbreaks."
        )
    return (
        f"🚨 **Disease Detected: {top_label} ({confidence*100:.2f}% confidence)**\n\n"
        "**Recommended Action:**\n"
        "1. **Isolate & Prune:** Remove heavily infected leaves immediately and do not compost them.\n"
        "2. **Improve Airflow:** Avoid overhead watering so foliage stays dry.\n"
        "3. **Targeted Treatment:** Apply an appropriate copper-based or crop-specific fungicide/bactericide "
        "following local agricultural extension guidelines."
    )

def diagnose_leaf(image: Image.Image):
    if image is None:
        return {}, "Please upload or capture a leaf image to begin diagnosis."
    
    img_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits_orig = model(img_tensor)
        logits_flip = model(torch.flip(img_tensor, dims=[3]))
        probs = (torch.softmax(logits_orig, dim=1) + torch.softmax(logits_flip, dim=1)) / 2.0
    
    top5_probs, top5_idxs = torch.topk(probs[0], k=5)
    
    predictions = {}
    for prob, idx in zip(top5_probs, top5_idxs):
        clean_name = CLASS_NAMES[idx].replace("___", " — ").replace("_", " ")
        predictions[clean_name] = float(prob)
        
    best_label = list(predictions.keys())[0]
    best_conf = list(predictions.values())[0]
    report = generate_report(best_label, best_conf)
    
    return predictions, report

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🌿 AI Crop Disease Diagnostic System (ResNet50)\n"
        "Upload a leaf photograph or use your device camera to detect **38 plant disease classes** "
        "(99.82% unseen test accuracy)."
    )
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Leaf Photo")
            submit_btn = gr.Button("Analyze Leaf", variant="primary")
        with gr.Column():
            label_output = gr.Label(num_top_classes=5, label="Top 5 Model Confidence Scores")
            report_output = gr.Markdown(label="Agronomic Assessment")
            
    submit_btn.click(fn=diagnose_leaf, inputs=image_input, outputs=[label_output, report_output])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
