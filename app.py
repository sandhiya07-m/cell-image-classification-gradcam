import streamlit as st
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms as T
from PIL import Image
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

CLASS_NAMES = [
    "basophil", "eosinophil", "erythroblast",
    "immature granulocytes", "lymphocyte", "monocyte",
    "neutrophil", "platelet"
]

@st.cache_resource
def load_model():
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(512, 8)
    state_dict = torch.load("bloodmnist_resnet18 (1).pth", map_location="cpu")
    state_dict = {k: v.float() for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model

model = load_model()
cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

tf = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

st.title("Blood Cell Classifier + Grad-CAM")
st.write("Upload a microscopic blood cell image to classify it across 8 BloodMNIST classes and visualize the Grad-CAM heatmap.")

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
if uploaded:
    img = Image.open(uploaded).convert("RGB")
    img_resized = img.resize((128, 128))
    input_tensor = tf(img).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax())

    grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_idx)])[0]
    rgb_img = np.array(img_resized).astype(np.float32) / 255.0
    overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    col1, col2 = st.columns(2)
    col1.image(img_resized, caption="Input Image (128×128)", use_container_width=True)
    col2.image(overlay, caption=f"Grad-CAM: {CLASS_NAMES[pred_idx]} ({probs[pred_idx]*100:.1f}%)", use_container_width=True)

    st.caption("Model: ResNet18 fine-tuned on the public BloodMNIST benchmark (93.16% test accuracy).")
