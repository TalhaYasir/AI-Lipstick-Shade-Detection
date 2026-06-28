
import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import joblib
import cv2
import mediapipe as mp
import os
import pandas as pd

# === Paths ===
MODEL_PATH = '/content/drive/MyDrive/lipstick_dataset/lipstick_app/model.pt'
ENCODER_PATH = '/content/drive/MyDrive/lipstick_dataset/lipstick_app/label_encoder.pkl'
CSV_PATH = '/content/drive/MyDrive/lipstick_dataset/csv_data.csv'

# === Load model and encoder ===
model = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
model.eval()
label_classes = model.label_classes
label_encoder = joblib.load(ENCODER_PATH)
df = pd.read_csv(CSV_PATH)
df['color_name'] = df['color_name'].str.lower().str.strip().str.replace(' ', '_')

# === Image Transform ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# === Lip detection using MediaPipe ===
def detect_lips(image):
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)
    img_np = np.array(image)
    img_rgb = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    results = face_mesh.process(img_rgb)

    if not results.multi_face_landmarks:
        return None

    h, w, _ = img_rgb.shape
    lips_idx = list(set([61, 291, 0, 17, 375, 78, 308, 13, 14, 87, 317, 82, 312, 95, 324, 185]))

    x_coords, y_coords = [], []

    for face_landmarks in results.multi_face_landmarks:
        for idx in lips_idx:
            x = int(face_landmarks.landmark[idx].x * w)
            y = int(face_landmarks.landmark[idx].y * h)
            x_coords.append(x)
            y_coords.append(y)

    if not x_coords or not y_coords:
        return None

    x_min = max(min(x_coords) - 10, 0)
    y_min = max(min(y_coords) - 10, 0)
    x_max = min(max(x_coords) + 10, w)
    y_max = min(max(y_coords) + 10, h)

    if x_max - x_min < 10 or y_max - y_min < 10:
        return None

    cropped = img_rgb[y_min:y_max, x_min:x_max]
    if cropped.size == 0:
        return None

    cropped_pil = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
    return cropped_pil

# === Inference ===
def predict(image):
    if image is None:
        return "❌ No image provided.", "", "", "", "", "", None

    try:
        lip_crop = detect_lips(image)
        if lip_crop is None:
            return "❌ Lips not clearly visible. Please upload a clearer face image.", "", "", "", "", "", None

        input_tensor = transform(lip_crop).unsqueeze(0)
        with torch.no_grad():
            outputs = model(input_tensor)
            _, predicted = torch.max(outputs, 1)
            pred_label = label_encoder.inverse_transform(predicted.numpy())[0]

        match = df[df['color_name'] == pred_label]
        if match.empty:
            return "❌ Lipstick not found in CSV.", "", "", "", "", "", lip_crop

        brand = match['brand'].values[0]
        type_ = match['type'].values[0]
        buy_from = match['buy_from'].values[0]
        if pd.isna(buy_from) or str(buy_from).strip() == "":
          buy_from = "Link not provided"

        rgb = match['RGB'].values[0]
        hsv = match['HSV'].values[0]

        return (
            f"✅ Lipstick: {pred_label}",
            f"Brand: {brand}",
            f"Type: {type_}",
            f"Buy: {buy_from}",
            f"RGB: {rgb}",
            f"HSV: {hsv}",
            lip_crop
        )

    except Exception as e:
        return f"❌ Error: {str(e)}", "", "", "", "", "", None

# === Gradio UI ===
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Face or Body Image"),
    outputs=[
        gr.Text(label="Prediction"),
        gr.Text(label="Brand"),
        gr.Text(label="Type"),
        gr.Text(label="Buy Link"),
        gr.Text(label="RGB"),
        gr.Text(label="HSV"),
        gr.Image(label="Detected Lips"),
    ],
    title="💄 Lipstick Shade Predictor",
    description="Upload a clear photo showing the face. This tool detects the lips and predicts the lipstick color, brand, and other details."
)

if __name__ == "__main__":
    demo.launch(share=True)

