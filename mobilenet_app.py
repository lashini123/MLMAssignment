import streamlit as st
import numpy as np
import time
from PIL import Image
from tensorflow.keras.applications import (
    MobileNet, MobileNetV2, MobileNetV3Small, MobileNetV3Large
)
from tensorflow.keras.applications.mobilenet import preprocess_input as preprocess_v1, decode_predictions as decode_v1
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as preprocess_v2, decode_predictions as decode_v2
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as preprocess_v3, decode_predictions as decode_v3
from tensorflow.keras.preprocessing import image


# -------------------------------
# Streamlit App Title
# -------------------------------
st.set_page_config(page_title="MobileNet Image Classifier", layout="wide")
st.title("📱 MobileNet Image Classification App")
st.write("Upload or capture an image and classify it using MobileNet models (V1, V2, V3).")


# -------------------------------
# Model Selection
# -------------------------------
model_choice = st.sidebar.selectbox(
    "Choose MobileNet Version:",
    ("MobileNetV1", "MobileNetV2", "MobileNetV3-Small", "MobileNetV3-Large")
)

if model_choice == "MobileNetV1":
    model = MobileNet(weights="imagenet")
    preprocess_input, decode_predictions = preprocess_v1, decode_v1
elif model_choice == "MobileNetV2":
    model = MobileNetV2(weights="imagenet")
    preprocess_input, decode_predictions = preprocess_v2, decode_v2
elif model_choice == "MobileNetV3-Small":
    model = MobileNetV3Small(weights="imagenet")
    preprocess_input, decode_predictions = preprocess_v3, decode_v3
else:
    model = MobileNetV3Large(weights="imagenet")
    preprocess_input, decode_predictions = preprocess_v3, decode_v3


# -------------------------------
# Upload or Capture Image
# -------------------------------
st.sidebar.write("### Upload or Capture Image")
uploaded_file = st.sidebar.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
camera_input = st.sidebar.camera_input("Take a picture")

img = None
if uploaded_file is not None:
    img = Image.open(uploaded_file)
elif camera_input is not None:
    img = Image.open(camera_input)

if img:
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img_resized = img.resize((224, 224))
    x = image.img_to_array(img_resized)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    # Prediction with timing
    start = time.time()
    preds = model.predict(x)
    end = time.time()

    st.write(f"⏱ Prediction Time: **{end - start:.2f} seconds**")

    # Decode top 5 predictions
    predictions = decode_predictions(preds, top=5)[0]

    st.subheader("🔎 Top Predictions:")
    for i, (imagenetID, label, score) in enumerate(predictions):
        st.write(f"{i+1}. **{label}** — {score*100:.2f}%")
        st.progress(float(score))
