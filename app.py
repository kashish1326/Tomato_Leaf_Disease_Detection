
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- Configuration ---
st.set_page_config(page_title="Tomato Leaf Disease Detector", page_icon="🍅", layout="centered")

MODEL_PATH = "tomato_disease_model.keras"
IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

def format_label(raw_label: str) -> str:
    return raw_label.replace("Tomato___", "").replace("_", " ").strip()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# --- UI ---
st.title("🍅 Tomato Leaf Disease Detection")
st.write("Upload a photo of a tomato leaf to identify the disease using MobileNetV2.")

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    with st.spinner("Analyzing leaf..."):
        model = load_model()

        # Preprocess image to match training pipeline
        img_resized = image.resize(IMAGE_SIZE)
        img_array = np.array(img_resized, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # Predict
        predictions = model.predict(img_array)[0]
        predicted_idx = int(np.argmax(predictions))
        confidence = float(predictions[predicted_idx]) * 100

        predicted_label = format_label(CLASS_NAMES[predicted_idx])

    # Display result
    if "healthy" in predicted_label.lower():
        st.success(f"**Prediction:** {predicted_label} ({confidence:.2f}% confidence)")
    else:
        st.warning(f"**Prediction:** {predicted_label} ({confidence:.2f}% confidence)")

    # Show top 3 probabilities
    st.subheader("Top 3 Predictions")
    top_3_idx = np.argsort(predictions)[::-1][:3]
    for idx in top_3_idx:
        label = format_label(CLASS_NAMES[idx])
        prob = float(predictions[idx])
        st.write(f"**{label}** — {prob * 100:.2f}%")
        st.progress(prob)