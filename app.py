
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import json

st.set_page_config(
    page_title="Rock Paper Scissors AI",
    page_icon="✊",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "rock_paper_scissors_final.keras",
        compile=False
    )

model = load_model()

with open("model_config.json") as f:
    config = json.load(f)

class_names = config["class_names"]

st.title("✊ Rock Paper Scissors AI")
st.write("Hand Gesture Recognition Using Deep Learning")

st.sidebar.header("Model Information")
st.sidebar.write("Architecture: MobileNetV2")
st.sidebar.write("Original dataset accuracy: 89.78%")
st.sidebar.write("New dataset accuracy: 100%")

uploaded_file = st.file_uploader(
    "Upload a hand gesture image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")

        st.image(image, caption="Uploaded image", width=300)

        processed = tf.image.resize(
            np.array(image), (224, 224)
        ) / 255.0

        prediction = model.predict(
            tf.expand_dims(processed, 0),
            verbose=0
        )[0]

        predicted_class = class_names[np.argmax(prediction)]
        confidence = float(np.max(prediction))

        emojis = {
            "rock": "✊",
            "paper": "✋",
            "scissors": "✌️"
        }

        st.success(
            f"Prediction: {emojis[predicted_class]} "
            f"{predicted_class.upper()}"
        )

        st.metric("Confidence", f"{confidence * 100:.2f}%")

        st.subheader("Class Probabilities")

        for name, probability in zip(class_names, prediction):
            st.write(f"{name.capitalize()}: {probability * 100:.2f}%")
            st.progress(float(probability))

    except Exception:
        st.error("Unable to process this image.")

st.divider()
st.caption(
    "Educational Deep Learning Project. "
    "Predictions may be incorrect on unfamiliar images."
)
