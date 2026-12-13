import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

try:
    import tensorflow as tf
except ImportError:
    tf = None


MODEL_DIR = Path(__file__).resolve().parent / "model"
TFLITE_PATH = MODEL_DIR / "plant_disease.tflite"
KERAS_PATH = MODEL_DIR / "plant_disease.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


@st.cache_resource
def load_model():
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            "class_names.json was not found. Train the model first with python train.py."
        )

    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as f:
        class_names = json.load(f)

    if TFLITE_PATH.exists():
        interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        return "tflite", class_names, (interpreter, input_details, output_details)

    if tf is not None and KERAS_PATH.exists():
        return "keras", class_names, tf.keras.models.load_model(KERAS_PATH)

    raise FileNotFoundError(
        "No trained model found. Run python train.py before starting this app."
    )


def predict_tflite(interpreter, input_details, output_details, image):
    input_index = input_details[0]["index"]
    input_shape = input_details[0]["shape"]
    height, width = int(input_shape[1]), int(input_shape[2])
    resized = image.resize((width, height), Image.Resampling.BILINEAR) if hasattr(Image, "Resampling") else image.resize((width, height))
    pixels = np.asarray(resized).astype(np.float32)
    pixels = tf.keras.applications.mobilenet_v2.preprocess_input(pixels)
    pixels = np.expand_dims(pixels, axis=0)
    interpreter.set_tensor(input_index, pixels)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]["index"])[0]


def predict_keras(model, image, image_size):
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR) if hasattr(Image, "Resampling") else image.resize((image_size, image_size))
    pixels = np.asarray(resized).astype(np.float32)
    pixels = tf.keras.applications.mobilenet_v2.preprocess_input(pixels)
    return model.predict(np.expand_dims(pixels, axis=0), verbose=0)[0]


st.set_page_config(page_title="Crop Disease Detector", page_icon="Leaf")
st.title("Crop and Plant Disease Detector")
st.write("Upload a clear photo of a plant leaf to identify its disease class.")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded leaf", use_container_width=True)
    try:
        model_type, class_names, model = load_model()
        with st.spinner("Analyzing leaf..."):
            if model_type == "tflite":
                interpreter, input_details, output_details = model
                probabilities = predict_tflite(
                    interpreter, input_details, output_details, image
                )
            else:
                probabilities = predict_keras(model, image, int(model.input_shape[1]))

        top_index = int(np.argmax(probabilities))
        confidence = float(probabilities[top_index])
        disease_name = class_names[top_index].replace("___", ": ").replace("_", " ")

        st.subheader("Prediction")
        st.success(f"**{disease_name}**")
        st.metric("Confidence", f"{confidence * 100:.2f}%")
        st.progress(min(max(confidence, 0.0), 1.0))

        top_count = min(5, len(class_names))
        top_indices = np.argsort(probabilities)[::-1][:top_count]
        st.subheader("Top predictions")
        for index in top_indices:
            label = class_names[int(index)].replace("___", ": ").replace("_", " ")
            st.write(f"{label}: {probabilities[int(index)] * 100:.2f}%")
    except Exception as exc:
        st.error(str(exc))
