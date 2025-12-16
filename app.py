import gradio as gr
import numpy as np
from PIL import Image

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ===============================
# Configuration
# ===============================
IMG_SIZE = 224

# ⚠️ MUST match training order exactly
CLASS_NAME = [
    "scottish_deerhound",
    "maltese_dog",
    "afghan_hound",
    "entlebucher",
    "bernese_mountain_dog"
]

MODEL_PATH = "dog_breed_model.h5"

# ===============================
# Load model once
# ===============================
model = load_model(MODEL_PATH)

# ===============================
# Prediction function
# ===============================
def predict_dog_breed(img):
    if img is None:
        return {}

    # Convert to RGB
    img = img.convert("RGB")

    # Resize
    img = img.resize((IMG_SIZE, IMG_SIZE))

    # Convert to numpy
    img_array = np.array(img)

    # MobileNetV2 preprocessing
    img_array = preprocess_input(img_array)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array, verbose=0)[0]

    # Format output for Gradio
    return {
        CLASS_NAME[i]: float(preds[i])
        for i in range(len(CLASS_NAME))
    }

# ===============================
# Gradio Interface
# ===============================
interface = gr.Interface(
    fn=predict_dog_breed,
    inputs=gr.Image(type="pil", label="Upload Dog Image"),
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    title="🐶 Dog Breed Classification",
    description="Upload a dog image to predict its breed using a MobileNetV2 model."
)

# ===============================
# Launch App
# ===============================
if __name__ == "__main__":
    interface.launch()
