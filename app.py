import gradio as gr
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import requests
from io import BytesIO
from flask import Flask, request, jsonify
import threading
import os

# Load model
model_path = "plant_disease_model.h5"
if not os.path.exists(model_path):
    raise FileNotFoundError("Upload your trained model file (plant_disease_model.h5) to this Space!")

model = tf.keras.models.load_model(model_path)

labels = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight',
    'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy',
    'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

# Prediction function
def classify_image(img):
    if isinstance(img, str) and img.startswith("http"):
        response = requests.get(img)
        img = Image.open(BytesIO(response.content))
    elif isinstance(img, np.ndarray):
        img = Image.fromarray(img)

    img = img.resize((150, 150))
    img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

    prediction = model.predict(img_array)[0]
    class_index = np.argmax(prediction)
    label_full = labels[class_index]

    if "___" in label_full:
        plant, disease = label_full.split("___")
    else:
        plant, disease = label_full, "Unknown"

    return {
        "plant": plant,
        "disease": disease.replace("_", " "),
        "confidence": round(float(prediction[class_index]), 4)
    }

# Flask app for simple link-based API
app = Flask(__name__)

@app.route("/api/predict", methods=["GET"])
def predict_from_link():
    image_url = request.args.get("image")
    if not image_url:
        return jsonify({"error": "Missing ?image= parameter"}), 400
    try:
        result = classify_image(image_url)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run Flask and Gradio in parallel
def run_flask():
    app.run(host="0.0.0.0", port=7861)

threading.Thread(target=run_flask).start()

# Gradio web interface
demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil", label="Upload leaf image"),
    outputs="json",
    title="🌿 Plant Disease Detector (with API)",
    description="Upload an image OR call /api/predict?image=<url> for JSON results."
)

demo.launch(server_name="0.0.0.0", server_port=7860)
