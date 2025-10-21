import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
from io import BytesIO
from fastapi import FastAPI, Request
from gradio.routes import mount_gradio_app

# Load model
model = tf.keras.models.load_model("plant_disease_model.h5", compile=False)

labels = ["Apple___healthy", "Apple___scab", "Corn___rust", "Grape___black_rot"]

def predict_from_url(image_url: str):
    response = requests.get(image_url)
    img = Image.open(BytesIO(response.content)).convert("RGB")
    img = img.resize((128, 128))
    img_array = np.expand_dims(np.array(img)/255.0, axis=0)
    prediction = model.predict(img_array)
    return {labels[i]: float(prediction[0][i]) for i in range(len(labels))}

# Create Gradio interface (optional for UI)
demo = gr.Interface(
    fn=predict_from_url,
    inputs=gr.Text(label="Image URL"),
    outputs=gr.JSON(label="Prediction"),
    title="Plant Disease Detector"
)

# Wrap Gradio in FastAPI
app = FastAPI()
app = mount_gradio_app(app, demo, path="/")

# Add GET route for direct URL usage
@app.get("/api/predict/")
async def api_predict(url: str):
    return predict_from_url(url)
