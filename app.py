import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
from io import BytesIO

# Load model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Labels
labels = ["Apple___healthy", "Apple___scab", "Corn___rust", "Grape___black_rot"]

# Prediction function
def predict(image):
    # If image is URL
    if isinstance(image, str) and image.startswith("http"):
        response = requests.get(image)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    
    image = image.resize((128, 128))  # match training size
    img_array = np.expand_dims(np.array(image) / 255.0, axis=0)
    prediction = model.predict(img_array)
    return {labels[i]: float(prediction[0][i]) for i in range(len(labels))}

# Gradio interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
    title="Plant Disease Detector",
)

# Make sure this is at the end
iface.launch(server_name="0.0.0.0", server_port=7860, share=True)
