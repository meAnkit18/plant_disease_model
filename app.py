import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
from io import BytesIO

# Load your trained model
model = tf.keras.models.load_model("plant_disease_model.h5")

# Replace with your actual class names
labels = ["Apple___healthy", "Apple___scab", "Corn___rust", "Grape___black_rot"]

def predict(image):
    try:
        # If input is a URL
        if isinstance(image, str) and image.startswith("http"):
            response = requests.get(image)
            image = Image.open(BytesIO(response.content)).convert("RGB")
        else:
            # Ensure it's RGB (Grayscale or RGBA can fail)
            image = image.convert("RGB")
        
        # Resize to match training
        image = image.resize((128, 128))
        img_array = np.expand_dims(np.array(image) / 255.0, axis=0)
        
        # Prediction
        prediction = model.predict(img_array)
        
        # Return dictionary {label: probability}
        return {labels[i]: float(prediction[0][i]) for i in range(len(labels))}
    except Exception as e:
        return {"error": str(e)}

# Create Gradio interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
    title="Plant Disease Detector",
)

# HF Spaces requires this exact launch
iface.launch(server_name="0.0.0.0", server_port=7860, share=True)
