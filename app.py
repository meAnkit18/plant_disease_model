import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("plant_disease_model.h5")

labels = ["Apple___healthy", "Apple___scab", "Corn___rust", "Grape___black_rot"]  # your actual class names

def predict(image):
    image = image.resize((128, 128))  # match your training size
    img_array = np.expand_dims(np.array(image) / 255.0, axis=0)
    prediction = model.predict(img_array)
    return {labels[i]: float(prediction[0][i]) for i in range(len(labels))}

gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
    title="Plant Disease Detector"
).launch()
