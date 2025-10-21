from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
from io import BytesIO

app = FastAPI(title="Plant Disease Detector API")

# Load model (compile=False avoids training config issues)
model = tf.keras.models.load_model("plant_disease_model.h5", compile=False)

labels = ["Apple___healthy", "Apple___scab", "Corn___rust", "Grape___black_rot"]

def predict_image(img: Image.Image):
    img = img.resize((128, 128))
    img_array = np.expand_dims(np.array(img)/255.0, axis=0)
    pred = model.predict(img_array)
    return {labels[i]: float(pred[0][i]) for i in range(len(labels))}

@app.get("/api/predict")
async def predict(url: str):
    try:
        response = requests.get(url)
        image = Image.open(BytesIO(response.content)).convert("RGB")
        result = predict_image(image)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
