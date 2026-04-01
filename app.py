import uvicorn
import numpy as np
import json
import io
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import tensorflow as tf

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model & class indices ────────────────────────────────────────────────
try:
    model = tf.keras.models.load_model("./plant_disease_model.h5")
    with open("./class_indices.json", "r") as f:
        idx_to_class = json.load(f)
    # keys are strings when loaded from JSON
    idx_to_class = {int(k): v for k, v in idx_to_class.items()}
    print(f"Model loaded. Classes: {len(idx_to_class)}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    idx_to_class = {}

IMG_SIZE = (128, 128)

# ── Friendly display names & treatments ──────────────────────────────────────
DISEASE_INFO = {
    "healthy": {
        "display": "Healthy",
        "treatment": "Your plant looks healthy! Keep up the good care.",
        "severity": "none",
    },
}

def get_disease_info(class_name: str):
    """Parse class name like 'Apple___Apple_scab' into plant + disease."""
    parts = class_name.split("___")
    plant = parts[0].replace("_", " ") if len(parts) > 0 else class_name
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"

    if "healthy" in disease.lower():
        return {
            "plant": plant,
            "disease": "Healthy",
            "display": f"{plant} - Healthy",
            "treatment": "Your plant is healthy! Maintain regular watering and sunlight.",
            "severity": "none",
        }

    treatments = {
        "apple scab": "Apply fungicides like captan or myclobutanil. Remove infected leaves.",
        "black rot": "Prune infected areas, apply copper-based fungicide.",
        "cedar apple rust": "Use fungicides containing myclobutanil. Remove nearby cedar trees.",
        "powdery mildew": "Apply sulfur-based fungicide or neem oil spray.",
        "leaf blight": "Use copper-based bactericide. Avoid overhead watering.",
        "common rust": "Apply fungicides with azoxystrobin. Rotate crops.",
        "northern leaf blight": "Use resistant varieties. Apply fungicides at early stages.",
        "early blight": "Remove infected leaves. Apply chlorothalonil fungicide.",
        "late blight": "Apply mancozeb or copper fungicide immediately. Destroy infected plants.",
        "leaf mold": "Improve ventilation. Apply fungicides like chlorothalonil.",
        "septoria leaf spot": "Remove infected leaves. Apply fungicide with chlorothalonil.",
        "spider mites": "Apply miticide or neem oil. Increase humidity around plants.",
        "target spot": "Apply fungicide. Avoid wetting foliage.",
        "mosaic virus": "Remove infected plants. Control aphid vectors.",
        "yellow leaf curl virus": "Control whitefly population. Remove infected plants.",
        "bacterial spot": "Apply copper-based bactericide. Avoid overhead irrigation.",
        "leaf scorch": "Ensure proper watering. Apply potassium fertilizer.",
        "haunglongbing": "No cure available. Remove infected trees to prevent spread.",
        "black measles": "Apply fungicide before symptoms appear. Prune infected wood.",
        "isariopsis leaf spot": "Apply copper fungicide. Remove infected leaves.",
    }

    treatment = "Consult a local agronomist for treatment advice."
    for key, val in treatments.items():
        if key in disease.lower():
            treatment = val
            break

    severity = "high" if any(w in disease.lower() for w in ["blight", "rot", "virus", "curl"]) else "medium"

    return {
        "plant": plant,
        "disease": disease,
        "display": f"{plant} - {disease}",
        "treatment": treatment,
        "severity": severity,
    }


@app.get("/")
def index():
    return {"message": "Plant Disease Detection API is running"}


@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        img = img.resize(IMG_SIZE)
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)
        predicted_idx = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0])) * 100

        class_name = idx_to_class.get(predicted_idx, "Unknown")
        info = get_disease_info(class_name)

        return {
            "result": info["display"],
            "plant": info["plant"],
            "disease": info["disease"],
            "treatment": info["treatment"],
            "severity": info["severity"],
            "confidence": round(confidence, 2),
            "class_name": class_name,
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)
