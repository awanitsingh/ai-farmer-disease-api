# Plant Disease Detection API

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Train the model (one-time):
```bash
python train_model.py
```
This will:
- Download the Kaggle dataset
- Train a MobileNetV2-based CNN
- Save `plant_disease_model.h5` and `class_indices.json`

3. Run the API:
```bash
python app.py
```
API will run on `http://127.0.0.1:8002`

## API Endpoints

### POST /predict
Upload an image file to detect plant disease.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: `file` (image file)

**Response:**
```json
{
  "result": "Tomato - Early Blight",
  "plant": "Tomato",
  "disease": "Early Blight",
  "treatment": "Remove infected leaves. Apply chlorothalonil fungicide.",
  "severity": "high",
  "confidence": 98.5,
  "class_name": "Tomato___Early_blight"
}
```

## Deploy to Render/Railway

1. Push code to GitHub
2. Connect repo to Render/Railway
3. Set build command: `pip install -r requirements.txt && python train_model.py`
4. Set start command: `gunicorn -w 2 -k uvicorn.workers.UvicornWorker app:app --timeout 120`
