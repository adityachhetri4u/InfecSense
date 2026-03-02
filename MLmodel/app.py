import torch
import torch.nn as nn
from torchvision.models import densenet121
import torchvision.transforms as transforms
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response
from PIL import Image
import numpy as np
import io
import json
import cv2
import os
import socket
from pathlib import Path

from gradcam import GradCAM

# ======================
# CONFIG
# ======================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_densenet_model.pth"
THRESHOLD_PATH = BASE_DIR / "optimal_thresholds.json"
NUM_CLASSES = 14

classes = [
    'Atelectasis','Cardiomegaly','Consolidation',
    'Edema','Effusion','Emphysema','Fibrosis',
    'Hernia','Infiltration','Mass','Nodule',
    'Pleural_Thickening','Pneumonia','Pneumothorax'
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# LOAD THRESHOLDS
# ======================
with open(THRESHOLD_PATH, encoding="utf-8") as f:
    thresholds = json.load(f)

# ======================
# LOAD MODEL
# ======================
model = densenet121(weights=None)
model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

gradcam = GradCAM(model)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

app = FastAPI()

# Store last heatmap (simple version)
last_heatmap = None


# ======================
# ROOT ENDPOINT
# ======================
@app.get("/")
def home():
    return {"message": "Chest X-ray AI API is running"}


# ======================
# PREDICTION ENDPOINT
# ======================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    global last_heatmap

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    input_tensor = transform(image).unsqueeze(0).to(device)

    # Forward pass
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.sigmoid(outputs).cpu().numpy()[0]

    results = {}
    top_class_idx = int(np.argmax(probs))
    top_prob = float(probs[top_class_idx])

    # Build full structured output
    for i, prob in enumerate(probs):
        class_name = classes[i]
        threshold = thresholds[class_name]

        results[class_name] = {
            "probability": float(prob),
            "threshold": float(threshold),
            "decision": bool(prob > threshold)
        }

    # ======================
    # GRAD-CAM GENERATION
    # ======================
    cam = gradcam.generate(input_tensor, top_class_idx)

    image_np = np.array(image.resize((224,224)))
    heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    overlay = heatmap * 0.4 + image_np

    _, buffer = cv2.imencode(".png", overlay.astype(np.uint8))
    heatmap_bytes = buffer.tobytes()

    # Save heatmap globally
    last_heatmap = heatmap_bytes

    return {
        "results": results,
        "top_prediction": classes[top_class_idx],
        "top_confidence": top_prob,
        "heatmap_endpoint": "/heatmap"
    }


# ======================
# HEATMAP ENDPOINT
# ======================
@app.get("/heatmap")
def get_heatmap():

    global last_heatmap

    if last_heatmap is None:
        return {"error": "No heatmap generated yet"}

    return Response(content=last_heatmap, media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    def find_available_port(start_port: int, host_name: str, max_tries: int = 20) -> int:
        for candidate in range(start_port, start_port + max_tries):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    sock.bind((host_name, candidate))
                    return candidate
                except OSError:
                    continue
        raise RuntimeError(f"No free port found in range {start_port}-{start_port + max_tries - 1}")

    host = os.getenv("HOST", "0.0.0.0")
    requested_port = int(os.getenv("PORT", "8000"))
    port = find_available_port(requested_port, host)

    if port != requested_port:
        print(f"Port {requested_port} is busy. Starting on port {port} instead.")
    print(f"Starting API at http://127.0.0.1:{port}")

    uvicorn.run(app, host=host, port=port)