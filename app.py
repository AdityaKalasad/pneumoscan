"""
PneumoScan AI - Flask app for Pneumonia Detection Using X-Rays
Model: ResNet50 (transfer learning), trained in Colab -> best_model_v2.pth
"""
import base64, io, os

import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
from torchvision import models, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best_model_v2.pth")
THRESHOLD = 0.51          # chosen on validation set for best_model_v2 (Colab cell 25)
CLASSES = ["NORMAL", "PNEUMONIA"]
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- same preprocessing as eval_tf in the Colab notebook ----
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ---- build the same architecture and load trained weights ----
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}\nCopy best_model_v2.pth from Google Drive into the 'model' folder.")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device).eval()

# ---- Grad-CAM on the last conv block (layer4) ----
_acts, _grads = {}, {}
model.layer4.register_forward_hook(lambda m, i, o: _acts.__setitem__("a", o))
model.layer4.register_full_backward_hook(lambda m, gi, go: _grads.__setitem__("g", go[0]))


def predict(img: Image.Image):
    x = eval_tf(img).unsqueeze(0).to(device)
    model.zero_grad()
    out = model(x)
    prob = torch.softmax(out, 1)[0, 1].item()            # P(pneumonia)
    label = 1 if prob >= THRESHOLD else 0
    out[0, label].backward()                              # explain the predicted class
    a, g = _acts["a"][0], _grads["g"][0]
    cam = torch.relu((g.mean(dim=(1, 2), keepdim=True) * a).sum(0)).detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)
    return label, prob, cam


def heatmap_overlay(img: Image.Image, cam: np.ndarray) -> str:
    """Monochrome-friendly overlay: warm glow on a grayscale X-ray."""
    base = img.convert("L").resize((448, 448))
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((448, 448), Image.BILINEAR)
    c = np.asarray(cam_img, dtype=np.float32) / 255.0
    g = np.asarray(base, dtype=np.float32) / 255.0
    # colormap: dark -> orange -> white-hot
    r = np.clip(c * 1.6, 0, 1); gch = np.clip(c * 1.6 - 0.45, 0, 1); b = np.clip(c * 2 - 1.4, 0, 1)
    heat = np.stack([r, gch, b], -1)
    alpha = np.clip(c * 1.2 - 0.15, 0, 0.75)[..., None]
    rgb = np.stack([g, g, g], -1) * (1 - alpha) + heat * alpha
    out = Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255))
    return to_data_url(out)


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


PAGES = os.path.join(BASE_DIR, "templates")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024     # 10 MB


@app.route("/")
def home():
    return send_from_directory(PAGES, "index.html")


@app.route("/upload")
def upload():
    return send_from_directory(PAGES, "upload.html")


@app.route("/results")
def results():
    return send_from_directory(PAGES, "results.html")


@app.route("/care")
def care():
    return send_from_directory(PAGES, "care.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    f = request.files.get("file")
    if not f:
        return jsonify(error="No file uploaded"), 400
    try:
        img = Image.open(f.stream).convert("RGB")
    except Exception:
        return jsonify(error="Could not read image. Please upload a JPG or PNG."), 400
    label, prob, cam = predict(img)
    return jsonify(
        label=CLASSES[label],
        prob_pneumonia=round(prob, 4),
        confidence=round(prob if label == 1 else 1 - prob, 4),
        threshold=THRESHOLD,
        original=to_data_url(img.convert("L").resize((448, 448))),
        heatmap=heatmap_overlay(img, cam),
        filename=f.filename,
    )


if __name__ == "__main__":
    import threading, webbrowser
    print(f"Model loaded on {device}. Open http://127.0.0.1:5000")
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(debug=False)
