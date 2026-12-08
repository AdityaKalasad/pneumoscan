"""
PneumoScan AI - Flask app (lightweight ONNX version for free hosting)
Model: ResNet50 transfer learning (PyTorch, Colab) -> exported to ONNX
"""
import base64
import io
import os

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PAGES = os.path.join(BASE_DIR, "templates")
MODEL_PATH = os.path.join(BASE_DIR, "model", "pneumonia_model.onnx")
THRESHOLD = 0.51          # chosen on validation set for best_model_v2
CLASSES = ["NORMAL", "PNEUMONIA"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run convert_to_onnx.py (local) or download_model.py (server).")
opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
sess = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])


def preprocess(img: Image.Image) -> np.ndarray:
    # identical to Colab eval_tf: Resize((224,224)) -> ToTensor -> Normalize
    x = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def predict(img: Image.Image):
    logits, cams = sess.run(None, {"input": preprocess(img)})
    e = np.exp(logits[0] - logits[0].max())
    p = e / e.sum()
    prob = float(p[1])                                   # P(pneumonia)
    label = 1 if prob >= THRESHOLD else 0
    cam = np.maximum(cams[0, label], 0)
    cam = cam / (cam.max() + 1e-8)
    return label, prob, cam


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def heatmap_overlay(img: Image.Image, cam: np.ndarray) -> str:
    base = img.convert("L").resize((448, 448))
    c = np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((448, 448), Image.BILINEAR), dtype=np.float32) / 255.0
    g = np.asarray(base, dtype=np.float32) / 255.0
    heat = np.stack([np.clip(c * 1.6, 0, 1), np.clip(c * 1.6 - 0.45, 0, 1), np.clip(c * 2 - 1.4, 0, 1)], -1)
    alpha = np.clip(c * 1.2 - 0.15, 0, 0.75)[..., None]
    rgb = np.stack([g, g, g], -1) * (1 - alpha) + heat * alpha
    return to_data_url(Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255)))


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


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
    return jsonify(label=CLASSES[label], prob_pneumonia=round(prob, 4),
                   confidence=round(prob if label == 1 else 1 - prob, 4), threshold=THRESHOLD,
                   original=to_data_url(img.convert("L").resize((448, 448))),
                   heatmap=heatmap_overlay(img, cam), filename=f.filename)


if __name__ == "__main__":
    import threading
    import webbrowser
    print("Model loaded. Open http://127.0.0.1:5000")
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(debug=False)
