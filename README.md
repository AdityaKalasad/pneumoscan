# PneumoScan AI — Pneumonia Detection Using X-Rays

Flask web app for Minor Project-1 (SDM College of Engineering & Technology, Dharwad).
Model: ResNet50 (transfer learning, PyTorch) trained in Google Colab.

## Setup (Windows)
1. Download `best_model_v2.pth` from Google Drive → `pneumonia_project` folder.
2. Put it in the `model` folder:  `pneumoscan/model/best_model_v2.pth`
3. Double-click `run.bat`  (first run installs packages — takes a few minutes).
4. Browser opens at http://127.0.0.1:5000

Manual way:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

## Pages
- `/` Home — 3D particle chest animation
- `/upload` Upload X-ray — sends image to the model
- `/results` Results — prediction, confidence, Grad-CAM heatmap

## Model details
- Input: 224×224 RGB, ImageNet normalisation (same as Colab `eval_tf`)
- Output: P(pneumonia) = softmax[:, 1]
- Threshold: 0.51 (chosen on validation set for v2)
- Test set: accuracy 88.8%, pneumonia recall 99.2%, pneumonia F1 0.917

For academic demonstration only — not a substitute for medical diagnosis.
