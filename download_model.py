"""Downloads the ONNX model from Google Drive during deployment (needs env var MODEL_DRIVE_ID)."""
import os
import gdown

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "pneumonia_model.onnx")
if not os.path.exists(dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    gdown.download(id=os.environ["MODEL_DRIVE_ID"], output=dst, quiet=False)
print("Model ready:", os.path.getsize(dst) // 1_000_000, "MB")
