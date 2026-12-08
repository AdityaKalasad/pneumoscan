"""
Run this ONCE on your laptop (inside the venv) to convert the PyTorch model
to a lightweight ONNX model for free hosting.

    pip install onnx onnxruntime
    python convert_to_onnx.py
"""
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

SRC = "model/best_model_v2.pth"
DST = "model/pneumonia_model.onnx"


class Wrapped(nn.Module):
    """Outputs logits + class activation maps (same result as Grad-CAM for ResNet)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        m = self.m
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        a = m.layer4(m.layer3(m.layer2(m.layer1(x))))          # (1,2048,7,7)
        logits = m.fc(torch.flatten(m.avgpool(a), 1))           # (1,2)
        cams = torch.einsum("kc,bchw->bkhw", m.fc.weight, a)    # (1,2,7,7)
        return logits, cams


model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(SRC, map_location="cpu"))
model.eval()
w = Wrapped(model).eval()

x = torch.randn(1, 3, 224, 224)
torch.onnx.export(w, x, DST, input_names=["input"], output_names=["logits", "cams"],
                  opset_version=17, dynamo=False)

import onnxruntime as ort

sess = ort.InferenceSession(DST, providers=["CPUExecutionProvider"])
with torch.no_grad():
    ref = torch.softmax(model(x), 1).numpy()
out = sess.run(None, {"input": x.numpy()})[0]
got = np.exp(out) / np.exp(out).sum(1, keepdims=True)
print("PyTorch P(pneumonia):", round(float(ref[0, 1]), 5), "| ONNX:", round(float(got[0, 1]), 5))
assert np.allclose(ref, got, atol=1e-4), "Mismatch!"
print("OK - saved", DST)
