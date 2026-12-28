# ===== Step 0 — Check MCP and download every model once =====
from importlib.metadata import version
from transformers import pipeline
from ultralytics import YOLO, YOLOE
from pathlib import Path
import os

print("mcp version:", version("mcp"), "(must start with 2)")
MODELS = Path.home() / "mv_models"                                  # downloaded once, used by every step (same as Week 13A)
MODELS.mkdir(exist_ok=True)
os.chdir(MODELS)
YOLO("yolo26n.pt")
YOLOE("yoloe-26s-seg.pt").set_classes(["person"])                   # also downloads its word model (250 MB)
pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
print("Everything is ready.")
