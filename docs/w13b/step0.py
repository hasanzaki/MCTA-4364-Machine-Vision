# ===== Step 0 — Check MCP and download every model once =====
from importlib.metadata import version
from transformers import pipeline
from ultralytics import YOLO, YOLOE

print("mcp version:", version("mcp"), "(must start with 2)")
YOLO("yolo26n.pt")
YOLOE("yoloe-26s-seg.pt").set_classes(["person"])
pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
print("Everything is ready.")
