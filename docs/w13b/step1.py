# ===== Step 1 — A vision tool: photo in, facts out =====
print("Loading, please wait ...")
from ultralytics import YOLO
from ultralytics.utils import ASSETS
from pathlib import Path

MODELS = Path.home() / "mv_models"                                  # downloaded once, used by every step (same as Week 13A)
MODELS.mkdir(exist_ok=True)
yolo = YOLO(MODELS / "yolo26n.pt")


def detect(image: str) -> dict:
    """List the everyday objects in a photo (80 classes: person, car, bus, chair, ...)."""
    result = yolo.predict(image, verbose=False)[0]
    names = [result.names[int(c)] for c in result.boxes.cls]
    return {"objects": {n: names.count(n) for n in sorted(set(names))}}


print("answer      :", detect(str(ASSETS / "bus.jpg")))             # facts that a program can read, not a picture

# an agent never sees our code. It sees only these three things:
print("name        :", detect.__name__)
print("description :", detect.__doc__)
print("inputs      :", {k: v.__name__ for k, v in detect.__annotations__.items() if k != "return"})
