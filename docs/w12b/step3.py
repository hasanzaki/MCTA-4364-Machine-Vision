# ===== Step 3 — YOLO + depth: which object is nearest? =====
print("Loading, please wait (up to 30 seconds) ...")
from transformers import pipeline
from PIL import Image
import numpy as np
import cv2
from ultralytics.utils import ASSETS

photo = cv2.imread(str(ASSETS / "bus.jpg"))                         # bus.jpg ships with ultralytics
# photo = cv2.imread("my_photo.jpg")                                # later: try your own photo

depth_model = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")


def get_depth(bgr):
    """BGR image -> H x W array of 0..255. Big number = NEAR, small number = FAR."""
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.array(depth_model(rgb)["depth"])


near = get_depth(photo)                                             # the depth map: 0..255, big = near

# ---------- new in Step 3 ----------
from ultralytics import YOLO

yolo = YOLO("yolo26n.pt")
r = yolo.predict(photo, verbose=False)[0]

objects = []
for box in r.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    inside = near[y1:y2, x1:x2]                                     # depth pixels inside the box
    score = float(np.median(inside))                                # median: ignores background corners
    objects.append((score, r.names[int(box.cls)], (x1, y1, x2, y2)))

objects.sort(reverse=True)                                          # biggest nearness first
view = photo.copy()
for rank, (score, name, (x1, y1, x2, y2)) in enumerate(objects, start=1):
    print(f"#{rank} {name:8s} nearness {score:5.1f}")
    col = (0, 0, 255) if rank == 1 else (0, 255, 0)                 # nearest = red
    cv2.rectangle(view, (x1, y1), (x2, y2), col, 3)
    cv2.putText(view, f"#{rank} {name}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, col, 2)
cv2.imshow("Step 3 - nearest first", cv2.resize(view, None, fx=0.6, fy=0.6))
cv2.waitKey(0)
cv2.destroyAllWindows()
