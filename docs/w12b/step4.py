# ===== Step 4 — Webcam: "TOO CLOSE" warning (press q to quit) =====
print("Loading, please wait (up to 30 seconds) ...")
from transformers import pipeline
from PIL import Image
import numpy as np
import cv2


# ---------- new in Step 4 ----------
from ultralytics import YOLO

yolo = YOLO("yolo26n.pt")
CAMERA = 0                                                          # wrong camera? try 1
TOO_CLOSE = 1.0                                                     # warn below this distance (metres)
SCALE = 0.7                                                         # stand at 1 m, change until it shows 1.0 m

# the METRIC version of the same model: its answer is in metres, so it is not rescaled in every frame
metre_model = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
metre_model.image_processor.size = {"height": 364, "width": 364}    # smaller input = about 2x faster


def get_metres(bgr):
    """BGR image -> H x W array of distances in metres. Small number = NEAR."""
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return metre_model(rgb)["predicted_depth"].squeeze().numpy() * SCALE


window = "Step 4 - distance warning (q = quit)"
cap = cv2.VideoCapture(CAMERA)
while True:
    for _ in range(4):
        cap.grab()                                                  # throw away old frames
    ok, frame = cap.read()
    if not ok:
        print("No picture from the camera. Close Teams / Zoom, or change CAMERA.")
        break
    metres = get_metres(frame)
    people = yolo.predict(frame, classes=[0], verbose=False)[0]     # 0 = person
    for box in people.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        dist = float(np.median(metres[y1:y2, x1:x2]))
        warn = dist < TOO_CLOSE
        col = (0, 0, 255) if warn else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
        cv2.putText(frame, ("TOO CLOSE " if warn else "") + f"{dist:.1f} m", (x1 + 5, max(y1 - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, col, 2)
    near8 = (255 * (1 - np.clip(metres / 5, 0, 1))).astype(np.uint8)  # 0 m = bright, 5 m or more = black
    small = cv2.applyColorMap(cv2.resize(near8, None, fx=0.3, fy=0.3), cv2.COLORMAP_INFERNO)
    frame[:small.shape[0], -small.shape[1]:] = small                # depth preview in the corner
    cv2.imshow(window, frame)
    key = cv2.waitKey(30) & 0xFF
    if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:   # q or the X button
        break
cap.release()
cv2.destroyAllWindows()
