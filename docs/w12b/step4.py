# ===== Step 4 — Webcam: "TOO CLOSE" warning (press q to quit) =====
print("Loading, please wait (up to 30 seconds) ...")
from transformers import pipeline
from PIL import Image
import numpy as np
import cv2

depth_model = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")


def get_depth(bgr):
    """BGR image -> H x W array of 0..255. Big number = NEAR, small number = FAR."""
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.array(depth_model(rgb)["depth"])


# ---------- new in Step 4 ----------
from ultralytics import YOLO

yolo = YOLO("yolo26n.pt")
TOO_CLOSE = 200                                                     # tune this for your room
cap = cv2.VideoCapture(0)                                           # 0 = laptop webcam
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    d = get_depth(frame)
    rp = yolo.predict(frame, classes=[0], verbose=False)[0]         # 0 = person
    for box in rp.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        score = float(np.median(d[y1:y2, x1:x2]))
        warn = score > TOO_CLOSE
        col = (0, 0, 255) if warn else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
        cv2.putText(frame, ("TOO CLOSE " if warn else "") + f"{score:.0f}", (x1, max(y1 - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, col, 2)
    small = cv2.applyColorMap(cv2.resize(d, None, fx=0.3, fy=0.3), cv2.COLORMAP_INFERNO)
    frame[:small.shape[0], -small.shape[1]:] = small                # depth preview in the corner
    cv2.imshow("Step 4 - distance warning", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
