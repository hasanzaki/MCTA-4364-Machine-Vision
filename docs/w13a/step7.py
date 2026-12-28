# ===== Step 7 — Train a small, fast YOLO on the auto-labels =====
print("Loading, please wait (up to 30 seconds) ...")
from ultralytics import YOLO
from glob import glob
from pathlib import Path
import cv2

MODELS = Path.home() / "mv_models"                                  # all YOLO files stay here: downloaded once, used by every step
MODELS.mkdir(exist_ok=True)
CAMERA = 0                                                          # wrong camera? try 1

if len(glob("autolabel/images/train/*.jpg")) < 5:                   # the photos and labels come from step6.py
    raise SystemExit("Not enough labelled photos. Run step6.py first, in this same folder.")

small = YOLO(MODELS / "yolo11n.pt")                                         # YOLO11 learns faster than YOLO26 from very few photos
small.train(data="autolabel/data.yaml", epochs=10, imgsz=320, workers=0, plots=False,
            batch=4, nbs=4,                                         # very few photos: learn after every 4 photos
            freeze=10)                                              # keep the backbone, train only the rest
print("your detector:", small.trainer.best)
mine = YOLO(small.trainer.best)                                     # best.pt: your own detector

window = "Step 7 - your own detector (q = quit)"
cap = cv2.VideoCapture(CAMERA)
while True:
    ok, frame = cap.read()
    if not ok:
        print("No picture from the camera. Close Teams / Zoom, or change CAMERA.")
        break
    result = mine.predict(frame, imgsz=320, conf=0.3, verbose=False)[0]
    cv2.imshow(window, result.plot())
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:   # q or the X button
        break
cap.release()
cv2.destroyAllWindows()
