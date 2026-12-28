# ===== Step 6 — Auto-labelling: webcam photos -> YOLO label files =====
print("Loading, please wait (up to 30 seconds) ...")
from ultralytics import YOLOE
from pathlib import Path
import cv2
import os
import shutil

MODELS = Path.home() / "mv_models"                                  # all YOLO files stay here: downloaded once, used by every step
MODELS.mkdir(exist_ok=True)
CAMERA = 0                                                          # wrong camera? try 1
OBJECT = "cup"                                                      # the thing you want to teach a small YOLO
PHOTOS = 30

yoloe = YOLOE(MODELS / "yoloe-26s-seg.pt")
here = os.getcwd()
os.chdir(MODELS)                                                    # YOLOE also needs a word model (250 MB): keep it here too
yoloe.set_classes([OBJECT])
os.chdir(here)

shutil.rmtree("autolabel", ignore_errors=True)                      # start again with an empty autolabel folder
os.makedirs("autolabel/images/train")
os.makedirs("autolabel/labels/train")

window = "Step 6 - move the object around (q = stop)"
cap = cv2.VideoCapture(CAMERA)
saved = 0
while saved < PHOTOS:
    ok, frame = cap.read()
    if not ok:
        print("No picture from the camera. Close Teams / Zoom, or change CAMERA.")
        break
    result = yoloe.predict(frame, conf=0.3, verbose=False)[0]
    if len(result.boxes) > 0:                                       # found it: save the photo and its label file
        cv2.imwrite(f"autolabel/images/train/{saved:03d}.jpg", frame)
        with open(f"autolabel/labels/train/{saved:03d}.txt", "w") as f:
            for x, y, w, h in result.boxes.xywhn.tolist():          # YOLO format: class cx cy w h (0..1)
                f.write(f"0 {x:.4f} {y:.4f} {w:.4f} {h:.4f}\n")
        saved += 1
    view = result.plot()
    cv2.putText(view, f"saved {saved}/{PHOTOS}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow(window, view)
    key = cv2.waitKey(300) & 0xFF                                   # wait, so that the photos are different
    if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:   # q or the X button
        break
cap.release()
cv2.destroyAllWindows()

with open("autolabel/data.yaml", "w") as f:
    f.write(f"path: {os.path.abspath('autolabel')}\ntrain: images/train\nval: images/train\nnames:\n  0: {OBJECT}\n")
print("saved", saved, "labelled photos in the folder autolabel")
