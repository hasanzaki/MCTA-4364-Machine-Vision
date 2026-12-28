# ===== Step 3 — YOLOE: detect anything you can name =====
print("Loading, please wait (up to 30 seconds) ...")
from ultralytics import YOLO, YOLOE
from ultralytics.utils import ASSETS
import cv2

words = ["bus", "glasses", "sneakers", "beige coat", "traffic sign"]   # any words, no training

photo = cv2.imread(str(ASSETS / "bus.jpg"))
yolo = YOLO("yolo26n.pt")                                           # normal YOLO: 80 fixed classes
yoloe = YOLOE("yoloe-26s-seg.pt")                                   # open-vocabulary YOLO
yoloe.set_classes(words)

fixed = yolo.predict(photo, verbose=False)[0]
free = yoloe.predict(photo, conf=0.15, verbose=False)[0]
for b in free.boxes:
    print(f"{free.names[int(b.cls)]:13s} {float(b.conf):.2f}")

cv2.imshow("Step 3 - YOLO (80 fixed classes)", cv2.resize(fixed.plot(), None, fx=0.5, fy=0.5))
cv2.imshow("Step 3 - YOLOE (your words)", cv2.resize(free.plot(), None, fx=0.5, fy=0.5))
print("\nClick on a photo window, then press any key to close.")
cv2.waitKey(0)
cv2.destroyAllWindows()
