# MCTA 4364 Machine Vision · Week 11A · YOLO segmentation code-along (checkpoint file)
# Run in VS Code with ▶ Run Python File. Click on an image window and press any key to continue.

# ===== Step 1 — Segment one image =====
from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO("yolo26n-seg.pt")      # -seg = segmentation weights (downloads the first time)
r = model.predict("https://ultralytics.com/images/bus.jpg")[0]

bus = r.orig_img.copy()             # keep the original image for Step 5
annotated = r.plot()                # boxes + masks drawn
cv2.imshow("Step 1 - masks", cv2.resize(annotated, None, fx=0.7, fy=0.7))
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===== Step 2 — Look inside the masks =====
print("boxes:", r.boxes.xyxy.shape)     # (N, 4) as in detection
print("masks:", r.masks.data.shape)     # (N, H', W') 0/1, model input size
print("image:", r.orig_shape)           # (H, W) of the original image

for box, poly in zip(r.boxes, r.masks.xy):
    name = r.names[int(box.cls)]
    conf = float(box.conf)
    print(f"{name:8s} {conf:.2f}  polygon: {len(poly)} points")

# ===== Step 3 — Use the mask: area, colour splash, cut-out =====
img = r.orig_img.copy()
H, W = img.shape[:2]
person = np.zeros((H, W), np.uint8)

for box, poly in zip(r.boxes, r.masks.xy):
    if r.names[int(box.cls)] == "person" and len(poly):
        cv2.fillPoly(person, [poly.astype(np.int32)], 255)

n = cv2.countNonZero(person)
print(f"person pixels: {n}  = {n / (H * W):.1%} of image")

# colour splash: colour inside the mask, grey outside
grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
splash = np.where(person[..., None] > 0, img, grey)

# cut-out: black outside the mask
cutout = cv2.bitwise_and(img, img, mask=person)

cv2.imshow("Step 3 - splash", cv2.resize(splash, None, fx=0.6, fy=0.6))
cv2.imshow("Step 3 - cutout", cv2.resize(cutout, None, fx=0.6, fy=0.6))
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===== Step 4 — Webcam: blur everything except people (press q to quit) =====
import time

cap = cv2.VideoCapture(0)               # 0 = laptop webcam; or a video path
prev = time.time()

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    r = model.predict(frame, classes=[0], verbose=False)[0]   # 0 = person

    mask = np.zeros(frame.shape[:2], np.uint8)
    if r.masks is not None:
        for poly in r.masks.xy:
            if len(poly):
                cv2.fillPoly(mask, [poly.astype(np.int32)], 255)

    blur = cv2.GaussianBlur(frame, (55, 55), 0)
    out = np.where(mask[..., None] > 0, frame, blur)

    now = time.time(); fps = 1 / (now - prev); prev = now
    cv2.putText(out, f"FPS {fps:.1f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Step 4 - virtual background", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()

# ===== Step 5 — Segment Anything (SAM): click on an object =====
from ultralytics import SAM

sam = SAM("sam2.1_b.pt")                # Segment Anything 2.1 base (~160 MB download, once)
img = bus.copy()                        # the bus image from Step 1 (r now holds a webcam frame)

# a) box prompt: x1, y1, x2, y2 in pixels
res = sam(img, bboxes=[[50, 400, 250, 900]])[0]
cv2.imshow("Step 5 - SAM box prompt", cv2.resize(res.plot(), None, fx=0.6, fy=0.6))
cv2.waitKey(0)
cv2.destroyAllWindows()


# b) click prompt: label 1 = "this", 0 = "not this"
def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        res = sam(img, points=[[x, y]], labels=[1], verbose=False)[0]
        cv2.imshow("click", res.plot())


cv2.namedWindow("click")
cv2.setMouseCallback("click", on_click)
cv2.imshow("click", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
