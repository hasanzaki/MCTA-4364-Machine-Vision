# MCTA 4364 Machine Vision · Week 11A · YOLO segmentation code-along (checkpoint file, 10 steps)
# Run in VS Code with ▶ Run Python File. Click on an image window and press any key to continue.

# ===== Step 1 — Segment one image =====
from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO("yolo26n-seg.pt")      # -seg = segmentation weights (downloads the first time)
r = model.predict("https://ultralytics.com/images/bus.jpg")[0]

bus = r.orig_img.copy()             # keep the original image for later steps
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

# ===== Step 3 — Measure every object: area, fill ratio, centre =====
H, W = bus.shape[:2]


def poly_to_mask(poly, h, w):
    """Polygon (K, 2) in pixels -> 0/255 mask of size h x w."""
    m = np.zeros((h, w), np.uint8)
    if len(poly):
        cv2.fillPoly(m, [poly.astype(np.int32)], 255)
    return m


view = bus.copy()
for i, (box, poly) in enumerate(zip(r.boxes, r.masks.xy)):
    name = r.names[int(box.cls)]
    m = poly_to_mask(poly, H, W)
    area = cv2.countNonZero(m)
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    fill = area / ((x2 - x1) * (y2 - y1))            # mask area / box area

    M = cv2.moments(m, binaryImage=True)             # Week 4: image moments
    cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

    print(f"{i} {name:7s} area={area:6d} px  fill={fill:.0%}  centre=({cx},{cy})")
    cv2.polylines(view, [poly.astype(np.int32)], True, (0, 255, 255), 2)
    cv2.circle(view, (cx, cy), 6, (0, 0, 255), -1)
    cv2.putText(view, f"{name} {fill:.0%}", (cx - 40, cy - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

cv2.imshow("Step 3 - measure", cv2.resize(view, None, fx=0.6, fy=0.6))
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===== Step 4 — Edit the image with the mask: splash, cut-out, blur =====
person = np.zeros((H, W), np.uint8)
for box, poly in zip(r.boxes, r.masks.xy):
    if r.names[int(box.cls)] == "person":
        person |= poly_to_mask(poly, H, W)

grey = cv2.cvtColor(cv2.cvtColor(bus, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
splash = np.where(person[..., None] > 0, bus, grey)               # colour inside, grey outside
cutout = cv2.bitwise_and(bus, bus, mask=person)                    # black outside
blurbg = np.where(person[..., None] > 0, bus, cv2.GaussianBlur(bus, (55, 55), 0))

cv2.imshow("Step 4 - splash", cv2.resize(splash, None, fx=0.5, fy=0.5))
cv2.imshow("Step 4 - cutout", cv2.resize(cutout, None, fx=0.5, fy=0.5))
cv2.imshow("Step 4 - blur bg", cv2.resize(blurbg, None, fx=0.5, fy=0.5))
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===== Step 5 — Export: transparent PNG per object + a YOLO-seg label file =====
import os

os.makedirs("out", exist_ok=True)
for i, (box, poly) in enumerate(zip(r.boxes, r.masks.xy)):
    name = r.names[int(box.cls)]
    m = poly_to_mask(poly, H, W)
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    b, g, rr = cv2.split(bus[y1:y2, x1:x2])
    rgba = cv2.merge([b, g, rr, m[y1:y2, x1:x2]])                  # mask = alpha channel
    cv2.imwrite(f"out/{i}_{name}.png", rgba)

with open("out/bus.txt", "w") as f:                                 # the training label format
    for box, polyn in zip(r.boxes, r.masks.xyn):
        coords = " ".join(f"{v:.4f}" for v in polyn.flatten())
        f.write(f"{int(box.cls)} {coords}\n")
print(open("out/bus.txt").read()[:200], "...")
print("saved:", sorted(os.listdir("out")))

# ===== Step 6 — From instances to a semantic class map =====
COLORS = {0: (60, 60, 230), 5: (230, 150, 40)}                      # person = red, bus = blue (BGR)
class_map = np.full((H, W), 255, np.uint8)                          # 255 = background
order = np.argsort(r.boxes.conf.cpu().numpy())                      # paint low conf first
for i in order:
    class_map[poly_to_mask(r.masks.xy[i], H, W) > 0] = int(r.boxes.cls[i])

ids, counts = np.unique(class_map, return_counts=True)
for c, n in zip(ids, counts):
    label = "background" if c == 255 else r.names[int(c)]
    print(f"{label:10s} {n / class_map.size:6.1%} of pixels")

colour = np.zeros_like(bus)
for c, col in COLORS.items():
    colour[class_map == c] = col
cv2.imshow("Step 6 - class map", cv2.resize(cv2.addWeighted(bus, 0.4, colour, 0.6, 0), None, fx=0.6, fy=0.6))
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===== Step 7 — Webcam: blur everything except people (press q to quit) =====
import time

cap = cv2.VideoCapture(0)               # 0 = laptop webcam; or a video path
prev = time.time()
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    r7 = model.predict(frame, classes=[0], verbose=False)[0]    # 0 = person
    mask = np.zeros(frame.shape[:2], np.uint8)
    if r7.masks is not None:
        for poly in r7.masks.xy:
            mask |= poly_to_mask(poly, *frame.shape[:2])
    out = np.where(mask[..., None] > 0, frame, cv2.GaussianBlur(frame, (55, 55), 0))
    now = time.time(); fps = 1 / (now - prev); prev = now
    cv2.putText(out, f"FPS {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("Step 7 - virtual background", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()

# ===== Step 8 — Track people with masks: an ID and an area for each person =====
cap = cv2.VideoCapture(0)
seen = set()
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    r8 = model.track(frame, classes=[0], persist=True, verbose=False)[0]   # persist = remember IDs
    out = r8.plot()
    if r8.boxes.id is not None and r8.masks is not None:
        for tid, poly in zip(r8.boxes.id.int().tolist(), r8.masks.xy):
            seen.add(tid)
            area = cv2.countNonZero(poly_to_mask(poly, *frame.shape[:2]))
            x, y = poly.min(0).astype(int)
            cv2.putText(out, f"id {tid}: {area / frame[..., 0].size:.0%}", (x, max(y - 30, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(out, f"people seen: {len(seen)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Step 8 - tracking", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()

# ===== Step 9 — Segment Anything (SAM): box, click, and "not this" click =====
from ultralytics import SAM

sam = SAM("sam2.1_b.pt")                # Segment Anything 2.1 base (~160 MB download, once)
img = bus.copy()

res = sam(img, bboxes=[[50, 400, 250, 900]])[0]                # a) box prompt: x1, y1, x2, y2
cv2.imshow("Step 9 - SAM box prompt", cv2.resize(res.plot(), None, fx=0.6, fy=0.6))
cv2.waitKey(0)
cv2.destroyAllWindows()

points, labels = [], []                 # b) left click = "this" (1), right click = "not this" (0)


def on_click(event, x, y, flags, param):
    if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
        points.append([x, y]); labels.append(1 if event == cv2.EVENT_LBUTTONDOWN else 0)
        res = sam(img, points=[points], labels=[labels], verbose=False)[0]   # all clicks = one object
        cv2.imshow("click", res.plot())


cv2.namedWindow("click")
cv2.setMouseCallback("click", on_click)
cv2.imshow("click", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===== Step 10 — Check YOLO with SAM: mask IoU per object =====
print("object   YOLO px   SAM px   IoU")
for box, poly in zip(r.boxes, r.masks.xy):
    y_mask = poly_to_mask(poly, H, W) > 0
    s = sam(bus, bboxes=[box.xyxy[0].tolist()], verbose=False)[0]          # same box -> SAM mask
    s_mask = s.masks.data[0].cpu().numpy() > 0.5
    iou = (y_mask & s_mask).sum() / (y_mask | s_mask).sum()
    print(f"{r.names[int(box.cls)]:7s} {y_mask.sum():8d} {s_mask.sum():8d}  {iou:.2f}")
# Low IoU = check that object by eye. This is how auto-labelling is quality-checked:
# from ultralytics.data.annotator import auto_annotate
# auto_annotate(data="my_images/", det_model="yolo26n.pt", sam_model="sam2.1_b.pt")
