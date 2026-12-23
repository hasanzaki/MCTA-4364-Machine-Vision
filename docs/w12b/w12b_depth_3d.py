# MCTA 4364 Machine Vision · Week 12B · 3D from one photo (checkpoint file, 6 steps)
# Run in VS Code with ▶ Run Python File. Click on an image window and press any key to continue.
# Install once:  pip install -U ultralytics transformers matplotlib

# ===== Step 1 — A depth map from one photo =====
from transformers import pipeline
from PIL import Image
import numpy as np
import cv2
from ultralytics.utils import ASSETS

photo = cv2.imread(str(ASSETS / "bus.jpg"))                         # bus.jpg ships with ultralytics
# photo = cv2.imread("my_photo.jpg")                                # later: try your own photo
H, W = photo.shape[:2]

depth_model = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")


def get_depth(bgr):
    """BGR image -> H x W array of 0..255. Big number = NEAR, small number = FAR."""
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.array(depth_model(rgb)["depth"])


near = get_depth(photo)
colour = cv2.applyColorMap(near, cv2.COLORMAP_INFERNO)              # yellow = near, black = far
cv2.imshow("Step 1 - photo | depth", cv2.resize(np.hstack([photo, colour]), None, fx=0.5, fy=0.5))
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===== Step 2 — Read the depth with your mouse =====
print("depth map:", near.shape, near.dtype, "min", near.min(), "max", near.max())


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        x, y = x * 2, y * 2                                         # window is shown at half size
        print(f"pixel ({x:4d},{y:4d})  nearness = {near[y, x]:3d}")


cv2.namedWindow("Step 2 - click to read")
cv2.setMouseCallback("Step 2 - click to read", on_click)
cv2.imshow("Step 2 - click to read", cv2.resize(colour, None, fx=0.5, fy=0.5))
cv2.waitKey(0)
cv2.destroyAllWindows()

# ===== Step 3 — YOLO + depth: which object is nearest? =====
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

# ===== Step 4 — Webcam: "TOO CLOSE" warning (press q to quit) =====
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

# ===== Step 5 — From depth to a 3D point cloud =====
import matplotlib.pyplot as plt

step = 6                                                            # keep every 6th pixel (fewer points)
v, u = np.mgrid[0:H:step, 0:W:step]                                 # pixel rows (v) and columns (u)
n = near[::step, ::step].astype(np.float32)
keep = n > 60                                                       # drop the far background (sky, walls)
Z = 1.0 / (n / 255 + 0.1)                                           # nearness -> distance (relative units)
f = W                                                               # guessed focal length in pixels
X = (u - W / 2) * Z / f                                             # pinhole model, run backwards
Y = (v - H / 2) * Z / f
X, Y, Z = X[keep], Y[keep], Z[keep]
rgb = photo[::step, ::step, ::-1][keep] / 255                       # point colours (BGR -> RGB)

ax = plt.figure("Step 5 - point cloud").add_subplot(projection="3d")
ax.scatter(X, Z, -Y, c=rgb, s=3)
ax.set_xlabel("X"); ax.set_ylabel("Z (distance)"); ax.set_zlabel("Y")
ax.view_init(elev=20, azim=-70)
plt.show()                                                          # drag with the mouse to rotate

with open("bus_cloud.ply", "w") as fh:                              # PLY = a standard point-cloud file
    pts = np.column_stack([X, -Y, -Z, (rgb * 255).astype(int)])
    fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
             "property float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    for x, y, z, rr, g, b in pts:
        fh.write(f"{x:.4f} {y:.4f} {z:.4f} {int(rr)} {int(g)} {int(b)}\n")
print("saved bus_cloud.ply with", len(pts), "points")

# ===== Step 6 — Photo -> 3D-printable relief (STL) =====
import struct


def save_relief_stl(height, path, width_mm=100, max_mm=8, base_mm=2):
    """height: 2-D array (0..255). Near = tall. Writes a closed, printable STL."""
    h, w = height.shape
    px = width_mm / (w - 1)                                         # mm per pixel
    top = base_mm + height.astype(np.float32) / 255 * max_mm
    xs, ys = np.meshgrid(np.arange(w) * px, (h - 1 - np.arange(h)) * px)
    T = np.dstack([xs, ys, top])                                    # top surface points
    B = np.dstack([xs, ys, np.zeros_like(top)])                     # flat bottom
    tris = []

    def quad(a, b, c, d):                                           # 4 corners -> 2 triangles
        tris.extend([(a, b, c), (a, c, d)])

    for i in range(h - 1):
        for j in range(w - 1):
            quad(T[i, j], T[i + 1, j], T[i + 1, j + 1], T[i, j + 1])        # top
            quad(B[i, j], B[i, j + 1], B[i + 1, j + 1], B[i + 1, j])        # bottom
    for j in range(w - 1):                                                  # 4 side walls
        quad(T[0, j], T[0, j + 1], B[0, j + 1], B[0, j])
        quad(T[-1, j + 1], T[-1, j], B[-1, j], B[-1, j + 1])
    for i in range(h - 1):
        quad(T[i + 1, 0], T[i, 0], B[i, 0], B[i + 1, 0])
        quad(T[i, -1], T[i + 1, -1], B[i + 1, -1], B[i, -1])

    with open(path, "wb") as fh:                                    # binary STL format
        fh.write(b"relief".ljust(80, b" ") + struct.pack("<I", len(tris)))
        for a, b, c in tris:
            fh.write(struct.pack("<12fH", 0, 0, 0, *a, *b, *c, 0))
    print(f"saved {path}: {len(tris)} triangles, {width_mm} x {width_mm * (h - 1) / (w - 1):.0f} mm")


relief = cv2.resize(near, (200, int(200 * H / W)))                  # 200 px wide is enough for printing
relief = cv2.GaussianBlur(relief, (5, 5), 0)                        # smooth, so the print is not spiky
save_relief_stl(relief, "bus_relief.stl")
# Open bus_relief.stl in a slicer (Cura, PrusaSlicer, Bambu Studio) or drag it into https://www.viewstl.com
