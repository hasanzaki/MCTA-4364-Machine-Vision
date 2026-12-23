# ===== Step 5 — From depth to a 3D point cloud =====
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

# ---------- new in Step 5 ----------
import matplotlib.pyplot as plt

H, W = photo.shape[:2]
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
