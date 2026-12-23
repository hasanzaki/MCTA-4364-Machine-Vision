# ===== Step 6 — Photo -> 3D-printable relief (STL) =====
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

# ---------- new in Step 6 ----------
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


H, W = photo.shape[:2]
relief = cv2.resize(near, (200, int(200 * H / W)))                  # 200 px wide is enough for printing
relief = cv2.GaussianBlur(relief, (5, 5), 0)                        # smooth, so the print is not spiky
save_relief_stl(relief, "bus_relief.stl")
# Open bus_relief.stl in a slicer (Cura, PrusaSlicer, Bambu Studio) or drag it into https://www.viewstl.com
