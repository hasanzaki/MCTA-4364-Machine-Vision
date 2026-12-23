# ===== Step 1 — A depth map from one photo =====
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

# ---------- new in Step 1 ----------
colour = cv2.applyColorMap(near, cv2.COLORMAP_INFERNO)              # yellow = near, black = far
cv2.imshow("Step 1 - photo | depth", cv2.resize(np.hstack([photo, colour]), None, fx=0.5, fy=0.5))
cv2.waitKey(0)
cv2.destroyAllWindows()
