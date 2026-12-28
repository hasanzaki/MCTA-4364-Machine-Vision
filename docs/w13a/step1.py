# ===== Step 1 — CLIP: which caption fits this photo? =====
print("Loading, please wait (up to 30 seconds) ...")
import cv2
import numpy as np
from transformers import pipeline
from PIL import Image
from ultralytics.utils import ASSETS

photos = {"bus.jpg": Image.open(ASSETS / "bus.jpg"),                # both photos ship with ultralytics
          "zidane.jpg": Image.open(ASSETS / "zidane.jpg")}
# photos = {"mine": Image.open("my_photo.jpg")}                     # later: try your own photo
captions = ["a bus on a city street", "two men in suits", "a football match", "a cat on a sofa", "a kitchen"]

MODEL = "openai/clip-vit-base-patch32"
try:                                                                # already on this computer? then no internet is needed
    clip = pipeline("zero-shot-image-classification", model=MODEL, local_files_only=True)
except OSError:
    print("First run: downloading CLIP (about 600 MB). This happens only once.")
    clip = pipeline("zero-shot-image-classification", model=MODEL)

for name, photo in photos.items():
    print(f"\n{name}")
    img = cv2.cvtColor(np.array(photo.convert("RGB")), cv2.COLOR_RGB2BGR)   # PIL is RGB, OpenCV is BGR
    img = cv2.resize(img, None, fx=600 / img.shape[0], fy=600 / img.shape[0])  # 600 px high, fits the screen
    for i, r in enumerate(clip(photo, candidate_labels=captions)):  # best caption first
        text = f"{r['score']:6.1%}  {r['label']}"
        print(f"  {text}")
        colour = (0, 255, 0) if i == 0 else (255, 255, 255)         # best caption in green
        cv2.putText(img, text, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)  # black outline
        cv2.putText(img, text, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    cv2.imshow(name, img)

print("\nClick on a photo window, then press any key to close.")
cv2.waitKey(0)
cv2.destroyAllWindows()
