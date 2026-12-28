# ===== Step 5 — A small VLM: describe the photo and answer questions =====
print("Loading, please wait (up to 30 seconds) ...")
import cv2
import numpy as np
import textwrap
from transformers import pipeline
from PIL import Image
from ultralytics.utils import ASSETS

photo = Image.open(ASSETS / "bus.jpg")
# photo = Image.open("my_photo.jpg").convert("RGB")                 # later: try your own photo
questions = ["Describe this image in one sentence.", "What colour is the bus?", "How many people are in this image?"]

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
try:                                                                # already on this computer? then no internet is needed
    vlm = pipeline("image-text-to-text", model=MODEL, local_files_only=True)
except OSError:
    print("First run: downloading SmolVLM (about 500 MB). This happens only once.")
    vlm = pipeline("image-text-to-text", model=MODEL)
vlm.processor.image_processor.do_image_splitting = False            # one view of the photo: about 10x faster on CPU
photo.thumbnail((512, 512))                                         # smaller photo = faster answer

img = cv2.cvtColor(np.array(photo.convert("RGB")), cv2.COLOR_RGB2BGR)       # PIL is RGB, OpenCV is BGR
img = cv2.resize(img, None, fx=600 / img.shape[0], fy=600 / img.shape[0])   # 600 px high, fits the screen
panel = np.full((600, 620, 3), 255, np.uint8)                       # white space for the questions and answers
y = 35
for q in questions:
    chat = [{"role": "user", "content": [{"type": "image", "image": photo}, {"type": "text", "text": q}]}]
    out = vlm(text=chat, max_new_tokens=40)
    a = out[0]["generated_text"][-1]["content"].strip()
    print(f"\nQ: {q}\nA: {a}")
    for text, colour in [("Q: " + q, (160, 80, 0)), ("A: " + a, (0, 0, 0))]:                # question in blue
        for line in textwrap.wrap(text, 52):                        # cut long text into short lines
            cv2.putText(panel, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)
            y += 27
    y += 20

cv2.imshow("Step 5 - SmolVLM", cv2.hconcat([img, panel]))
print("\nClick on the photo window, then press any key to close.")
cv2.waitKey(0)
cv2.destroyAllWindows()
