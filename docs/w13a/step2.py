# ===== Step 2 — CLIP search: find the person from a description =====
print("Loading, please wait (up to 30 seconds) ...")
from transformers import CLIPModel, CLIPProcessor
from ultralytics import YOLO
from ultralytics.utils import ASSETS
from PIL import Image
from pathlib import Path
import torch
import cv2

MODELS = Path.home() / "mv_models"                                  # all YOLO files stay here: downloaded once, used by every step
MODELS.mkdir(exist_ok=True)
query = "a man in a beige coat"                                     # try your own words

# 1. YOLO cuts out every person
photo = cv2.imread(str(ASSETS / "bus.jpg"))
boxes = YOLO(MODELS / "yolo26n.pt").predict(photo, classes=[0], verbose=False)[0].boxes.xyxy.int().tolist()
crops = [Image.fromarray(cv2.cvtColor(photo[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)) for x1, y1, x2, y2 in boxes]

# 2. CLIP turns the sentence and every crop into a vector of 512 numbers
CLIP = "openai/clip-vit-base-patch32"
try:                                                                # already on this computer? then no internet is needed
    model = CLIPModel.from_pretrained(CLIP, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(CLIP, local_files_only=True)
except OSError:
    print("First run: downloading CLIP (about 600 MB). This happens only once.")
    model = CLIPModel.from_pretrained(CLIP)
    processor = CLIPProcessor.from_pretrained(CLIP)
with torch.no_grad():
    out = model(**processor(text=[query], images=crops, return_tensors="pt", padding=True))
print("photo vectors:", tuple(out.image_embeds.shape), " text vector:", tuple(out.text_embeds.shape))

# 3. dot product = cosine similarity (all vectors have length 1)
sim = (out.image_embeds @ out.text_embeds.T).squeeze(1).tolist()
for i, s in enumerate(sim):
    print(f"person {i}: similarity {s:.3f}")

best = sim.index(max(sim))
for i, (x1, y1, x2, y2) in enumerate(boxes):
    col = (0, 0, 255) if i == best else (160, 160, 160)             # red = best match
    cv2.rectangle(photo, (x1, y1), (x2, y2), col, 5)
    cv2.putText(photo, f"{sim[i]:.3f}", (x1, max(y1 - 12, 40)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3)
cv2.imshow("Step 2 - " + query, cv2.resize(photo, None, fx=0.6, fy=0.6))
print("\nClick on the photo window, then press any key to close.")
cv2.waitKey(0)
cv2.destroyAllWindows()
