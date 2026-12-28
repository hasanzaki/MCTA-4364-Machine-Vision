# ===== Step 1 — CLIP: which caption fits this photo? =====
print("Loading, please wait (up to 30 seconds) ...")
from transformers import pipeline
from PIL import Image
from ultralytics.utils import ASSETS

photos = {"bus.jpg": Image.open(ASSETS / "bus.jpg"),                # both photos ship with ultralytics
          "zidane.jpg": Image.open(ASSETS / "zidane.jpg")}
# photos = {"mine": Image.open("my_photo.jpg")}                     # later: try your own photo
captions = ["a bus on a city street", "two men in suits", "a football match", "a cat on a sofa", "a kitchen"]

clip = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
for name, photo in photos.items():
    print(f"\n{name}")
    for r in clip(photo, candidate_labels=captions):                # best caption first
        print(f"  {r['score']:6.1%}  {r['label']}")
