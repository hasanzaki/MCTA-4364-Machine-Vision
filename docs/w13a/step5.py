# ===== Step 5 — A small VLM: describe the photo and answer questions =====
print("Loading, please wait (up to 30 seconds) ...")
from transformers import pipeline
from PIL import Image
from ultralytics.utils import ASSETS

photo = Image.open(ASSETS / "bus.jpg")
# photo = Image.open("my_photo.jpg").convert("RGB")                 # later: try your own photo
questions = ["Describe this image in one sentence.", "What colour is the bus?", "How many people are in this image?"]

vlm = pipeline("image-text-to-text", model="HuggingFaceTB/SmolVLM-256M-Instruct")
vlm.processor.image_processor.do_image_splitting = False            # one view of the photo: about 10x faster on CPU
photo.thumbnail((512, 512))                                         # smaller photo = faster answer

for q in questions:
    chat = [{"role": "user", "content": [{"type": "image", "image": photo}, {"type": "text", "text": q}]}]
    out = vlm(text=chat, max_new_tokens=40)
    print(f"\nQ: {q}\nA: {out[0]['generated_text'][-1]['content'].strip()}")
