# ===== Step 4 — Webcam: type what to look for (press q to quit) =====
print("Loading, please wait (up to 30 seconds) ...")
from ultralytics import YOLOE
import cv2

CAMERA = 0                                                          # wrong camera? try 1

yoloe = YOLOE("yoloe-26s-seg.pt")
wanted = input("What should I look for? (example: pen, phone, glasses)  ")   # type in the TERMINAL
yoloe.set_classes([w.strip() for w in wanted.split(",") if w.strip()] or ["person"])

window = "Step 4 - open-vocabulary webcam (q = quit)"
cap = cv2.VideoCapture(CAMERA)
while True:
    ok, frame = cap.read()
    if not ok:
        print("No picture from the camera. Close Teams / Zoom, or change CAMERA.")
        break
    result = yoloe.predict(frame, conf=0.2, verbose=False)[0]
    cv2.imshow(window, result.plot())
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:   # q or the X button
        break
cap.release()
cv2.destroyAllWindows()
