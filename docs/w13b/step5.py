# ===== Step 5 — Webcam guard: the agent watches your camera (press q to quit) =====
import asyncio
import sys
import cv2
from mcp import Client, StdioServerParameters

# ---------- PART A: the SERVER (owns the vision models) ----------
if "server" in sys.argv:
    from pathlib import Path
    from mcp.server import MCPServer
    from transformers import pipeline
    from ultralytics import YOLO
    from PIL import Image
    import numpy as np

    SCALE = 0.7                                                     # same correction as Week 12B
    MODELS = Path.home() / "mv_models"                              # downloaded once, used by every step (same as Week 13A)
    MODELS.mkdir(exist_ok=True)
    yolo = YOLO(MODELS / "yolo26n.pt")
    DEPTH = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    try:                                                            # already on this computer? then no internet is needed
        metres = pipeline("depth-estimation", model=DEPTH, local_files_only=True)
    except OSError:
        metres = pipeline("depth-estimation", model=DEPTH)
    mcp = MCPServer("vision")

    @mcp.tool()
    def detect(image: str) -> dict[str, object]:
        """List the everyday objects in a photo (80 classes: person, car, bus, chair, ...)."""
        result = yolo.predict(image, verbose=False)[0]
        names = [result.names[int(c)] for c in result.boxes.cls]
        return {"objects": {n: names.count(n) for n in sorted(set(names))}}

    @mcp.tool()
    def distance(image: str, thing: str) -> dict[str, object]:
        """Distance in metres from the camera to the nearest object of one of the 80 classes."""
        result = yolo.predict(image, verbose=False)[0]
        depth = metres(Image.open(image).convert("RGB"))["predicted_depth"].squeeze().numpy() * SCALE
        near = []
        for (x1, y1, x2, y2), c in zip(result.boxes.xyxyn.tolist(), result.boxes.cls):
            if result.names[int(c)] == thing:
                h, w = depth.shape                                  # middle part of the box = the object itself
                part = depth[int((.75*y1+.25*y2)*h):int((.25*y1+.75*y2)*h)+1, int((.75*x1+.25*x2)*w):int((.25*x1+.75*x2)*w)+1]
                near.append(round(float(np.median(part)), 1))
        return {"thing": thing, "count": len(near), "nearest_m": min(near) if near else None}

    mcp.run()                                                       # wait for requests from a client
    sys.exit()

# ---------- PART B: the CLIENT ----------
# start this same file again as the server, in the background
server = StdioServerParameters(command=sys.executable, args=[__file__, "server"])

CAMERA = 0                                                          # wrong camera? try 1
TOO_CLOSE = 1.0                                                     # metres (smaller than Step 4: you sit near the camera)


async def check(client, photo):
    """One round of the agent. It measures the distance only if it sees a person."""
    seen = (await client.call_tool("detect", {"image": photo})).structured_content
    if "person" not in seen["objects"]:
        return "SAFE: nobody here", ["detect"]
    d = (await client.call_tool("distance", {"image": photo, "thing": "person"})).structured_content["nearest_m"]
    if d is None:
        return "NOT SURE", ["detect", "distance"]
    return (f"TOO CLOSE: person at {d} m" if d < TOO_CLOSE else f"SAFE: person at {d} m"), ["detect", "distance"]


async def main():
    window = "Step 5 - webcam guard (q = quit)"
    status, tools, last, job = "looking ...", [], "", None
    async with Client(server) as client:
        cap = cv2.VideoCapture(CAMERA)
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No picture from the camera. Close Teams / Zoom, or change CAMERA.")
                break
            if job is None:                                         # start a new round with the newest picture
                cv2.imwrite("now.jpg", frame)
                job = asyncio.create_task(check(client, "now.jpg"))
            elif job.done():
                status, tools = job.result()
                job = None
                if status.split(" at ")[0] != last:                 # print only when something changes
                    last = status.split(" at ")[0]
                    print(f"{status:28s} tools used: {tools}")
            col = (0, 0, 255) if status.startswith("TOO") else (0, 160, 0)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), col, -1)
            cv2.putText(frame, f"{status}   {' + '.join(tools)}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:   # q or the X button
                break
            await asyncio.sleep(0.01)                               # let the agent work while the video runs
        cap.release()
        cv2.destroyAllWindows()
        if job:
            await job


print("Starting the vision server, please wait (up to 1 minute the first time) ...")
asyncio.run(main())
