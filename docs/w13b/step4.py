# ===== Step 4 — The agent: is anyone too close to the robot? =====
import asyncio
import sys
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

TOO_CLOSE = 1.5                                                     # the robot's safety distance in metres
MAX_TURNS = 3


def brain(seen):
    """Look at what we know so far and choose ONE next move. (Rules now, an LLM in Step 7.)"""
    if "detect" not in seen:
        return "detect", {}, "I do not know what is in the photo yet"
    if "person" not in seen["detect"]["objects"]:
        return "ANSWER", "SAFE. I see no person.", "no person, so no distance is needed"
    if "distance" not in seen:
        return "distance", {"thing": "person"}, "there is a person, so I must measure"
    d = seen["distance"]["nearest_m"]
    if d is None:
        return "ANSWER", "NOT SURE. Please check yourself.", "the two tools do not agree"
    word = "TOO CLOSE" if d < TOO_CLOSE else "SAFE"
    return "ANSWER", f"{word}. The nearest person is at {d} m.", f"I compare {d} m with {TOO_CLOSE} m"


async def agent(client, photo):
    seen = {}                                                       # the agent's memory
    for turn in range(1, MAX_TURNS + 1):
        move, value, why = brain(seen)                              # PLAN
        print(f"  turn {turn}  think: {why}")
        if move == "ANSWER":
            return value
        result = await client.call_tool(move, {"image": photo, **value})                   # ACT
        seen[move] = result.structured_content                      # OBSERVE
        print(f"          {move} -> {seen[move]}")
    return "NOT SURE. I used all my turns."


async def main():
    from skimage import data, io
    from ultralytics.utils import ASSETS
    io.imsave("coffee.jpg", data.coffee())                          # a photo with no person in it
    async with Client(server) as client:
        for photo in [str(ASSETS / "zidane.jpg"), str(ASSETS / "bus.jpg"), "coffee.jpg"]:
            print("\n" + photo.replace("\\", "/").split("/")[-1])
            print("  ANSWER:", await agent(client, photo))


print("Starting the vision server, please wait (up to 1 minute the first time) ...")
asyncio.run(main())
