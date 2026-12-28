# ===== Step 3 — A toolbox with 3 vision tools. YOU are the brain =====
import asyncio
import sys
from mcp import Client, StdioServerParameters

# ---------- PART A: the SERVER (owns the vision models) ----------
if "server" in sys.argv:
    import os
    from pathlib import Path
    from mcp.server import MCPServer
    from transformers import pipeline
    from ultralytics import YOLO, YOLOE
    from PIL import Image
    import numpy as np

    SCALE = 0.7                                                     # same correction as Week 12B
    MODELS = Path.home() / "mv_models"                              # downloaded once, used by every step (same as Week 13A)
    MODELS.mkdir(exist_ok=True)
    yolo = YOLO(MODELS / "yolo26n.pt")
    yoloe = YOLOE(MODELS / "yoloe-26s-seg.pt")
    here = os.getcwd()
    os.chdir(MODELS)                                                # YOLOE also needs a word model (250 MB): keep it here too
    yoloe.set_classes(["person"])
    os.chdir(here)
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
    def find(image: str, thing: str) -> dict[str, object]:
        """Look for ANY thing described in words, for example 'glasses' or 'beige coat'."""
        yoloe.set_classes([thing])
        result = yoloe.predict(image, conf=0.2, verbose=False)[0]
        return {"thing": thing, "count": len(result.boxes)}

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


async def main():
    from ultralytics.utils import ASSETS
    photo = str(ASSETS / "zidane.jpg")                              # or "my_photo.jpg"
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        for t in tools.values():
            print(f"  {t.name:9s} {t.description}")
        print("\nQuestion: is anyone wearing a tie, and how far away is the nearest person?")
        print("Type a tool and a thing, for example:  detect   or   find tie   or   distance person   (q = quit)")
        while True:
            name, _, thing = input("\nyour choice > ").strip().partition(" ")
            if name == "q":
                break
            if name not in tools:
                print("There is no tool with that name.")
                continue
            args = {"image": photo}
            if name != "detect":
                args["thing"] = thing or "person"
            print("   ", (await client.call_tool(name, args)).structured_content)


print("Starting the vision server, please wait (up to 1 minute the first time) ...")
asyncio.run(main())
