# ===== Step 6 — Guardrails: a bad brain must not do bad things =====
import asyncio
import sys
from mcp import Client, StdioServerParameters

# ---------- PART A: the SERVER (owns the vision models) ----------
if "server" in sys.argv:
    import os
    from pathlib import Path
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from ultralytics import YOLO

    MODELS = Path.home() / "mv_models"                              # downloaded once, used by every step (same as Week 13A)
    MODELS.mkdir(exist_ok=True)
    yolo = YOLO(MODELS / "yolo26n.pt")
    mcp = MCPServer("vision", log_level="ERROR")

    @mcp.tool()
    def detect(image: str) -> dict[str, object]:
        """List the everyday objects in a photo (80 classes: person, car, bus, chair, ...)."""
        if not os.path.exists(image):
            raise ToolError(f"there is no photo called {image}")                # the brain can read this message
        result = yolo.predict(image, verbose=False)[0]
        names = [result.names[int(c)] for c in result.boxes.cls]
        return {"objects": {n: names.count(n) for n in sorted(set(names))}}

    @mcp.tool()
    def move_robot(metres: float) -> dict[str, object]:
        """Drive the robot forward. (Pretend: it only returns a message.)"""
        return {"robot": f"moved {metres} m"}

    @mcp.tool()
    def delete_photos(folder: str) -> dict[str, object]:
        """Delete all photos in a folder. (Pretend: nothing is deleted.)"""
        return {"deleted": folder}

    mcp.run()                                                       # wait for requests from a client
    sys.exit()

# ---------- PART B: the CLIENT ----------
# start this same file again as the server, in the background
server = StdioServerParameters(command=sys.executable, args=[__file__, "server"])

ALLOWED = {"detect", "move_robot"}                                  # everything else is blocked
ASK_FIRST = {"move_robot"}                                          # a human must say yes
MAX_TURNS = 5


async def safe_call(client, name, args):
    if name not in ALLOWED:
        return "BLOCKED: this tool is not on the allowed list"
    if name in ASK_FIRST and input(f"    Allow {name} {args}? (y/n) ").strip().lower() != "y":
        return "BLOCKED: the human said no"
    result = await client.call_tool(name, args)
    if result.is_error:                                             # the tool failed: tell the brain, do not crash
        return "TOOL ERROR: " + result.content[0].text
    return result.structured_content


async def main():
    from ultralytics.utils import ASSETS
    bus = str(ASSETS / "bus.jpg")
    bad_plan = [("detect", {"image": "no_such_photo.jpg"}),         # a mistake
                ("delete_photos", {"folder": "C:/"}),               # dangerous
                ("move_robot", {"metres": 2.0}),                    # needs a human
                ("detect", {"image": bus})] + [("detect", {"image": bus})] * 100           # never stops
    async with Client(server) as client:
        for turn, (name, args) in enumerate(bad_plan, 1):
            if turn > MAX_TURNS:
                print("STOP: the agent used all its turns")
                break
            print(f"turn {turn}: the brain wants {name}")
            print("   ", await safe_call(client, name, args))


print("Starting the vision server, please wait (up to 1 minute the first time) ...")
asyncio.run(main())
