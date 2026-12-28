# ===== Step 2 — Your first MCP server and client =====
import asyncio
import sys
from mcp import Client, StdioServerParameters

# ---------- PART A: the SERVER (owns the vision models) ----------
if "server" in sys.argv:
    from pathlib import Path
    from mcp.server import MCPServer
    from ultralytics import YOLO

    MODELS = Path.home() / "mv_models"                              # downloaded once, used by every step (same as Week 13A)
    MODELS.mkdir(exist_ok=True)
    yolo = YOLO(MODELS / "yolo26n.pt")
    mcp = MCPServer("vision")

    @mcp.tool()
    def detect(image: str) -> dict[str, object]:
        """List the everyday objects in a photo (80 classes: person, car, bus, chair, ...)."""
        result = yolo.predict(image, verbose=False)[0]
        names = [result.names[int(c)] for c in result.boxes.cls]
        return {"objects": {n: names.count(n) for n in sorted(set(names))}}

    mcp.run()                                                       # wait for requests from a client
    sys.exit()

# ---------- PART B: the CLIENT ----------
# start this same file again as the server, in the background
server = StdioServerParameters(command=sys.executable, args=[__file__, "server"])


async def main():
    from ultralytics.utils import ASSETS
    async with Client(server) as client:
        for tool in (await client.list_tools()).tools:              # 1. ask: what can you do?
            print("tool        :", tool.name)
            print("description :", tool.description)
            print("inputs      :", tool.input_schema["properties"])

        answer = await client.call_tool("detect", {"image": str(ASSETS / "bus.jpg")})      # 2. use a tool
        print("answer      :", answer.structured_content)


print("Starting the vision server, please wait (up to 1 minute the first time) ...")
asyncio.run(main())
