# ===== Step 7 (optional) — Swap the brain: Gemini chooses the tools =====
import asyncio
import sys
import os
from getpass import getpass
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

MODEL = "gemini-helium"                                             # has a free tier (checked December 2026)
MAX_TURNS = 5
RULES = ("You are the brain of a robot camera. You cannot see the photo. Use the tools to get facts. "
         "Never guess. Answer in one or two short sentences and give the numbers from the tools.")


async def ask(client, gemini, types, photo, question):
    # show Gemini the tools of our server. We fill in the photo ourselves, so we hide that input
    cards = []
    for t in (await client.list_tools()).tools:
        inputs = {k: {"type": v["type"]} for k, v in t.input_schema["properties"].items() if k != "image"}
        schema = {"type": "object", "properties": inputs, "required": list(inputs)} if inputs else None
        cards.append(types.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=schema))
    names = {c.name for c in cards}
    config = types.GenerateContentConfig(system_instruction=RULES, tools=[types.Tool(function_declarations=cards)])

    chat = [types.Content(role="user", parts=[types.Part(text=question)])]
    for turn in range(1, MAX_TURNS + 1):
        reply = await gemini.aio.models.generate_content(model=MODEL, contents=chat, config=config)    # PLAN
        if not reply.function_calls:
            return reply.text                                       # no more tools: this is the answer
        chat.append(reply.candidates[0].content)
        parts = []
        for call in reply.function_calls:
            args = dict(call.args or {})
            if call.name in names:
                result = await client.call_tool(call.name, {**args, "image": photo})       # ACT
                facts = {"error": result.content[0].text} if result.is_error else result.structured_content
            else:
                facts = {"error": "there is no tool with that name"}
            print(f"  turn {turn}  {call.name} {args} -> {facts}")
            answer = types.FunctionResponse(id=call.id, name=call.name, response=facts)
            parts.append(types.Part(function_response=answer))
        chat.append(types.Content(role="user", parts=parts))        # OBSERVE
    return "NOT SURE. I used all my turns."


async def main():
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    from ultralytics.utils import ASSETS
    key = os.environ.get("GEMINI_API_KEY") or getpass("Paste your Gemini API key (it stays hidden), then Enter: ")
    gemini = genai.Client(api_key=key.strip())
    photo = str(ASSETS / "zidane.jpg")
    async with Client(server) as client:
        for question in ["Is anyone closer than 1 metre to the robot?", "Is anyone wearing a tie? Is there a dog?"]:
            print("\nQ:", question)
            try:
                print("A:", await ask(client, gemini, types, photo, question))
            except APIError as e:                                   # wrong key, no free quota left, busy server
                print("Gemini said no:", e.code, e.message)
                break


print("Starting the vision server, please wait (up to 1 minute the first time) ...")
asyncio.run(main())
