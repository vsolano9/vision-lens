"""End to end through an installed `vision-lens` command: a real MCP stdio session asks lens_look about the demo page and
must get its planted bugs back. Run with the Python of the environment under test:

    python tests/e2e_installed.py [path/to/vision-lens]
"""
import asyncio
import shutil
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

DEMO = Path(__file__).resolve().parents[1] / "docs" / "demo" / "pricing.png"
EXPECTED = {("clipping", "Start free trial"), ("overlap", "Most popular"), ("contrast", "For side projects and trials")}


async def main(command):
    params = StdioServerParameters(command=command, args=["serve"], env={"VISION_LENS_STATE": "off"})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            names = {t.name for t in (await client.list_tools()).tools}
            assert {"lens_look", "lens_measure", "lens_compare", "lens_note"} <= names, names
            reply = await client.call_tool("lens_look", {"images": [str(DEMO)]})
            assert not reply.is_error, reply.content
            text = "\n".join(b.text for b in reply.content if b.type == "text")
            images = [b for b in reply.content if b.type == "image"]
            high = [line for line in text.splitlines() if " high " in line]
            missing = [(check, words) for check, words in EXPECTED
                       if not any(f" {check} " in line and words in line for line in high)]
            assert not missing and images, f"missing {missing}\n{text}"
            print(f"ok: {len(high)} high findings, {len(images)} pictures, tools {sorted(names)}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else shutil.which("vision-lens")))
