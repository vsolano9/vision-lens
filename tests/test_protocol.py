"""Real stdio transport: images reach clients as image blocks with the published schema, not base64 text."""
import asyncio
import base64
import io
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image


async def with_client(body):
    params = StdioServerParameters(command=sys.executable, args=["-B", "-m", "vision_lens.server"], env={"VISION_LENS_STATE": "off"})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            return await body(client)


def text_of(result):
    return " ".join(c.text for c in result.content if c.type == "text")


def test_schema_is_plain_json_schema_with_enums():
    async def body(client):
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert list(tools)[0] == "lens_look" and set(tools) == {
            "lens_look", "lens_measure", "lens_compare", "lens_ocr", "lens_open", "lens_view", "lens_note", "lens_scan",
            "lens_report", "lens_close"}
        for t in tools.values():
            assert t.annotations.read_only_hint and not t.annotations.open_world_hint
            assert "$ref" not in json.dumps(t.input_schema) and "$defs" not in json.dumps(t.input_schema)
        view = tools["lens_view"].input_schema["properties"]
        assert view["enhance"]["enum"] == ["none", "grayscale", "autocontrast", "brighten", "darken", "invert", "red",
                                           "green", "blue", "saturation"]
        finding = tools["lens_note"].input_schema["properties"]["findings"]["anyOf"][0]["items"]
        assert finding["properties"]["confidence"]["enum"] == ["certain", "likely", "uncertain"]
        assert finding["additionalProperties"] is False
        assert tools["lens_open"].input_schema["properties"]["high_bit"]["enum"] == ["reject", "reduce", "stretch"]
    asyncio.run(with_client(body))


def test_stdio_image_notes_report_and_errors(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (800, 600), (11, 22, 33)).save(source)
    other = tmp_path / "other.png"
    im = Image.new("RGB", (800, 600), (11, 22, 33)); im.putpixel((700, 500), (200, 22, 33)); im.save(other)

    async def body(client):
        rel = await client.call_tool("lens_open", {"path": "source.png"})
        assert rel.is_error and "absolute path" in text_of(rel)
        opened = await client.call_tool("lens_open", {"path": source.as_uri(), "goal": "verify one crop"})
        assert not opened.is_error, text_of(opened)
        sid = opened.structured_content["session"]
        view = await client.call_tool("lens_view", {"session": sid, "box": [10, 20, 40, 60], "zoom": 2})
        assert not view.is_error and [c.type for c in view.content] == ["text", "image"]
        meta = json.loads(view.content[0].text)
        assert view.content[1].meta == {"codex/imageDetail": "original"}
        pixels = Image.open(io.BytesIO(base64.b64decode(view.content[1].data)))
        cl, ct, cr, cb = meta["content_box"]
        assert (cr - cl, cb - ct) == (60, 80) and pixels.getpixel((cl, ct)) == (11, 22, 33)
        assert meta["scale_xy"] == [2, 2] and meta["detail_eligible"]
        report = await client.call_tool("lens_report", {"session": sid})
        assert report.structured_content["coverage"]["observed_views"] == 0
        note = await client.call_tool("lens_note", {"session": sid, "view_id": meta["id"],
                                                    "observation": "Solid dark blue crop, no text.",
                                                    "findings": [{"box": [cl, ct, cl + 2, ct + 2], "space": "view",
                                                                  "text": "corner", "confidence": "certain"}]})
        assert not note.is_error, text_of(note)
        assert note.structured_content["coverage"]["detail_observed_fraction"] == 1200 / (800 * 600)
        bad = await client.call_tool("lens_note", {"session": sid, "view_id": meta["id"], "observation": "x",
                                                   "findings": [{"box": [10, 20, 11, 21], "text": "t",
                                                                 "confidence": "sure"}]})
        assert bad.is_error and "certain" in text_of(bad)
        bad = await client.call_tool("lens_view", {"session": sid, "box": [900, 0, 950, 2]})
        assert bad.is_error and "does not overlap" in text_of(bad)
        edge = await client.call_tool("lens_view", {"session": sid, "box": [790, 590, 810, 610]})
        assert not edge.is_error and json.loads(edge.content[0].text)["requested_box"] == [790, 590, 810, 610]
        bad = await client.call_tool("lens_view", {"session": sid, "box": [0, 0, 2]})
        assert bad.is_error
        other_id = (await client.call_tool("lens_open", {"path": str(other)})).structured_content["session"]
        cmp = await client.call_tool("lens_compare", {"session": sid, "other_session": other_id})
        assert not cmp.is_error and [c.type for c in cmp.content] == ["text", "image", "image"]
        assert "region 1 [700, 500, 701, 501] 1 px" in cmp.content[0].text
        listing = await client.call_tool("lens_report", {})
        assert {s["session"] for s in listing.structured_content["sessions"]} == {sid, other_id}
        full = await client.call_tool("lens_report", {"session": sid})
        assert "corner" in full.structured_content["handoff_markdown"] and "views" not in full.structured_content
        views = await client.call_tool("lens_report", {"session": sid, "include_views": True})
        assert views.structured_content["views"][0]["id"] == "v001"
        hi = tmp_path / "h16.png"
        Image.new("I;16", (4, 4), 40000).save(hi)
        refused = await client.call_tool("lens_open", {"path": str(hi)})
        assert refused.is_error and "high_bit='reduce'" in text_of(refused)
        reduced = await client.call_tool("lens_open", {"path": str(hi), "high_bit": "reduce"})
        assert not reduced.is_error and reduced.structured_content["source"]["display_conversion"]["mode"] == "reduce"
        pbm = tmp_path / "p1.pbm"
        pbm.write_bytes(b"P1\n2 1\n0 1\n")
        bitonal = await client.call_tool("lens_open", {"path": str(pbm)})
        assert not bitonal.is_error and bitonal.structured_content["source"]["bits_per_sample"] == 1
        closed = await client.call_tool("lens_close", {"session": sid})
        assert not closed.is_error and "handoff_markdown" in closed.structured_content
        gone = await client.call_tool("lens_view", {"session": sid})
        assert gone.is_error and "lens_report()" in text_of(gone)
    asyncio.run(with_client(body))


def test_stdio_damaged_tga_reasons_reach_agents(tmp_path):
    import struct
    head = struct.pack("<BBBHHBHHHHBB", 0, 0, 10, 0, 0, 0, 0, 0, 1, 1, 24, 0)
    overrun = tmp_path / "overrun.tga"
    overrun.write_bytes(head + bytes.fromhex("01 00 00 ff 00 ff 00"))
    missing = tmp_path / "missing.tga"
    missing.write_bytes(struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 24, 0) +
                        struct.pack("<II", 0, 0) + b"TRUEVISION-XFILE.\x00")

    async def body(client):
        stamp = tmp_path / "stamp.tga"
        block = bytearray(495)
        struct.pack_into("<H", block, 0, 495)
        struct.pack_into("<I", block, 486, 18)
        stamp.write_bytes(struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 24, 0x20) +
                          b"\x01\x01\x00\x00\xff" + bytes(block) + struct.pack("<II", 23, 0) +
                          b"TRUEVISION-XFILE.\x00")
        for path, reason in ((overrun, "covers 2 pixels but only 1 remain"), (missing, "0 remain before"),
                             (stamp, "0 remain before the postage stamp")):
            result = await client.call_tool("lens_open", {"path": str(path)})
            assert result.is_error and reason in text_of(result) and "damaged" in text_of(result), text_of(result)
    asyncio.run(with_client(body))


def test_stdio_damaged_apng_and_signed_samples_reach_agents(tmp_path):
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    raw = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) +
           chunk(b"acTL", struct.pack(">II", 2, 0)) +
           chunk(b"fcTL", struct.pack(">IIIIIHHBB", 0, 1, 1, 0, 0, 1, 10, 0, 0)) +
           chunk(b"IDAT", zlib.compress(b"\0\xff\0\0")) +
           chunk(b"fcTL", struct.pack(">IIIIIHHBB", 1, 1, 1, 0, 0, 1, 10, 0, 7)) +
           chunk(b"fdAT", struct.pack(">I", 2) + zlib.compress(b"\0\0\xff\0")) + chunk(b"IEND", b""))
    bad = tmp_path / "blend7.png"
    bad.write_bytes(raw)

    tags = [(256, 4, 1, 2), (257, 4, 1, 1), (258, 3, 1, 8), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 134),
            (277, 3, 1, 1), (278, 4, 1, 1), (279, 4, 1, 2), (339, 3, 1, 2)]
    table = bytes(4 * 256)
    pixels = bytes.fromhex("00 02 00 ff 00 01")
    offset = 14 + 40 + len(table)
    delta = tmp_path / "delta.bmp"
    delta.write_bytes(struct.pack("<2sIHHI", b"BM", offset + len(pixels), 0, 0, offset) +
                      struct.pack("<IiiHHIIiiII", 40, 4, 1, 1, 8, 1, len(pixels), 0, 0, 256, 0) + table + pixels)
    plain = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) +
             chunk(b"IDAT", zlib.compress(b"\0\xff\0\0")) + chunk(b"IEND", b""))
    head = bytearray(148)
    head[:4] = b"DDS "
    struct.pack_into("<7I", head, 4, 124, 0x100F, 1, 1, 8, 0, 0)
    struct.pack_into("<II4s", head, 76, 32, 0x4, b"DX10")
    struct.pack_into("<I", head, 108, 0x1000)
    struct.pack_into("<IIIII", head, 128, 10, 3, 0, 1, 0)
    dib = struct.pack("<IiiHHIIiiII", 40, 1, 2, 1, 1, 0, 8, 0, 0, 2, 0)
    payload = dib + bytes.fromhex("00000000 ffffff00 80000000 80000000")
    invert = tmp_path / "invert.ico"
    invert.write_bytes(b"\0\0\1\0\1\0" + struct.pack("<BBBBHHII", 1, 1, 2, 0, 1, 1, len(payload), 22) + payload)
    rows = bytes.fromhex("ffff0000") * 16
    core_payload = struct.pack("<IHHHH", 12, 16, 32, 1, 1) + bytes.fromhex("000000ffffff") + rows + rows
    core = tmp_path / "core-invert.ico"
    core.write_bytes(b"\0\0\1\0\1\0" + struct.pack("<BBBBHHII", 16, 16, 2, 0, 1, 1, len(core_payload), 22) +
                     core_payload)
    header = bytearray(108)
    struct.pack_into("<IiiHHIIiiII", header, 0, 108, 1, 1, 1, 0, 5, len(plain), 0, 0, 0, 0)
    zero_pnm = tmp_path / "zero.pgm"
    zero_pnm.write_bytes(b"P5\n1 1\n0\n\x00")
    wrapped = tmp_path / "wrapped.bmp"
    wrapped.write_bytes(struct.pack("<2sIHHI", b"BM", 14 + 108 + len(plain), 0, 0, 122) + bytes(header) + plain)
    plain_text = tmp_path / "plain-text.gif"
    plain_text.write_bytes(b"GIF89a" + struct.pack("<HHBBB", 1, 1, 0x80, 0, 0) + bytes.fromhex("000000ffffff") +
                           b"\x21\x01\x0c" + struct.pack("<HHHHBBBB", 0, 0, 1, 1, 1, 1, 1, 0) + b"\x01A\x00" +
                           bytes.fromhex("2c00000000010001000002024401003b"))
    half = tmp_path / "half.dds"
    half.write_bytes(bytes(head) + bytes(8))
    critical = tmp_path / "critical.png"
    critical.write_bytes(plain[:33] + chunk(b"VpAG", b"") + plain[33:])
    cut = tmp_path / "cut.png"
    cut.write_bytes(plain[:-1])
    qoi = tmp_path / "short.qoi"
    qoi.write_bytes(b"qoif" + struct.pack(">II", 2, 1) + bytes([4, 0]) + bytes([0xFF, 255, 0, 0, 255]) +
                    b"\0" * 7 + b"\1")
    signed = tmp_path / "signed8.tif"
    signed.write_bytes(b"II" + struct.pack("<HIH", 42, 8, len(tags)) +
                       b"".join(struct.pack("<HHII", *t) for t in tags) + struct.pack("<I", 0) +
                       struct.pack("<bb", -128, 127))

    async def body(client):
        result = await client.call_tool("lens_open", {"path": str(bad), "page": 1})
        assert result.is_error and "undefined dispose_op" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(invert)})
        assert result.is_error and "XOR" in text_of(result) and "PNG" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(zero_pnm)})
        assert result.is_error and "maxval 0 is invalid" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(wrapped)})
        assert result.is_error and "BI_PNG" in text_of(result) and "corrupt" not in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(plain_text)})
        assert result.is_error and "Plain Text" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(core)})
        assert result.is_error and "XOR" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(half)})
        assert result.is_error and "unsupported DDS variant" in text_of(result) and "PNG" in text_of(result), \
            text_of(result)
        result = await client.call_tool("lens_open", {"path": str(critical)})
        assert result.is_error and "unknown critical chunk" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(cut)})
        assert result.is_error and "truncated" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(qoi)})
        assert result.is_error and "ends before the image is complete" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(delta)})
        assert result.is_error and "outside the 4x1 image" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(signed)})
        assert result.is_error and "signed 8-bit samples" in text_of(result), text_of(result)
        result = await client.call_tool("lens_open", {"path": str(signed), "high_bit": "stretch"})
        assert not result.is_error and result.structured_content["source"]["display_conversion"][
            "source_value_range"] == [-128, 127]
    asyncio.run(with_client(body))


def test_stdio_damaged_tiff_directory_reason_reaches_agents(tmp_path):
    import struct
    bad = tmp_path / "bad-next.tif"
    Image.new("L", (1, 1)).save(bad)
    raw = bytearray(bad.read_bytes())
    ifd = struct.unpack_from("<I", raw, 4)[0]
    entries = struct.unpack_from("<H", raw, ifd)[0]
    struct.pack_into("<I", raw, ifd + 2 + 12 * entries, len(raw) + 32)
    bad.write_bytes(raw)

    async def body(client):
        result = await client.call_tool("lens_open", {"path": str(bad), "page": 0})
        text = text_of(result)
        assert result.is_error and "TIFF directory 1 is damaged" in text and "re-export" in text, text
        assert "internal" not in text.lower() and "retry" not in text.lower(), text
    asyncio.run(with_client(body))


def test_stdio_dds_array_refusal_reaches_agents(tmp_path):
    import struct
    hdr = bytearray(148)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0x100F, 1, 1, 4, 0, 0)
    struct.pack_into("<II4s", hdr, 76, 32, 0x4, b"DX10")
    struct.pack_into("<I", hdr, 108, 0x1008)
    struct.pack_into("<IIIII", hdr, 128, 28, 3, 0, 2, 1)  # R8G8B8A8, TEXTURE2D, arraySize 2
    array = tmp_path / "array.dds"
    array.write_bytes(bytes(hdr) + bytes((255, 0, 0, 255, 0, 0, 255, 255)))

    async def body(client):
        result = await client.call_tool("lens_open", {"path": str(array)})
        text = text_of(result)
        assert result.is_error and "an array of 2 surfaces" in text and "PNG" in text, text
    asyncio.run(with_client(body))


def test_stdio_unsupported_tiff_layout_reason_reaches_agents(tmp_path):
    import struct
    tags = [(256, 3, 1, 2), (257, 3, 1, 1), (258, 3, 1, 24), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 8 + 2 + 12 * 8 + 4),
            (277, 3, 1, 1), (279, 4, 1, 6)]
    gray24 = tmp_path / "gray24.tif"
    gray24.write_bytes(b"II" + struct.pack("<HI", 42, 8) + struct.pack("<H", len(tags)) +
                       b"".join(struct.pack("<HHII", *t) for t in tags) + struct.pack("<I", 0) + bytes(range(6)))
    wiz = tmp_path / "wiz-be.tif"
    Image.frombytes("I;16B", (2, 1), b"\x00\x00\xff\xff").save(wiz, compression="raw", tiffinfo={262: 0})
    big_tags = [(256, 3, 1, 2), (257, 3, 1, 1), (258, 3, 1, 24), (259, 3, 1, 1), (262, 3, 1, 1),
                (273, 4, 1, 16 + 8 + 8 * 20 + 8), (277, 3, 1, 1), (279, 4, 1, 6)]
    big = tmp_path / "gray24-big.tif"
    big.write_bytes(b"II" + struct.pack("<HHHQ", 43, 8, 0, 16) + struct.pack("<Q", len(big_tags)) +
                    b"".join(struct.pack("<HHQQ", *t) for t in big_tags) + struct.pack("<Q", 0) + bytes(range(6)))

    async def body(client):
        for path in (gray24, big):
            result = await client.call_tool("lens_open", {"path": str(path)})
            text = text_of(result)
            assert result.is_error and "TIFF variant" in text and "convert it to PNG" in text, text
        result = await client.call_tool("lens_open", {"path": str(wiz), "high_bit": "reduce"})
        assert not result.is_error, text_of(result)
    asyncio.run(with_client(body))


def test_stdio_planar_16bit_tiff_shows_its_samples(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_workbench import planar_tiff
    p = tmp_path / "planar16.tif"
    p.write_bytes(planar_tiff(16, "<"))

    async def body(client):
        opened = await client.call_tool("lens_open", {"path": str(p), "high_bit": "reduce"})
        assert not opened.is_error, text_of(opened)
        sid = opened.structured_content["session"]
        view = await client.call_tool("lens_view", {"session": sid, "box": [0, 0, 2, 1], "zoom": 1, "ruler": False})
        assert not view.is_error, text_of(view)
        png = next(c for c in view.content if c.type == "image")
        with Image.open(io.BytesIO(base64.b64decode(png.data))) as shown:
            shown = shown.convert("RGB")
            assert [shown.getpixel((x, 0)) for x in range(2)] == [(255, 0, 0), (0, 255, 128)]
    asyncio.run(with_client(body))


def test_stdio_planar_cmyk16_refusal_reaches_agents(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_workbench import planar_cmyk16_tiff
    p = tmp_path / "planar-cmyk16.tif"
    p.write_bytes(planar_cmyk16_tiff(">"))

    async def body(client):
        result = await client.call_tool("lens_open", {"path": str(p), "high_bit": "reduce"})
        text = text_of(result)
        assert result.is_error and "separate colour planes" in text and "convert it to PNG" in text, text
    asyncio.run(with_client(body))


def test_stdio_ycbcr_tiff_refusal_reaches_agents(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_workbench import ycbcr_tiff
    p = tmp_path / "ycbcr.tif"
    p.write_bytes(ycbcr_tiff())

    async def body(client):
        result = await client.call_tool("lens_open", {"path": str(p)})
        text = text_of(result)
        assert result.is_error and "YCbCr TIFF" in text and "convert it to PNG" in text, text
    asyncio.run(with_client(body))


def test_stdio_tiff_layout_refusals_reach_agents(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_workbench import padded_tile_tiff, planar_fillorder2_tiff
    tile = tmp_path / "padded-tile.tif"
    tile.write_bytes(padded_tile_tiff())
    fill = tmp_path / "planar-fillorder2.tif"
    fill.write_bytes(planar_fillorder2_tiff())
    dot = tmp_path / "dot-range.tif"
    Image.new("CMYK", (1, 1), (0, 0, 0, 100)).save(dot, compression="raw", tiffinfo={336: (0, 100)})
    per = tmp_path / "per-component-dot-range.tif"
    Image.new("CMYK", (1, 1), (0, 0, 0, 100)).save(per, compression="raw",
                                                  tiffinfo={336: (0, 255, 0, 255, 0, 255, 0, 100)})

    async def body(client):
        for path, reason in ((tile, "TIFF tiles are 16384x16384"), (fill, "FillOrder 2"), (dot, "DotRange"),
                             (per, "every ink must be 0..255")):
            result = await client.call_tool("lens_open", {"path": str(path)})
            text = text_of(result)
            assert result.is_error and reason in text and "PNG" in text, text
    asyncio.run(with_client(body))


def test_stdio_strip_count_and_ink_refusals_reach_agents(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_workbench import (
        aliased_metadata_tiff,
        big_endian_bigtiff_aliased,
        many_strips_tiff,
        truncated_aliased_metadata_tiff,
    )
    strips = tmp_path / "many-strips.tif"
    strips.write_bytes(many_strips_tiff())
    aliased = tmp_path / "aliased-metadata.tif"
    aliased.write_bytes(aliased_metadata_tiff())
    truncated = tmp_path / "truncated.tif"
    truncated.write_bytes(truncated_aliased_metadata_tiff())
    mmbig = tmp_path / "mm-bigtiff.tif"
    mmbig.write_bytes(big_endian_bigtiff_aliased())
    inks = tmp_path / "custom-inks.tif"
    Image.new("CMYK", (1, 1), (255, 0, 0, 0)).save(inks, compression="raw",
                                                   tiffinfo={332: 2, 333: "Red\0Green\0Blue\0White\0", 334: 4})

    async def body(client):
        for path, reason in ((strips, "1000000 strips or tiles"), (inks, "InkSet 2"),
                             (aliased, "bytes of tag data"), (truncated, "the file ends after 4009"),
                             (mmbig, "big-endian BigTIFF")):
            result = await client.call_tool("lens_open", {"path": str(path)})
            text = text_of(result)
            assert result.is_error and reason in text and "PNG" in text, text
    asyncio.run(with_client(body))
