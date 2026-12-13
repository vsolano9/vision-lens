# Third-party notices

## Bundled in the wheel

**PP-OCRv6 small text detection and recognition models** (`vision_lens/models/PP-OCRv6_det_small.onnx`,
`PP-OCRv6_rec_small.onnx`). Trained by the PaddlePaddle authors (PaddleOCR, https://github.com/PaddlePaddle/PaddleOCR) and
converted to ONNX by the RapidOCR project (https://github.com/RapidAI/RapidOCR); taken unchanged from the `rapidocr`
3.10.1 wheel on PyPI and checked against pinned SHA-256 digests (`vision_lens/fetch_models.py`).
License: Apache License 2.0, full text in `LICENSES/Apache-2.0.txt`.

## Installed as dependencies (not bundled)

| Package | License |
| --- | --- |
| mcp (Model Context Protocol Python SDK) | MIT |
| pydantic | MIT |
| Pillow | MIT-CMU (HPND) |
| pillow-heif | BSD-3-Clause; its wheels bundle libheif (LGPL-3.0) |
| numpy | BSD-3-Clause |
| scipy | BSD-3-Clause |
| opencv-python-headless | Apache-2.0 (OpenCV), MIT (packaging) |
| onnxruntime / onnxruntime-directml | MIT |
| av (PyAV) | BSD-3-Clause; its wheels bundle FFmpeg (LGPL) |
