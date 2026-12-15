"""Exact frames from video files (PyAV, FFmpeg inside the wheel): the picture a player shows at a given second."""
from __future__ import annotations

import hashlib
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

SUFFIXES = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".ts", ".mpg", ".mpeg", ".wmv", ".flv")


def is_video(path):
    return Path(path).suffix.lower() in SUFFIXES


def _open(path):
    try:
        import av
    except ImportError as exc:
        raise ValueError(f"video frames need PyAV in the tool venv ({exc}): pip install -r requirements.txt") from None
    try:
        container = av.open(str(path))
    except (av.FFmpegError, OSError) as exc:
        raise ValueError(f"cannot open video {path}: {exc}") from None
    if not container.streams.video:
        container.close()
        raise ValueError(f"{path} has no video stream")
    stream = container.streams.video[0]
    stream.codec_context.thread_type = "AUTO"
    return container, stream


def _base(stream):
    return Fraction(stream.time_base.numerator, stream.time_base.denominator)


def _start(stream):
    return (stream.start_time or 0) * _base(stream)


@lru_cache(maxsize=32)
def _probe(path, _size, _mtime):
    container, stream = _open(path)
    with container:
        rate = float(stream.average_rate) if stream.average_rate else None
        seconds = float(stream.duration * stream.time_base) if stream.duration else \
            container.duration / 1_000_000 if container.duration else None
        codec = stream.codec_context
        return {"width": codec.width, "height": codec.height, "fps": round(rate, 3) if rate else None,
                "seconds": round(seconds, 3) if seconds else None, "frames": stream.frames or None,
                "codec": codec.name}


def probe(path):
    st = Path(path).stat()
    return _probe(str(path), st.st_size, st.st_mtime_ns)


@lru_cache(maxsize=32)
def _digest(path, _size, _mtime):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(path):
    st = Path(path).stat()
    return _digest(str(path), st.st_size, st.st_mtime_ns)


def spread(seconds, count):
    """`count` moments evenly through the clip, never its very first or last frame (often black)."""
    return [round((i + 0.5) / count * seconds, 3) for i in range(count)]


def _picture(frame):
    """8-bit RGB, turned upright. HD video that names no colour matrix is BT.709, as players assume."""
    src = None
    if int(frame.colorspace) == 2 and frame.height >= 720:
        src = "ITU709"
    img = frame.reformat(format="rgb24", src_colorspace=src).to_image() if src else frame.to_image()
    turn = getattr(frame, "rotation", 0) % 360
    return img.rotate(turn, expand=True) if turn else img


def frame_at(path, seconds):
    """(RGB image, its exact presentation time): the last frame that starts at or before `seconds`, counted from the
    first frame. Past the end it is the last frame."""
    container, stream = _open(path)
    with container:
        base, start = _base(stream), _start(stream)
        target = start + Fraction(seconds).limit_denominator(1_000_000)
        best = None
        for attempt in (target, start):      # a clip without an index may not seek: then decode from its start
            container.seek(int(attempt / base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                if frame.pts * base > target and best is not None:
                    break
                best = frame
                if frame.pts * base > target:
                    break
            if best is not None and best.pts * base <= target:
                break
        if best is None:
            raise ValueError(f"no decodable frame in {path}")
        return _picture(best), round(float(best.pts * base - start), 6)
