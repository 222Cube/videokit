# -*- coding: utf-8 -*-
"""videokit 0.1 — 给大模型的「视频外周神经」原型。

流程：ffmpeg 抽灰度小帧 -> dHash 感知哈希 -> 跟"上一张留下的关键帧"比 -> 只留变化帧。
不调用任何模型 API，不训练。Token 估算用公开锚点：768x432 一帧约 404 image tokens。

用法（Python）:
    import videokit
    r = videokit.scan("seg.ts", fps=1.0, threshold=8)
    print(r["kept"], r["naive_tokens"], r["kept_tokens"])
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# ---- 手装工具在 工具库/（见 工具库/注释.md）；别删。这里自动加进 sys.path ----
_HERE = Path(__file__).resolve().parent
_TOOLKIT = _HERE.parent / "工具库"
for _p in (_TOOLKIT / "pylib_img", _TOOLKIT / "pylibs"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    # fallback: PATH / 常见位置
    p = shutil.which("ffmpeg")
    if p:
        return p
    raise FileNotFoundError("ffmpeg not found (need imageio_ffmpeg in PYTHONPATH or ffmpeg on PATH)")


def probe(video: str | os.PathLike) -> dict[str, Any]:
    """读时长、分辨率、帧率（从 ffmpeg -i 的 stderr 解析）。"""
    p = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True, errors="replace")
    s = p.stderr or ""
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", s)
    dur = None
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    w = h = fps = None
    mv = re.search(r",\s*(\d{2,5})x(\d{2,5})", s)
    if mv:
        w, h = int(mv.group(1)), int(mv.group(2))
    mf = re.search(r"(\d+(?:\.\d+)?)\s*fps", s)
    if mf:
        fps = float(mf.group(1))
    return {"duration": dur, "width": w, "height": h, "fps": fps}


def read_gray_frames(video: str | os.PathLike, fps: float = 1.0, size: int = 64,
                     start: float = 0.0, duration: float | None = None):
    """用 ffmpeg 把视频按 fps 抽成 size×size 灰度 numpy 帧。返回 (grays list, actual_fps)。

    start / duration（秒）用于「回看」某个时间段。
    """
    vf = f"fps={fps},scale={size}:{size}:flags=area"
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error"]
    if start and start > 0:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(video)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        err = (p.stderr or b"").decode("utf-8", "replace")[:500]
        raise RuntimeError(f"ffmpeg failed ({p.returncode}): {err}")
    data = p.stdout
    fs = size * size
    n = len(data) // fs
    frames = [np.frombuffer(data[i * fs:(i + 1) * fs], dtype=np.uint8).reshape(size, size)
              for i in range(n)]
    return frames, float(fps)


def dhash64(gray: np.ndarray, hash_size: int = 8) -> int:
    """dHash（差哈希）：缩到 9×8 灰度，逐行比相邻像素。返回 64-bit int。"""
    if gray.ndim != 2:
        raise ValueError("gray must be 2D")
    im = Image.fromarray(gray.astype(np.uint8), mode="L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    px = np.asarray(im, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).reshape(-1)
    v = 0
    for i, b in enumerate(bits):
        if b:
            v |= (1 << i)
    return v


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def scan(video: str | os.PathLike, fps: float = 1.0, threshold: int = 8,
         size: int = 64, tokens_per_frame: int = 404, with_audio: bool = False,
         start: float = 0.0, duration: float | None = None) -> dict[str, Any]:
    """抽帧 → 去重 → 事件列表。

    threshold：跟「上一张留下的关键帧」相比的 dHash 汉明距离（0..64）。
    注意：是跟上一张**留下的**比，不是跟上一帧比 —— 防「慢慢变」漏掉。
    start / duration（秒）：只看某个窗口（回看用）。
    """
    info = probe(video)
    frames, afps = read_gray_frames(video, fps=fps, size=size, start=start, duration=duration)
    events: list[dict[str, Any]] = []
    prev_gray = None
    prev_hash = None
    for i, g in enumerate(frames):
        h = dhash64(g)
        t = round(start + i / afps, 2)
        if prev_hash is None:
            events.append({"index": i, "t": t, "hash": h, "dh": 0, "mad": 0.0})
            prev_gray, prev_hash = g, h
        else:
            dh = hamming(h, prev_hash)
            mad = float(np.mean(np.abs(g.astype(np.int16) - prev_gray.astype(np.int16))))
            if dh >= threshold:
                events.append({"index": i, "t": t, "hash": h, "dh": dh, "mad": round(mad, 1)})
                prev_gray, prev_hash = g, h
    n = len(frames)
    full_dur = info.get("duration") or (n / afps if afps else 0)
    win_dur = duration if duration is not None else max(0.0, full_dur - start)
    naive = n * tokens_per_frame + (int(round(win_dur * 20)) if with_audio else 0)
    kept = len(events) * tokens_per_frame + (int(round(win_dur * 20)) if with_audio else 0)
    return {
        "video": str(video),
        "probe": info,
        "fps": afps,
        "duration": full_dur,
        "window": win_dur,
        "start": start,
        "sampled_frames": n,
        "kept_frames": len(events),
        "threshold": threshold,
        "events": events,
        "naive_tokens": naive,
        "kept_tokens": kept,
        "saved_pct": (0.0 if naive == 0 else round((1 - kept / naive) * 100, 1)),
        "assumption": "768x432 ~= 404 image tokens/frame; audio 20 tokens/s (only if with_audio)",
    }


def revisit(video: str | os.PathLike, t0: float, t1: float, fps: float = 8.0,
            threshold: int = 8, **kw) -> dict[str, Any]:
    """主动回看：[t0, t1] 秒这段用更高 fps 重抽一遍（时间戳仍是原视频的）。"""
    if t1 <= t0:
        raise ValueError("t1 must be > t0")
    return scan(video, fps=fps, threshold=threshold, start=t0, duration=t1 - t0, **kw)


def save_sheet(result: dict[str, Any], out_png: str | os.PathLike) -> None:
    """把关键帧拼成一张小联系表（64×64 灰度），方便肉眼扫。"""
    v = result["video"]
    frames, _ = read_gray_frames(v, fps=float(result["fps"]), size=64,
                                 start=float(result.get("start", 0.0)),
                                 duration=result.get("window"))
    ev = [e["index"] for e in result["events"]]
    if not ev:
        return
    cols = min(len(ev), 8)
    rows = (len(ev) + cols - 1) // cols
    sheet = Image.new("L", (cols * 64, rows * 64), 0)
    for k, i in enumerate(ev):
        sheet.paste(Image.fromarray(frames[i]), ((k % cols) * 64, (k // cols) * 64))
    sheet.save(out_png)
