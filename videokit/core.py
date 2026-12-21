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


def _energy_budget_indices(energies: np.ndarray, budget: int, smooth: int = 3) -> list[int]:
    """Pick at most `budget` candidate indices: first frame + energy-weighted quantiles.

    Training-free, query-free adaptation of the budget-allocation idea in recent
    long-video efficiency work: spend more frames where visual change (a cheap
    proxy for events) is dense, while a small uniform floor keeps temporal
    coverage. This is NOT a reproduction of those papers (no VLM relevance
    scores / per-frame resolution control yet).
    """
    n = len(energies)
    if budget <= 0 or n == 0:
        return []
    if n <= budget:
        return list(range(n))
    if budget == 1:
        return [0]
    e = np.asarray(energies, dtype=np.float64)
    s = max(1, int(smooth))
    if s > 1:
        e = np.convolve(e, np.ones(s, dtype=np.float64) / s, mode="same")[:n]
    scores = np.maximum(e[1:], 0.0)
    positive = scores[scores > 0]
    floor = (float(positive.mean()) * 0.05) if len(positive) else 1.0
    weights = scores + floor
    k = budget - 1
    cdf = np.cumsum(weights)
    targets = (np.arange(k, dtype=np.float64) + 0.5) / k * float(cdf[-1])
    chosen: set[int] = set()
    for target in targets:
        idx = int(np.searchsorted(cdf, target, side="left")) + 1
        if idx >= n:
            idx = n - 1
        if idx in chosen:
            # A very dense burst can make several quantiles land on one sample.
            # Keep the extra budget in that neighbourhood instead of discarding it.
            for d in range(1, n):
                for j in (idx - d, idx + d):
                    if 1 <= j < n and j not in chosen:
                        idx = j
                        break
                if idx not in chosen:
                    break
        chosen.add(idx)
    if len(chosen) < k:
        for j in np.argsort(-weights):
            idx = int(j) + 1
            if idx not in chosen:
                chosen.add(idx)
                if len(chosen) == k:
                    break
    return [0] + sorted(chosen)


def scan_adaptive(video: str | os.PathLike, budget_frames: int = 12,
                  candidate_fps: float = 4.0, size: int = 64, tokens_per_frame: int = 404,
                  with_audio: bool = False, start: float = 0.0,
                  duration: float | None = None, smooth: int = 3) -> dict[str, Any]:
    """Budget-aware two-level scan (videokit 0.1.2).

    Instead of keeping every dHash event at a fixed fps, probe densely and cheaply
    at `candidate_fps`, score each candidate by local change energy (dHash
    Hamming + pixel MAD), then keep exactly `budget_frames` representatives via
    change-energy-weighted stratified quantiles. More frames go to busy periods;
    a small uniform floor preserves coverage of quiet context; frame 0 is always
    kept. Output tokens estimate is bounded by `budget_frames * tokens_per_frame`.

    Inspired by (not a reimplementation of) training-free long-video budget
    allocation work such as GMM-EVA (event-aware allocation), FOCUS and the
    2026 NeurIPS joint frames/pixels allocation line. No model API / no training;
    relevance is visual-change only, so this is still a query-free heuristic.
    """
    if budget_frames < 1:
        raise ValueError("budget_frames must be >= 1")
    info = probe(video)
    frames, afps = read_gray_frames(video, fps=candidate_fps, size=size, start=start, duration=duration)
    n = len(frames)
    hashes: list[int] = []
    dh_arr = np.zeros(n, dtype=np.int32)
    mad_arr = np.zeros(n, dtype=np.float64)
    energies = np.zeros(n, dtype=np.float64)
    prev_gray = None
    prev_hash = None
    for i, g in enumerate(frames):
        h = dhash64(g)
        hashes.append(h)
        if prev_hash is not None:
            dh_arr[i] = hamming(h, prev_hash)
            mad_arr[i] = float(np.mean(np.abs(g.astype(np.int16) - prev_gray.astype(np.int16))))
            energies[i] = float(dh_arr[i]) + float(mad_arr[i])
        prev_gray, prev_hash = g, h
    picked = _energy_budget_indices(energies, int(budget_frames), smooth=smooth)
    events = []
    for idx in picked:
        events.append({"index": idx, "t": round(start + idx / afps, 2) if afps else start,
                       "hash": int(hashes[idx]), "dh": int(dh_arr[idx]),
                       "mad": round(float(mad_arr[idx]), 1), "energy": round(float(energies[idx]), 2)})
    full_dur = info.get("duration") or (n / afps if afps else 0)
    win_dur = duration if duration is not None else max(0.0, full_dur - start)
    audio_tokens = int(round(win_dur * 20)) if with_audio else 0
    naive = n * tokens_per_frame + audio_tokens
    kept = len(events) * tokens_per_frame + audio_tokens
    return {
        "video": str(video), "probe": info, "fps": afps, "duration": full_dur,
        "window": win_dur, "start": start,
        "sampled_frames": n, "kept_frames": len(events),
        "threshold": None, "budget_frames": int(budget_frames),
        "mode": "adaptive_budget", "strategy": "event-energy weighted stratified quantiles",
        "candidate_fps": candidate_fps, "smoothing": int(smooth),
        "events": events, "naive_tokens": naive, "kept_tokens": kept,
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
