# -*- coding: utf-8 -*-
"""videokit.audio — 低配「audio tokens」。

没有神经音频编码器，也不训练：50 ms 一块声音 → 6 个可解释的特征。
  db       RMS 响度 (dB)
  cen      频谱质心 (Hz)
  flat     频谱平坦度
  flux     正向频谱通量（起音/变化）
  low      <300 Hz 的能量占比
  high     >2000 Hz 的能量占比

`audio_tokens()` 给出全部块；`audio_highlights()` 只挑显著的声音峰值。
全部本地 numpy 计算；ffmpeg 只负责抽音轨。
"""
from __future__ import annotations

import subprocess
from typing import Any

import numpy as np

from .core import ffmpeg_exe


def extract_audio(video: str, sr: int = 16000, start: float = 0.0,
                  duration: float | None = None) -> np.ndarray:
    """用 ffmpeg 把视频的音轨抽成 float32 单声道 PCM（-1..1）。"""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error"]
    if start and start > 0:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(video)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        err = (p.stderr or b"").decode("utf-8", "replace")[:500]
        raise RuntimeError("ffmpeg audio failed (%s): %s" % (p.returncode, err))
    if not p.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def audio_tokens(video: str, fps: float = 20.0, sr: int = 16000,
                 start: float = 0.0, duration: float | None = None) -> dict[str, Any]:
    """把音轨变成每块 1/fps 秒的「audio token」（特征向量，不是词）。"""
    x = extract_audio(video, sr=sr, start=start, duration=duration)
    win = max(32, int(round(sr / float(fps))))
    n = len(x) // win
    hann = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    tokens = []
    prev_mag = None
    for i in range(n):
        seg = x[i * win:(i + 1) * win]
        rms = float(np.sqrt(np.mean(seg * seg)))
        db = 20.0 * np.log10(rms + 1e-6)
        mag = np.abs(np.fft.rfft(seg * hann))
        total = float(mag.sum()) + 1e-9
        cen = float((freqs * mag).sum() / total)
        p = mag * mag + 1e-12
        flat = float(np.exp(np.log(p).mean()) / p.mean())
        flux = 0.0 if prev_mag is None else float(np.maximum(mag - prev_mag, 0).sum() / total)
        tok = {
            "t": round(start + i / float(fps), 2),
            "db": round(float(db), 1),
            "cen": round(cen),
            "flat": round(flat, 3),
            "flux": round(flux, 3),
            "low": round(float(mag[freqs < 300].sum() / total), 2),
            "high": round(float(mag[freqs > 2000].sum() / total), 2),
        }
        tokens.append(tok)
        prev_mag = mag
    return {
        "video": str(video), "sr": sr, "fps": float(fps),
        "token_seconds": round(1.0 / float(fps), 3),
        "duration": round(len(x) / float(sr), 2),
        "count": n, "tokens": tokens,
    }


def audio_highlights(audio: dict[str, Any] | list[dict[str, Any]],
                     max_events: int = 12, min_gap: float = 0.25,
                     flux_min: float = 0.35) -> list[dict[str, Any]]:
    """挑出频谱通量的局部峰值（声音的起音/变化点），去重后按时间排序。"""
    toks = audio.get("tokens", []) if isinstance(audio, dict) else audio
    if not toks:
        return []
    cand = []
    for i in range(1, len(toks)):
        flux = toks[i].get("flux", 0.0)
        if flux < flux_min:
            continue
        prev = toks[i - 1].get("flux", 0.0)
        nxt = toks[i + 1].get("flux", -1.0) if i + 1 < len(toks) else -1.0
        if flux >= prev and flux > nxt:
            cand.append((flux, i))
    cand.sort(reverse=True)
    picked: list[int] = []
    for _, i in cand:
        if all(abs(toks[i]["t"] - toks[j]["t"]) >= min_gap for j in picked):
            picked.append(i)
        if len(picked) >= max_events:
            break
    picked.sort()
    return [{"t": toks[i]["t"], "flux": toks[i]["flux"], "db": toks[i]["db"],
             "cen": toks[i]["cen"]} for i in picked]
