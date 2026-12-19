# -*- coding: utf-8 -*-
"""videokit.pipeline — 把 core 的事件 + objects 的跟踪 串成一条线。

analyze(video, bbox_norm=None) ->
  {  ...scan结果..., "events": [...每个 event 挂 "object": 最近的一条 track 行...], "digest": "文本摘要" }

给模型看的是 digest：几行字，不是一堆帧。
"""
from __future__ import annotations

from typing import Any

from .core import scan
from .objects import track_object


def _nearest(rows: list[dict[str, Any]], t: float):
    best = None
    for r in rows:
        if not r.get("ok"):
            continue
        d = abs(float(r["t"]) - t)
        if best is None or d < best[0]:
            best = (d, r)
    return best


def analyze(video: str, bbox_norm=None, scan_fps: float = 1.0, threshold: int = 8,
            track_fps: float = 10.0, width: int = 320,
            tokens_per_frame: int = 404) -> dict[str, Any]:
    sc = scan(video, fps=scan_fps, threshold=threshold, tokens_per_frame=tokens_per_frame)
    tr = None
    if bbox_norm is not None:
        tr = track_object(video, bbox_norm, fps=track_fps, width=width)
    events = []
    for e in sc["events"]:
        ev = {"t": e["t"], "dh": e["dh"], "mad": e["mad"]}
        if tr is not None:
            hit = _nearest(tr["rows"], e["t"])
            if hit is not None and hit[0] <= max(0.1, 1.0 / max(scan_fps, 0.01)):
                ev["object"] = {k: hit[1].get(k) for k in ("bbox", "hist_corr", "speed")}
        events.append(ev)
    out = dict(sc)
    out["events"] = events
    out["track"] = tr
    out["digest"] = digest(out)
    return out


def digest(result: dict[str, Any]) -> str:
    """把结果压成几行给大模型看的文本（不是帧）。"""
    lines = [
        "video %.2fs | sampled %d -> kept %d | tokens %d -> %d (saved %s%%)" % (
            result.get("duration") or 0, result.get("sampled_frames", 0),
            result.get("kept_frames", 0), result.get("naive_tokens", 0),
            result.get("kept_tokens", 0), result.get("saved_pct", 0)),
    ]
    for ev in result.get("events", []):
        s = "[%5.2fs] change dh=%s mad=%s" % (ev["t"], ev["dh"], ev["mad"])
        ob = ev.get("object")
        if ob:
            s += " | obj bbox=%s speed=%s corr=%s" % (ob.get("bbox"), ob.get("speed"), ob.get("hist_corr"))
        lines.append(s)
    return "\n".join(lines)
