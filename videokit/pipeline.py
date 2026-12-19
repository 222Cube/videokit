# -*- coding: utf-8 -*-
"""videokit.pipeline — 把 core 的事件 + objects 的跟踪 串成一条线。

analyze(video, bbox_norm=None) ->
  {  ...scan结果..., "events": [...每个 event 挂 "object": 最近的一条 track 行...], "digest": "文本摘要" }

给模型看的是 digest：几行字，不是一堆帧。
"""
from __future__ import annotations

from bisect import bisect_left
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


def _attach_audio(events: list[dict[str, Any]], audio: dict[str, Any]) -> None:
    """给每个画面事件挂上最近的一个 audio token（若在 token 时长内）。"""
    toks = audio.get("tokens") or []
    if not toks:
        return
    times = [x["t"] for x in toks]
    span = audio.get("token_seconds", 0.05)
    for ev in events:
        i = bisect_left(times, ev["t"])
        cand = [j for j in (i - 1, i) if 0 <= j < len(times)]
        if not cand:
            continue
        j = min(cand, key=lambda k: abs(times[k] - ev["t"]))
        if abs(times[j] - ev["t"]) <= span:
            t = toks[j]
            ev["audio"] = {"db": t["db"], "flux": t["flux"], "cen": t["cen"]}


def analyze(video: str, bbox_norm=None, scan_fps: float = 1.0, threshold: int = 8,
            track_fps: float = 10.0, width: int = 320,
            tokens_per_frame: int = 404, with_audio: bool = True) -> dict[str, Any]:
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
    if with_audio:
        try:
            from .audio import audio_tokens, audio_highlights
            at = audio_tokens(video, fps=20.0)
            _attach_audio(events, at)
            out["audio"] = {
                "fps": at["fps"], "token_seconds": at["token_seconds"],
                "token_count": at["count"], "duration": at["duration"],
                "highlights": audio_highlights(at["tokens"], max_events=max(1, min(12, int(round(at["duration"] / 2.0))))),
            }
        except Exception as e:  # no audio track etc.
            out["audio"] = {"error": str(e)[:300]}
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
    au = result.get("audio") or {}
    if au and not au.get("error"):
        lines.append("audio: %s tokens @ %s/s (%ss each), %d highlights" % (
            au.get("token_count", 0), au.get("fps", 0), au.get("token_seconds", 0),
            len(au.get("highlights", []))))
    for ev in result.get("events", []):
        s = "[%5.2fs] change dh=%s mad=%s" % (ev["t"], ev["dh"], ev["mad"])
        ob = ev.get("object")
        if ob:
            s += " | obj bbox=%s speed=%s corr=%s" % (ob.get("bbox"), ob.get("speed"), ob.get("hist_corr"))
        a = ev.get("audio")
        if a:
            s += " | audio db=%s flux=%s cen=%s" % (a.get("db"), a.get("flux"), a.get("cen"))
        lines.append(s)
    for h in au.get("highlights", []):
        lines.append("[%5.2fs] audio onset flux=%s db=%s cen=%s" % (
            h.get("t", 0), h.get("flux"), h.get("db"), h.get("cen")))
    return "\n".join(lines)
