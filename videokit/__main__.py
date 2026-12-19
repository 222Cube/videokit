# -*- coding: utf-8 -*-
"""python -m videokit <video> [--fps 1] [--threshold 8] [--sheet out.png] [--with-audio]"""
import argparse
import json

from .core import scan, save_sheet


def main() -> None:
    ap = argparse.ArgumentParser(prog="videokit")
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--threshold", type=int, default=8)
    ap.add_argument("--tokens-per-frame", type=int, default=404)
    ap.add_argument("--with-audio", action="store_true")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--start", type=float, default=0.0, help="回看起点（秒）")
    ap.add_argument("--duration", type=float, default=None, help="回看时长（秒）")
    a = ap.parse_args()
    r = scan(a.video, fps=a.fps, threshold=a.threshold,
             tokens_per_frame=a.tokens_per_frame, with_audio=a.with_audio,
             start=a.start, duration=a.duration)
    if a.sheet:
        save_sheet(r, a.sheet)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return
    print(f"video: {r['video']}")
    print(f"duration {r['duration']}s | window start {r['start']}s len {r['window']}s | probe {r['probe']} | sample fps {r['fps']}")
    print(f"sampled frames {r['sampled_frames']} -> kept {r['kept_frames']}  (dHash threshold {r['threshold']})")
    print("events (t, dh, mad):")
    for e in r["events"]:
        print(f"  t={e['t']:>6}s  dh={e['dh']:>2}  mad={e['mad']:>5}")
    print(f"token estimate: naive {r['naive_tokens']} -> kept {r['kept_tokens']}  saved {r['saved_pct']}%")
    print("assumption:", r["assumption"])


if __name__ == "__main__":
    main()
