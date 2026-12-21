# -*- coding: utf-8 -*-
"""English command line interface for videokit.

Usage:
  videokit scan VIDEO [--fps 1] [--threshold 8] [--json]
  videokit scan VIDEO --budget-frames 12 [--candidate-fps 4] [--json]   # budget-aware
  videokit revisit VIDEO T0 T1 [--fps 8] [--json]
  videokit analyze VIDEO [--bbox X0 Y0 X1 Y1] [--no-audio] [--json]
  videokit track VIDEO --bbox X0 Y0 X1 Y1 [--fps 10] [--json]
  videokit ocr IMAGE [--json]
  videokit ocr VIDEO T --bbox X0 Y0 X1 Y1 [--pad 1.5]
  videokit audio VIDEO [--fps 20] [--max-events 12] [--json]
  videokit report VIDEO OUT_DIR [--max-frames 12]
"""
from __future__ import annotations

import argparse
import json


def _dump(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _print_scan(r: dict) -> None:
    print("video: %s" % r.get("video"))
    print("duration %.2fs | sampled %.1f fps | window start %s len %s" % (
        r.get("duration") or 0, r.get("fps") or 0, r.get("start"), r.get("window")))
    if r.get("mode") == "adaptive_budget":
        print("budget-aware: %s dense candidates -> kept %s frames (budget %s, event-energy quantiles) | saved %s%%" % (
            r.get("sampled_frames"), r.get("kept_frames"), r.get("budget_frames"), r.get("saved_pct")))
    else:
        print("sampled %s -> kept %s frames (dHash threshold %s) | saved %s%%" % (
            r.get("sampled_frames"), r.get("kept_frames"), r.get("threshold"), r.get("saved_pct")))
    print("estimated image tokens: %s -> %s" % (r.get("naive_tokens"), r.get("kept_tokens")))
    print("events (t, dh, mad):")
    for e in r.get("events", []):
        print("  t=%6.2fs  dh=%2s  mad=%5s" % (e["t"], e["dh"], e["mad"]))


def cmd_scan(a) -> None:
    from .core import scan, scan_adaptive
    if a.budget_frames is not None:
        r = scan_adaptive(a.video, budget_frames=a.budget_frames, candidate_fps=a.candidate_fps,
                          tokens_per_frame=a.tokens_per_frame, with_audio=a.with_audio,
                          start=a.start, duration=a.duration)
    else:
        r = scan(a.video, fps=a.fps, threshold=a.threshold, tokens_per_frame=a.tokens_per_frame,
                 with_audio=a.with_audio, start=a.start, duration=a.duration)
    if a.sheet:
        from .core import save_sheet
        save_sheet(r, a.sheet)
    if a.json:
        _dump(r)
    else:
        _print_scan(r)


def cmd_revisit(a) -> None:
    from .core import revisit
    r = revisit(a.video, a.t0, a.t1, fps=a.fps, threshold=a.threshold)
    if a.json:
        _dump(r)
    else:
        _print_scan(r)


def cmd_analyze(a) -> None:
    from .pipeline import analyze
    r = analyze(a.video, bbox_norm=a.bbox, scan_fps=a.scan_fps, threshold=a.threshold,
                track_fps=a.track_fps, with_audio=not a.no_audio)
    if a.json:
        _dump(r)
    else:
        print(r["digest"])


def cmd_track(a) -> None:
    from .objects import track_object
    r = track_object(a.video, a.bbox, fps=a.fps, width=a.width)
    good = [x for x in r["rows"] if x.get("ok")]
    if a.json:
        _dump(r)
        return
    print("track: %s | %s frames | hist_corr min=%s mean=%s" % (
        a.video, r.get("frames"), r.get("hist_corr_min"), r.get("hist_corr_mean")))
    step = max(1, (len(good) + a.max_rows - 1) // max(1, a.max_rows))
    for x in good[::step]:
        print("  t=%6.2fs bbox=%s hist_corr=%s speed=%s" % (
            x["t"], x.get("bbox"), x.get("hist_corr"), x.get("speed")))


def cmd_ocr(a) -> None:
    from .ocr import ocr_image, ocr_around
    if a.t is not None:
        if not a.bbox:
            raise SystemExit("videokit ocr: --bbox X0 Y0 X1 Y1 is required with VIDEO + T")
        r = ocr_around(a.image, a.t, a.bbox, pad=a.pad)
        texts = r.get("texts", [])
    else:
        texts = ocr_image(a.image)
    if a.json:
        _dump(texts)
        return
    for x in texts:
        print("%.3f  %s" % (x.get("score", 0), x.get("text", "")))


def cmd_audio(a) -> None:
    from .audio import audio_tokens, audio_highlights
    at = audio_tokens(a.video, fps=a.fps)
    hi = audio_highlights(at["tokens"], max_events=a.max_events)
    out = {"video": at["video"], "token_count": at["count"], "token_seconds": at["token_seconds"],
           "duration": at["duration"], "highlights": hi}
    if a.json:
        _dump(out)
        return
    print("audio tokens: %s (%ss each, %.1f/s), duration %ss, %s highlights" % (
        at["count"], at["token_seconds"], at["fps"], at["duration"], len(hi)))
    for h in hi:
        print("  t=%6.2fs flux=%s db=%s cen=%s" % (h["t"], h["flux"], h["db"], h["cen"]))


def cmd_report(a) -> None:
    from .report import build_report
    r = build_report(a.video, a.out_dir, fps=a.fps, threshold=a.threshold,
                     max_frames=a.max_frames, max_width=a.width)
    _dump(r)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="videokit",
                                 description="Local, token-lean video inspection: frame sampling, dHash dedupe, tracking, OCR, audio features, digests.")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan", help="Sample a video and keep only dHash key frames.")
    p.add_argument("video")
    p.add_argument("--fps", type=float, default=1.0, help="frames sampled per second (default 1)")
    p.add_argument("--threshold", type=int, default=8, help="dHash Hamming threshold 0-64 (default 8)")
    p.add_argument("--budget-frames", type=int, default=None,
                   help="budget-aware mode: dense cheap probe, then keep at most this many frames (event-energy quantiles)")
    p.add_argument("--candidate-fps", type=float, default=4.0,
                   help="dense probe fps for --budget-frames mode (default 4)")
    p.add_argument("--tokens-per-frame", type=int, default=404)
    p.add_argument("--with-audio", action="store_true", help="add an audio-token estimate")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--sheet", default=None, help="write a PNG contact sheet")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("revisit", help="Scan only the [T0, T1] window at a higher fps.")
    p.add_argument("video")
    p.add_argument("t0", type=float)
    p.add_argument("t1", type=float)
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--threshold", type=int, default=8)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_revisit)

    p = sub.add_parser("analyze", help="Scan + object tracking + audio features -> a short text digest.")
    p.add_argument("video")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="normalized bbox of the object on the first frame")
    p.add_argument("--scan-fps", type=float, default=1.0)
    p.add_argument("--threshold", type=int, default=8)
    p.add_argument("--track-fps", type=float, default=10.0)
    p.add_argument("--no-audio", action="store_true", help="skip audio features")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("track", help="Follow one object from a first-frame bbox with OpenCV MIL.")
    p.add_argument("video")
    p.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--max-rows", type=int, default=30)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("ocr", help="Read text from an image, or from a video crop at time T.")
    p.add_argument("image", help="image path (or video path when used with --t/--bbox)")
    p.add_argument("--t", type=float, default=None, help="timestamp in seconds for a video crop")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    p.add_argument("--pad", type=float, default=1.5)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ocr)

    p = sub.add_parser("audio", help="Low-fi audio tokens: 50 ms DSP feature blocks + flux highlights.")
    p.add_argument("video")
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--max-events", type=int, default=12)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_audio)

    p = sub.add_parser("report", help="Write a Markdown + HTML illustrated report with embedded frames.")
    p.add_argument("video")
    p.add_argument("out_dir")
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--threshold", type=int, default=8)
    p.add_argument("--max-frames", type=int, default=12)
    p.add_argument("--width", type=int, default=960)
    p.set_defaults(func=cmd_report)

    return ap


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
