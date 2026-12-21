# -*- coding: utf-8 -*-
"""JSON bridge used by the dsh-videokit Host plugin.

Usage: python bridge.py <action> '<json params>'
Prints one JSON object to stdout.
"""
from __future__ import annotations

import json
import sys


def _shape_scan(r):
    return {
        "ok": True,
        "duration": r.get("duration"),
        "fps": r.get("fps"),
        "sampled_frames": r.get("sampled_frames"),
        "kept_frames": r.get("kept_frames"),
        "saved_pct": r.get("saved_pct"),
        "naive_tokens": r.get("naive_tokens"),
        "kept_tokens": r.get("kept_tokens"),
        "events": [{"t": e["t"], "dh": e["dh"], "mad": e["mad"]} for e in r.get("events", [])],
    }


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"ok": False, "error": "action required"}))
        return
    action = sys.argv[1]
    args = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    import videokit  # noqa: F401  (bridge.py sits at the package root with videokit/)
    from videokit import scan, scan_adaptive, revisit, track_object, ocr_image, analyze

    if action == "scan":
        n = int(args.get("tokens_per_frame", 404))
        if args.get("budget_frames") is not None:
            # 0.1.2: budget-aware mode — dense cheap probe + event-energy quantiles.
            r = scan_adaptive(args["video"], budget_frames=int(args["budget_frames"]),
                              candidate_fps=float(args.get("candidate_fps", 4.0)),
                              tokens_per_frame=n, with_audio=bool(args.get("with_audio", False)))
        else:
            r = scan(args["video"], fps=float(args.get("fps", 1.0)),
                     threshold=int(args.get("threshold", 8)),
                     tokens_per_frame=n, with_audio=bool(args.get("with_audio", False)))
        out = _shape_scan(r)
        if r.get("mode"):
            out["mode"] = r.get("mode")
            out["budget_frames"] = r.get("budget_frames")
    elif action == "revisit":
        r = revisit(args["video"], float(args["t0"]), float(args["t1"]),
                    fps=float(args.get("fps", 8.0)), threshold=int(args.get("threshold", 8)))
        out = _shape_scan(r)
        out["start"] = r.get("start")
        out["window"] = r.get("window")
    elif action == "track":
        r = track_object(args["video"], args["bbox"], fps=float(args.get("fps", 10.0)),
                         width=int(args.get("width", 320)))
        good = [x for x in r.get("rows", []) if x.get("ok")]
        limit = max(1, int(args.get("max_rows", 30)))
        step = max(1, (len(good) + limit - 1) // limit)
        rows = [{k: x.get(k) for k in ("t", "bbox", "hist_corr", "speed")} for x in good[::step]]
        out = {"ok": True, "frames": r.get("frames"), "hist_corr_min": r.get("hist_corr_min"),
               "hist_corr_mean": r.get("hist_corr_mean"), "rows": rows,
               "downsampled": step > 1}
    elif action == "ocr":
        if args.get("image"):
            texts = ocr_image(args["image"])
            out = {"ok": True, "texts": [{"text": x["text"], "score": x["score"]} for x in texts]}
        else:
            c = videokit.ocr_around(args["video"], float(args.get("t", 0.0)),
                                    args["bbox"], pad=float(args.get("pad", 1.5)))
            out = {"ok": True, "t": c.get("t"), "size": c.get("size"),
                   "texts": [{"text": x["text"], "score": x["score"]} for x in c.get("texts", [])]}
    elif action == "analyze":
        r = analyze(args["video"], bbox_norm=args.get("bbox"),
                    scan_fps=float(args.get("scan_fps", args.get("fps", 1.0))),
                    threshold=int(args.get("threshold", 8)),
                    track_fps=float(args.get("track_fps", 10.0)),
                    with_audio=bool(args.get("with_audio", True)))
        out = {"ok": True, "digest": r.get("digest"), "duration": r.get("duration"),
               "sampled_frames": r.get("sampled_frames"), "kept_frames": r.get("kept_frames"),
               "saved_pct": r.get("saved_pct"), "naive_tokens": r.get("naive_tokens"),
               "kept_tokens": r.get("kept_tokens")}
    elif action == "audio":
        at = videokit.audio_tokens(args["video"], fps=float(args.get("fps", 20.0)))
        hi = videokit.audio_highlights(at["tokens"], max_events=int(args.get("max_rows", 12)))
        out = {"ok": True, "token_count": at["count"], "token_seconds": at["token_seconds"],
               "duration": at["duration"], "highlights": hi}
    else:
        out = {"ok": False, "error": "unknown action: " + str(action)}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
