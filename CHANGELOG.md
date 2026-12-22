# Changelog

## Unreleased

- README (EN + zh-CN): add the declauded badge and a No Claude note (local
  DeepSeek Harness tool; no Claude integration, Anthropic API calls, or Claude
  Code dependency).

## 0.1.2 — 2026-12-21

- Added `videokit.scan_adaptive(video, budget_frames=12, candidate_fps=4.0)`:
  budget-aware two-level scan (dense cheap low-res probe → local change-energy
  scoring → energy-weighted stratified quantile selection; first frame always
  kept). Training-free, local-only; no model calls.
- CLI: `videokit scan VIDEO --budget-frames N [--candidate-fps 4]`.
- DSH tool `videokit` action `scan` now accepts `budget_frames` / `candidate_fps`.
- README (EN + zh-CN): method, paper motivation, small local sanity numbers and
  explicit caveats (heuristic approximation; no VLM answer-accuracy A/B yet).
- Version metadata aligned to 0.1.2 (`package.json`, `pyproject.toml`, `__init__.py`).

## 0.1.1

- Audio module, English standalone CLI, `pyproject.toml` (astra-videokit), locale,
  package 0.1.1 (see git history for details).
