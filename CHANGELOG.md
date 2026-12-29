# Changelog

## 0.1.4 — 2026-12-29

- DSH compatibility metadata updated to `engines.dsh: ^0.4.0-rc.1`
  (current DeepSeek Harness desktop runtime). No functional changes; the
  video/audio inspection code, tool actions and documentation remain as in
  0.1.3. Version metadata aligned to 0.1.4 (`package.json`, `pyproject.toml`,
  `videokit/__init__.py`, README engines references).

## 0.1.3 — 2026-12-26

- Relicensed from MIT to **MITNC-1.1** (MIT + No Capture, `LicenseRef-MITNC-1.1`);
  source-available, not OSI open source. Versions already published under MIT
  (including 0.1.2) remain MIT.
- README (EN + zh-CN): add the declauded badge and a No Claude note (local
  DeepSeek Harness tool; no Claude integration, Anthropic API calls, or Claude
  Code dependency).
- Add a blind VLM answer-quality micro-pilot report (`A_B_pilot_2026-12-22.md`):
  dHash@4fps vs `scan_adaptive` at equal frame counts, 2 clips × 2 questions,
  one `deepseek-flash` answerer per cell. Inconclusive; it exposed a possible
  end-of-clip coverage gap for the energy selector and no reliable ranking.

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
