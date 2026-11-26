# Handoff: circus redesign of the Qt operator dashboard (2026-11-26)

State: built, NOT committed, on `main` (local working tree). Chat stopped at the 400k context hold.

## MY REMAINING TASKS
- [x] Run `.venv\Scripts\python.exe -m unittest discover -s tests`; it must be OK after the last qt_stage.py caching rewrite (was 271 OK just before it). Done: 271 OK.
- [x] Update README: circus dashboard, playful labels, Calm the Circus toggle, `assets/fonts` OFL licences.
- [x] When the owner says "commit": commit on branch `feat/circus-dashboard` and push.
- Note: a calmer "refined" variant was built and then reverted at the owner's request; this commit is the original circus design.

## Context
- New `scripts/qt_circus.py` (tokens, bundled Rye + DM Serif Display fonts, cached Layer, bulb/heart sprites, TicketButton, PaperCard, LoveOMeter, reduced-motion check).
- New `scripts/qt_stage.py` (MarqueeHeader, StageView with curtains and gold frames, AlertBanner with Dismiss and DAMAGE #n stamp, message decks).
- `scripts/qt_operator.py` rewritten to the circus layout; same keys, bridge, worker thread, `run_qt_operator` signature.
- `scripts/qt_bridge.py`: `BridgeView.started_at`, `confirmations` (backend confirmation events, counted once).
- New `tests/test_qt_circus.py` (6 tests).
- Perf, offscreen fake camera, loop p50/p95: pipeline only 35.6/39.8 ms; old dashboard 38.9/64.5; circus 37.9/70.2 animated, 36.6/62.4 calm.
- Limits: reference images were never attached; no sound or mascot; only 3 real presets, so no "Unbothered".
