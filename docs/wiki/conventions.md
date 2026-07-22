# Conventions

## Session workflow (Claude Web ↔ Claude Code)
- Anton authors step prompts in Claude Web against this wiki; Claude Code implements in this repo.
- One roadmap step per session/commit. No bundling, no jumping ahead.
- Claude Code starts every session by reading `index.md` → `roadmap.md` → pages relevant to the step.
- After the step: update roadmap checkbox, append log.md entry, update touched wiki pages. This is part of the step, not optional.

## Code
- Python 3.12, PEP 8, type hints on public functions, docstrings on modules and non-trivial functions.
- `core/` imports no Qt. `ui/` contains all Qt. Engines conform to `core/engines/base.py`.
- Heavy work in QThread workers only; UI thread never blocks.
- Subprocesses: `sys.executable` for Python children, stderr captured, cancellation supported, temp dirs always cleaned (finally blocks).
- Errors shown to the user are human sentences with a suggested action, not tracebacks (tracebacks go to the log panel).

## Commits
- Format: `<stage><step>: <imperative summary>` — e.g. `B6: add ProPainterEngine with VRAM presets`.
- Wiki-only changes: `wiki: <summary>`.
- Fixes within a done step: `fix(<step>): <summary>` + learnings.md entry if the cause was non-obvious.

## Testing
- `core/` tested standalone (pytest), no Qt required.
- Smoke set lives in `tests/fixtures/` (short watermarked clip, long clip, photo) — added at step B5.
- Every engine gets a CLI smoke test runnable without the UI.
