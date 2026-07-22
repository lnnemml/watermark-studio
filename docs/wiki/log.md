# Log — append-only

## [2026-07-13] note | Project initialized
Repo skeleton created: llm-wiki structure (raw/ + docs/wiki/ + CLAUDE.md schema), empty code dirs (ui/, core/, presets/, tests/). CLI prototypes and initial plan filed into raw/ as immutable sources. Five ADRs recorded from prototyping phase. No implementation yet — next action is roadmap step A1.

## [2026-07-22] step | A1 project scaffold
Added entry point `app.py` (QApplication → empty `MainWindow`, 900×600 min, title "Watermark Studio"), `ui/main_window.py`, and `requirements.txt` (PySide6/opencv-headless/numpy only). Added top-level `config.py`: JSON settings in `~/.config/watermark-studio/settings.json` with load/save/get/set, first-run defaults, and the fixed VRAM presets table (`4gb_safe`/`8gb_plus`/`cpu_only`) from architecture.md. Wired package `__init__.py` files for `core/`, `core/engines/`, `ui/`; removed their `.gitkeep`s. config.py smoke-tested standalone; UI modules byte-compiled (PySide6 not installed in this env, GUI not launched).
