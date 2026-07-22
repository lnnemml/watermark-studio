# ADR-0001: PySide6 desktop app over web UI (Gradio)

**Date:** 2026-07-13 · **Status:** accepted

## Context
The tool is a daily production instrument for one user on Linux Mint. Needs: drag&drop, precise brush mask editing with zoom/pan, video timeline scrubbing, native file system access, background jobs with cancel. Existing pipeline code is Python (OpenCV/ffmpeg/subprocess).

## Decision
PySide6 (Qt 6). Gradio was considered (faster to build, brush editor built-in) but gives weaker control over canvas interactions, timeline scrubbing, and local file workflows.

## Consequences
- More UI code than Gradio, offset by full UX control.
- Hard rule: core/ stays Qt-free so the pipeline remains testable standalone.
- If a quick remote/web access need ever appears, a thin Gradio wrapper over core/ is possible without rework.
