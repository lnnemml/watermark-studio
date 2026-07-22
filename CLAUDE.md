# CLAUDE.md — Watermark Studio

Desktop app (PySide6) for removing watermarks and unwanted objects from video (ProPainter) and photos (LaMa). Solo project, developed via Claude Web (planning/prompting) + Claude Code (implementation).

## Knowledge system (llm-wiki pattern)

This repo follows the three-layer llm-wiki pattern:

1. **`raw/`** — immutable sources. CLI prototypes, research docs, external references. **Never edit anything in `raw/`.** Read from it, cite it, but do not modify.
2. **`docs/wiki/`** — the living knowledge base. You (Claude Code) own and maintain this layer entirely. Update it as part of your work, not as an afterthought.
3. **`CLAUDE.md`** (this file) — the schema. Conventions, workflows, and rules. Co-evolves with the project; propose changes when a convention proves wrong.

## Wiki maintenance rules

- **After every implemented step:** append an entry to `docs/wiki/log.md` (format below), tick the step in `docs/wiki/roadmap.md`, and update any affected wiki pages (architecture, learnings, conventions).
- **When you hit a non-obvious problem and solve it:** record it in `docs/wiki/learnings.md`. This file is the project's accumulated debugging wisdom — the prototypes already seeded it with hard-won lessons; keep the quality bar.
- **When an architectural choice is made or reversed:** write an ADR in `docs/wiki/decisions/` (numbered, one page, context → decision → consequences). Never silently contradict an existing ADR — supersede it explicitly.
- **`docs/wiki/index.md`** is the catalog: every wiki page listed with a one-line summary. Update it whenever you add or significantly change a page.
- **Read before writing:** at the start of a session, read `index.md`, then `roadmap.md`, then the pages relevant to the current step. Do not re-derive knowledge that is already in the wiki.

### log.md entry format

```
## [YYYY-MM-DD] <type> | <short title>
<type> ∈ {step, fix, decision, lint, note}
2–5 lines: what was done, what changed, links to files/ADRs.
```

Parseable with `grep "^## \[" docs/wiki/log.md | tail -5`.

## Implementation workflow

- Steps come from `docs/wiki/roadmap.md` (15 atomic steps, A–E stages). One step = one focused commit.
- Anton (the human) directs which step to do next via prompts authored in Claude Web. Do not jump ahead or bundle steps.
- The full technical plan lives in `raw/research/initial-plan.md`; the wiki pages are the living, updateable derivative of it. If plan and wiki disagree, the wiki wins (and note the divergence in log.md).
- CLI prototypes in `raw/prototypes/` are the reference implementation for the core pipeline (mean-frame mask building, crop planning, ProPainter invocation, masked compositing). Port logic from them; do not import them.

## Code conventions

- Python 3.12, PEP 8, type hints on public functions.
- `core/` must not import Qt. It is tested standalone; UI talks to it via signals/slots wrappers in `ui/`.
- Engines implement `core/engines/base.py` interface: `process(media_path, mask, options, progress_cb, cancel_event) -> result_path`.
- Long-running work only in QThread workers, never the UI thread.
- All subprocess calls (ffmpeg, ProPainter): capture stderr, surface human-readable errors, always support cancellation.
- VRAM safety is a feature, not an option: every GPU codepath must respect the active VRAM preset (see `docs/wiki/architecture.md`).
- Commit messages: `<stage><step>: <imperative summary>` e.g. `A2: add DropZone with media probing`.

## Hard constraints (do not violate)

- `raw/` is read-only.
- No implementation before its step is reached in the roadmap.
- ProPainter is invoked as a subprocess against a cloned repo (path from settings), never vendored into this codebase.
- Temp artifacts go to a managed temp dir and are always cleaned up, including on cancel/error.
