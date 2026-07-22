# Watermark Studio

Desktop app (PySide6) for removing watermarks and unwanted objects from **video** (ProPainter, temporal deep inpainting) and **photos** (LaMa). Local-first, GPU-aware (works on 4GB VRAM), built for a daily video-production workflow: drag & drop → paint mask → clean file in the output folder.

**Status:** pre-implementation. Repo contains the knowledge base and proven CLI prototypes; code starts at roadmap step A1.

## Repo layout (llm-wiki pattern)

```
CLAUDE.md          # schema: how the agent works in this repo (read first)
docs/wiki/         # living knowledge base — maintained by Claude Code
  index.md         #   catalog of all pages
  roadmap.md       #   15 atomic steps, current status
  architecture.md  #   layers, pipelines, VRAM presets
  learnings.md     #   non-obvious lessons from prototyping
  conventions.md   #   code/commit/testing rules
  log.md           #   append-only project log
  decisions/       #   ADRs 0001–0005
raw/               # immutable sources — never edited
  prototypes/      #   working CLI prototypes (pipeline reference)
  research/        #   initial implementation plan
ui/ core/ presets/ tests/   # empty until their roadmap steps
```

## Workflow

Prompts are authored in Claude Web against this wiki; Claude Code implements one roadmap step per session and updates the wiki as part of the step. See `CLAUDE.md`.

## Language

Repo and wiki are in English (agent-facing). Conversations may be in Ukrainian.
