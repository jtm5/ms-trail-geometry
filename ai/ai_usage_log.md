# AI Usage Log: ms-trail-geometry

This log records every substantive AI-assisted session on the project "Meteor trail geometry".

Required by the HamSCI Generative AI Use Agreement, and by any institutional or funder policy
that applies to this project (see `.claude/rules/ai-governance.md`).

**This log is the source of truth for what AI did on this project.** A disclosure paragraph in a
manuscript, poster, or software release summarizes this log truthfully. Keep it current: an
entry written from memory weeks later is not a record.

## Entry format

```
## [YYYY-MM-DD HH:MM TZ]
- **Tool**: Claude (Anthropic), <exact-model-id>
- **Session Purpose**: What the session set out to accomplish
- **Sections/Files Affected**: Specific files, sections, or documents touched
- **Nature of Contribution**: Draft / Edit / Analysis / Code generation / Research / Scaffolding
- **Human Review Status**: Reviewed and verified / Partially reviewed / Pending review
- **Git Hash**: <filled in after committing>
```

The date and time come from the system clock via `date`, never from an estimate. The `/commit`
command produces this format and appends it in the right order.

---

<!-- Append new entries below this line, newest at the bottom.
     On instantiating a new project from this template, delete every entry below:
     they belong to the template's own development, not to your project.

## [2026-11-28 00:50 UTC]
- **Tool**: Claude (Anthropic), claude-sonnet-5-5
- **Session Purpose**: Adopt the HamSCI `ai_project_template` into this repository, as requested by the owner.
- **Sections/Files Affected**: `CLAUDE.md`, `CITATION.cff`, `.claude/` (commands, hooks, rules, settings, template.json), `.github/ISSUE_TEMPLATE/`, `ai/ai_usage_log.md`, `.gitignore` (template entries appended). README.md and LICENSE kept as the project's own; `docs/GETTING_STARTED.md` not adopted.
- **Nature of Contribution**: Scaffolding. Placeholders filled from the existing README and LICENSE; Tier 2 and 3 of the governance rules removed on the assumption the project is unfunded and volunteer-run.
- **Human Review Status**: Pending review.
- **Git Hash**: see the commit on branch `adopt-ai-project-template`.
