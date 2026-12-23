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
     they belong to the template's own development, not to your project. -->

## [2026-11-28 00:50 UTC]
- **Tool**: Claude (Anthropic), claude-sonnet-5-5
- **Session Purpose**: Adopt the HamSCI `ai_project_template` into this repository, as requested by the owner.
- **Sections/Files Affected**: `CLAUDE.md`, `CITATION.cff`, `.claude/` (commands, hooks, rules, settings, template.json), `.github/ISSUE_TEMPLATE/`, `ai/ai_usage_log.md`, `.gitignore` (template entries appended). README.md and LICENSE kept as the project's own; `docs/GETTING_STARTED.md` not adopted.
- **Nature of Contribution**: Scaffolding. Placeholders filled from the existing README and LICENSE; Tier 2 and 3 of the governance rules removed on the assumption the project is unfunded and volunteer-run.
- **Human Review Status**: Pending review.
- **Git Hash**: ec31ce5.

## [2026-11-28 11:50 EST]
- **Tool**: Claude (Anthropic), claude-sonnet-5-5
- **Session Purpose**: Follow-up to the template adoption. Reviewed the repo after moving it to the correctly spelled folder, rebuilt the venv and Jupyter kernel, and reviewed the owner's fixes to the AI log, CITATION.cff and CLAUDE.md.
- **Sections/Files Affected**: `ai/ai_usage_log.md` (owner's fixes: closed the HTML comment, filled in the git hash), `CITATION.cff` (owner added ORCID), `CLAUDE.md` (owner filled in collaborators and working group). No code or notebook changes; notebook save-noise was discarded.
- **Nature of Contribution**: Analysis and review. The file edits in this commit were written by the owner; Claude found the log issues, rebuilt the venv outside git, and ran the checks.
- **Human Review Status**: Reviewed and verified (by the owner), includingok callsign verification.
- **Git Hash**: 7f04720 (PR jtm5/ms-trail-geometry#1)

## [2026-12-22 19:37 EST]
- **Tool**: Claude (Anthropic), claude-sonnet-5-5
- **Session Purpose**: Add a disclaimer to the Step 6c (polarization and trail aspect) introduction of the notebook, at the owner's direction: daytime Faraday rotation makes modelling polarization effects false precision. Code left unchanged.
- **Sections/Files Affected**: `meteor_detect_demo.ipynb` (Step 6c introduction cell only)
- **Nature of Contribution**: Edit (draft wording of the disclaimer, from the owner's description)
- **Human Review Status**: Pending review
- **Git Hash**: 40b3ed2 (PR jtm5/ms-trail-geometry#2)
