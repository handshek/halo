# Sources

## PartiPrompts (all eval prompts; most train prompts)

- Repo: https://github.com/google-research/parti (Google Research)
- File: `PartiPrompts.tsv` (columns: Prompt, Category, Challenge, Note; 1,632 rows)
- Pinned commit: `5a657978134374ce28973948331b319adef164bd` (latest on `main` when fetched, 2026-12-13, via unauthenticated GitHub API)
- Download URL: https://raw.githubusercontent.com/google-research/parti/5a657978134374ce28973948331b319adef164bd/PartiPrompts.tsv
- Local copy: `prompts/raw/PartiPrompts.tsv` (sha256 `fab29e41bb512a169b56acab4cf2a41dcb675e285df2efcde6640c7dd3c440eb`)
- Licence: Apache License 2.0 (copy of the repo's LICENSE in `prompts/raw/LICENSE`)
- Prompts are human-written; used verbatim (whitespace collapsed only). `source: "parti"`.

## Template prompts (train only)

- `source: "template:v1"`: mechanical combinations `{subject} {setting} {time}` from the small
  generic word lists in `prompts/build_prompts.py` (`T_SUBJECTS`, `T_SETTINGS`, `T_TIMES`),
  covering landscapes, cities, seasons and fantasy. Never used in eval.
