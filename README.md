# nlp4css-project

Collects CNNW captions and matching screenshots from the Internet Archive TV News Archive.

## Setup

```sh
uv sync
```

## Collect captions + frames

```sh
uv run collect --start 2023-12-03 --end 2026-12-03
```

Defaults to the last 6 months (`--start`/`--end` in `YYYY-MM-DD`). Resumes automatically by skipping broadcasts already saved on disk.

- **Captions:** `data/cnn_archive/transcripts/<broadcast_id>.jsonl` (`{"id", "start", "end", "text"}`, 1-minute snippets, lowercase, `>>` marks speaker changes).
- **Frames:** for any minute matching `--keywords` (default: `"kalshi"`, `"prediction market"`), saves thumbnails (±30 s, every `--interval` 30 s) to `data/cnn_archive/frames/<broadcast_id>/<seconds>.jpg` and updates `index.csv`. Pass `--no-frames` to skip frames.

## Data

- `data/cnn_archive/transcripts/` — 900 JSONL files across 40 days (2025-12-02 to 2026-11-04; Kalshi partnership/mentions start 2025-12-02)
- `data/cnn_archive/frames/` — 1,816 JPG thumbnails across 65 broadcasts, indexed in `index.csv`
