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

Defaults to the last 6 months (`--start`/`--end` in `YYYY-MM-DD`). Resumes automatically by reusing caption files and JPEGs already on disk.

When most thumbnails for a broadcast are missing, the collector requests the Archive's thumbnail ZIP rather than making one request per JPEG. Frames missing from the ZIP, and small gaps on resume, are fetched individually. Both paths use the same filenames and caption alignment.

- **Captions:** `data/raw/captions/<broadcast_id>.jsonl` (`{"id", "start", "end", "text"}`, 1-minute snippets, lowercase, `>>` marks speaker changes).
- **Frames:** downloads every timestamped Archive thumbnail, without keyword filtering or interval sampling, to `data/raw/frames/<broadcast_id>/<seconds>.jpg`. Updates `index.csv` after each broadcast. Pass `--no-frames` for captions only, or explicitly set `--keywords` or `--interval` to collect a subset.
- **Caption alignment:** For each frame, `minute_start` and `minute_end` identify the caption in the same broadcast where `start <= seconds < end`. Both are blank if no caption covers the frame. The optional `keyword` records why a frame was selected in a filtered run, not necessarily what the aligned caption says. Existing index rows are realigned on resume.

## Data

- `data/raw/captions/` — one JSONL file per broadcast with available captions
- `data/raw/frames/` — timestamped JPG thumbnails, indexed in `index.csv`
