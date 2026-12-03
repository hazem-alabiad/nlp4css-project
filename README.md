# nlp4css-project

Collects CNN transcripts and screenshots.

## Setup

```sh
uv sync
```

Both transcript collectors default to the last 6 months, take `--start`/`--end`
(YYYY-MM-DD), and resume from a per-day checkpoint if re-run.

## Internet Archive captions

```sh
uv run collect-transcripts --start 2026-06-01 --end 2026-06-30
```

CNNW closed captions from each broadcast's public TV News Archive page, in one-minute
snippets (~1 h for 6 months). Output: `data/cnn_archive/transcripts/<broadcast_id>.jsonl`:

```json
{"id": "CNNW_20261110_120000_CNN_News_Central", "start": 0, "end": 60, "text": "..."}
```

`start`/`end` are seconds into the broadcast; text is lowercase, `>>` marks a speaker change.

## CNN official transcripts

```sh
uv run collect-cnn-transcripts --start 2026-06-01 --end 2026-06-30
```

Or from Python: `from nlp4css_project.collect_cnn_com_transcripts import collect; collect(start=..., end=...)`.

Speaker-turn transcripts of CNN's ~30 transcribed shows from transcripts.cnn.com (~2–3 min
for 6 months). Output: `data/cnn_com/transcripts/<date>_<show>_<segment>.json`.

## Screenshots

```sh
uv run collect-frames --keywords kalshi "the odds" --interval 30
```

Archive thumbnails every `--interval` seconds around caption minutes mentioning a keyword
(default: "kalshi", "prediction market"). Output: `data/cnn_archive/frames/` plus `index.csv`.

## Data

- `data/cnn_com/transcripts/` — 13,853 JSON files, 2025-12-03 to 2026-12-03 (366 days, continuous)
- `data/cnn_archive/transcripts/` — 900 JSONL files across 40 days (2025-12-02 to 2026-11-04; Kalshi partnership/mentions start 2025-12-02)
- `data/cnn_archive/frames/` — 1,816 JPG thumbnails across 65 broadcasts, indexed in `index.csv`
