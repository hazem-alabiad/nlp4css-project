"""Download TV News Archive screenshots around caption mentions of Kalshi.

Searches the saved transcripts (see collect_archive_captions) for keywords, then downloads
one of the archive's public thumbnails every 30 s (--interval) during each matching
minute, ±30 s:

    data/cnn_archive/frames/<broadcast_id>/<seconds>.jpg
    data/cnn_archive/frames/index.csv   broadcast_id, seconds, minute_start, keyword, file

Usage:
    uv run collect-frames
    uv run collect-frames --keywords kalshi "prediction market" "the odds"

The archive has a thumbnail every 30 s before May 2026 and every 5 s since; --interval
keeps at most one per interval. Frames already saved are skipped, so the command can be
re-run after downloading more transcripts.
"""

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from nlp4css_project.collect_archive_captions import BASE, fetch_with_retries
from nlp4css_project.collect_archive_captions import OUTPUT as TRANSCRIPTS

OUTPUT = TRANSCRIPTS.parent / "frames"
MARGIN = 30  # seconds of context before and after a matching minute


def find_keyword_minutes(path, keywords):
    """(minute_start, minute_end, keyword) for each transcript minute naming a keyword."""
    found = []
    for line in path.read_text().splitlines():
        minute = json.loads(line)
        text = minute["text"].lower()
        hit = next((k for k in keywords if k in text), None)
        if hit:
            found.append((minute["start"], minute["end"], hit))
    return found


def list_broadcast_thumbnails(identifier):
    """{seconds: file name} for the broadcast's public thumbnails."""
    files = fetch_with_retries(f"{BASE}/metadata/{identifier}").json().get("files", [])
    return {int(m.group(1)): f["name"] for f in files if f.get("format") == "Thumbnail"
            and (m := re.search(r"_(\d+)\.jpg$", f["name"]))}


def download_frame(identifier, name, target):
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(fetch_with_retries(f"{BASE}/download/{identifier}/{name}").content)
        partial.replace(target)


def select_broadcast_frames(identifier, thumbs, minute_hits, interval, output):
    """Return [(row, thumb_name, target_path)] thinned to one frame per interval."""
    candidates = {}
    for start, end, keyword in minute_hits:
        for second in thumbs:
            if start - MARGIN <= second < end + MARGIN:
                candidates.setdefault(second, (start, keyword))
    chosen, last = {}, None
    for second in sorted(candidates):  # thin to one frame per interval
        if last is None or second - last >= interval:
            chosen[second], last = candidates[second], second
    items = []
    for second, (start, keyword) in chosen.items():
        target = output / identifier / f"{second:06d}.jpg"
        row = [identifier, second, start, keyword, str(target.relative_to(output))]
        items.append((row, thumbs[second], target))
    return items


def collect_broadcast_frames(identifier, minute_hits, interval=30, output=OUTPUT):
    """Download matching frames for a single broadcast; returns (rows, failed_count)."""
    thumbs = list_broadcast_thumbnails(identifier)
    items = select_broadcast_frames(identifier, thumbs, minute_hits, interval, output)
    failed = 0
    for _, thumb_name, target in items:
        try:
            download_frame(identifier, thumb_name, target)
        except Exception as exc:
            failed += 1
            print(f"Download failed ({identifier}/{thumb_name}): {exc}")
    return [row for row, _, _ in items], failed


def write_index(rows, output):
    """Write frames/index.csv atomically, sorted by broadcast_id and seconds."""
    output.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(rows, key=lambda r: (r[0], int(r[1])))
    lines = [["broadcast_id", "seconds", "minute_start", "keyword", "file"], *sorted_rows]
    tmp = output / "index.csv.tmp"
    with tmp.open("w", newline="") as stream:
        csv.writer(stream).writerows(lines)
    tmp.replace(output / "index.csv")


def load_index(output):
    """Load existing rows from frames/index.csv if present."""
    path = output / "index.csv"
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)  # skip header
        return [[r[0], int(r[1]), int(r[2]), r[3], r[4]] for r in reader if len(r) >= 5]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keywords", nargs="+", default=["kalshi", "prediction market"],
                        help="Case-insensitive caption keywords (default: kalshi, prediction market)")
    parser.add_argument("--interval", type=int, default=30,
                        help="Seconds between saved frames (default: 30)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    keywords = [k.lower() for k in args.keywords]

    hits = {p.stem: m for p in sorted(TRANSCRIPTS.glob("*.jsonl")) if (m := find_keyword_minutes(p, keywords))}
    print(f"{sum(map(len, hits.values()))} matching minutes in {len(hits)} broadcasts", flush=True)

    rows, jobs = [], []
    with ThreadPoolExecutor(args.workers) as pool:
        listed = {pool.submit(list_broadcast_thumbnails, i): i for i in hits}
        for job in tqdm(as_completed(listed), total=len(listed), desc="Listing", unit="show"):
            identifier = listed[job]
            try:
                thumbs = job.result()
            except Exception as exc:
                print(f"Could not list {identifier}: {exc}")
                continue
            for row, thumb_name, target in select_broadcast_frames(
                identifier, thumbs, hits[identifier], args.interval, args.output
            ):
                rows.append(row)
                jobs.append((identifier, thumb_name, target))

        failed = 0
        futures = [pool.submit(download_frame, *j) for j in jobs]
        for job in tqdm(as_completed(futures), total=len(futures), desc="Frames", unit="img"):
            try:
                job.result()
            except Exception as exc:
                failed += 1
                print(f"Download failed: {exc}")

    write_index(rows, args.output)
    print(f"{len(rows) - failed} frames in {args.output} | failed {failed}"
          + (" (re-run to retry)" if failed else ""))


if __name__ == "__main__":
    main()
