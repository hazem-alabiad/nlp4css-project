#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "tqdm"]
# ///
"""Download CNNW captions and matching screenshots from the Internet Archive TV News Archive.

For each CNNW broadcast in the date range (UTC):
1. Saves 1-minute closed-caption snippets to data/cnn_archive/transcripts/<id>.jsonl
   (skips broadcasts whose .jsonl file already exists on disk).
2. If any caption minute mentions a keyword (default: "kalshi", "prediction market"),
   downloads public thumbnails (±30 s, thinned to --interval) to
   data/cnn_archive/frames/<id>/<seconds>.jpg and updates frames/index.csv.

Usage:
    uv run collect --start 2023-12-03 --end 2026-12-03
    python src/nlp4css_project/collect.py --start 2023-12-03 --end 2026-12-03
"""

import argparse
import csv
import html
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "https://archive.org"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cnn_archive"
HEADERS = {"User-Agent": "nlp4css-transcript-study/1.0"}
RETRY_CODES = {429, 500, 502, 503, 504}
MARGIN = 30  # seconds of context before and after a matching minute

SNIPPET_RE = re.compile(r'href="/start/(\d+)/end/(\d+)".*?class="snipin[^"]*"[^>]*>(.*?)</div>', re.S)
TAG_RE = re.compile(r"<[^>]+>")
THUMB_RE = re.compile(r"_(\d+)\.jpg$")

_local = threading.local()


def fetch_with_retries(url, **params):
    """GET with a per-thread keep-alive session; backs off on rate limits and server errors."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(HEADERS)
    for attempt in range(6):
        try:
            response = _local.session.get(url, params=params, timeout=60)
            if response.status_code not in RETRY_CODES:
                response.raise_for_status()
                return response
            wait = response.headers.get("Retry-After", "")
        except (requests.ConnectionError, requests.Timeout):
            wait = ""
        if attempt == 5:
            raise OSError(f"Gave up after retries: {url}")
        time.sleep(int(wait) if wait.isdigit() else 2**attempt)


def write_atomic(path, data):
    partial = path.with_name(path.name + ".part")
    if isinstance(data, bytes):
        partial.write_bytes(data)
    else:
        partial.write_text(data)
    partial.replace(path)


def list_broadcasts(start, end):
    """Return sorted CNNW broadcast IDs aired between start and end (inclusive, UTC)."""
    ids, month = [], start.replace(day=1)
    while month <= end:
        result = fetch_with_retries(
            f"{BASE}/advancedsearch.php",
            q=f"identifier:CNNW_{month:%Y%m}*",
            **{"fl[]": "identifier"},
            rows=10000,
            output="json",
        ).json()["response"]
        if len(result["docs"]) < result["numFound"]:
            raise ValueError(f"Search for {month:%Y-%m} returned a partial list")
        for doc in result["docs"]:
            aired = datetime.strptime(doc["identifier"].split("_")[1], "%Y%m%d").date()
            if start <= aired <= end:
                ids.append(doc["identifier"])
        month = (month + timedelta(days=32)).replace(day=1)
    return sorted(ids)


def parse_captions(page):
    minutes, seen = [], set()
    for start, end, text in SNIPPET_RE.findall(page):
        cleaned = " ".join(html.unescape(TAG_RE.sub(" ", text)).split())
        if start not in seen and cleaned:
            seen.add(start)
            minutes.append({"start": int(start), "end": int(end), "text": cleaned})
    return sorted(minutes, key=lambda m: m["start"])


def find_keyword_minutes(jsonl_path, keywords):
    """Return [(start, end, keyword)] for each caption minute mentioning a keyword."""
    hits = []
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        minute = json.loads(line)
        text = minute["text"].lower()
        hit = next((k for k in keywords if k in text), None)
        if hit:
            hits.append((minute["start"], minute["end"], hit))
    return hits


def collect_broadcast_frames(identifier, hits, interval, frames_dir):
    """Download matching thumbnails for one broadcast; returns (rows, failed_count)."""
    files = fetch_with_retries(f"{BASE}/metadata/{identifier}").json().get("files", [])
    thumbs = {
        int(m.group(1)): f["name"]
        for f in files
        if f.get("format") == "Thumbnail" and (m := THUMB_RE.search(f["name"]))
    }
    candidates = {}
    for start, end, keyword in hits:
        for second in thumbs:
            if start - MARGIN <= second < end + MARGIN:
                candidates.setdefault(second, (start, keyword))

    chosen, last = {}, None
    for second in sorted(candidates):
        if last is None or second - last >= interval:
            chosen[second], last = candidates[second], second

    rows, failed = [], 0
    for second, (start, keyword) in chosen.items():
        target = frames_dir / identifier / f"{second:06d}.jpg"
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                content = fetch_with_retries(f"{BASE}/download/{identifier}/{thumbs[second]}").content
                write_atomic(target, content)
            except Exception as exc:
                failed += 1
                print(f"Frame failed ({identifier}/{thumbs[second]}): {exc}")
                continue
        rows.append([identifier, second, start, keyword, str(target.relative_to(frames_dir))])
    return rows, failed


def process_broadcast(identifier, captions_dir, frames_dir, keywords, interval, collect_frames):
    """Download captions if missing, then download matching frames if not yet fetched."""
    caption_path = captions_dir / f"{identifier}.jsonl"
    status = "skipped"
    if not caption_path.is_file():
        minutes = parse_captions(fetch_with_retries(f"{BASE}/details/{identifier}").text)
        if not minutes:
            return "empty", [], 0
        payload = "".join(json.dumps({"id": identifier, **m}, ensure_ascii=False) + "\n" for m in minutes)
        write_atomic(caption_path, payload)
        status = "saved"

    if not collect_frames:
        return status, [], 0

    hits = find_keyword_minutes(caption_path, keywords)
    if not hits or (frames_dir / identifier).is_dir():
        return status, [], 0

    rows, failed = collect_broadcast_frames(identifier, hits, interval, frames_dir)
    return status, rows, failed


def load_index(frames_dir):
    path = frames_dir / "index.csv"
    if not path.is_file():
        return {}
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)
        return {(r[0], int(r[1])): [r[0], int(r[1]), int(r[2]), r[3], r[4]] for r in reader if len(r) >= 5}


def write_index(by_key, frames_dir):
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(by_key.values(), key=lambda r: (r[0], int(r[1])))
    tmp = frames_dir / "index.csv.tmp"
    with tmp.open("w", newline="") as stream:
        csv.writer(stream).writerows([["broadcast_id", "seconds", "minute_start", "keyword", "file"], *rows])
    tmp.replace(frames_dir / "index.csv")


def main():
    today = datetime.now(UTC).date()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=today - timedelta(days=183))
    parser.add_argument("--end", type=date.fromisoformat, default=today)
    parser.add_argument("--workers", type=int, default=4, help="Parallel broadcasts (default: 4)")
    parser.add_argument("--captions-dir", type=Path, default=DATA_DIR / "transcripts")
    parser.add_argument("--frames-dir", type=Path, default=DATA_DIR / "frames")
    parser.add_argument("--keywords", nargs="+", default=["kalshi", "prediction market"])
    parser.add_argument("--interval", type=int, default=30, help="Seconds between frames (default: 30)")
    parser.add_argument("--no-frames", action="store_true", help="Only download captions")
    args = parser.parse_args()

    start, end = args.start, args.end
    if start > end:
        parser.error("--start must not be after --end")

    args.captions_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_frames:
        args.frames_dir.mkdir(parents=True, exist_ok=True)
    for leftover in list(args.captions_dir.glob("*.part")) + list(args.frames_dir.glob("*/*.part")):
        leftover.unlink()

    print(f"Listing broadcasts {start} .. {end}...", flush=True)
    ids = list_broadcasts(start, end)
    todo = [
        i for i in ids
        if not (args.captions_dir / f"{i}.jsonl").is_file()
        or (not args.no_frames and not (args.frames_dir / i).is_dir())
    ]
    print(f"{len(ids)} broadcasts ({start} .. {end}); {len(ids) - len(todo)} already on disk, fetching {len(todo)}", flush=True)

    keywords = [k.lower() for k in args.keywords]
    by_key = load_index(args.frames_dir) if not args.no_frames else {}
    saved = empty = failed = frame_failed = 0

    with ThreadPoolExecutor(args.workers) as pool, tqdm(total=len(todo), unit="show") as bar:
        jobs = {
            pool.submit(
                process_broadcast, i, args.captions_dir, args.frames_dir, keywords, args.interval, not args.no_frames
            ): i
            for i in todo
        }
        for job in as_completed(jobs):
            try:
                status, rows, n_fail = job.result()
                if status == "saved":
                    saved += 1
                elif status == "empty":
                    empty += 1
                frame_failed += n_fail
                for r in rows:
                    by_key[(r[0], int(r[1]))] = r
            except Exception as exc:
                failed += 1
                print(f"Failed {jobs[job]}: {exc}")
            bar.update()
            bar.set_postfix(saved=saved, empty=empty, failed=failed, frames=len(by_key), refresh=False)

    if not args.no_frames and by_key:
        write_index(by_key, args.frames_dir)
    print(f"Done: saved {saved} | empty {empty} | failed {failed} | frames indexed {len(by_key)} (frame failures {frame_failed})")


if __name__ == "__main__":
    main()
