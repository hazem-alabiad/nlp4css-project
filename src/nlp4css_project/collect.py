#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["requests", "tqdm"]
# ///
"""Download CNNW captions and matching screenshots from the Internet Archive TV News Archive.

For each CNNW broadcast in the date range (UTC):
1. Saves 1-minute closed-caption snippets to data/raw/captions/<id>.jsonl
   (skips broadcasts whose .jsonl file already exists on disk).
2. Downloads all timestamped Archive thumbnails to data/raw/frames/<id>/<seconds>.jpg
   and indexes them in frames/index.csv, even for broadcasts without captions.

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
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryFile
from urllib.parse import quote

import requests
from tqdm import tqdm

BASE = "https://archive.org"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
HEADERS = {"User-Agent": "nlp4css-caption-study/1.0"}
RETRY_CODES = {429, 500, 502, 503, 504}
MARGIN = 30  # seconds of context before and after a matching minute
INDEX_FIELDS = ["broadcast_id", "seconds", "minute_start", "keyword", "file", "minute_end"]

SNIPPET_RE = re.compile(r'href="/start/(\d+)/end/(\d+)".*?class="snipin[^"]*"[^>]*>(.*?)</div>', re.S)
TAG_RE = re.compile(r"<[^>]+>")
THUMB_RE = re.compile(r"_(\d+)\.jpg$")

_local = threading.local()


def fetch_with_retries(url, *, stream=False, **params):
    """GET with a per-thread keep-alive session; backs off on rate limits and server errors."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(HEADERS)
    for attempt in range(6):
        try:
            response = _local.session.get(url, params=params, timeout=60, stream=stream)
            if response.status_code not in RETRY_CODES:
                response.raise_for_status()
                return response
            wait = response.headers.get("Retry-After", "")
            response.close()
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


def read_minutes(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return sorted((json.loads(line) for line in stream if line.strip()), key=lambda m: m["start"])


def caption_bounds(minutes, second):
    for minute in reversed(minutes):
        if minute["start"] <= second < minute["end"]:
            return minute["start"], minute["end"]
    return "", ""


def save_thumbnail(path, content):
    if not content.startswith(b"\xff\xd8") or not content.endswith(b"\xff\xd9"):
        raise ValueError("Invalid JPEG")
    write_atomic(path, content)


def download_thumbnail_bundle(identifier, missing, folder):
    """Fetch the Archive's thumbnail-only ZIP; never extract paths supplied by the ZIP."""
    url = f"{BASE}/compress/{identifier}/formats=THUMBNAIL&file=/{identifier}.zip"
    with TemporaryFile() as tmp:
        with fetch_with_retries(url, stream=True) as response:
            for chunk in response.iter_content(256 * 1024):
                tmp.write(chunk)
        with zipfile.ZipFile(tmp) as archive:
            members = set(archive.namelist())
            for second, name in missing.items():
                if name in members:
                    save_thumbnail(folder / f"{second:06d}.jpg", archive.read(name))


def collect_broadcast_frames(identifier, minutes, keywords, interval, frames_dir):
    """Download matching thumbnails for one broadcast; returns (rows, failed_count)."""
    metadata = fetch_with_retries(f"{BASE}/metadata/{identifier}").json()
    files = metadata["files"]
    thumbs = {
        int(m.group(1)): f["name"]
        for f in files
        if f.get("format") == "Thumbnail" and (m := THUMB_RE.search(f["name"]))
    }
    candidates = dict.fromkeys(thumbs, "") if not keywords else {}
    if keywords:
        for minute in minutes:
            text = minute["text"].lower()
            keyword = next((k for k in keywords if k in text), None)
            if keyword:
                for second in thumbs:
                    if minute["start"] - MARGIN <= second < minute["end"] + MARGIN:
                        candidates.setdefault(second, keyword)

    chosen, last = {}, None
    for second in sorted(candidates):
        if last is None or second - last >= interval:
            chosen[second], last = candidates[second], second

    folder = frames_dir / identifier
    missing = {s: thumbs[s] for s in chosen if not (folder / f"{s:06d}.jpg").is_file()}
    if missing:
        folder.mkdir(parents=True, exist_ok=True)
    # Avoid downloading a whole ZIP for a few missing or keyword-selected frames.
    if len(missing) >= 8 and len(missing) * 2 >= len(thumbs):
        try:
            download_thumbnail_bundle(identifier, missing, folder)
        except (OSError, EOFError, ValueError, zipfile.BadZipFile) as exc:
            print(f"Thumbnail bundle unavailable ({identifier}); resuming individual files: {exc}")

    canonical = f"{BASE}/download/{identifier}"
    server, directory = metadata.get("server") or "", metadata.get("dir") or ""
    source = canonical
    if re.fullmatch(r"[a-zA-Z0-9.-]+\.archive\.org", server) and directory.endswith(f"/items/{identifier}"):
        source = f"https://{server}{directory}"
    rows, failed = [], 0
    for second, keyword in chosen.items():
        target = folder / f"{second:06d}.jpg"
        if not target.is_file():
            try:
                name = quote(thumbs[second])
                try:
                    save_thumbnail(target, fetch_with_retries(f"{source}/{name}").content)
                except (OSError, ValueError):
                    if source == canonical:
                        raise
                    source = canonical
                    save_thumbnail(target, fetch_with_retries(f"{source}/{name}").content)
            except Exception as exc:
                failed += 1
                print(f"Frame failed ({identifier}/{thumbs[second]}): {exc}")
                continue
        start, end = caption_bounds(minutes, second)
        rows.append([identifier, second, start, keyword, str(target.relative_to(frames_dir)), end])
    return rows, failed


def process_broadcast(identifier, captions_dir, frames_dir, keywords, interval, collect_frames):
    """Download captions if missing, then download matching frames if not yet fetched."""
    caption_path = captions_dir / f"{identifier}.jsonl"
    status = "skipped"
    if not caption_path.is_file():
        try:
            minutes = parse_captions(fetch_with_retries(f"{BASE}/details/{identifier}").text)
        except OSError as exc:
            print(f"Caption fetch failed ({identifier}): {exc}", flush=True)
            minutes = []
            status = "failed"
        if minutes:
            payload = "".join(json.dumps({"id": identifier, **m}, ensure_ascii=False) + "\n" for m in minutes)
            write_atomic(caption_path, payload)
            status = "saved"
        elif status != "failed":
            status = "empty"

    if not collect_frames:
        return status, [], 0

    rows, failed = collect_broadcast_frames(identifier, read_minutes(caption_path), keywords, interval, frames_dir)
    return status, rows, failed


def sync_index(index_path, captions_dir):
    """Refresh caption joins on saved rows before appending, including legacy keyword rows."""
    indexed = {}
    if not index_path.exists():
        return indexed
    minutes_for = lru_cache(maxsize=8)(lambda identifier: read_minutes(captions_dir / f"{identifier}.jsonl"))
    tmp = index_path.with_suffix(".csv.tmp")
    with index_path.open(newline="") as src, tmp.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        for row in csv.DictReader(src):
            identifier, second = row["broadcast_id"], int(row["seconds"])
            if not (index_path.parent / row["file"]).is_file():
                continue
            known = indexed.setdefault(identifier, set())
            if second not in known:
                row["minute_start"], row["minute_end"] = caption_bounds(minutes_for(identifier), second)
                writer.writerow(row)
                known.add(second)
    tmp.replace(index_path)
    return indexed


def main():
    today = datetime.now(UTC).date()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=today - timedelta(days=183))
    parser.add_argument("--end", type=date.fromisoformat, default=today)
    parser.add_argument("--workers", type=int, default=4, help="Parallel broadcasts (default: 4)")
    parser.add_argument("--newest-first", action="store_true", help="Schedule the newest broadcasts first")
    parser.add_argument("--captions-dir", type=Path, default=DATA_DIR / "captions")
    parser.add_argument("--frames-dir", type=Path, default=DATA_DIR / "frames")
    parser.add_argument("--keywords", nargs="+", help="Optional: restrict frames to keyword windows")
    parser.add_argument("--interval", type=int, default=0, help="Minimum seconds between frames (default: no thinning)")
    parser.add_argument("--no-frames", action="store_true", help="Only download captions")
    args = parser.parse_args()

    start, end = args.start, args.end
    if start > end:
        parser.error("--start must not be after --end")

    args.captions_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_frames:
        args.frames_dir.mkdir(parents=True, exist_ok=True)

    print(f"Listing broadcasts {start} .. {end}...", flush=True)
    ids = list_broadcasts(start, end)
    if args.newest_first:
        ids.reverse()
    todo = [
        i for i in ids
        if not args.no_frames or not (args.captions_dir / f"{i}.jsonl").is_file()
    ]
    print(f"{len(ids)} broadcasts ({start} .. {end}); {len(ids) - len(todo)} already on disk, fetching {len(todo)}", flush=True)

    keywords = [k.lower() for k in (args.keywords or [])]
    index_path = args.frames_dir / "index.csv"
    indexed = {} if args.no_frames else sync_index(index_path, args.captions_dir)
    frame_count = sum(map(len, indexed.values()))
    saved = empty = failed = frame_failed = 0

    with ThreadPoolExecutor(args.workers) as pool, tqdm(total=len(todo), unit="show") as bar:
        jobs = {
            pool.submit(
                process_broadcast, i, args.captions_dir, args.frames_dir, keywords, args.interval, not args.no_frames
            ): i
            for i in todo
        }
        for completed, job in enumerate(as_completed(jobs), 1):
            try:
                status, rows, n_fail = job.result()
                if status == "saved":
                    saved += 1
                elif status == "empty":
                    empty += 1
                elif status == "failed":
                    failed += 1
                frame_failed += n_fail
                known = indexed.setdefault(jobs[job], set())
                additions = [r for r in rows if r[1] not in known]
                if additions:
                    with index_path.open("a", newline="") as stream:
                        writer = csv.writer(stream)
                        if stream.tell() == 0:
                            writer.writerow(INDEX_FIELDS)
                        writer.writerows(additions)
                    known.update(r[1] for r in additions)
                    frame_count += len(additions)
            except Exception as exc:
                failed += 1
                print(f"Failed {jobs[job]}: {exc}")
            bar.update()
            bar.set_postfix(saved=saved, empty=empty, failed=failed, frames=frame_count, refresh=False)
            if bar.disable and (completed == 1 or completed % 25 == 0):
                print(f"Processed {completed}/{len(todo)} broadcasts; {frame_count} frames indexed; "
                      f"{failed} broadcast errors, {frame_failed} frame errors", flush=True)

    if saved and not args.no_frames:
        # Previously unmatched frames may now have newly available captions.
        sync_index(index_path, args.captions_dir)
    print(f"Done: saved {saved} | empty {empty} | failed {failed} | frames indexed {frame_count} (frame failures {frame_failed})")


if __name__ == "__main__":
    main()
