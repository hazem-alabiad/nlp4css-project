"""Download per-minute CNN (CNNW) transcripts from the Internet Archive TV News Archive.

The archive's caption files (.srt/.txt) are access-restricted, but each broadcast's
public details page shows its closed captions as one-minute snippets. This lists the
broadcasts aired in a date range (UTC) and saves each one's snippets as JSONL:

    data/cnn_archive/transcripts/<broadcast_id>.jsonl   {"id", "start", "end", "text"}

Usage:
    uv run collect-transcripts                                   # last 6 months
    uv run collect-transcripts --start 2026-06-01 --end 2026-06-30

Broadcasts are fetched one air day (UTC) at a time. After each day is fully saved it is
recorded in transcripts/_checkpoint.json. A re-run resumes from that checkpoint: it skips
the days already done, except the last one, which it downloads again (as well as any day
that was interrupted or had failures), in case the run stopped part-way through it.
Expect about 1.2 broadcasts/s (archive.org's limit): 6 months (~4,300 shows) takes ~1 hour.
"""

import argparse
import html
import json
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "https://archive.org"
OUTPUT = Path(__file__).resolve().parents[2] / "data" / "cnn_archive" / "transcripts"
HEADERS = {"User-Agent": "nlp4css-transcript-study/1.0"}
RETRY = {429, 500, 502, 503, 504}

# One block per minute: a link to /start/S/end/E, then the caption text.
SNIPPET = re.compile(r'href="/start/(\d+)/end/(\d+)".*?class="snipin[^"]*"[^>]*>(.*?)</div>', re.S)
TAG = re.compile(r"<[^>]+>")
CHECKPOINT = "_checkpoint.json"

_local = threading.local()


def fetch_with_retries(url, **params):
    """GET with a per-thread keep-alive session; backs off on rate limits and server errors."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(HEADERS)
    for attempt in range(6):
        try:
            response = _local.session.get(url, params=params, timeout=60)
            if response.status_code not in RETRY:
                response.raise_for_status()
                return response
            wait = response.headers.get("Retry-After", "")
        except (requests.ConnectionError, requests.Timeout):
            wait = ""
        if attempt == 5:
            raise OSError(f"Gave up after retries: {url}")
        time.sleep(int(wait) if wait.isdigit() else 2 ** attempt)


def list_broadcasts(start, end):
    """Identifiers of CNNW broadcasts aired between start and end (inclusive, UTC)."""
    ids, month = [], start.replace(day=1)
    while month <= end:
        result = fetch_with_retries(f"{BASE}/advancedsearch.php", q=f"identifier:CNNW_{month:%Y%m}*",
                     **{"fl[]": "identifier"}, rows=10000, output="json").json()["response"]
        if len(result["docs"]) < result["numFound"]:
            raise ValueError(f"Search for {month:%Y-%m} returned a partial list")
        for doc in result["docs"]:
            aired = datetime.strptime(doc["identifier"].split("_")[1], "%Y%m%d").date()
            if start <= aired <= end:
                ids.append(doc["identifier"])
        month = (month + timedelta(days=32)).replace(day=1)
    return sorted(ids)


def parse_caption_snippets(page):
    minutes, seen = [], set()
    for start, end, text in SNIPPET.findall(page):
        text = " ".join(html.unescape(TAG.sub(" ", text)).split())
        if start not in seen and text:
            seen.add(start)
            minutes.append({"start": int(start), "end": int(end), "text": text})
    return sorted(minutes, key=lambda m: m["start"])


def save_broadcast_transcript(identifier, directory):
    minutes = parse_caption_snippets(fetch_with_retries(f"{BASE}/details/{identifier}").text)
    if not minutes:
        return 0
    write_atomic(directory / f"{identifier}.jsonl",
                 "".join(json.dumps({"id": identifier, **m}, ensure_ascii=False) + "\n"
                         for m in minutes))
    return len(minutes)


def write_atomic(path, text):
    partial = path.with_name(path.name + ".part")
    partial.write_text(text)
    partial.replace(path)


def load_checkpoint(directory):
    path = directory / CHECKPOINT
    return set(json.loads(path.read_text())["completed_days"]) if path.is_file() else set()


def save_checkpoint(directory, done):
    write_atomic(directory / CHECKPOINT, json.dumps(
        {"completed_days": sorted(done), "updated": datetime.now(UTC).isoformat(timespec="seconds")},
        indent=1))


def main():
    today = datetime.now(UTC).date()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=today - timedelta(days=183),
                        help="First air date, YYYY-MM-DD (default: 6 months ago)")
    parser.add_argument("--end", type=date.fromisoformat, default=today,
                        help="Last air date, YYYY-MM-DD (default: today)")
    # archive.org answers /details pages about one at a time per client (~1.2 pages/s);
    # a few workers keep that pipe full, more only queue up and risk timeouts.
    parser.add_argument("--workers", type=int, default=4, help="Parallel downloads (default: 4)")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--with-frames", action="store_true",
                        help="Also download matching frames in parallel as captions finish")
    parser.add_argument("--keywords", nargs="+", default=["kalshi", "prediction market"],
                        help="Caption keywords for --with-frames (default: kalshi, prediction market)")
    parser.add_argument("--interval", type=int, default=30,
                        help="Seconds between saved frames for --with-frames (default: 30)")
    parser.add_argument("--frames-output", type=Path, default=OUTPUT.parent / "frames")
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must not be after --end")

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for leftover in out.glob("*.part"):  # half-written files from an interrupted run
        leftover.unlink()

    print(f"Listing CNNW broadcasts {args.start} .. {args.end}", flush=True)
    by_day = defaultdict(list)
    for identifier in list_broadcasts(args.start, args.end):
        by_day[f"{identifier[5:9]}-{identifier[9:11]}-{identifier[11:13]}"].append(identifier)

    done = load_checkpoint(out)
    if done:
        last = max(done)  # the last checkpoint is re-downloaded, in case it was cut short
        done.discard(last)
        print(f"Resuming from checkpoint: {len(done) + 1} days done, re-downloading {last}")
    days = [d for d in sorted(by_day) if d not in done]
    total = sum(len(by_day[d]) for d in days)
    print(f"{sum(map(len, by_day.values()))} broadcasts on {len(by_day)} days; "
          f"fetching {total} on {len(days)} days", flush=True)

    saved, empty, failed = 0, [], []
    frame_futures = []
    frames_pool = ThreadPoolExecutor(4) if args.with_frames else None
    if args.with_frames:
        from nlp4css_project.collect_archive_frames import (
            collect_broadcast_frames,
            find_keyword_minutes,
            load_index,
            write_index,
        )
        keywords = [k.lower() for k in args.keywords]

    try:
        with ThreadPoolExecutor(args.workers) as pool, tqdm(total=total, unit="show") as bar:
            for day in days:
                jobs = {pool.submit(save_broadcast_transcript, i, out): i for i in by_day[day]}
                day_failed = False
                for job in as_completed(jobs):
                    identifier = jobs[job]
                    try:
                        if job.result():
                            saved += 1
                            if frames_pool is not None:
                                hits = find_keyword_minutes(out / f"{identifier}.jsonl", keywords)
                                if hits:
                                    frame_futures.append(frames_pool.submit(
                                        collect_broadcast_frames,
                                        identifier, hits, args.interval, args.frames_output,
                                    ))
                        else:
                            empty.append(identifier)
                    except Exception as exc:
                        failed.append((identifier, exc))
                        day_failed = True
                    bar.update()
                    bar.set_postfix(day=day, saved=saved, empty=len(empty), failed=len(failed),
                                    refresh=False)
                if not day_failed:  # a day with failures stays unchecked and is retried next run
                    done.add(day)
                    save_checkpoint(out, done)

        if frames_pool is not None and frame_futures:
            by_key = {(r[0], int(r[1])): r for r in load_index(args.frames_output)}
            frame_failed = 0
            for fut in tqdm(as_completed(frame_futures), total=len(frame_futures),
                            desc="Frames", unit="show"):
                rows, n_fail = fut.result()
                frame_failed += n_fail
                for r in rows:
                    by_key[(r[0], int(r[1]))] = r
            write_index(list(by_key.values()), args.frames_output)
            print(f"Frames: {len(by_key)} indexed in {args.frames_output} | failed {frame_failed}")
    finally:
        if frames_pool is not None:
            frames_pool.shutdown(wait=True)

    print(f"Saved {saved} | no transcript on page {len(empty)} | failed {len(failed)}")
    for identifier, exc in failed:
        print(f"Failed: {identifier}: {exc}")
    if failed:
        print("Re-run the same command to retry the days with failures.")


if __name__ == "__main__":
    main()
