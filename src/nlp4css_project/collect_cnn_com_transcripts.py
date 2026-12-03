"""Download CNN's official transcripts from transcripts.cnn.com for a range of air dates.

Each transcript (one show segment) is saved as JSON:

    data/cnn_com/transcripts/<date>_<show>_<segment>.json
    {"url", "date", "show_code", "segment", "show", "title", "aired",
     "turns": [{"time", "speaker", "text"}, ...]}

`time` is the latest [hh:mm:ss] marker in the transcript (ET), or null before the first
one. `speaker` is the label as CNN writes it (e.g. "ANDERSON COOPER, CNN HOST"), or null
for lines like "(BEGIN VIDEO CLIP)".

Usage:
    uv run collect-cnn-transcripts                                   # last 6 months
    uv run collect-cnn-transcripts --start 2026-06-01 --end 2026-06-30

From Python (e.g. a notebook):
    from nlp4css_project.collect_cnn_com_transcripts import collect
    files = collect(start="2026-06-01", end="2026-06-30")

The site lists each day's transcripts on /date/<YYYY-MM-DD>. Every day whose transcripts
are all saved is recorded in _checkpoint.json; a re-run skips those days except the last
one, which it downloads again in case it was cut short, as well as any unfinished day.
"""

import argparse
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests
from tqdm import tqdm

from nlp4css_project.collect_archive_captions import (
    fetch_with_retries,
    load_checkpoint,
    save_checkpoint,
    write_atomic,
)

BASE = "https://transcripts.cnn.com"
OUTPUT = Path(__file__).resolve().parents[2] / "data" / "cnn_com" / "transcripts"

LINK = re.compile(r'href="(/show/([a-z0-9]+)/date/(\d{4}-\d{2}-\d{2})/segment/(\d+))"')
HEAD = re.compile(r'class="cnnTransStoryHead">(.*?)<', re.S)
SUBHEAD = re.compile(r'class="cnnTransSubHead">(.*?)<', re.S)
BODY = re.compile(r'<p class="cnnBodyText">(.*?)</p>', re.S)
TIME = re.compile(r"^\[(\d{1,2}:\d{2}:\d{2})\]$")
# Upper-case label, possibly with quoted show names that contain colons, then ": text".
SPEAKER = re.compile(r'^((?:[A-Z0-9 .,\'&/()\-]|"[^"]*")+?):\s+(.*)$')


def strip_html_tags(fragment):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def list_day_segments(day):
    """[(path, show_code, date, segment)] listed for one air date."""
    try:
        page = fetch_with_retries(f"{BASE}/date/{day}").text
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return []
        raise
    return sorted({m for m in LINK.findall(page) if m[2] == day})


def parse_transcript_page(page):
    paragraphs = BODY.findall(page)
    aired = next((strip_html_tags(p) for p in paragraphs if strip_html_tags(p).startswith("Aired ")), None)
    turns, time = [], None
    for paragraph in paragraphs:
        if "<br" not in paragraph:  # the transcript itself is the <br/>-separated paragraph
            continue
        for line in re.split(r"<br\s*/?>", paragraph):
            line = strip_html_tags(line)
            if not line:
                continue
            if stamp := TIME.match(line):
                time = stamp.group(1)
            elif label := SPEAKER.match(line):
                turns.append({"time": time, "speaker": label.group(1), "text": label.group(2)})
            elif turns and turns[-1]["speaker"] and not line.startswith("("):
                turns[-1]["text"] += " " + line  # continuation of the same speaker
            else:
                turns.append({"time": time, "speaker": None, "text": line})
    head, sub = HEAD.search(page), SUBHEAD.search(page)
    return {"show": strip_html_tags(head.group(1)) if head else None,
            "title": strip_html_tags(sub.group(1)) if sub else None, "aired": aired, "turns": turns}


def save_segment_transcript(path, show_code, day, segment, directory):
    record = {"url": BASE + path, "date": day, "show_code": show_code, "segment": segment,
              **parse_transcript_page(fetch_with_retries(BASE + path).text)}
    write_atomic(directory / f"{day}_{show_code}_{segment}.json",
                 json.dumps(record, ensure_ascii=False, indent=1))
    return bool(record["turns"])


def parse_iso_date(value):
    return value if isinstance(value, date) else date.fromisoformat(value)


def collect(start=None, end=None, workers=16, output=OUTPUT):
    """Download CNN transcripts aired from `start` to `end` (inclusive, ET air dates).

    `start`/`end` are dates or "YYYY-MM-DD" strings; they default to 6 months ago and today.
    Returns the paths of all saved transcripts in the range, including earlier downloads.

        from nlp4css_project.collect_cnn_com_transcripts import collect
        files = collect("2026-06-01", "2026-06-30")
    """
    today = datetime.now(UTC).date()
    start = parse_iso_date(start) if start else today - timedelta(days=183)
    end = parse_iso_date(end) if end else today
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    for leftover in out.glob("*.part"):
        leftover.unlink()
    all_days = [str(start + timedelta(days=i)) for i in range((end - start).days + 1)]
    done = load_checkpoint(out)
    if done:
        last = max(done)  # re-download the last checkpointed day, in case it was cut short
        done.discard(last)
        print(f"Resuming from checkpoint: {len(done) + 1} days done, re-downloading {last}")
    days = [d for d in all_days if d not in done]

    failed, per_day = [], {}
    with ThreadPoolExecutor(workers) as pool:
        listings = {pool.submit(list_day_segments, d): d for d in days}
        for job in tqdm(as_completed(listings), total=len(days), desc="Listing days", unit="day"):
            day = listings[job]
            try:
                per_day[day] = job.result()
            except Exception as exc:
                failed.append((f"/date/{day}", exc))

        todo = [s for d in sorted(per_day) for s in per_day[d]]
        remaining = {d: len(per_day[d]) for d in per_day}
        day_failed = {f[0].removeprefix("/date/") for f in failed}
        for day in sorted(d for d, n in remaining.items() if n == 0):
            done.add(day)  # nothing aired with a transcript that day
        print(f"{len(todo)} transcripts on {len(per_day)} days", flush=True)

        saved = empty = 0
        jobs = {pool.submit(save_segment_transcript, *seg, out): seg for seg in todo}
        with tqdm(total=len(jobs), desc="Transcripts", unit="doc") as bar:
            for job in as_completed(jobs):
                path, _, day, _ = jobs[job]
                try:
                    if job.result():
                        saved += 1
                    else:
                        empty += 1
                except Exception as exc:
                    failed.append((path, exc))
                    day_failed.add(day)
                remaining[day] -= 1
                if remaining[day] == 0 and day not in day_failed:
                    done.add(day)
                    save_checkpoint(out, done)
                bar.update()
                bar.set_postfix(saved=saved, empty=empty, failed=len(failed), refresh=False)
    save_checkpoint(out, done)

    print(f"Saved {saved} | no transcript text {empty} | failed {len(failed)}")
    for what, exc in failed:
        print(f"Failed: {what}: {exc}")
    if failed:
        print("Re-run the same command to retry the days with failures.")
    return sorted(p for d in all_days for p in out.glob(f"{d}_*.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat,
                        help="First air date, YYYY-MM-DD (default: 6 months ago)")
    parser.add_argument("--end", type=date.fromisoformat,
                        help="Last air date, YYYY-MM-DD (default: today)")
    parser.add_argument("--workers", type=int, default=16, help="Parallel downloads (default: 16)")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        collect(args.start, args.end, args.workers, args.output)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
