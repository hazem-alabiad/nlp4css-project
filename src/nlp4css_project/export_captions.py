"""Rebuild matching JSONL and Zstandard Parquet exports from CNNW broadcasts."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from .collect import DATA_DIR

SCHEMA = pa.schema([
    ("id", pa.large_string()), ("start", pa.int64()), ("end", pa.int64()), ("text", pa.large_string()),
])


def export(start, end):
    if start > end:
        raise ValueError("Start must not be after end")
    output = DATA_DIR.parent / "processed"
    output.mkdir(exist_ok=True)
    days = {start + timedelta(days=i) for i in range((end - start).days + 1)}
    broadcasts, shows, covered = set(), set(), set()
    rows = 0
    with TemporaryDirectory(dir=output) as temp:
        merged = Path(temp) / "captions.jsonl"
        parquet = Path(temp) / "captions.parquet"
        with merged.open("w", encoding="utf-8") as stream, pq.ParquetWriter(
            parquet, SCHEMA, compression="zstd", compression_level=6,
            # PyArrow accepts column lists, but Pylance infers bool from the defaults.
            use_dictionary=["id"],  # pyright: ignore[reportArgumentType]
            write_statistics=["id", "start", "end"],  # pyright: ignore[reportArgumentType]
        ) as writer:
            batch = []
            for path in sorted((DATA_DIR / "captions").glob("CNNW_*.jsonl"), reverse=True):
                aired = date.fromisoformat(path.name[5:13])
                if aired not in days:
                    continue
                seen = set()
                with path.open(encoding="utf-8") as source:
                    for line in source:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if not (row["text"] or "").strip():
                            continue
                        if (row["id"] != path.stem or row["start"] in seen
                                or not 0 <= row["start"] < row["end"]):
                            raise ValueError(f"Invalid or duplicate segment in {path}")
                        seen.add(row["start"])
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        batch.append(row)
                if seen:
                    broadcasts.add(path.stem)
                    shows.add(path.stem[21:])
                    covered.add(aired)
                    rows += len(seen)
                if len(batch) >= 32768:
                    writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))

        if not covered or min(covered) != start or max(covered) != end:
            raise ValueError("Missing boundary dates; previous exports unchanged")
        with pq.ParquetFile(parquet) as check:
            if check.metadata.num_rows != rows or check.schema_arrow != SCHEMA:
                raise ValueError("Parquet verification failed")
            with merged.open(encoding="utf-8") as source:
                for batch in check.iter_batches(batch_size=8192):
                    records = [json.loads(next(source)) for _ in range(batch.num_rows)]
                    if not batch.equals(pa.RecordBatch.from_pylist(records, schema=SCHEMA)):
                        raise ValueError("Parquet and JSONL contents differ")
                if source.read(1):
                    raise ValueError("Unexpected trailing JSONL data")
        for file in (merged, parquet):
            print(f"{file.name}: {file.stat().st_size:,} bytes")
            file.replace(output / file.name)
    print(f"{rows:,} rows, {len(broadcasts):,} broadcasts, {len(shows):,} shows, "
          f"{len(covered):,}/{len(days):,} days")
    if days - covered:
        print("Missing dates:", ", ".join(map(str, sorted(days - covered))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    export(args.start, args.end)
