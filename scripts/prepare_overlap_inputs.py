#!/usr/bin/env python3
"""Convert local upstream metadata into identity CSVs; no annotations exported."""

import argparse
import csv
import itertools
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def video_id(value):
    parsed = urlparse(value)
    host = parsed.netloc.lower().removeprefix("www.")
    candidate = ""
    if host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        elif parsed.path.startswith(("/shorts/", "/embed/")):
            candidate = parsed.path.rstrip("/").split("/")[-1]
    elif host == "youtu.be":
        candidate = parsed.path.strip("/").split("/")[0]
    return candidate if re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate) else ""


def walk(record):
    if isinstance(record, dict):
        for key, value in record.items():
            if isinstance(value, str):
                yield key.lower(), value
            else:
                yield from walk(value)
    elif isinstance(record, list):
        for value in record:
            yield from walk(value)


def records(path, spec):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    elif path.suffix in {".yaml", ".yml"}:
        import yaml

        def mappings(value):
            if isinstance(value, dict):
                yield value
                for item in value.values():
                    yield from mappings(item)
            elif isinstance(value, list):
                for item in value:
                    yield from mappings(item)

        yield from mappings(yaml.safe_load(path.read_text()))
    elif path.suffix == ".jsonl":
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == ".json":
        payload = json.loads(path.read_text())
        yield from payload if isinstance(payload, list) else payload.values()
    else:
        with path.open(
            encoding=spec.get("encoding", "utf-8-sig"), newline=""
        ) as stream:
            # AudioSet's real column header is a commented line.
            def lines():
                for line in stream:
                    if line.lstrip().startswith("#"):
                        head = line.lstrip()[1:].lstrip()
                        if head.startswith("YTID,"):
                            yield head
                        continue
                    yield line

            yield from csv.DictReader(
                lines(),
                delimiter=spec.get("delimiter", ",").replace("\\t", "\t"),
                skipinitialspace=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tracks = sub.add_parser("tracks")
    tracks.add_argument(
        "--index", required=True, help="local no-annotation upstream index"
    )
    tracks.add_argument("--memberships", default="configs/paper/memberships.json")
    tracks.add_argument(
        "--sidecars",
        required=True,
        help="local validated .meta files named by video ID",
    )
    sources = sub.add_parser("sources")
    sources.add_argument(
        "--manifest",
        required=True,
        help="local JSON source specs; every spec requires files",
    )
    for command in (tracks, sources):
        command.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    if args.command == "tracks":
        index = json.loads(Path(args.index).read_text())
        membership = json.loads(Path(args.memberships).read_text())["test"]
        for tid in membership:
            record = index[tid]
            vid = record["youtube_id"]
            sidecar = Path(args.sidecars) / f"{vid}.meta"
            local = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            # Use the title from the audio sidecar.
            rows.append(
                dict(
                    track_id=tid,
                    youtube_id=vid,
                    main_artist=record.get("main_artist") or record.get("artist") or "",
                    sidecar_artist=local.get("artist") or "",
                    title=local.get("track") or local.get("title") or "",
                )
            )
    else:
        specs = json.loads(Path(args.manifest).read_text())["sources"]

        def source_rows():
            for spec in specs:
                if spec["subset"] not in {"train", "all"}:
                    raise ValueError("exclude uncertain/validation/test subsets")
                if not spec.get("files"):
                    raise ValueError(
                        f"source requires explicit local files: {spec['source']}"
                    )
                for filename in spec["files"]:
                    for record in records(Path(filename), spec):
                        videos = set()
                        for key, value in walk(record):
                            found = video_id(value)
                            if found:
                                videos.add(found)
                            if key in {
                                "youtube_id",
                                "ytid",
                                "video_id",
                            } and re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
                                videos.add(value)
                            if spec.get("youtube_ids_from_stems") and key in {
                                "sound",
                                "audio",
                                "audio_path",
                                "music",
                                "video_id",
                            }:
                                stem = Path(value).stem
                                if re.fullmatch(r"[A-Za-z0-9_-]{11}", stem):
                                    videos.add(stem)
                        base = dict(
                            model=spec["model"],
                            source=spec["source"],
                            subset=spec["subset"],
                        )
                        for vid in sorted(videos):
                            yield dict(**base, youtube_id=vid, artist="", title="")
                        # Pairs only within one metadata record; never join unrelated rows.
                        artist_keys = spec.get(
                            "artist_fields", [spec.get("artist_field", "artist")]
                        )
                        title_keys = spec.get(
                            "title_fields", [spec.get("title_field", "title")]
                        )
                        artists = [
                            record[k]
                            for k in artist_keys
                            if isinstance(record.get(k), str) and record[k].strip()
                        ]
                        titles = [
                            record[k]
                            for k in title_keys
                            if isinstance(record.get(k), str) and record[k].strip()
                        ]
                        for artist, title in itertools.product(artists, titles):
                            yield dict(
                                **base, youtube_id="", artist=artist, title=title
                            )

        rows = source_rows()
    rows = iter(rows)
    first = next(rows, None)
    if first is None:
        raise ValueError("no comparable metadata; report incomplete source coverage")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerows(itertools.chain([first], rows))


if __name__ == "__main__":
    main()
