#!/usr/bin/env python3
"""Reconstruct matches OR score local aligned predictions; no downloads."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from music_schema_extension.overlap import match_sources, paired_changes


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    match = sub.add_parser("match")
    match.add_argument("--tracks", required=True, help="local identity CSV")
    match.add_argument("--sources", required=True, help="local confirmed training CSV")
    score = sub.add_parser("score")
    score.add_argument(
        "--inputs",
        required=True,
        help="NPZ: track_ids, attribute_ids, targets, mf, cnn",
    )
    score.add_argument("--membership", required=True)
    score.add_argument(
        "--groups", required=True, help="JSON mapping group names to attribute IDs"
    )
    score.add_argument("--replicates", type=int, default=2000)
    score.add_argument("--seed", type=int, default=20260912)
    for command in (match, score):
        command.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "match":
        paths = [args.tracks, args.sources]
        rows = match_sources(read_csv(args.tracks), read_csv(args.sources))
    else:
        paths = [args.inputs, args.membership, args.groups]
        membership = read_csv(args.membership)
        by_id = {row["track_id"]: row for row in membership}
        if len(by_id) != len(membership):
            raise ValueError("duplicate membership IDs")
        with np.load(args.inputs, allow_pickle=False) as data:
            ids = data["track_ids"].astype(str).tolist()
            attrs = data["attribute_ids"].astype(str).tolist()
            if (
                len(set(ids)) != len(ids)
                or len(set(attrs)) != len(attrs)
                or set(by_id) != set(ids)
            ):
                raise ValueError("unique aligned IDs and identical membership required")
            if any(
                row["shared_excluded"].lower() not in {"true", "false"}
                for row in membership
            ):
                raise ValueError("shared_excluded must be true/false")
            retained = [by_id[tid]["shared_excluded"].lower() == "false" for tid in ids]
            groups = {
                name: [attrs.index(a) for a in values]
                for name, values in json.loads(Path(args.groups).read_text()).items()
            }
            rows = paired_changes(
                data["targets"],
                data["mf"],
                data["cnn"],
                retained,
                groups,
                replicates=args.replicates,
                seed=args.seed,
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("no output rows")
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(output.suffix + ".provenance.json").write_text(
        json.dumps(
            {
                "protocol": "audio-overlap-exact-v1",
                "command": vars(args),
                "input_sha256": {
                    str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                    for p in paths
                },
                "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "interpretation": "possible song exposure; unmatched is not certified unseen",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
