#!/usr/bin/env python3
"""Convert a locally reconstructed canonical MGPHot index; never downloads data."""

import argparse, csv, json
from pathlib import Path
import numpy as np


def prepare(source, scenarios, output, audio_root, prefix_length=3, extension="mp3"):
    if prefix_length < 0 or prefix_length > 11:
        raise ValueError("prefix length must be between 0 and 11")
    if extension not in {"mp3", "opus", "wav", "flac", "m4a", "ogg"}:
        raise ValueError("unsupported audio extension")
    index = json.loads(Path(source).read_text())
    attributes = json.loads(Path(scenarios).read_text())["attribute_order"]
    if not isinstance(index, dict) or not index:
        raise ValueError("canonical index must be a nonempty ID mapping")
    rows = []
    for track, record in index.items():
        labels = np.asarray(record["gene_values"], dtype=float)
        if labels.shape != (len(attributes),) or not np.isfinite(labels).all():
            raise ValueError(f"invalid attribute values for {track}")
        split = {
            "train": "train",
            "val": "validation",
            "validation": "validation",
            "test": "test",
        }.get(record["split"])
        if split is None:
            raise ValueError(f"unknown split for {track}")
        video = str(record["youtube_id"])
        rows.append(
            [
                str(track),
                split,
                str(
                    Path(audio_root).resolve()
                    / video[:prefix_length]
                    / (video + "." + extension)
                ),
                *labels.tolist(),
            ]
        )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["track_id", "split", "audio_path", *attributes])
        writer.writerows(rows)
    print(
        f"Prepared {len(rows)} locally reconstructed recordings; labels remain evaluator-controlled"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True)
    p.add_argument("--scenarios", default="configs/paper/scenarios.json")
    p.add_argument("--audio-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--prefix-length",
        type=int,
        default=3,
        help="Video-ID folder length; 0 for flat audio",
    )
    p.add_argument(
        "--extension",
        choices=["mp3", "opus", "wav", "flac", "m4a", "ogg"],
        default="mp3",
    )
    a = p.parse_args()
    prepare(a.index, a.scenarios, a.output, a.audio_root, a.prefix_length, a.extension)


if __name__ == "__main__":
    main()
