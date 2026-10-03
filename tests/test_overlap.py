import numpy as np
import pytest
from music_schema_extension.overlap import (
    normalize_artist,
    normalize_title,
    match_sources,
    paired_changes,
)


def test_exact_normalization_and_no_uploader_inference():
    assert normalize_artist("Beyoncé & X feat. Y") == "beyonce and x y"
    assert normalize_title("Song (Official Video)") == "song official video"
    tracks = [
        dict(
            track_id="a",
            youtube_id="abcdefghijk",
            main_artist="Wrong",
            sidecar_artist="Beyoncé",
            title="Song",
        )
    ]
    sources = [dict(model="mf", subset="train", artist="Beyonce", title="Song")]
    assert match_sources(tracks, sources)[0]["shared_excluded"]
    sources = [dict(model="mf", subset="train", uploader="Beyonce", title="Song")]
    assert not match_sources(tracks, sources)[0]["shared_excluded"]
    sources[0]["subset"] = "test"
    with pytest.raises(ValueError):
        match_sources(tracks, sources)


def test_paired_bootstrap_independent_calculation():
    y = np.zeros((12, 2))
    mf = np.arange(24).reshape(12, 2) / 30
    cnn = mf / 2
    keep = np.arange(12) >= 2
    row = paired_changes(y, mf, cnn, keep, {"both": [0, 1]}, replicates=80, seed=11)[0]
    samples = np.random.default_rng(11).integers(0, 12, size=(80, 12))
    changes = []
    for sample in samples:
        subset = sample[keep[sample]]
        delta = []
        for p in (mf, cnn):
            delta.append(
                np.sqrt((p[subset] ** 2).mean(0)).mean()
                - np.sqrt((p[sample] ** 2).mean(0)).mean()
            )
        changes.append(delta[0] - delta[1])
    assert row["difference_ci_lower"] == pytest.approx(
        np.percentile(changes, 2.5), abs=1e-14
    )
    assert row["difference_ci_upper"] == pytest.approx(
        np.percentile(changes, 97.5), abs=1e-14
    )
    identical = paired_changes(
        y, mf, mf, keep, {"both": [0, 1]}, replicates=80, seed=11
    )[0]
    assert identical["difference_of_changes"] == 0
    assert identical["difference_ci_lower"] == identical["difference_ci_upper"] == 0


def test_source_adapter_and_cli_alignment(tmp_path):
    import csv
    import json
    import subprocess
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    metadata = tmp_path / "source.csv"
    metadata.write_text(
        "# description\n# YTID, start_seconds, end_seconds\nabcdefghijk, 0, 10\n"
    )
    manifest = tmp_path / "sources.json"
    manifest.write_text(
        json.dumps(
            {
                "sources": [
                    dict(
                        source="fixture",
                        model="clap",
                        subset="train",
                        files=[str(metadata)],
                    )
                ]
            }
        )
    )
    source_output = tmp_path / "source-identities.csv"
    subprocess.run(
        [
            sys.executable,
            str(scripts / "prepare_overlap_inputs.py"),
            "sources",
            "--manifest",
            str(manifest),
            "--output",
            str(source_output),
        ],
        check=True,
    )
    with source_output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["youtube_id"] == "abcdefghijk"
    tracks = tmp_path / "tracks.csv"
    tracks.write_text(
        "track_id,youtube_id,main_artist,sidecar_artist,title\na,abcdefghijk,,,\nb,zzzzzzzzzzz,,,\n"
    )
    membership = tmp_path / "membership.csv"
    subprocess.run(
        [
            sys.executable,
            str(scripts / "reproduce_overlap.py"),
            "match",
            "--tracks",
            str(tracks),
            "--sources",
            str(source_output),
            "--output",
            str(membership),
        ],
        check=True,
    )
    with membership.open() as stream:
        matches = list(csv.DictReader(stream))
    assert matches[0]["shared_excluded"] == "True"
    assert matches[1]["shared_excluded"] == "False"
    assert matches[0]["clap_excluded"] == "True"
    assert membership.with_suffix(".csv.provenance.json").exists()
