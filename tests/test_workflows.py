"""Check benchmark workflows with fixed paper IDs and synthetic ratings."""

import csv
import json
from pathlib import Path

import pytest

from baselines import prepare_views, run
from examples.external_adaptation import main as external_main
from music_schema_extension.manifests import (
    original_availability,
    paper_file,
    make_manifest,
    validate_manifest,
)
from music_schema_extension.protocol import digest
from music_schema_extension.scoring import score
from music_schema_extension.support import resolve_supports
from scripts.plot_results import load_scores
from scripts.prepare_index import prepare

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = "paper-v1-new-category-vocals"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("paper-fixture") / "index.csv"
    memberships = paper_file("memberships.json")
    attributes = paper_file("scenarios.json")["attribute_order"]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["track_id", "split", "audio_path", *attributes])
        for split in ("train", "validation", "test"):
            ids = memberships[split]
            if split == "validation":
                ids = list(dict.fromkeys(ids + memberships["cnn_stopping_validation"]))
            for i in ids:
                writer.writerow([i, split, "fixture.wav", *([0.4] * len(attributes))])
    return path


def baseline(index, output, availability=None):
    args = [
        "support-mean",
        "--index",
        str(index),
        "--scenario",
        SCENARIO,
        "--budget",
        "8",
        "--draw",
        "0",
        "--output",
        str(output),
    ]
    if availability:
        args += ["--availability", str(availability)]
    run.main(args)
    manifest = json.loads(Path(str(output) + ".manifest.json").read_text())
    return manifest, score(output, index, manifest)


def test_converter_matches_pinned_downloader_and_supports_other_layouts(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            {
                "test-id": {
                    "youtube_id": "abcdefghi01",
                    "gene_values": [0.4] * 58,
                    "split": "test",
                }
            }
        )
    )
    output = tmp_path / "index.csv"
    for prefix, extension in [(3, "mp3"), (2, "opus"), (0, "wav")]:
        prepare(
            source,
            ROOT / "configs/paper/scenarios.json",
            output,
            tmp_path,
            prefix,
            extension,
        )
        with output.open() as stream:
            row = next(csv.DictReader(stream))
        assert row["audio_path"] == str(
            tmp_path / "abcdefghi01"[:prefix] / ("abcdefghi01." + extension)
        )
        assert row["Vocal Register"] == "0.4"


def test_baseline_score_plot_preserves_frozen_membership(index, tmp_path):
    manifest, result = baseline(index, tmp_path / "nested/predictions.csv")
    assert manifest["variant"] == "original"
    assert result["support_hash"] == original_availability()["support_hash"]
    assert result["summary"][0]["mean_macro_rmse"] == pytest.approx(0, abs=1e-15)
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(result))
    assert load_scores([path])[0]["method"] == "support-mean"


@pytest.mark.parametrize(
    "change,match",
    [
        ({"track_ids": ["example-a"]}, "cohort_hash"),
        ({"support_hash": "wrong"}, "support_hash"),
        ({"cohort_hash": "wrong"}, "cohort_hash"),
        (
            {"cells": [{"scenario_id": SCENARIO, "budget": 8, "draw_id": "99"}]},
            "Run cell",
        ),
        (
            {"scenarios": [{"scenario_id": SCENARIO, "target_attributes": ["Tempo"]}]},
            "seven target",
        ),
    ],
)
def test_original_claims_are_checked(index, tmp_path, change, match):
    predictions = tmp_path / "predictions.csv"
    manifest, _ = baseline(index, predictions)
    manifest.update(change)
    with pytest.raises(ValueError, match=match):
        score(predictions, index, manifest)


def test_partial_preparation_and_external_adapter(index, tmp_path):
    original = original_availability()
    protected = next(
        c["track_ids"]
        for c in original["cells"]
        if c["scenario_id"] == SCENARIO
        and c["budget"] == 8
        and str(c["draw_id"]) == "0"
    )
    lost = next(
        i for c in original["cells"] for i in c["track_ids"] if i not in protected
    )
    available = set(paper_file("memberships.json")["train"] + original["test_ids"]) - {
        lost,
        original["test_ids"][0],
    }
    variant = resolve_supports(
        {"cells": original["cells"]}, available, original["test_ids"], "partial"
    )
    path = tmp_path / "availability.json"
    path.write_text(json.dumps(variant))
    prepared = tmp_path / "views"
    prepare_views.main(
        [
            "--index",
            str(index),
            "--scenarios",
            str(ROOT / "configs/paper/scenarios.json"),
            "--supports",
            str(ROOT / "configs/paper/supports.json"),
            "--memberships",
            str(ROOT / "configs/paper/memberships.json"),
            "--scenario",
            SCENARIO,
            "--availability",
            str(path),
            "--output",
            str(prepared),
        ]
    )
    assert not (prepared / "replay.csv").exists()
    with (prepared / "test-inputs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0]) == ["track_id", "audio_path"]
    assert [r["track_id"] for r in rows] == variant["test_ids"]
    external = tmp_path / "external"
    external_main(
        ["--index", str(index), "--availability", str(path), "--output", str(external)]
    )
    manifest = json.loads((external / "run.json").read_text())
    result = score(external / "predictions.csv", index, manifest)
    _, reference = baseline(index, tmp_path / "reference.csv", path)
    assert (
        result["per_draw"][0]["per_attribute_rmse"]
        == reference["per_draw"][0]["per_attribute_rmse"]
    )
    assert result["per_draw"][0]["macro_rmse"] == reference["per_draw"][0]["macro_rmse"]
    assert manifest["checkpoint"]["sha256"]
    assert result["variant"] == variant["variant"]


def test_label_identity_is_portable_but_detects_rating_changes(index, tmp_path):
    predictions = tmp_path / "predictions.csv"
    manifest, first = baseline(index, predictions)
    with index.open() as stream:
        reader = csv.DictReader(stream)
        rows, fields = list(reader), reader.fieldnames
    for row in rows:
        row["audio_path"] = "/other-machine/audio/fixture.mp3"
    moved = tmp_path / "moved.csv"

    def write_index():
        with moved.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(reversed(rows))

    write_index()
    second = score(predictions, moved, {**manifest, "model_id": "another-machine"})
    assert first["data_hash"] != second["data_hash"]
    assert first["label_hash"] == second["label_hash"]
    paths = [tmp_path / "one.json", tmp_path / "two.json"]
    for path, result in zip(paths, [first, second]):
        path.write_text(json.dumps(result))
    assert len(load_scores(paths)) == 2
    target = manifest["scenarios"][0]["target_attributes"][0]
    next(r for r in rows if r["track_id"] == manifest["track_ids"][0])[target] = "0.7"
    write_index()
    second = score(predictions, moved, {**manifest, "model_id": "changed-ratings"})
    paths[1].write_text(json.dumps(second))
    with pytest.raises(ValueError, match="same test recordings"):
        load_scores(paths)


def test_resampled_membership_remains_paired_nested_and_training_only(index):
    original = original_availability()
    train = paper_file("memberships.json")["train"]
    variant = resolve_supports(
        {"cells": original["cells"]},
        train + original["test_ids"],
        original["test_ids"],
        "resampled",
        train,
        seed=21,
    )
    scenario = paper_file("scenarios.json")["scenarios"][0]
    cell = next(
        c for c in variant["cells"] if c["scenario_id"] == SCENARIO and c["budget"] == 8
    )
    manifest = make_manifest(
        "support-mean", variant["test_ids"], [scenario], [cell], variant
    )
    assert validate_manifest(manifest, index)["support_hash"] == variant["support_hash"]
    variant["cells"][0]["track_ids"] = list(reversed(variant["cells"][0]["track_ids"]))
    variant["support_hash"] = digest(variant["cells"])
    manifest["support_hash"] = variant["support_hash"]
    with pytest.raises(ValueError, match="paired and nested"):
        validate_manifest(manifest, index)


def test_paper_replay_export_preserves_original_order(index, tmp_path):
    from baselines.reference import replay_order

    root = tmp_path / "views"
    prepare_views.main(
        [
            "--index",
            str(index),
            "--scenarios",
            str(ROOT / "configs/paper/scenarios.json"),
            "--supports",
            str(ROOT / "configs/paper/supports.json"),
            "--memberships",
            str(ROOT / "configs/paper/memberships.json"),
            "--scenario",
            SCENARIO,
            "--replay",
            "--output",
            str(root),
        ]
    )
    with (root / "replay.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    union = set().union(
        *(
            set(c["track_ids"])
            for c in original_availability()["cells"]
            if c["scenario_id"] == SCENARIO and c["budget"] == 128
        )
    )
    expected = replay_order(paper_file("memberships.json")["train"], union)
    assert [r["track_id"] for r in rows] == list(expected)
    assert len(rows) == 256
    assert not set(rows[0]) & set(
        paper_file("scenarios.json")["scenarios"][0]["target_attributes"]
    )


def test_inference_preparation_needs_no_support_cell(index, tmp_path):
    supports = tmp_path / "supports.json"
    supports.write_text('{"cells": []}')
    root = tmp_path / "views"
    prepare_views.main(
        [
            "--index",
            str(index),
            "--scenarios",
            str(ROOT / "configs/paper/scenarios.json"),
            "--supports",
            str(supports),
            "--memberships",
            str(ROOT / "configs/paper/memberships.json"),
            "--scenario",
            SCENARIO,
            "--inference-only",
            "--output",
            str(root),
        ]
    )
    assert {p.name for p in root.iterdir()} == {"test-inputs.csv"}
