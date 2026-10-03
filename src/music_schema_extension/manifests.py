"""Frozen run metadata shared by examples, baselines and the evaluator."""

import json
import sys
from pathlib import Path

from .data import BenchmarkData, read_index
from .protocol import digest


def paper_file(name):
    source = Path(__file__).resolve().parents[2] / "configs/paper" / name
    installed = Path(sys.prefix) / "share/music-schema-extension/configs/paper" / name
    path = source if source.is_file() else installed
    if not path.is_file():
        raise ValueError(
            "Paper protocol files are missing; reinstall music-schema-extension"
        )
    return json.loads(path.read_text())


def original_availability():
    ids = paper_file("memberships.json")["test"]
    cells = paper_file("supports.json")["cells"]
    return {
        "variant": "original",
        "policy": "original",
        "test_ids": ids,
        "cells": cells,
        "cohort_hash": digest(ids),
        "support_hash": digest(cells),
    }


def load_availability(path=None):
    value = json.loads(Path(path).read_text()) if path else original_availability()
    if value.get("cohort_hash") != digest(value["test_ids"]):
        raise ValueError("Availability cohort_hash disagrees with test_ids")
    if value.get("support_hash") != digest(value["cells"]):
        raise ValueError("Availability support_hash disagrees with support membership")
    return value


def cell_key(cell):
    return cell["scenario_id"], int(cell["budget"]), str(cell["draw_id"])


def make_manifest(
    model_id,
    track_ids,
    scenarios,
    cells=None,
    availability=None,
    configuration=None,
    checkpoint=None,
):
    ids = list(map(str, track_ids))
    original = original_availability()
    # A fixture or an explicitly different cohort must never silently claim original.
    if availability is None and ids == original["test_ids"]:
        availability = original
    manifest = {
        "model_id": model_id,
        "prediction_kind": "adapted" if cells else "zero-shot",
        "prediction_semantics": "raw",
        "track_ids": ids,
        "scenarios": scenarios,
        "cells": cells or [],
        "variant": "custom",
        "cohort_hash": digest(ids),
        "configuration": configuration or {},
        "checkpoint": checkpoint,
    }
    if availability is not None:
        if ids != availability["test_ids"]:
            raise ValueError(
                "Prediction inputs disagree with frozen availability test_ids"
            )
        manifest.update(
            variant=availability["variant"],
            availability=availability,
            support_hash=availability["support_hash"],
        )
    return manifest


def validate_manifest(manifest, index_csv=None):
    """Validate claimed paper membership; custom fixtures remain explicitly custom."""
    ids = manifest["track_ids"]
    if manifest.get("cohort_hash", digest(ids)) != digest(ids):
        raise ValueError("Run cohort_hash disagrees with track_ids")
    variant = manifest.get("variant", "custom")
    if variant != "original" and not variant.startswith(("partial-", "resampled-")):
        return None
    rows = read_index(index_csv) if index_csv is not None else None
    if variant == "original":
        frozen = original_availability()
        if ids != frozen["test_ids"]:
            raise ValueError("Original benchmark requires the frozen paper test cohort")
        # Reports may include coverage fields; compare only paper membership.
        supplied = manifest.get("availability", frozen)
        if any(supplied.get(key) != value for key, value in frozen.items()):
            raise ValueError("Original availability disagrees with paper membership")
    elif variant.startswith(("partial-", "resampled-")):
        frozen = manifest.get("availability")
        if frozen is None or frozen.get("variant") != variant:
            raise ValueError(
                "Availability variants require their saved availability manifest"
            )
        if frozen["test_ids"] != ids or frozen["cohort_hash"] != digest(ids):
            raise ValueError("Availability cohort disagrees with run")
        if frozen["support_hash"] != digest(frozen["cells"]):
            raise ValueError("Availability support_hash disagrees with membership")
        original = original_availability()
        if not set(ids) <= set(original["test_ids"]):
            raise ValueError(
                "Availability test cohort must be a subset of the paper cohort"
            )
        allowed = {cell_key(c): c for c in original["cells"]}
        train = (
            {r["track_id"] for r in rows if r["split"] == "train"}
            if rows is not None
            else set(paper_file("memberships.json")["train"])
        )
        chosen = {}
        for cell in frozen["cells"]:
            key = cell_key(cell)
            tracks = cell["track_ids"]
            if (
                key not in allowed
                or key in chosen
                or len(tracks) != key[1]
                or len(set(tracks)) != key[1]
            ):
                raise ValueError("Invalid availability support cell")
            if variant.startswith("partial-") and cell != allowed[key]:
                raise ValueError(
                    "Partial variants must retain original support membership"
                )
            if variant.startswith("resampled-") and not set(tracks) <= train:
                raise ValueError(
                    "Resampled supports require frozen training recordings"
                )
            chosen[key] = tracks
        if variant.startswith("resampled-"):
            if set(chosen) != set(allowed):
                raise ValueError(
                    "Resampled variants require all eight draws at each paper budget"
                )
            largest = {}
            for (_, budget, draw), tracks in chosen.items():
                if budget > len(largest.get(draw, [])):
                    largest[draw] = tracks
            for (_, budget, draw), tracks in chosen.items():
                if tracks != largest[draw][:budget]:
                    raise ValueError(
                        "Resampled support draws must stay paired and nested"
                    )
    if rows is not None:
        by_id = {r["track_id"]: r for r in rows}
        if any(i not in by_id or by_id[i]["split"] != "test" for i in ids):
            raise ValueError("Benchmark evaluation requires canonical test recordings")
    scenarios = {s["scenario_id"]: s for s in paper_file("scenarios.json")["scenarios"]}
    for scenario in manifest["scenarios"]:
        expected = scenarios.get(scenario["scenario_id"])
        if (
            expected is None
            or scenario["target_attributes"] != expected["target_attributes"]
        ):
            raise ValueError(
                "Paper benchmark requires the frozen seven target attributes"
            )
        if (
            "base_attributes" in scenario
            and scenario["base_attributes"] != expected["base_attributes"]
        ):
            raise ValueError(
                "Paper benchmark base attributes disagree with the scenario"
            )
    if manifest.get("support_hash", frozen["support_hash"]) != frozen["support_hash"]:
        raise ValueError("Run support_hash disagrees with frozen support membership")
    allowed = {cell_key(c): c for c in frozen["cells"]}
    for cell in manifest.get("cells", []):
        expected = allowed.get(cell_key(cell))
        if expected is None or (
            "track_ids" in cell and cell["track_ids"] != expected["track_ids"]
        ):
            raise ValueError("Run cell disagrees with frozen support membership")
    return frozen


def benchmark_data(
    index, scenarios, supports, memberships, audio_root=None, availability=None
):
    """Apply one frozen availability report to all model-facing inputs."""
    definitions = json.loads(Path(scenarios).read_text())
    support = json.loads(Path(supports).read_text())
    membership = json.loads(Path(memberships).read_text())
    if availability is not None:
        support = {"cells": availability["cells"]}
        membership = {**membership, "test": availability["test_ids"]}
    return BenchmarkData(
        read_index(index), definitions, support, audio_root, membership
    )
