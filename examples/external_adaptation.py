"""An external method needs no trainer base class or registry."""

import csv
import argparse
import importlib
import json
from pathlib import Path
from music_schema_extension.manifests import (
    benchmark_data,
    load_availability,
    make_manifest,
)
from music_schema_extension.audio import file_hash


def adapt_and_predict(data, scenario, budget, draw, fit, predict, output_csv):
    # Pass only permitted views to external model code.
    base = data.base_training(scenario)
    support = data.support(scenario, budget, draw)
    model = fit(base, support)
    inputs = data.prediction_inputs("test")
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario_id",
                "budget",
                "draw_id",
                "track_id",
                "attribute_id",
                "prediction",
            ]
        )
        for track_id, path in zip(inputs.track_ids, inputs.audio_paths):
            values = predict(model, path, support.attribute_ids)
            if len(values) != len(support.attribute_ids):
                raise ValueError(
                    "Predictor must return one value per requested attribute"
                )
            for attribute, value in zip(support.attribute_ids, values):
                writer.writerow([scenario, budget, draw, track_id, attribute, value])
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run a fit/predict adapter on one frozen support cell"
    )
    parser.add_argument("--index", required=True)
    parser.add_argument(
        "--adapter",
        default="examples.support_mean_adapter",
        help="Importable module with fit(base_view, support_view) and predict(model, path, attributes)",
    )
    parser.add_argument("--model-id", help="Distinct result identity")
    parser.add_argument("--scenario", default="paper-v1-new-category-vocals")
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--scenarios", default="configs/paper/scenarios.json")
    parser.add_argument("--supports", default="configs/paper/supports.json")
    parser.add_argument("--memberships", default="configs/paper/memberships.json")
    parser.add_argument("--availability", help="Saved preflight .variant.json")
    parser.add_argument("--audio-root", default=".")
    parser.add_argument("--output", required=True, help="Output directory")
    args = parser.parse_args(argv)
    if args.model_id is None:
        args.model_id = "external-" + args.adapter.rsplit(".", 1)[-1].replace("_", "-")
    availability = load_availability(args.availability) if args.availability else None
    if (
        availability is None
        and json.loads(Path(args.supports).read_text())["cells"]
        != load_availability()["cells"]
    ):
        parser.error(
            "Changed supports require --availability with their frozen preflight variant"
        )
    data = benchmark_data(
        args.index,
        args.scenarios,
        args.supports,
        args.memberships,
        args.audio_root,
        availability,
    )
    adapter = importlib.import_module(args.adapter)
    output = Path(args.output)
    model = adapt_and_predict(
        data,
        args.scenario,
        args.budget,
        args.draw,
        adapter.fit,
        adapter.predict,
        output / "predictions.csv",
    )
    # Serialization belongs to the adapter; model code still receives only DataViews.
    checkpoint = None
    if hasattr(adapter, "save") and hasattr(adapter, "load"):
        path = output / "model.npz"
        adapter.save(model, path)
        reloaded = adapter.load(path)
        inputs = data.prediction_inputs()
        attributes = data.scenario(args.scenario)["target_attributes"]
        import numpy as np

        if not np.array_equal(
            adapter.predict(model, inputs.audio_paths[0], attributes),
            adapter.predict(reloaded, inputs.audio_paths[0], attributes),
        ):
            raise ValueError("Adapter save/reload predictions differ")
        checkpoint = {"sha256": file_hash(path)}
    support = data.support(args.scenario, args.budget, args.draw)
    cell = {
        "scenario_id": args.scenario,
        "budget": args.budget,
        "draw_id": str(args.draw),
        "track_ids": list(support.track_ids),
    }
    scenario = {
        "scenario_id": args.scenario,
        "target_attributes": list(data.scenario(args.scenario)["target_attributes"]),
    }
    manifest = make_manifest(
        args.model_id,
        data.prediction_inputs().track_ids,
        [scenario],
        [cell],
        availability,
        vars(args),
        checkpoint,
    )
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {output / 'predictions.csv'} and {output / 'run.json'}")


if __name__ == "__main__":
    main()
