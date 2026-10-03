"""Export only stage-permitted baseline inputs to a local directory."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from music_schema_extension.manifests import benchmark_data, load_availability


def write(path, view, attributes=None, labels=None):
    attributes = view.attribute_ids if attributes is None else attributes
    labels = view.labels if labels is None else labels
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["track_id", "audio_path", *attributes])
        for j, i in enumerate(view.track_ids):
            writer.writerow(
                [
                    i,
                    view.audio_paths[j],
                    *(
                        ["" if not np.isfinite(v) else float(v) for v in labels[j]]
                        if labels is not None
                        else []
                    ),
                ]
            )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["index", "scenarios", "supports", "memberships", "scenario", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--audio-root", default=".")
    p.add_argument("--budget", type=int, default=8)
    p.add_argument("--draw", type=int, default=0)
    p.add_argument("--fully-supervised", action="store_true")
    p.add_argument("--availability", help="Saved preflight .variant.json")
    p.add_argument(
        "--replay",
        action="store_true",
        help="Export exact paper CNN replay inputs; requires original supports",
    )
    p.add_argument(
        "--inference-only",
        action="store_true",
        help="Export label-free test inputs without training or support inputs",
    )
    args = p.parse_args(argv)
    availability = load_availability(args.availability) if args.availability else None
    if args.replay and availability and availability["variant"] != "original":
        p.error(
            "Paper CNN replay requires the original benchmark; use final checkpoints for variant inference"
        )
    data = benchmark_data(
        args.index,
        args.scenarios,
        args.supports,
        args.memberships,
        args.audio_root,
        availability,
    )
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    write(root / "test-inputs.csv", data.prediction_inputs())
    if availability:
        (root / "availability.json").write_text(
            json.dumps(availability, indent=2) + "\n"
        )
    elif (root / "availability.json").exists():
        (root / "availability.json").unlink()
    if args.inference_only:
        print(f"Prepared label-free test inputs in {root}")
        return
    train = data.base_training(args.scenario)
    stopping = data.stopping_validation(args.scenario)
    support = data.support(args.scenario, args.budget, args.draw)
    if args.fully_supervised:
        # Deliberately outside the support-budget benchmark, using all58 supervised labels.
        from music_schema_extension.data import read_index

        rows = {r["track_id"]: r for r in read_index(args.index)}
        for name, view in [("train", train), ("stopping_validation", stopping)]:
            allowed = np.asarray(
                [
                    [
                        float(rows[i][a]) if rows[i].get(a, "") else np.nan
                        for a in data.attributes
                    ]
                    for i in view.track_ids
                ]
            )
            write(root / (name + ".csv"), view, data.attributes, allowed)
        (root / "base-attributes.json").write_text(json.dumps(data.attributes))
    else:
        write(root / "train.csv", train)
        write(root / "stopping_validation.csv", stopping)
        (root / "base-attributes.json").write_text(json.dumps(train.attribute_ids))
    write(root / "support-targets.csv", support)
    write(
        root / "support-adaptation.csv",
        data.adaptation_support(args.scenario, args.budget, args.draw),
    )
    if args.replay:
        from baselines.reference import replay_order

        union = set().union(
            *(set(data.support(args.scenario, 128, d).track_ids) for d in range(8))
        )
        ids = replay_order(list(train.track_ids), union)
        write(root / "replay.csv", data.replay(args.scenario, ids))
    elif (root / "replay.csv").exists():
        (root / "replay.csv").unlink()
    write(root / "validation.csv", data.selection())
    (root / "target-attributes.json").write_text(json.dumps(support.attribute_ids))
    (root / "shared-attributes.json").write_text(
        json.dumps(data.shared_base_attributes)
    )
    print(f"Prepared permitted inputs in {root}")


if __name__ == "__main__":
    main()
