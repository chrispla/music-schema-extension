"""Select MF prompts on shared-base validation; select CNN LR from training summaries."""

import argparse, json
from pathlib import Path
import numpy as np
from music_schema_extension.data import BenchmarkData
from music_schema_extension.scoring import read_predictions
from baselines.selection import macro_rmse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["mf", "cnn-base"], required=True)
    p.add_argument("--candidates", required=True)
    p.add_argument("--output", required=True)
    for name in ["index", "scenarios", "memberships"]:
        p.add_argument("--" + name)
    args = p.parse_args()
    root = Path(args.candidates).parent
    specs = json.loads(Path(args.candidates).read_text())
    if args.method == "cnn-base":
        from baselines.training import select_scenario_candidate

        rows = [json.loads((root / path).read_text()) for path in specs.values()]
        selected = select_scenario_candidate(rows)
    else:
        data = BenchmarkData.from_files(
            args.index, args.scenarios, memberships_json=args.memberships
        )
        view = data.selection()
        rows = []
        for candidate, path in specs.items():
            if candidate not in {
                "numeric_definition",
                "numeric_anchors3",
                "probability_anchors2",
                "probability_anchors5",
            }:
                raise ValueError("unknown MF candidate")
            predictions = read_predictions(root / path, False)
            required = {(i, a) for i in view.track_ids for a in view.attribute_ids}
            if not required <= set(predictions):
                raise ValueError("MF validation predictions incomplete")
            values = np.asarray(
                [
                    [predictions[(i, a)] for a in view.attribute_ids]
                    for i in view.track_ids
                ]
            )
            rows.append(
                {
                    "candidate": candidate,
                    "validation_rmse": macro_rmse(values, view.labels),
                }
            )
        selected = {
            family: min(
                [r for r in rows if r["candidate"].startswith(family)],
                key=lambda r: (r["validation_rmse"], r["candidate"]),
            )
            for family in ["numeric", "probability"]
        }
    Path(args.output).write_text(
        json.dumps(
            {"selected": selected, "comparison": rows, "test_labels_used": False},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
