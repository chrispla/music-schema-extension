import argparse
import csv
import json
from pathlib import Path
from .audio import preflight, coverage_summary
from .data import read_index
from .scoring import score, write_score
from .support import resolve_supports


def quickstart(output):
    """Create an explicitly synthetic, label-free prediction-file example."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "index.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "split", "audio_path", "brightness", "breathiness"])
        w.writerows(
            [
                ["example-a", "test", "example-a.wav", 0.1, 0.2],
                ["example-b", "test", "example-b.wav", 0.8, 0.6],
            ]
        )
    with (root / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track_id", "attribute_id", "prediction"])
        w.writerows(
            [["example-b", "breathiness", 0.5], ["example-a", "breathiness", 0.3]]
        )
    manifest = {
        "model_id": "synthetic-custom-model",
        "prediction_kind": "zero-shot",
        "prediction_semantics": "raw",
        "variant": "synthetic-example",
        "track_ids": ["example-a", "example-b"],
        "scenarios": [
            {"scenario_id": "synthetic", "target_attributes": ["breathiness"]}
        ],
    }
    (root / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return root


def main(argv=None):
    p = argparse.ArgumentParser(description="Music schema extension benchmark")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser(
        "quickstart", help="Generate and score synthetic custom predictions"
    )
    q.add_argument("--output", required=True)
    s = sub.add_parser("score", help="Score predictions against a frozen run manifest")
    s.add_argument("--predictions", required=True)
    s.add_argument("--index", required=True)
    s.add_argument("--manifest", required=True)
    s.add_argument("--before")
    s.add_argument("--output", required=True)
    a = sub.add_parser(
        "preflight",
        help="Decode audio and optionally freeze an explicit availability policy",
    )
    a.add_argument("--index", required=True)
    a.add_argument("--audio-root", default=".")
    a.add_argument("--cache")
    a.add_argument("--supports")
    a.add_argument(
        "--cohort", help="JSON list of frozen test IDs; mandatory with --supports"
    )
    a.add_argument(
        "--policy", choices=["original", "partial", "resampled"], default="original"
    )
    a.add_argument("--seed", type=int, default=20261002)
    a.add_argument("--output", required=True)
    args = p.parse_args(argv)
    try:
        if args.command == "quickstart":
            root = quickstart(args.output)
            print(
                write_score(
                    score(
                        root / "predictions.csv",
                        root / "index.csv",
                        json.loads((root / "run.json").read_text()),
                    ),
                    root / "scores",
                )
            )
        elif args.command == "score":
            print(
                write_score(
                    score(
                        args.predictions,
                        args.index,
                        json.loads(Path(args.manifest).read_text()),
                        args.before,
                    ),
                    args.output,
                )
            )
        else:
            rows = read_index(args.index)
            report = preflight(rows, args.audio_root, args.cache)
            print(coverage_summary(report))
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
            if args.supports:
                if not args.cohort:
                    raise ValueError(
                        "--cohort is required with --supports; canonical test indices are not the paper cohort"
                    )
                supports = json.loads(Path(args.supports).read_text())
                cohort = json.loads(Path(args.cohort).read_text())
                if isinstance(cohort, dict):
                    cohort = cohort["test"]
                variant = resolve_supports(
                    supports,
                    report["available_ids"],
                    cohort,
                    args.policy,
                    [r["track_id"] for r in rows if r["split"] == "train"],
                    args.seed,
                )
                Path(args.output).with_suffix(".variant.json").write_text(
                    json.dumps(variant, indent=2) + "\n"
                )
            elif any(r["status"] != "ok" for r in report["recordings"]):
                raise ValueError(
                    "Audio preflight found unavailable inputs; see detailed report"
                )
    except (ValueError, KeyError, OSError) as e:
        p.exit(2, f"Error: {e}\n")


if __name__ == "__main__":
    main()
