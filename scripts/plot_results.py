"""Plot paper results and scores from additional models. Run from the repo root."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from music_schema_extension.protocol import PROTOCOL_VERSION, digest

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ["paper-v1-new-category-vocals", "paper-v1-mixed-one-per-category"]
TITLES = ["E1: New category", "E2: Cross-category"]
BUDGETS = [8, 32, 128]
STYLES = {
    "Support mean": ("#777777", "o", "none"),
    "CLAP regression": ("#5099BF", "s", "none"),
    "CLAP head": ("#075B8C", "D", "none"),
    "CNN head": ("#CF842B", "^", "none"),
    "CNN deep": ("#994A19", "v", "none"),
    "CLAP zero-shot": ("#075B8C", None, (0, (5, 3))),
    "MF zero-shot": ("#8C4D86", None, (0, (5, 3))),
    "Fully supervised CNN": ("#222222", None, (0, (1, 2))),
}


def load_scores(paths, include_paper=True):
    scenarios = json.loads((ROOT / "configs/paper/scenarios.json").read_text())
    attributes = {
        s["scenario_id"]: set(s["target_attributes"]) for s in scenarios["scenarios"]
    }
    cohort = json.loads((ROOT / "configs/paper/memberships.json").read_text())["test"]
    supports = json.loads((ROOT / "configs/paper/supports.json").read_text())["cells"]
    groups, identity, kinds, counts = {}, None, {}, set()
    support_hashes = set()
    for path in paths:
        result = json.loads(Path(path).read_text())
        if (
            result.get("status") != "scored"
            or result.get("protocol_version") != PROTOCOL_VERSION
        ):
            raise ValueError(f"{path}: expected scored benchmark results")
        current = (
            result["cohort_hash"],
            result["variant"],
            ("labels", result["label_hash"])
            if result.get("label_hash")
            else ("index", result["data_hash"]),
        )
        if identity is not None and current != identity:
            raise ValueError(
                "Results must use the same test recordings, variant and label index"
            )
        identity = current
        if include_paper and (current[0] != digest(cohort) or current[1] != "original"):
            raise ValueError(
                "Paper comparison requires the original paper test cohort; use --no-paper for other cohorts"
            )
        model = str(result["model_id"]).strip()
        if not model or model in STYLES:
            raise ValueError("Use a distinct model_id for each additional model")
        kind = result["prediction_kind"]
        if kind not in {"adapted", "zero-shot"} or kinds.get(model, kind) != kind:
            raise ValueError(f"{model}: inconsistent prediction kind")
        kinds[model] = kind
        if kind == "adapted":
            support_hash = result.get("support_hash")
            if not support_hash:
                raise ValueError(
                    "Adapted results need support_hash in the run manifest; add it and rescore"
                )
            if include_paper and support_hash != digest(supports):
                raise ValueError(
                    "Paper comparison requires the original support sets; use --no-paper for resampled supports"
                )
            support_hashes.add(support_hash)
            if len(support_hashes) > 1:
                raise ValueError("Adapted results must use the same support sets")
        for row in result["per_draw"]:
            scenario = row["scenario_id"]
            if (
                scenario not in attributes
                or set(row["per_attribute_rmse"]) != attributes[scenario]
            ):
                raise ValueError(
                    "Results must score the seven target attributes of E1 or E2"
                )
            budget = int(row["budget"]) if kind == "adapted" else 0
            draw = str(row["draw_id"]) if kind == "adapted" else "zero-shot"
            if kind == "adapted" and (
                budget not in BUDGETS
                or (include_paper and draw not in {str(i) for i in range(8)})
            ):
                raise ValueError("Unsupported budget or paper draw ID")
            values = groups.setdefault((scenario, model, budget), {})
            if draw in values:
                raise ValueError(
                    f"Duplicate result for {model}, {scenario}, K={budget}, draw={draw}"
                )
            value = float(row["macro_rmse"])
            if not math.isfinite(value) or value < 0:
                raise ValueError("RMSE must be finite and nonnegative")
            count = int(row["recording_count"])
            if count != result["coverage"]["recordings"]:
                raise ValueError("Inconsistent recording count")
            counts.add(count)
            values[draw] = value
    if len(counts) > 1 or (include_paper and counts and counts != {len(cohort)}):
        raise ValueError("Inconsistent test recording counts")
    rows = []
    for (scenario, model, budget), values in groups.items():
        rows.append(
            {
                "scenario": scenario,
                "method": model,
                "budget": budget,
                "rmse": statistics.mean(values.values()),
                "sd": statistics.stdev(values.values()) if len(values) > 1 else None,
                "draws": len(values),
            }
        )
    if paths and not rows:
        raise ValueError("No results to plot")
    return rows


def plot(rows, output):
    output = Path(output).resolve()
    for target in (output, output.with_suffix(".csv")):
        if any(
            target.is_relative_to(ROOT / folder)
            for folder in ("figures", "results/paper")
        ):
            raise ValueError(
                "Save plots outside the shipped paper figures and results, for example in local-results/"
            )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = list(dict.fromkeys(row["method"] for row in rows))
    styles = dict(STYLES)
    for i, name in enumerate(n for n in names if n not in styles):
        styles[name] = (
            plt.get_cmap("Dark2")(i % 8),
            ["P", "X", "*", "h"][i % 4],
            "none",
        )
        if all(row["budget"] == 0 for row in rows if row["method"] == name):
            styles[name] = (styles[name][0], None, "-.")
    fitted = [name for name in names if styles[name][1] is not None]
    offsets = {
        name: (i - (len(fitted) - 1) / 2) * 0.75 / max(len(fitted), 1)
        for i, name in enumerate(fitted)
    }
    legend_rows = math.ceil(len(names) / 4)
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "path",
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5 + 0.3 * legend_rows))
        for ax, scenario, title in zip(axes, SCENARIOS, TITLES):
            for group in range(3):
                ax.axvspan(group - 0.40, group + 0.40, color="#F2F3F4", linewidth=0)
            for name in names:
                values = sorted(
                    (
                        r
                        for r in rows
                        if r["scenario"] == scenario and r["method"] == name
                    ),
                    key=lambda r: r["budget"],
                )
                color, marker, line = styles[name]
                for row in values:
                    if row["budget"] == 0:
                        ax.axhline(
                            row["rmse"], color=color, linestyle=line, linewidth=1.2
                        )
                    else:
                        x = BUDGETS.index(row["budget"]) + offsets[name]
                        ax.errorbar(
                            x,
                            row["rmse"],
                            yerr=row["sd"],
                            color=color,
                            marker=marker,
                            linestyle="none",
                            markersize=5,
                            capsize=2,
                            linewidth=1,
                        )
                        if name not in STYLES and row["draws"] != 8:
                            ax.annotate(
                                f"n={row['draws']}",
                                (x, row["rmse"]),
                                xytext=(4, 5),
                                textcoords="offset points",
                                fontsize=7,
                            )
            ax.set(title=title, xlabel="Support tracks, K", xlim=(-0.5, 2.5))
            ax.set_xticks([0, 1, 2], ["8", "32", "128"])
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="y", color="#E4E4E4", linewidth=0.5)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Target RMSE (lower is better)")
        handles = [
            Line2D(
                [],
                [],
                color=styles[n][0],
                marker=styles[n][1],
                linestyle=styles[n][2],
                label=n,
                markersize=5,
            )
            for n in names
        ]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0.08 * legend_rows, 1, 1))
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=300, facecolor="white")
        plt.close(fig)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["scenario", "method", "budget", "rmse", "sd", "draws"]
        )
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores",
        nargs="*",
        default=[],
        help="scores.json files from music-schema score",
    )
    parser.add_argument(
        "--no-paper",
        action="store_true",
        help="Plot only your results, without paper baselines",
    )
    parser.add_argument("--output", required=True, help="PNG, SVG or PDF filename")
    args = parser.parse_args(argv)
    try:
        rows = []
        if not args.no_paper:
            with (ROOT / "results/paper/benchmark.csv").open(newline="") as stream:
                rows = [
                    {
                        "scenario": r["scenario"],
                        "method": r["method"],
                        "budget": int(r["budget"]),
                        "rmse": float(r["rmse"]),
                        "sd": float(r["sd"]) if r["sd"] else None,
                        "draws": int(r["draws"]),
                    }
                    for r in csv.DictReader(stream)
                ]
        rows.extend(load_scores(args.scores, not args.no_paper))
        if not rows:
            raise ValueError("Supply --scores when using --no-paper")
        plot(rows, args.output)
    except ImportError:
        parser.exit(
            2, "Install plotting dependencies with: python -m pip install '.[plot]'\n"
        )
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"Error: {error}\n")
    print(f"Saved {args.output} and {Path(args.output).with_suffix('.csv')}")


if __name__ == "__main__":
    main()
