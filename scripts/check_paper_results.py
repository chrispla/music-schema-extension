#!/usr/bin/env python3
"""Check result hashes and the paper's rounded audio-overlap values."""

import csv
import hashlib
import json
import statistics
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results/paper"
    provenance = json.loads((results / "provenance.json").read_text())
    paper_sources = {
        "benchmark_summary.csv": "2aecafe474594bd14d06bd98769c5f0212b15da7b343fb300243f93d1c605eb4",
        "support_mean.csv": "49eaa17bcda8f3b4912c1cf6b1fdab2e8787b9107a657fa1cc867b2c2cc612f3",
        "all58_reference.csv": "f02dd02d2f70f6438b22ab9a10a6639f9fccdde9b6ec3bc7162f85ae2ed56b0c",
        "audio_overlap_comparisons.csv": "0895bc15164caece550ea68835b6b705aa19a6247a0fb6ea29b13ecb5833b3cd",
    }
    for name, expected in paper_sources.items():
        assert provenance["artifacts"][name]["source_sha256"] == expected
    for name, binding in provenance["artifacts"].items():
        got = hashlib.sha256((results / name).read_bytes()).hexdigest()
        if got != binding["export_sha256"]:
            raise ValueError(f"aggregate hash mismatch: {name}")

    def read(name):
        with (results / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    benchmark, draws, support = (
        read("benchmark.csv"),
        read("benchmark_draws.csv"),
        read("support_mean.csv"),
    )
    selected = {
        "CLAP regression": ("CLAP_regression", "frozen_head"),
        "CLAP head": ("CLAP_head", "frozen_head"),
        "CNN head": ("CNN", "frozen_head"),
        "CNN deep": ("CNN", "adapted"),
    }
    for row in benchmark:
        name, scenario, budget = row["method"], row["scenario"], row["budget"]
        if name == "Support mean":
            values = [
                float(d["rmse"])
                for d in support
                if d["scenario"] == scenario and d["budget"] == budget
            ]
        elif name in selected:
            method, variant = selected[name]
            values = [
                float(d["rmse"])
                for d in draws
                if d["method"] == method
                and d["variant"] == variant
                and d["scenario"] == scenario
                and d["budget"] == budget
                and d["group"] == "new"
            ]
        else:
            assert row["draws"] == "1" and row["sd"] == ""
            continue
        assert len(values) == 8 and row["draws"] == "8"
        assert abs(statistics.mean(values) - float(row["rmse"])) < 1e-9
        assert abs(statistics.stdev(values) - float(row["sd"])) < 1e-9
    targets = {
        s["scenario_id"]: s["target_attributes"]
        for s in json.loads((root / "configs/paper/scenarios.json").read_text())[
            "scenarios"
        ]
    }
    per_attribute = read("per_attribute.csv")
    for row in benchmark:
        cell = [
            r
            for r in per_attribute
            if all(r[k] == row[k] for k in ("scenario", "method", "budget", "draws"))
        ]
        assert [r["attribute"] for r in cell] == targets[row["scenario"]]
        assert (
            abs(statistics.mean(float(r["rmse"]) for r in cell) - float(row["rmse"]))
            < 1e-6
        )
    assert len(per_attribute) == 7 * len(benchmark)
    for row in read("target_distributions.csv"):
        assert sum(int(v) for k, v in row.items() if k.startswith("count_")) == 4183
    with (results / "audio_overlap_comparisons.csv").open(newline="") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["mf_method"] == "mf_probability"
            and r["cohort"] == "shared_exact_excluded"
        ]
    for group, expected in [
        ("all_58", "0.0017"),
        ("paper-v1-new-category-vocals__new", "0.0004"),
        ("paper-v1-mixed-one-per-category__new", "-0.0008"),
    ]:
        row = next(r for r in rows if r["group"] == group)
        assert f"{float(row['mf_change']):.4f}" == expected
        assert (
            float(row["difference_ci_lower"]) <= 0 <= float(row["difference_ci_upper"])
        )
        assert int(row["bootstrap_replicates"]) == 2000
    row = next(r for r in rows if r["group"] == "all_58")
    assert f"{float(row['cnn_change']):.4f}" == "0.0013"
    assert f"{float(row['difference_of_changes']):.4f}" == "0.0003"
    assert f"{float(row['difference_ci_lower']):.4f}" == "-0.0005"
    assert f"{float(row['difference_ci_upper']):.4f}" == "0.0012"
    counts = json.loads((root / "configs/paper/overlap.json").read_text())["counts"]
    assert [
        counts[k]
        for k in (
            "test_recordings",
            "mf_excluded",
            "clap_excluded",
            "shared_excluded",
            "shared_remaining",
        )
    ] == [4183, 1700, 3, 1703, 2480]
    print(
        f"Verified {len(provenance['artifacts'])} aggregate hashes and paper overlap claims"
    )


if __name__ == "__main__":
    main()
