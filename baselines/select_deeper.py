"""Executable original 48+16-trajectory simulation selection; no target test labels."""

from __future__ import annotations
import argparse, csv, json, itertools
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
from music_schema_extension.data import BenchmarkData
from baselines.reference import (
    load_cnn,
    decode,
    cnn_windows,
    ten_crop_starts,
    fit_attribute_heads,
    file_hash,
    replay_order,
)
from baselines.run import adapt
from baselines.adaptation import (
    choose_common_duration,
    rank_with_tolerance,
    replay_gate,
    selection_score,
)
from baselines.selection import macro_rmse


def summarized_candidates(
    rows: list[dict[str, Any]], budget: int
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, float, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if int(row["budget"]) == budget:
            grouped[
                (
                    int(row["depth"]),
                    int(row["replay"]),
                    float(row["learning_rate"]),
                    int(row["duration"]),
                )
            ].append(row)
    candidates = []
    for (depth, replay, learning_rate, duration), cells in grouped.items():
        if len(cells) != 4 or {
            (row["emulation_id"], int(row["draw_id"])) for row in cells
        } != {
            ("E1", 0),
            ("E1", 1),
            ("E2", 0),
            ("E2", 1),
        }:
            raise RuntimeError("candidate does not contain four unique paired cells")
        candidates.append(
            {
                "depth": depth,
                "replay": replay,
                "learning_rate": learning_rate,
                "duration": duration,
                "mean_q": float(np.mean([row["q"] for row in cells])),
                "cells": cells,
            }
        )
    return candidates


def selected_duration_rows(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, float], list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        grouped[(row["depth"], row["replay"], row["learning_rate"])].append(row)
    return [choose_common_duration(rows) for rows in grouped.values()]


def arm_key(row: dict[str, Any]) -> tuple[float, int, int, float, int]:
    return (
        float(row["mean_q"]),
        int(row["replay"] != 0),
        int(row["depth"]),
        float(row["learning_rate"]),
        int(row["duration"]),
    )


def choose_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("no eligible candidate remains")
    return rank_with_tolerance(rows, lambda row: arm_key(row)[1:])[0]


def shortlist(rows):
    selected = selected_duration_rows(summarized_candidates(rows, 32))
    by_identity = {(r["depth"], r["replay"], r["learning_rate"]): r for r in selected}
    eligible = []
    gates = []
    for row in selected:
        if row["replay"] == 0:
            eligible.append(row)
            continue
        baseline = by_identity[(row["depth"], 0, row["learning_rate"])]
        key = lambda r: (r["emulation_id"], r["draw_id"])
        gate = replay_gate(
            [r["q"] for r in sorted(row["cells"], key=key)],
            [r["q"] for r in sorted(baseline["cells"], key=key)],
            all(r["correctness"] for r in row["cells"]),
        )
        gates.append(
            dict(depth=row["depth"], learning_rate=row["learning_rate"], **gate)
        )
        if gate["passed"]:
            eligible.append(row)
    arms = [
        choose_best([r for r in eligible if (r["depth"], r["replay"]) == identity])
        for identity in sorted({(r["depth"], r["replay"]) for r in eligible})
    ]
    ranked = rank_with_tolerance(arms, lambda row: arm_key(row)[1:])
    if not ranked:
        raise ValueError("no valid simulation arm")
    return ranked[:2], gates


def write_view(path, ids, paths, attributes, labels):
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["track_id", "audio_path", *attributes])
        for i, track in enumerate(ids):
            writer.writerow(
                [
                    track,
                    paths[i],
                    *["" if not np.isfinite(v) else float(v) for v in labels[i]],
                ]
            )


def execute(args):
    data = BenchmarkData.from_files(
        args.index, args.scenarios, args.supports, args.audio_root, args.memberships
    )
    scenario = json.loads(Path(args.scenarios).read_text())["scenarios"][0][
        "scenario_id"
    ]
    simulations = json.loads(Path(args.emulation).read_text())["schemas"]
    checkpoints = json.loads(Path(args.checkpoints).read_text())
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    union = set().union(
        *(set(data.support(scenario, 128, d).track_ids) for d in range(8))
    )
    train = data.base_training(scenario)
    replay_ids = replay_order(list(train.track_ids), union)
    validation = data.selection()
    vi = {a: j for j, a in enumerate(validation.attribute_ids)}
    rows = []

    def trajectory(sim, budget, draw, depth, replay, lr):
        identity = f"{sim['emulation_id']}-b{budget}-draw{draw}-depth{depth}-replay{replay}-lr{lr}"
        directory = root / identity
        directory.mkdir(exist_ok=True)
        scores = directory / "scores.json"
        if scores.exists():
            return json.loads(scores.read_text())
        old_train, _ = data.simulation(scenario, sim["new_attributes"])
        target = data.simulation_support(scenario, sim["new_attributes"], budget, draw)
        old_index = {i: j for j, i in enumerate(old_train.track_ids)}
        indices = [old_index[i] for i in target.track_ids]
        old_attributes = old_train.attribute_ids
        new_attributes = target.attribute_ids
        labels = np.column_stack([old_train.labels[indices], target.labels])
        support_path = directory / "support.csv"
        write_view(
            support_path,
            target.track_ids,
            target.audio_paths,
            old_attributes + new_attributes,
            labels,
        )
        replay_path = directory / "replay.csv"
        replay_indices = [old_index[i] for i in replay_ids]
        if replay:
            write_view(
                replay_path,
                replay_ids,
                [old_train.audio_paths[i] for i in replay_indices],
                old_attributes,
                old_train.labels[replay_indices],
            )
        base, ordered = load_cnn(checkpoints[sim["emulation_id"]], args.device)
        if ordered != old_attributes:
            raise ValueError("simulation checkpoint attribute order differs")
        head_path = directory / "initializer.npz"
        features = []
        for path in target.audio_paths:
            wave = decode(path, 16000)
            features.append(
                cnn_windows(
                    base,
                    wave,
                    args.device,
                    features=True,
                    starts=ten_crop_starts(len(wave)),
                ).mean(axis=0)
            )
        penalty = (
            {8: 1, 32: 1, 128: 0.1}
            if sim["emulation_id"] == "E1"
            else {8: 10, 32: 1, 128: 0.1}
        )[budget]
        w, b = fit_attribute_heads(features, target.labels, penalty)
        np.savez(
            head_path,
            weights=w,
            intercepts=b,
            attributes=np.asarray(new_attributes),
            penalty=penalty,
            checkpoint_sha256=file_hash(checkpoints[sim["emulation_id"]]),
        )
        del base
        output = directory / "adapted.pt"
        adapt(
            argparse.Namespace(
                checkpoint=checkpoints[sim["emulation_id"]],
                head=str(head_path),
                initializer_kind="simulation-ten-crop",
                support=str(support_path),
                replay=str(replay_path) if replay else None,
                device=args.device,
                output=str(output),
                depth=depth,
                learning_rate=lr,
                updates=200,
                draw=draw,
                save_every=25,
            )
        )
        checks = json.loads(Path(str(output) + ".checks.json").read_text())
        cells = []
        for duration in [25, 100, 200]:
            model, attributes = load_cnn(
                output.with_suffix(f".step{duration:03}.pt"), args.device
            )
            prediction = []
            for path in validation.audio_paths:
                wave = decode(path, 16000)
                prediction.append(
                    cnn_windows(
                        model, wave, args.device, starts=ten_crop_starts(len(wave))
                    ).mean(axis=0)
                )
            prediction = np.stack(prediction)
            old_y = validation.labels[:, [vi[a] for a in old_attributes]]
            new_y = validation.labels[:, [vi[a] for a in new_attributes]]
            old_rmse = macro_rmse(prediction[:, :38], old_y)
            new_rmse = macro_rmse(prediction[:, 38:], new_y)
            cells.append(
                dict(
                    emulation_id=sim["emulation_id"],
                    budget=budget,
                    draw_id=draw,
                    depth=depth,
                    replay=replay,
                    learning_rate=lr,
                    duration=duration,
                    q=selection_score(old_rmse, new_rmse),
                    old_rmse=old_rmse,
                    new_rmse=new_rmse,
                    correctness=checks["frozen_state_unchanged"]
                    and checks["old_predictions_changed"],
                )
            )
            del model
        scores.write_text(json.dumps(cells, indent=2))
        return cells

    for sim, draw, depth, replay, lr in itertools.product(
        simulations, [0, 1], [1, 4, 7], [0, 256], [1e-5, 3e-5]
    ):
        rows.extend(trajectory(sim, 32, draw, depth, replay, lr))
    arms, gates = shortlist(rows)
    (root / "shortlist.json").write_text(
        json.dumps({"arms": arms, "replay_gates": gates}, indent=2)
    )
    for budget, arm, sim, draw in itertools.product(
        [8, 128], arms, simulations, [0, 1]
    ):
        rows.extend(
            trajectory(
                sim, budget, draw, arm["depth"], arm["replay"], arm["learning_rate"]
            )
        )
    recipes = {}
    for budget in [8, 32, 128]:
        candidates = selected_duration_rows(summarized_candidates(rows, budget))
        candidates = [
            r
            for r in candidates
            if (r["depth"], r["replay"], r["learning_rate"])
            in {(a["depth"], a["replay"], a["learning_rate"]) for a in arms}
        ]
        recipes[str(budget)] = choose_best(candidates)
    (root / "selection.json").write_text(
        json.dumps(
            {
                "recipes": recipes,
                "replay_gates": gates,
                "per_cell": rows,
                "actual_target_labels_used": False,
            },
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in [
        "index",
        "scenarios",
        "supports",
        "memberships",
        "checkpoints",
        "output",
    ]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--emulation", default="configs/paper/cnn-emulation.json")
    p.add_argument("--audio-root", default=".")
    p.add_argument("--device", default="cpu")
    execute(p.parse_args())


if __name__ == "__main__":
    main()
