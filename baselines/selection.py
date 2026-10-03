"""Shared-base validation selection from local frozen feature caches.

Cache manifest JSON candidates contain candidate_id, checkpoint_id, bank, style,
train_features, validation_features and text_embeddings (NPZ key embeddings).
Feature NPZs use track_ids/features/offsets, as emitted by baselines.run infer.
No test input is accepted. Paths resolve relative to the manifest.
"""

import argparse, json
from pathlib import Path
import numpy as np
from music_schema_extension.data import BenchmarkData
from baselines.reference import (
    recording_means,
    clap_window_ratings,
    similarity_features,
    fit_attribute_heads,
    apply_heads,
)


def macro_rmse(prediction, labels):
    error = (np.clip(prediction, 0, 1) - labels) ** 2
    if not np.isfinite(error).any(axis=0).all():
        raise ValueError("selection attribute has no observed validation labels")
    return float(np.sqrt(np.nanmean(error, axis=0)).mean())


def cache(path):
    value = np.load(path, allow_pickle=False)
    ids = list(value["track_ids"].astype(str))
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate feature IDs")
    return value, {track: i for i, track in enumerate(ids)}


def select(args):
    data = BenchmarkData.from_files(
        args.index, args.scenarios, args.supports, memberships_json=args.memberships
    )
    validation = data.selection()
    scenario = json.loads(Path(args.scenarios).read_text())["scenarios"][0][
        "scenario_id"
    ]
    training = data.base_training(scenario)
    train_label_ids = {i: j for j, i in enumerate(training.track_ids)}
    columns = [training.attribute_ids.index(a) for a in validation.attribute_ids]
    root = Path(args.candidates).parent
    specs = json.loads(Path(args.candidates).read_text())["candidates"]
    rows = []
    for spec in specs:
        if args.method == "frozen" and args.ridge_grid == "cnn":
            if "scenario_id" not in spec:
                raise ValueError("CNN frozen candidate requires scenario_id")
            scenario = spec["scenario_id"]
            training = data.base_training(scenario)
            train_label_ids = {i: j for j, i in enumerate(training.track_ids)}
            columns = [
                training.attribute_ids.index(a) for a in validation.attribute_ids
            ]
        val, vi = cache(root / spec["validation_features"])
        if set(val["track_ids"].astype(str)) != set(validation.track_ids):
            raise ValueError(
                "validation cache must equal frozen shared-base membership"
            )
        val_idx = [vi[i] for i in validation.track_ids]
        if args.method == "zero-shot":
            text = np.load(root / spec["text_embeddings"], allow_pickle=False)
            ta = list(text["attributes"].astype(str))
            tv = text["embeddings"][[ta.index(a) for a in validation.attribute_ids]]
            boundaries = val["offsets"]
            for anchors in [2, 5]:
                for temperature in [0.01, 0.03, 0.07, 0.1, 0.2, 0.5, 1.0]:
                    tx = tv[:, [0, -1]] if anchors == 2 else tv
                    predicted = np.stack(
                        [
                            clap_window_ratings(
                                val["features"][boundaries[i] : boundaries[i + 1]],
                                tx,
                                [0, 1] if anchors == 2 else [0, 0.25, 0.5, 0.75, 1],
                                temperature,
                            )
                            for i in val_idx
                        ]
                    )
                    rows.append(
                        dict(
                            candidate_id=spec["candidate_id"],
                            scenario_id=scenario,
                            anchors=anchors,
                            temperature=temperature,
                            validation_rmse=macro_rmse(predicted, validation.labels),
                        )
                    )
            continue
        train, ti = cache(root / spec["train_features"])
        if set(train["track_ids"].astype(str)) != set(training.track_ids):
            raise ValueError(
                "train feature cache must equal frozen training membership"
            )
        train_mean = recording_means(train["features"], train["offsets"])
        val_mean = recording_means(val["features"], val["offsets"])[val_idx]
        families = (
            ["embedding"]
            if args.method == "frozen"
            else ["endpoint_difference", "two", "five"]
        )
        if args.method == "similarity":
            text = np.load(root / spec["text_embeddings"], allow_pickle=False)
            ta = list(text["attributes"].astype(str))
            tv = text["embeddings"][[ta.index(a) for a in validation.attribute_ids]]
        for family in families:
            train_x = (
                train_mean
                if family == "embedding"
                else similarity_features(train_mean, tv, family)
            )
            val_x = (
                val_mean
                if family == "embedding"
                else similarity_features(val_mean, tv, family)
            )
            if args.method == "frozen" and args.ridge_grid == "clap":
                full_ids = [i for i in training.track_ids if i in ti]
                for penalty in (
                    [0, 0.0001, 0.001, 0.01, 0.1, 1]
                    if args.ridge_grid == "clap"
                    else [0, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
                ):
                    w, b = fit_attribute_heads(
                        train_x[[ti[i] for i in full_ids]],
                        training.labels[[train_label_ids[i] for i in full_ids]][
                            :, columns
                        ],
                        penalty,
                    )
                    rows.append(
                        dict(
                            candidate_id=spec["candidate_id"],
                            scenario_id=scenario,
                            family=family,
                            budget="base",
                            draw="",
                            penalty=penalty,
                            validation_rmse=macro_rmse(
                                apply_heads(val_x, w, b), validation.labels
                            ),
                        )
                    )
            for budget in [8, 32, 128]:
                for draw in range(8):
                    ids = data.support(scenario, budget, draw).track_ids
                    x = train_x[[ti[i] for i in ids]]
                    y = training.labels[[train_label_ids[i] for i in ids]][:, columns]
                    for penalty in (
                        [0]
                        if args.method == "similarity"
                        else (
                            [0, 0.0001, 0.001, 0.01, 0.1, 1]
                            if args.ridge_grid == "clap"
                            else [0, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]
                        )
                    ):
                        w, b = fit_attribute_heads(x, y, penalty)
                        rows.append(
                            dict(
                                candidate_id=spec["candidate_id"],
                                scenario_id=scenario,
                                family=family,
                                budget=budget,
                                draw=draw,
                                penalty=penalty,
                                validation_rmse=macro_rmse(
                                    apply_heads(val_x, w, b), validation.labels
                                ),
                            )
                        )
    groups = {}
    for row in rows:
        key = tuple(
            (k, row[k])
            for k in [
                "candidate_id",
                "scenario_id",
                "family",
                "anchors",
                "temperature",
                "penalty",
            ]
            if k in row
        )
        # Frozen penalties are selected separately by budget.
        if args.method == "frozen":
            key += (("budget", row["budget"]),)
        groups.setdefault(key, []).append(row["validation_rmse"])
    summary = [
        dict(key, validation_rmse=float(np.mean(values)), cells=len(values))
        for key, values in groups.items()
    ]
    summary.sort(
        key=lambda row: (
            row["validation_rmse"],
            row["candidate_id"],
            row.get("anchors", 0),
            row.get("penalty", 0),
        )
    )
    selected = summary[0]
    if args.method == "frozen":
        checkpoints = {}
        for candidate in sorted({r["candidate_id"] for r in summary}):
            support = [
                min(
                    [
                        r
                        for r in summary
                        if r["candidate_id"] == candidate and r["budget"] == k
                    ],
                    key=lambda r: (r["validation_rmse"], r["penalty"]),
                )
                for k in [8, 32, 128]
            ]
            base = (
                min(
                    [
                        r
                        for r in summary
                        if r["candidate_id"] == candidate and r["budget"] == "base"
                    ],
                    key=lambda r: (r["validation_rmse"], r["penalty"]),
                )
                if args.ridge_grid == "clap"
                else None
            )
            checkpoints[candidate] = {
                "rank_score": float(np.mean([r["validation_rmse"] for r in support])),
                "support": support,
                "base": base,
            }
        if args.ridge_grid == "cnn":
            selected = {}
            for scenario_id in sorted({r["scenario_id"] for r in summary}):
                eligible = {
                    r["candidate_id"]
                    for r in summary
                    if r["scenario_id"] == scenario_id
                }
                chosen = min(eligible, key=lambda c: (checkpoints[c]["rank_score"], c))
                selected[scenario_id] = {"checkpoint": chosen, **checkpoints[chosen]}
        else:
            chosen = min(checkpoints, key=lambda c: (checkpoints[c]["rank_score"], c))
            selected = {"checkpoint": chosen, **checkpoints[chosen]}

    output = {
        "method": args.method,
        "selection_attributes": list(validation.attribute_ids),
        "selection_recordings": len(validation.track_ids),
        "selected": selected,
        "comparison": summary,
        "per_cell": rows,
    }
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(selected))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in [
        "index",
        "scenarios",
        "supports",
        "memberships",
        "candidates",
        "output",
    ]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--ridge-grid", choices=["clap", "cnn"], default="clap")
    p.add_argument(
        "--method", choices=["zero-shot", "similarity", "frozen"], required=True
    )
    select(p.parse_args())


if __name__ == "__main__":
    main()
