"""Strict ID-aligned long-form prediction scoring."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .data import load_evaluator_labels, read_index
from .protocol import PROTOCOL_VERSION, digest
from .manifests import validate_manifest


def evaluation_label_hash(index_csv, ids):
    """Hash evaluation ratings independently of local paths and CSV formatting."""
    rows = {r["track_id"]: r for r in read_index(index_csv)}
    metadata = {"track_id", "split", "audio_path", "duration_seconds", "sha256"}
    attributes = sorted(set(next(iter(rows.values()))) - metadata)
    return digest(
        {
            "attributes": attributes,
            "recordings": [
                [
                    i,
                    [
                        float(rows[i][a]) if rows[i].get(a, "") else None
                        for a in attributes
                    ],
                ]
                for i in sorted(ids)
            ],
        }
    )


def read_predictions(path, adapted=False):
    required = {"track_id", "attribute_id", "prediction"}
    if adapted:
        required |= {"scenario_id", "budget", "draw_id"}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Prediction CSV requires {sorted(required)}")
        rows = list(reader)
    result = {}
    for row in rows:
        try:
            value = float(row["prediction"])
        except (ValueError, TypeError):
            raise ValueError("Predictions must be numeric") from None
        if not np.isfinite(value):
            raise ValueError("Nonfinite prediction")
        key = (
            (
                row["scenario_id"],
                str(int(row["budget"])),
                row["draw_id"],
                row["track_id"],
                row["attribute_id"],
            )
            if adapted
            else (row["track_id"], row["attribute_id"])
        )
        if key in result:
            raise ValueError(f"Duplicate prediction key: {key}")
        result[key] = value
    return result


def macro_rmse(predictions, labels):
    per_attribute = np.sqrt(
        np.mean((np.asarray(predictions) - np.asarray(labels)) ** 2, axis=0)
    )
    return float(per_attribute.mean()), per_attribute


def score(prediction_csv, index_csv, manifest, before_csv=None):
    """Manifest freezes cohorts and cells; zero-shot has one predictor per scenario.

    Required manifest: model_id, prediction_kind ('zero-shot'/'adapted'),
    prediction_semantics ('raw'/'clipped'), track_ids, scenarios (each with
    scenario_id and target_attributes), and cells for adapted runs.
    Optional base_attributes plus before_csv add paired forgetting.
    """
    kind = manifest["prediction_kind"]
    if kind not in {"zero-shot", "adapted"}:
        raise ValueError("prediction_kind must be zero-shot or adapted")
    semantics = manifest["prediction_semantics"]
    if semantics not in {"raw", "clipped"}:
        raise ValueError("prediction_semantics must be raw or clipped")
    adapted = kind == "adapted"
    pred = read_predictions(prediction_csv, adapted)
    before = read_predictions(before_csv, False) if before_csv else None
    ids = manifest["track_ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Evaluation cohort must contain unique IDs and be nonempty")
    frozen = validate_manifest(manifest, index_csv)
    scenario_map = {s["scenario_id"]: s for s in manifest["scenarios"]}
    if len(scenario_map) != len(manifest["scenarios"]):
        raise ValueError("Duplicate scenario definitions")
    if not scenario_map:
        raise ValueError("At least one scenario is required")
    for s in scenario_map.values():
        attrs = s["target_attributes"]
        if not attrs or len(set(attrs)) != len(attrs):
            raise ValueError("Target attributes must be nonempty and unique")
    cells = (
        manifest.get("cells", [])
        if adapted
        else [{"scenario_id": s} for s in scenario_map]
    )
    if adapted:
        identities = [
            (c["scenario_id"], str(int(c["budget"])), str(c["draw_id"])) for c in cells
        ]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate run cells")
    if adapted and not cells:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "status": "no_result",
            "reason": "No complete support cells retained",
            "actual_draw_count": 0,
        }
    expected_keys, allowed_keys, results = set(), set(), []
    all_attributes = set(manifest.get("attribute_order", [])) | {
        a
        for s in scenario_map.values()
        for key in ("target_attributes", "base_attributes")
        for a in s.get(key, [])
    }
    for cell in cells:
        scenario = scenario_map[cell["scenario_id"]]
        attributes = scenario["target_attributes"]
        prefix = (
            (cell["scenario_id"], str(int(cell["budget"])), str(cell["draw_id"]))
            if adapted
            else ()
        )
        expected = {prefix + (i, a) for i in ids for a in attributes}
        expected_keys |= expected
        allowed_keys |= {prefix + (i, a) for i in ids for a in all_attributes}
        missing = expected - pred.keys()
        if missing:
            raise ValueError(
                f"Incomplete prediction coverage: {len(missing)} missing keys in {cell}"
            )
        raw = np.array([[pred[prefix + (i, a)] for a in attributes] for i in ids])
        if semantics == "clipped" and ((raw < 0).any() or (raw > 1).any()):
            raise ValueError("Clipped predictions must lie in [0,1]")
        evaluated = np.clip(raw, 0, 1) if semantics == "raw" else raw
        labels = load_evaluator_labels(index_csv, ids, attributes)
        rmse, per = macro_rmse(evaluated, labels)
        result = {
            **cell,
            "macro_rmse": rmse,
            "recording_count": len(ids),
            "per_attribute_rmse": dict(zip(attributes, per.tolist())),
        }
        if semantics == "raw":
            result["raw_macro_rmse"] = macro_rmse(raw, labels)[0]
        base = scenario.get("base_attributes", [])
        if before is not None:
            if not base:
                raise ValueError(
                    "Forgetting requires explicit identical base attributes"
                )
            keys = {prefix + (i, a) for i in ids for a in base}
            if (
                not keys <= pred.keys()
                or not {(i, a) for i in ids for a in base} <= before.keys()
            ):
                raise ValueError(
                    "Forgetting requires complete paired base predictions on the same cohort"
                )
            after_values = np.array(
                [[pred[prefix + (i, a)] for a in base] for i in ids]
            )
            before_values = np.array([[before[(i, a)] for a in base] for i in ids])
            if semantics == "clipped" and (
                ((before_values < 0) | (before_values > 1)).any()
                or ((after_values < 0) | (after_values > 1)).any()
            ):
                raise ValueError("Clipped before/after predictions must lie in [0,1]")
            base_labels = load_evaluator_labels(index_csv, ids, base)
            result["forgetting_rmse_change"] = (
                macro_rmse(np.clip(after_values, 0, 1), base_labels)[0]
                - macro_rmse(np.clip(before_values, 0, 1), base_labels)[0]
            )
        results.append(result)
    unknown = pred.keys() - allowed_keys
    if unknown:
        raise ValueError(
            f"Unknown prediction IDs or cells: {len(unknown)} unexpected keys"
        )
    if before is not None and any(
        i not in ids or a not in all_attributes for i, a in before
    ):
        raise ValueError("Unknown before-adaptation IDs")
    groups = {}
    for row in results:
        key = (row["scenario_id"], row.get("budget"))
        groups.setdefault(key, []).append(row)
    summary = []
    for (scenario, budget), rows in groups.items():
        values = [r["macro_rmse"] for r in rows]
        entry = {
            "scenario_id": scenario,
            "budget": budget,
            "mean_macro_rmse": float(np.mean(values)),
            "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "actual_draw_count": len(values) if adapted else 0,
            "predictor_count": len(values),
            "draw_ids": [r["draw_id"] for r in rows] if adapted else [],
        }
        if before is not None:
            entry["mean_forgetting_rmse_change"] = float(
                np.mean([r["forgetting_rmse_change"] for r in rows])
            )
        summary.append(entry)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "status": "scored",
        "model_id": manifest["model_id"],
        "checkpoint": manifest.get("checkpoint", manifest.get("checkpoint_id")),
        "configuration": manifest.get("configuration", {}),
        "prediction_kind": kind,
        "prediction_semantics": semantics,
        "variant": manifest.get("variant", "custom"),
        "data_hash": hashlib.sha256(Path(index_csv).read_bytes()).hexdigest(),
        "label_hash": evaluation_label_hash(index_csv, ids),
        "cohort_hash": digest(ids),
        "support_hash": frozen["support_hash"]
        if frozen
        else manifest.get("support_hash"),
        "head_sha256": manifest.get("head_sha256"),
        "coverage": {
            "recordings": len(ids),
            "required_predictions": len(expected_keys),
            "provided_predictions": len(pred),
        },
        "summary": summary,
        "per_draw": results,
    }


def write_score(result, output_dir):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [f"Protocol: {result['protocol_version']}; status: {result['status']}"]
    for row in result.get("summary", []):
        sd = "unavailable" if row["sample_sd"] is None else f"{row['sample_sd']:.6f}"
        lines.append(
            f"{row['scenario_id']} K={row['budget']}: RMSE {row['mean_macro_rmse']:.6f}; SD {sd}; draws {row['actual_draw_count']}"
        )
    (root / "summary.txt").write_text("\n".join(lines) + "\n")
    with (root / "per_draw.csv").open("w", newline="") as f:
        fields = [
            "scenario_id",
            "budget",
            "draw_id",
            "macro_rmse",
            "raw_macro_rmse",
            "forgetting_rmse_change",
            "recording_count",
        ]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result.get("per_draw", []))
    with (root / "per_attribute.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario_id", "budget", "draw_id", "attribute_id", "rmse"])
        for row in result.get("per_draw", []):
            for attr, rmse in row["per_attribute_rmse"].items():
                writer.writerow(
                    [
                        row["scenario_id"],
                        row.get("budget", ""),
                        row.get("draw_id", ""),
                        attr,
                        rmse,
                    ]
                )
    return "\n".join(lines)
