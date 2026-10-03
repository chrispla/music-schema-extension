import csv
import json
import wave
import numpy as np
import pytest
from music_schema_extension.audio import preflight
from music_schema_extension.cli import quickstart
from music_schema_extension.data import BenchmarkData
from music_schema_extension.protocol import (
    consecutive_starts,
    consecutive_windows,
    fit_ridge,
    average_predictions,
)
from music_schema_extension.scoring import score, macro_rmse
from music_schema_extension.support import resolve_supports


def test_windows_and_repeat():
    assert consecutive_starts(9, 4) == [0, 4, 5]
    assert consecutive_starts(8, 4) == [0, 4]
    assert list(consecutive_windows(np.array([1, 2]), 5))[0].tolist() == [1, 2, 1, 2, 1]
    with pytest.raises(ValueError):
        list(consecutive_windows(np.array([]), 5))


def test_equal_recording_mean_feature_fit():
    # Recordings have different window counts. Direct recording-average
    # prediction loss equals fitting their feature means, with no row weighting.
    windows = [
        np.array([[0.0, 1.0], [2.0, 3.0]]),
        np.array([[3.0, 0.0]]),
        np.array([[1.0, 4.0], [5.0, 2.0], [6.0, 0.0]]),
    ]
    x = np.stack([a.mean(0) for a in windows])
    y = np.array([0.2, 0.9, 0.5])
    w, b = fit_ridge(x, y, 0.1)
    direct = np.array([(a @ w + b).mean() for a in windows])
    assert np.allclose(direct, x @ w + b, atol=1e-15)
    xc, yc = x - x.mean(0), y - y.mean()
    expected = np.linalg.solve(xc.T @ xc + len(x) * 0.1 * np.eye(2), xc.T @ yc)
    assert np.allclose(w, expected)
    assert np.isclose(b, y.mean() - x.mean(0) @ expected)
    assert average_predictions([[-1.0], [2.0]], clip=True).tolist() == [0.5]


def test_metric_is_attribute_macro_not_pooled():
    pred, target = np.array([[0.0, 0.0], [1.0, 0.0]]), np.zeros((2, 2))
    value, per = macro_rmse(pred, target)
    assert np.isclose(value, np.sqrt(0.5) / 2)
    assert not np.isclose(value, np.sqrt(np.mean((pred - target) ** 2)))


def test_score_strict_keys_and_zero_shot(tmp_path):
    quickstart(tmp_path)
    run = json.loads((tmp_path / "run.json").read_text())
    result = score(tmp_path / "predictions.csv", tmp_path / "index.csv", run)
    assert np.isclose(result["summary"][0]["mean_macro_rmse"], 0.1)
    assert result["summary"][0]["predictor_count"] == 1
    assert result["summary"][0]["sample_sd"] is None
    original = (tmp_path / "predictions.csv").read_text()
    for suffix, match in [
        ("example-b,breathiness,0.5\n", "Duplicate"),
        ("unknown,breathiness,0.2\n", "Unknown"),
        ("example-b,brightness,nan\n", "Nonfinite"),
    ]:
        (tmp_path / "predictions.csv").write_text(original + suffix)
        with pytest.raises(ValueError, match=match):
            score(tmp_path / "predictions.csv", tmp_path / "index.csv", run)
    (tmp_path / "predictions.csv").write_text(
        "track_id,attribute_id,prediction\nexample-a,breathiness,0.3\n"
    )
    with pytest.raises(ValueError, match="Incomplete"):
        score(tmp_path / "predictions.csv", tmp_path / "index.csv", run)


def test_isolated_label_views():
    scenarios = {
        "attribute_order": ["a", "b", "c"],
        "scenarios": [
            {
                "scenario_id": "s1",
                "base_attributes": ["a", "b"],
                "target_attributes": ["c"],
            },
            {
                "scenario_id": "s2",
                "base_attributes": ["a", "c"],
                "target_attributes": ["b"],
            },
        ],
    }
    rows = [
        {
            "track_id": "1",
            "split": "train",
            "audio_path": "1.wav",
            "a": "0.1",
            "b": "0.2",
            "c": "0.9",
        },
        {
            "track_id": "2",
            "split": "validation",
            "audio_path": "2.wav",
            "a": "0.3",
            "b": "0.8",
            "c": "0.9",
        },
        {
            "track_id": "3",
            "split": "test",
            "audio_path": "3.wav",
            "a": "0.7",
            "b": "0.8",
            "c": "0.9",
        },
    ]
    data = BenchmarkData(
        rows,
        scenarios,
        {
            "cells": [
                {"scenario_id": "s1", "budget": 1, "draw_id": "0", "track_ids": ["1"]}
            ]
        },
    )
    assert data.prediction_inputs().labels is None
    assert data.prediction_inputs().attribute_ids == ()
    assert data.selection().attribute_ids == ("a",)
    assert data.base_training("s1").labels.shape == (1, 2)
    assert data.support("s1", 1, "0").labels.tolist() == [[0.9]]
    assert not hasattr(data.support("s1", 1, "0"), "_rows")


def test_adapted_draw_sd_and_forgetting(tmp_path):
    quickstart(tmp_path)
    run = {
        "model_id": "adapted",
        "prediction_kind": "adapted",
        "prediction_semantics": "raw",
        "track_ids": ["example-a", "example-b"],
        "scenarios": [
            {
                "scenario_id": "s",
                "target_attributes": ["breathiness"],
                "base_attributes": ["brightness"],
            }
        ],
        "cells": [
            {"scenario_id": "s", "budget": 8, "draw_id": str(d)} for d in range(2)
        ],
    }
    with (tmp_path / "adapted.csv").open("w", newline="") as f:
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
        for draw in range(2):
            for track, target, base in [
                ("example-a", 0.2, 0.1),
                ("example-b", 0.6, 0.8),
            ]:
                writer.writerow(
                    ["s", 8, draw, track, "breathiness", target + draw * 0.1]
                )
                writer.writerow(["s", 8, draw, track, "brightness", base + 0.1])
    (tmp_path / "before.csv").write_text(
        "track_id,attribute_id,prediction\nexample-a,brightness,0.1\nexample-b,brightness,0.8\n"
    )
    result = score(
        tmp_path / "adapted.csv", tmp_path / "index.csv", run, tmp_path / "before.csv"
    )
    summary = result["summary"][0]
    assert summary["actual_draw_count"] == 2
    assert np.isclose(summary["mean_macro_rmse"], 0.05)
    assert np.isclose(summary["sample_sd"], np.std([0.0, 0.1], ddof=1))
    assert np.isclose(summary["mean_forgetting_rmse_change"], 0.1)
    run["cells"].append(run["cells"][0])
    with pytest.raises(ValueError, match="Duplicate run cells"):
        score(tmp_path / "adapted.csv", tmp_path / "index.csv", run)


def test_policies_nested_label_blind():
    cells = [
        {
            "scenario_id": s,
            "budget": k,
            "draw_id": "original",
            "track_ids": [str(i) for i in range(k)],
        }
        for s in ["e1", "e2"]
        for k in [1, 2]
    ]
    manifest = {"cells": cells}
    with pytest.raises(ValueError, match="Original"):
        resolve_supports(manifest, ["0", "test"], ["test"])
    partial = resolve_supports(manifest, ["0", "test"], ["test"], "partial")
    assert len(partial["cells"]) == 2
    assert all(c["budget"] == 1 for c in partial["cells"])
    resampled = resolve_supports(
        manifest,
        ["0", "1", "2", "test"],
        ["test"],
        "resampled",
        ["2", "1", "0"],
        seed=10,
    )
    assert len(resampled["cells"]) == 32
    for draw in range(8):
        selected = [c for c in resampled["cells"] if c["draw_id"] == str(draw)]
        assert selected[0]["track_ids"] == selected[1]["track_ids"]
        assert selected[0]["track_ids"] == selected[2]["track_ids"][:1]


def test_audio_decode_failures_and_cache_invalidation(tmp_path):
    path = tmp_path / "good.wav"

    def make_wav(frames):
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(np.arange(frames, dtype=np.int16).tobytes())

    make_wav(160)
    (tmp_path / "bad.wav").write_bytes(b"not audio")
    rows = [
        {"track_id": name, "split": "test", "audio_path": name + ".wav"}
        for name in ["good", "bad", "absent"]
    ]
    cache = tmp_path / "cache.json"
    result = preflight(rows, tmp_path, cache)
    assert result["coverage"]["test"] == {"ok": 1, "decode_failed": 1, "absent": 1}
    assert preflight(rows, tmp_path, cache)["recordings"][0]["cached"]
    make_wav(320)
    result = preflight(rows, tmp_path, cache)
    assert result["recordings"][0]["duration_seconds"] == 0.02
    assert not result["recordings"][0].get("cached")
