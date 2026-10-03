import numpy as np
import pytest
from baselines.reference import (
    clap_window_ratings,
    expected_rating,
    recording_means,
    fit_attribute_heads,
    apply_heads,
    random_crop_start,
    ten_crop_starts,
)
from music_schema_extension.protocol import fit_ridge


def test_nonlinear_clap_order():
    audio = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    text = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    result = clap_window_ratings(audio, text, [0, 1], 0.1)
    expected = np.mean(
        [
            expected_rating(np.array([1.0, 0.0]), [0, 1], 0.1),
            expected_rating(np.array([0.0, 1.0]), [0, 1], 0.1),
            expected_rating(np.array([0.0, 1.0]), [0, 1], 0.1),
        ]
    )
    np.testing.assert_allclose(result, [expected], atol=1e-14)
    wrong = expected_rating((audio @ text[0].T).mean(axis=0), [0, 1], 0.1)
    assert abs(float(result[0]) - wrong) > 0.2


def test_unequal_window_fit_equal_recordings():
    windows = np.array([[0.0], [2.0], [0.0], [2.0], [4.0], [6.0]])
    offsets = np.array([0, 2, 6])
    labels = np.array([[0.0], [1.0]])
    means = recording_means(windows, offsets)
    weights, bias = fit_attribute_heads(means, labels, 0)
    np.testing.assert_allclose(weights, [[0.5]], atol=1e-12)
    np.testing.assert_allclose(bias, [-0.5], atol=1e-12)
    wrong, _ = fit_ridge(windows, np.repeat(labels, np.diff(offsets), axis=0), 0)
    assert abs(wrong.item() - weights.item()) > 0.1
    np.testing.assert_allclose(
        (windows[:2] @ weights + bias).mean(axis=0),
        means[0] @ weights + bias,
        atol=1e-14,
    )


def test_cnn_learning_rate_selection():
    pytest.importorskip("torch")
    from baselines.training import TrainingError, select_scenario_candidate

    candidates = [
        {"best_rmse": 0.2, "learning_rate": 1e-4},
        {"best_rmse": 0.1, "learning_rate": 3e-4},
    ]
    assert select_scenario_candidate(candidates) is candidates[1]
    candidates[1]["best_rmse"] = 0.2 - 0.5e-4
    assert select_scenario_candidate(candidates) is candidates[0]
    for value in (np.nan, np.inf):
        candidates[1]["best_rmse"] = value
        with pytest.raises(TrainingError, match="nonfinite"):
            select_scenario_candidate(candidates)


def test_per_attribute_similarity_heads():
    x = np.array([[[0], [3]], [[1], [2]], [[2], [1]]], dtype=float)
    y = np.array([[0.1, 0.2], [0.4, 0.5], [0.7, 0.8]])
    w, b = fit_attribute_heads(x, y, 0)
    np.testing.assert_allclose(apply_heads(x, w, b), y, atol=1e-12)


def test_original_crop_hash():
    import hashlib

    n = 123456
    expected = int.from_bytes(hashlib.sha256(b"17:4:000001").digest()[:8], "big") % (
        n - 59049 + 1
    )
    assert random_crop_start("000001", 4, n) == expected
    assert ten_crop_starts(59049) == (0,) * 10
    assert ten_crop_starts(59050) == (0, 0, 0, 0, 0, 1, 1, 1, 1, 1)


def test_mf_probability_and_strict_numeric_parser():
    from baselines.music_flamingo import probability_prediction, parse_decimal_rating

    result = probability_prediction([1000, 1001], [0, 1])
    assert result["prediction"] == pytest.approx(1 / (1 + np.exp(-1)))
    assert parse_decimal_rating("Rating: 0.125")["value"] == 0.125
    assert parse_decimal_rating("Rating: 0.1 or Rating: 0.9")["value"] is None


def test_crop_stream_save_reload():
    pytest.importorskip("torch")
    from baselines.adaptation import CropStream

    original = CropStream.create(8, 0, "support")
    original.next()
    restored = CropStream.restore(original.state())
    for _ in range(3):
        a, b = original.next()
        c, d = restored.next()
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_mf_numeric_native_multimodal_prefill():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from baselines.music_flamingo import _constrained_decimal_generate

    class Model:
        device = "cpu"
        generation_config = SimpleNamespace(eos_token_id=2)

        def __init__(self):
            self.calls = []

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            logits = torch.zeros((1, 1, 3))
            logits[0, 0, 1 if len(self.calls) == 1 else 2] = 5
            return SimpleNamespace(logits=logits, past_key_values=object())

    model = Model()
    features = torch.ones((1, 4, 3))
    result, truncated, _ = _constrained_decimal_generate(
        model,
        {
            "input_ids": torch.tensor([[0]]),
            "attention_mask": torch.ones((1, 1)),
            "input_features": features,
        },
        {1: {2: {}}},
        torch,
    )
    assert model.calls[0]["input_features"] is features
    assert "input_features" not in model.calls[1]
    assert result.tolist() == [[1]] and not truncated


def test_original_membership_and_replay_binding():
    from baselines.reference import validate_paper_membership, replay_order

    support = [f"s{i}" for i in range(8)]
    membership = {"train": support + [f"t{i}" for i in range(300)]}
    manifest = {
        "cells": [
            {"scenario_id": "E1", "budget": 8, "draw_id": 0, "track_ids": support},
            {"scenario_id": "E1", "budget": 128, "draw_id": 0, "track_ids": support},
        ]
    }
    replay = replay_order(membership["train"], set(support))
    validate_paper_membership(support, replay, "E1", 8, 0, manifest, membership)
    with pytest.raises(ValueError, match="support IDs/order"):
        validate_paper_membership(
            support[::-1], replay, "E1", 8, 0, manifest, membership
        )
    with pytest.raises(ValueError, match="replay IDs/order"):
        validate_paper_membership(
            support, replay[::-1], "E1", 8, 0, manifest, membership
        )


def test_frozen_cnn_selection_keeps_both_scenarios(tmp_path):
    import csv, json
    from types import SimpleNamespace
    from baselines.selection import select

    ids = [f"t{i}" for i in range(128)]
    validation = ["v0", "v1"]
    scenarios = {
        "attribute_order": ["a", "b", "t1", "t2"],
        "scenarios": [
            {
                "scenario_id": "E1",
                "base_attributes": ["a", "b", "t2"],
                "target_attributes": ["t1"],
            },
            {
                "scenario_id": "E2",
                "base_attributes": ["a", "b", "t1"],
                "target_attributes": ["t2"],
            },
        ],
    }
    with (tmp_path / "index.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["track_id", "split", "audio_path", "a", "b", "t1", "t2"])
        for j, i in enumerate(ids + validation):
            writer.writerow(
                [
                    i,
                    "train" if i in ids else "validation",
                    "",
                    (j % 7) / 7,
                    (j % 5) / 5,
                    0.5,
                    0.5,
                ]
            )
    (tmp_path / "scenarios.json").write_text(json.dumps(scenarios))
    cells = [
        dict(scenario_id=s, budget=k, draw_id=d, track_ids=ids[:k])
        for s in ["E1", "E2"]
        for k in [8, 32, 128]
        for d in range(8)
    ]
    (tmp_path / "supports.json").write_text(json.dumps({"cells": cells}))
    (tmp_path / "memberships.json").write_text(
        json.dumps({"train": ids, "validation": validation, "test": []})
    )
    candidates = []
    rng = np.random.default_rng(17)
    for scenario in ["E1", "E2"]:
        np.savez(
            tmp_path / (scenario + "-train.npz"),
            track_ids=ids,
            features=rng.normal(size=(128, 2)),
            offsets=np.arange(129),
        )
        np.savez(
            tmp_path / (scenario + "-validation.npz"),
            track_ids=validation,
            features=rng.normal(size=(2, 2)),
            offsets=np.arange(3),
        )
        candidates.append(
            dict(
                candidate_id=scenario,
                scenario_id=scenario,
                train_features=scenario + "-train.npz",
                validation_features=scenario + "-validation.npz",
            )
        )
    (tmp_path / "candidates.json").write_text(json.dumps({"candidates": candidates}))
    args = SimpleNamespace(
        index=tmp_path / "index.csv",
        scenarios=tmp_path / "scenarios.json",
        supports=tmp_path / "supports.json",
        memberships=tmp_path / "memberships.json",
        candidates=tmp_path / "candidates.json",
        output=tmp_path / "selected.json",
        method="frozen",
        ridge_grid="cnn",
    )
    select(args)
    selected = json.loads((tmp_path / "selected.json").read_text())["selected"]
    assert set(selected) == {"E1", "E2"}
    assert selected["E1"]["checkpoint"] == "E1" and selected["E2"]["checkpoint"] == "E2"
    assert {r["budget"] for r in selected["E1"]["support"]} == {8, 32, 128}


def test_long_recording_caps(monkeypatch):
    from music_schema_extension.protocol import consecutive_starts
    from baselines.reference import CNN_RATE, CNN_WIDTH, CLAP_WIDTH
    from baselines import music_flamingo as mf

    # CNN and CLAP retain the tail beyond ten minutes.
    assert (
        consecutive_starts(601 * CNN_RATE, CNN_WIDTH)[-1] + CNN_WIDTH == 601 * CNN_RATE
    )
    assert consecutive_starts(601 * 48000, CLAP_WIDTH)[-1] + CLAP_WIDTH == 601 * 48000
    pytest.importorskip("torch")
    from types import SimpleNamespace

    class Seen(Exception):
        pass

    def capture(processor, conversation, device, dtype):
        audio = conversation[0]["content"][0]["audio"]
        assert len(audio) == 600 * 16000
        raise Seen

    monkeypatch.setattr(mf, "_encoded", capture)
    monkeypatch.setattr(mf, "render_prompt", lambda *a: {"text": "fixture"})
    with pytest.raises(Seen):
        mf.predict(
            SimpleNamespace(device="cpu", dtype=None),
            None,
            np.zeros(601 * 16000, dtype=np.float32),
            {},
        )


def test_streamed_fitted_head_inference(monkeypatch, tmp_path):
    from baselines import run
    from baselines.reference import file_hash, load_head
    import csv, json

    checkpoint = tmp_path / "encoder.pt"
    checkpoint.write_bytes(b"fixture")
    head = tmp_path / "head.npz"
    np.savez(
        head,
        weights=np.array([[1.0], [2.0]]),
        intercepts=[0.25],
        attributes=["target"],
        family="embedding",
        feature_checkpoint_sha256=file_hash(checkpoint),
    )
    with pytest.raises(ValueError, match="checkpoint differs"):
        load_head(head, "another encoder")
    inputs = tmp_path / "inputs.csv"
    inputs.write_text("track_id,audio_path\na,a.wav\nb,b.wav\n")
    scenarios = tmp_path / "scenarios.json"
    scenarios.write_text(json.dumps({"scenarios": []}))
    output = tmp_path / "predictions.csv"
    args = run.parser().parse_args(
        [
            "infer",
            "--model",
            "cnn",
            "--checkpoint",
            str(checkpoint),
            "--head",
            str(head),
            "--inputs",
            str(inputs),
            "--output",
            str(output),
            "--scenarios",
            str(scenarios),
        ]
    )
    events = []
    monkeypatch.setattr(run, "load_cnn", lambda *a: (object(), ("base",)))

    def decode(*a):
        events.append("decode")
        return np.ones(4)

    def windows(*a, **kwargs):
        assert kwargs["features"]
        events.append("predict")
        return np.array([[0.0, 1.0], [2.0, 3.0]])

    monkeypatch.setattr(run, "decode", decode)
    monkeypatch.setattr(run, "cnn_windows", windows)
    run.infer(args)
    assert events == ["decode", "predict", "decode", "predict"]
    with output.open() as stream:
        assert [float(row["prediction"]) for row in csv.DictReader(stream)] == [
            5.25,
            5.25,
        ]
    args.model = "clap"
    args.prompt_bank = str(tmp_path / "unused.json")
    monkeypatch.setattr(run, "load_clap", lambda *a: object())
    monkeypatch.setattr(
        run, "clap_windows", lambda *a: np.array([[0.0, 1.0], [2.0, 3.0]])
    )
    run.infer(args)
    with output.open() as stream:
        assert [float(row["prediction"]) for row in csv.DictReader(stream)] == [
            5.25,
            5.25,
        ]
    args.output = str(tmp_path / "failed.csv")

    def missing(*a):
        raise FileNotFoundError("missing audio")

    monkeypatch.setattr(run, "decode", missing)
    with pytest.raises(ValueError, match="required baseline audio failed"):
        run.infer(args)
    assert not (tmp_path / "failed.csv").exists()
    assert (tmp_path / "failed.csv.audio-failures.json").exists()
