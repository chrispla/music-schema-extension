import json

import pytest

from music_schema_extension.protocol import PROTOCOL_VERSION, digest
from scripts.plot_results import ROOT, SCENARIOS, load_scores, plot


def score_file(path, value, draw="0"):
    cohort = json.loads((ROOT / "configs/paper/memberships.json").read_text())["test"]
    attributes = json.loads((ROOT / "configs/paper/scenarios.json").read_text())[
        "scenarios"
    ][0]["target_attributes"]
    result = {
        "protocol_version": PROTOCOL_VERSION,
        "status": "scored",
        "model_id": "Example model",
        "prediction_kind": "adapted",
        "variant": "original",
        "cohort_hash": digest(cohort),
        "data_hash": "synthetic-label-index",
        "support_hash": digest(
            json.loads((ROOT / "configs/paper/supports.json").read_text())["cells"]
        ),
        "coverage": {"recordings": len(cohort)},
        "per_draw": [
            {
                "scenario_id": SCENARIOS[0],
                "budget": 8,
                "draw_id": draw,
                "macro_rmse": value,
                "recording_count": len(cohort),
                "per_attribute_rmse": dict.fromkeys(attributes, value),
            }
        ],
    }
    path.write_text(json.dumps(result))
    return result


def test_merge_draws_without_averaging_reported_standard_deviations(tmp_path):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    score_file(first, 0.1)
    score_file(second, 0.3, "1")
    row = load_scores([first, second])[0]
    assert row["rmse"] == pytest.approx(0.2)
    assert row["sd"] == pytest.approx(0.2 / 2**0.5)
    assert row["draws"] == 2
    assert load_scores([first])[0]["sd"] is None
    with pytest.raises(ValueError, match="Duplicate result"):
        load_scores([first, first])


@pytest.mark.parametrize(
    "change, message",
    [
        ({"cohort_hash": "different"}, "original paper test cohort"),
        ({"variant": "resampled-fixture"}, "original paper test cohort"),
        ({"support_hash": "different"}, "original support sets"),
    ],
)
def test_reject_incompatible_paper_comparisons(tmp_path, change, message):
    path = tmp_path / "scores.json"
    result = score_file(path, 0.2)
    result.update(change)
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match=message):
        load_scores([path])
    assert load_scores([path], include_paper=False)[0]["rmse"] == 0.2
    other = tmp_path / "other.json"
    score_file(other, 0.3, "1")
    with pytest.raises(
        ValueError,
        match="same support sets"
        if "support_hash" in change
        else "same test recordings",
    ):
        load_scores([path, other], include_paper=False)


def test_require_adaptation_provenance_and_protect_paper_assets(tmp_path):
    path = tmp_path / "scores.json"
    result = score_file(path, 0.2)
    result.pop("support_hash")
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="need support_hash"):
        load_scores([path])
    for output in [
        ROOT / "figures/benchmark-results.png",
        ROOT / "results/paper/benchmark.png",
    ]:
        with pytest.raises(ValueError, match="outside the shipped paper"):
            plot([], output)
