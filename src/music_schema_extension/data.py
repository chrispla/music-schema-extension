"""Model-facing views contain only labels allowed at their protocol stage.

Index CSV: track_id,split,audio_path, then one column per attribute ID.
Scenarios JSON uses the paper's scenario_id/base_attributes/target_attributes.
Support JSON: {cells: [{scenario_id,budget,draw_id,track_ids}], ...}.
Keep reconstructed indices and annotations outside the public repository.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class DataView:
    track_ids: tuple
    audio_paths: tuple
    attribute_ids: tuple = ()
    labels: object = None


def read_index(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [r.get("track_id", "") for r in rows]
    if not rows or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Index must contain unique nonempty track_id values")
    if any(r.get("split") not in {"train", "validation", "test"} for r in rows):
        raise ValueError("Index split must be train, validation, or test")
    return rows


class BenchmarkData:
    """Construct stage views; do not pass this annotation holder to a model.

    Pass only a returned DataView to third-party code. Evaluators load their
    labels independently; prediction_inputs never carries labels or attribute
    values behind an observation mask.
    """

    @classmethod
    def from_files(
        cls,
        index_csv,
        scenario_json,
        support_json=None,
        audio_root=None,
        memberships_json=None,
    ):
        scenarios = json.loads(Path(scenario_json).read_text())
        supports = (
            json.loads(Path(support_json).read_text())
            if support_json
            else {"cells": []}
        )
        memberships = (
            json.loads(Path(memberships_json).read_text()) if memberships_json else None
        )
        return cls(read_index(index_csv), scenarios, supports, audio_root, memberships)

    def __init__(
        self, rows, scenarios, supports=None, audio_root=None, memberships=None
    ):
        ids = [r["track_id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate index IDs")
        self._rows = {r["track_id"]: dict(r) for r in rows}
        self._scenarios = {s["scenario_id"]: s for s in scenarios["scenarios"]}
        self._supports = supports or {"cells": []}
        self._audio_root = Path(audio_root or ".")
        self._memberships = memberships
        self.attributes = tuple(scenarios["attribute_order"])
        self.definitions = dict(scenarios.get("attribute_definitions", {}))
        self.shared_base_attributes = tuple(
            a
            for a in self.attributes
            if all(a in s["base_attributes"] for s in self._scenarios.values())
        )

    def scenario(self, scenario):
        s = self._scenarios[scenario]
        return {k: tuple(s[k]) for k in ("base_attributes", "target_attributes")}

    def _view(self, ids, attributes=()):
        ids, attributes = tuple(ids), tuple(attributes)
        rows = [self._rows[i] for i in ids]
        labels = None
        if attributes:
            labels = np.array(
                [
                    [float(r[a]) if r.get(a, "") else np.nan for a in attributes]
                    for r in rows
                ]
            )
            labels.setflags(write=False)
        paths = tuple(str(self._audio_root / r.get("audio_path", "")) for r in rows)
        return DataView(ids, paths, attributes, labels)

    def _split(self, split):
        if self._memberships is not None:
            ids = self._memberships[split]
            if len(set(ids)) != len(ids) or any(
                i not in self._rows or self._rows[i]["split"] != split for i in ids
            ):
                raise ValueError("Frozen membership disagrees with canonical index")
            return ids
        return [i for i, r in self._rows.items() if r["split"] == split]

    def prediction_inputs(self, split="test"):
        return self._view(self._split(split))

    def base_training(self, scenario):
        return self._view(
            self._split("train"), self._scenarios[scenario]["base_attributes"]
        )

    def support(self, scenario, budget, draw):
        cells = [
            c
            for c in self._supports["cells"]
            if c["scenario_id"] == scenario
            and int(c["budget"]) == int(budget)
            and str(c["draw_id"]) == str(draw)
        ]
        if len(cells) != 1:
            raise ValueError("Expected exactly one frozen support cell")
        ids = cells[0]["track_ids"]
        if (
            len(ids) != int(budget)
            or len(set(ids)) != len(ids)
            or any(
                i not in self._rows or self._rows[i]["split"] != "train" for i in ids
            )
        ):
            raise ValueError(
                "Support cell must contain K distinct canonical training recordings"
            )
        return self._view(ids, self._scenarios[scenario]["target_attributes"])

    def adaptation_support(self, scenario, budget, draw):
        """All permitted support annotations; no other training target labels."""
        view = self.support(scenario, budget, draw)
        attributes = (
            self._scenarios[scenario]["base_attributes"]
            + self._scenarios[scenario]["target_attributes"]
        )
        return self._view(view.track_ids, attributes)

    def replay(self, scenario, track_ids):
        """Explicit training membership with base labels only."""
        ids = tuple(track_ids)
        if len(set(ids)) != len(ids) or any(
            i not in self._rows or self._rows[i]["split"] != "train" for i in ids
        ):
            raise ValueError("Replay requires distinct canonical training IDs")
        return self._view(ids, self._scenarios[scenario]["base_attributes"])

    def selection(self, scenario=None):
        if scenario is not None:
            self._scenarios[scenario]  # validate identity
        return self._view(self._split("validation"), self.shared_base_attributes)

    def simulation(self, scenario, held_out_attributes):
        """38-to-seven simulation restricted to shared-base annotations."""
        held = tuple(held_out_attributes)
        if (
            len(held) != 7
            or len(set(held)) != 7
            or not set(held) <= set(self.shared_base_attributes)
            or len(self.shared_base_attributes) != 45
        ):
            raise ValueError(
                "Simulation must hold out seven of the 45 shared base attributes"
            )
        remaining = tuple(a for a in self.shared_base_attributes if a not in held)
        return self._view(self._split("train"), remaining), self._view(
            self._split("validation"), held
        )

    def simulation_support(self, scenario, held_out_attributes, budget, draw):
        """Seven emulated target annotations on the same frozen support IDs."""
        self.simulation(scenario, held_out_attributes)  # validate shared-base boundary
        permitted = self.support(scenario, budget, draw)
        return self._view(permitted.track_ids, held_out_attributes)

    def stopping_validation(self, scenario):
        """Paper CNN stopping cohort; separate from full-recording selection."""
        if (
            self._memberships is None
            or "cnn_stopping_validation" not in self._memberships
        ):
            raise ValueError("Exact paper CNN stopping membership is required")
        ids = self._memberships["cnn_stopping_validation"]
        if any(
            i not in self._rows or self._rows[i]["split"] != "validation" for i in ids
        ) or len(set(ids)) != len(ids):
            raise ValueError("Invalid paper stopping membership")
        return self._view(ids, self._scenarios[scenario]["base_attributes"])


def load_evaluator_labels(index_csv, track_ids, attribute_ids):
    """Explicit evaluator-only label access, aligned by stable IDs."""
    rows = {r["track_id"]: r for r in read_index(index_csv)}
    values = np.array([[float(rows[i][a]) for a in attribute_ids] for i in track_ids])
    if not np.isfinite(values).all():
        raise ValueError("Evaluator labels must be complete and finite")
    return values
