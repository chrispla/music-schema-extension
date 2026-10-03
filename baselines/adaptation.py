"""Scientific primitives for the fixed CNN deeper-adaptation study."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from baselines.shortchunk import (
    ShortChunkEmulationRegressor,
    ShortChunkSchemaRegressor,
)

DEPTHS = (1, 4, 7)
SHARED_LRS = (1e-5, 3e-5)
DURATIONS = (25, 100, 200)
SUPPORT_BATCH = 32
RNG_ROOT = 20260911
TIE_TOLERANCE = 1e-6
REPLAY_MARGIN = 0.0005


class CNNDeeperError(RuntimeError):
    """The fixed deeper-adaptation contract was violated."""


class CombinedAdaptedPredictor(nn.Module):
    """One shared encoder/trunk with frozen old and trainable new outputs."""

    def __init__(
        self,
        base: ShortChunkSchemaRegressor | ShortChunkEmulationRegressor,
        new_attributes: tuple[str, ...],
        weights: NDArray[np.floating[Any]],
        intercepts: NDArray[np.floating[Any]],
    ) -> None:
        super().__init__()
        if len(new_attributes) != 7 or len(set(new_attributes)) != 7:
            raise CNNDeeperError("new schema must contain seven unique attributes")
        weight_array = np.asarray(weights, dtype=np.float64)
        intercept_array = np.asarray(intercepts, dtype=np.float64)
        if weight_array.shape != (512, 7) or intercept_array.shape != (7,):
            raise CNNDeeperError("new-head parameter shape differs")
        if (
            not np.isfinite(weight_array).all()
            or not np.isfinite(intercept_array).all()
        ):
            raise CNNDeeperError("new-head parameters are nonfinite")
        self.base = base
        self.new_attributes = new_attributes
        self.new_head = nn.Linear(512, 7)
        with torch.no_grad():
            self.new_head.weight.copy_(torch.from_numpy(weight_array.T).float())
            self.new_head.bias.copy_(torch.from_numpy(intercept_array).float())

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trunk = self.base.forward_features(waveform).regression_trunk
        return self.base.dense2(trunk), self.new_head(trunk)


def configure_adaptation(
    model: CombinedAdaptedPredictor, depth: int
) -> tuple[str, ...]:
    """Freeze all state, then enable only the selected tensors for ``depth``."""
    if depth not in DEPTHS:
        raise CNNDeeperError(f"unsupported depth: {depth}")
    model.requires_grad_(False)
    model.eval()
    first = 7 - depth
    for layer in model.base.encoder.layers[first:]:
        layer.conv.weight.requires_grad_(True)
        if layer.conv.bias is not None:
            layer.conv.bias.requires_grad_(True)
    model.base.dense1.weight.requires_grad_(True)
    model.base.dense1.bias.requires_grad_(True)
    model.new_head.weight.requires_grad_(True)
    model.new_head.bias.requires_grad_(True)
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.Dropout)):
            module.eval()
    trainable = tuple(
        name for name, value in model.named_parameters() if value.requires_grad
    )
    if any(".bn." in name or "spec_bn" in name for name in trainable):
        raise CNNDeeperError("BatchNorm parameters became trainable")
    if any(name.startswith("base.dense2") for name in trainable):
        raise CNNDeeperError("the old output layer became trainable")
    return trainable


def trainable_optimizer_groups(
    model: CombinedAdaptedPredictor, shared_lr: float
) -> list[dict[str, Any]]:
    if shared_lr not in SHARED_LRS:
        raise CNNDeeperError("shared learning rate is outside the fixed grid")
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        learning_rate = shared_lr * 10.0 if name.startswith("new_head.") else shared_lr
        decay = 0.0 if parameter.ndim == 1 or name.endswith(".bias") else 1e-4
        groups.setdefault((learning_rate, decay), []).append(parameter)
    if not groups:
        raise CNNDeeperError("optimizer has no enabled parameters")
    return [
        {"params": parameters, "lr": learning_rate, "weight_decay": decay}
        for (learning_rate, decay), parameters in groups.items()
    ]


def masked_group_mse(
    predictions: torch.Tensor, targets: torch.Tensor, observed: torch.Tensor
) -> torch.Tensor:
    """Mean of per-attribute observed-entry MSEs with hidden NaNs sanitized."""
    if predictions.shape != targets.shape or targets.shape != observed.shape:
        raise CNNDeeperError("loss shapes differ")
    mask = observed.bool()
    counts = mask.sum(dim=0)
    if bool((counts == 0).any()):
        raise CNNDeeperError("a required loss attribute has no observed entries")
    safe_targets = torch.where(mask, targets, predictions.detach())
    squares = (predictions.float() - safe_targets.float()).square()
    sums = torch.where(mask, squares, torch.zeros_like(squares)).sum(dim=0)
    return (sums / counts.float()).mean()


def adaptation_loss(
    support_old: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    support_new: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    replay_old: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> dict[str, torch.Tensor]:
    old_support = masked_group_mse(*support_old)
    new = masked_group_mse(*support_new)
    if replay_old is None:
        old = old_support
        replay = old_support.detach().new_zeros(())
    else:
        replay = masked_group_mse(*replay_old)
        old = 0.5 * old_support + 0.5 * replay
    return {
        "total": new + old,
        "new": new,
        "old": old,
        "old_support": old_support,
        "old_replay": replay,
    }


def named_seed(draw_id: int, stream: str) -> int:
    if draw_id < 0 or draw_id > 7 or not stream:
        raise CNNDeeperError("invalid named RNG stream")
    digest = hashlib.sha256(f"{RNG_ROOT + draw_id}|{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass
class CropStream:
    """Serializable shuffled track cycle with an independent crop stream."""

    size: int
    track_rng: np.random.Generator
    crop_rng: np.random.Generator
    order: NDArray[np.int64]
    position: int = 0

    @classmethod
    def create(cls, size: int, draw_id: int, prefix: str) -> CropStream:
        if size <= 0:
            raise CNNDeeperError("crop stream requires at least one track")
        track_rng = np.random.default_rng(named_seed(draw_id, f"{prefix}:track"))
        crop_rng = np.random.default_rng(named_seed(draw_id, f"{prefix}:crop"))
        return cls(
            size, track_rng, crop_rng, track_rng.permutation(size).astype(np.int64)
        )

    def next(
        self, batch: int = SUPPORT_BATCH
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        tracks: list[int] = []
        while len(tracks) < batch:
            take = min(batch - len(tracks), self.size - self.position)
            tracks.extend(self.order[self.position : self.position + take].tolist())
            self.position += take
            if self.position == self.size:
                self.order = self.track_rng.permutation(self.size).astype(np.int64)
                self.position = 0
        crops = self.crop_rng.integers(0, 10, size=batch, dtype=np.int64)
        return np.asarray(tracks, dtype=np.int64), crops

    def state(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "track_rng": self.track_rng.bit_generator.state,
            "crop_rng": self.crop_rng.bit_generator.state,
            "order": self.order.tolist(),
            "position": self.position,
        }

    @classmethod
    def restore(cls, state: dict[str, Any]) -> CropStream:
        track_rng = np.random.default_rng()
        crop_rng = np.random.default_rng()
        track_rng.bit_generator.state = state["track_rng"]
        crop_rng.bit_generator.state = state["crop_rng"]
        return cls(
            int(state["size"]),
            track_rng,
            crop_rng,
            np.asarray(state["order"], dtype=np.int64),
            int(state["position"]),
        )


def selection_score(old_rmse: float, new_rmse: float) -> float:
    if not math.isfinite(old_rmse) or not math.isfinite(new_rmse):
        raise CNNDeeperError("selection metrics must be finite")
    return (51.0 * old_rmse + 7.0 * new_rmse) / 58.0


def choose_common_duration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    durations = {int(row["duration"]) for row in rows}
    if durations != set(DURATIONS):
        raise CNNDeeperError("candidate does not contain all fixed durations")
    ordered = sorted(rows, key=lambda row: (float(row["mean_q"]), int(row["duration"])))
    best_q = float(ordered[0]["mean_q"])
    tied = [row for row in ordered if float(row["mean_q"]) <= best_q + TIE_TOLERANCE]
    return min(tied, key=lambda row: int(row["duration"]))


def rank_with_tolerance(
    rows: list[dict[str, Any]],
    tie_key: Any,
) -> list[dict[str, Any]]:
    """Rank scores while applying the fixed tolerance before deterministic tie rules."""
    remaining = list(rows)
    ranked: list[dict[str, Any]] = []
    while remaining:
        best_q = min(float(row["mean_q"]) for row in remaining)
        tied = [
            row for row in remaining if float(row["mean_q"]) <= best_q + TIE_TOLERANCE
        ]
        winner = min(tied, key=tie_key)
        ranked.append(winner)
        remaining.remove(winner)
    return ranked


def replay_gate(
    replay_q: list[float], no_replay_q: list[float], correctness: bool
) -> dict[str, Any]:
    if len(replay_q) != 4 or len(no_replay_q) != 4:
        raise CNNDeeperError("replay gate requires four paired schema/draw cells")
    differences = [
        candidate - baseline
        for candidate, baseline in zip(replay_q, no_replay_q, strict=True)
    ]
    improvement = -float(np.mean(differences))
    wins = sum(value < 0.0 for value in differences)
    passed = correctness and improvement >= REPLAY_MARGIN and wins >= 3
    return {
        "passed": passed,
        "correctness": correctness,
        "mean_improvement": improvement,
        "wins": wins,
        "paired_differences": differences,
    }
