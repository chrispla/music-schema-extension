"""Random-crop ShortChunkCNN training and ten-crop stopping validation."""

from __future__ import annotations
import argparse, json, math, random
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from baselines.reference import (
    decode,
    crop,
    random_crop_start,
    ten_crop_starts,
    file_hash,
)
from baselines.run import read_inputs
from baselines.shortchunk import (
    ShortChunkSchemaRegressor,
    ShortChunkEmulationRegressor,
    ShortChunkAll58Regressor,
)


class TrainingError(ValueError):
    pass


def masked_attribute_balanced_mse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    observed: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if predictions.shape != targets.shape or targets.shape != observed.shape:
        raise TrainingError("loss tensor shapes differ")
    if weights.shape != (predictions.shape[1],):
        raise TrainingError("attribute weight shape differs")
    safe_targets = torch.where(observed.bool(), targets, predictions.detach())
    squared = (predictions.float() - safe_targets.float()).square()
    masked = torch.where(observed.bool(), squared, torch.zeros_like(squared))
    return (masked * weights.float()).sum(dim=1).mean()


class MacroRMSE:
    def __init__(self, attributes: int = 51) -> None:
        self.sse = torch.zeros(attributes, dtype=torch.float64)
        self.count = torch.zeros(attributes, dtype=torch.int64)

    def update(
        self, predictions: torch.Tensor, targets: torch.Tensor, observed: torch.Tensor
    ) -> None:
        safe_targets = torch.where(observed.bool(), targets, predictions.detach())
        errors = (predictions.double() - safe_targets.double()).square()
        self.sse += (
            torch.where(observed.bool(), errors, torch.zeros_like(errors))
            .sum(dim=0)
            .cpu()
        )
        self.count += observed.to(torch.int64).sum(dim=0).cpu()

    def compute(self) -> tuple[float, list[float]]:
        if bool((self.count <= 0).any()):
            missing = torch.nonzero(self.count <= 0).flatten().tolist()
            raise TrainingError(
                f"validation attributes have no observations: {missing}"
            )
        values = torch.sqrt(self.sse / self.count.double())
        return float(values.mean()), [float(value) for value in values]


def optimizer_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if (
            parameter.ndim == 1
            or name.endswith(".bias")
            or ".bn." in name
            or "spec_bn" in name
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def capture_rng_state() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, object]) -> None:
    # PyTorch's RNG restore functions require CPU byte tensors.
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all([tensor.cpu() for tensor in state["cuda"]])


def select_scenario_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if len(candidates) != 2:
        raise TrainingError("scenario selection requires exactly two LR candidates")
    if any(not math.isfinite(float(row["best_rmse"])) for row in candidates):
        raise TrainingError("scenario candidate has a nonfinite best RMSE")
    ordered = sorted(candidates, key=lambda row: float(row["best_rmse"]))
    if abs(float(ordered[0]["best_rmse"]) - float(ordered[1]["best_rmse"])) <= 1e-4:
        preferred = [row for row in candidates if float(row["learning_rate"]) == 1e-4]
        if len(preferred) != 1:
            raise TrainingError("practical tie requires one 1e-4 candidate")
        return preferred[0]
    return ordered[0]


class Recordings(torch.utils.data.Dataset):
    def __init__(self, rows, attributes, cache, training, seed=17):
        self.rows = rows
        self.attributes = attributes
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.labels = np.asarray(
            [
                [float(r[a]) if r.get(a, "") else np.nan for a in attributes]
                for r in rows
            ],
            dtype=np.float32,
        )
        self.paths = []
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        failures = []
        for row in rows:
            source = Path(row["audio_path"])
            try:
                identity = file_hash(source)
                path = cache / (identity + ".npy")
                if not path.exists():
                    np.save(path, decode(source, 16000), allow_pickle=False)
                wave = np.load(path, mmap_mode="r", allow_pickle=False)
                if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
                    raise ValueError("invalid cached waveform")
                self.paths.append(path)
            except Exception as error:
                failures.append({"track_id": row["track_id"], "error": str(error)})
        print(
            f"Audio coverage: {len(rows) - len(failures)}/{len(rows)} decoded; {len(failures)} failed",
            flush=True,
        )
        if failures:
            (cache / "audio-failures.json").write_text(json.dumps(failures, indent=2))
            raise ValueError("required training audio failed")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        wave = np.load(self.paths[i], mmap_mode="r", allow_pickle=False)
        if self.training:
            start = random_crop_start(
                self.rows[i]["track_id"], self.epoch, len(wave), self.seed
            )
            audio = crop(wave, start)
        else:
            audio = np.stack([crop(wave, s) for s in ten_crop_starts(len(wave))])
        y = self.labels[i]
        return (
            torch.from_numpy(audio),
            torch.from_numpy(y),
            torch.from_numpy(np.isfinite(y)),
        )


def train(args):
    attributes = tuple(json.loads(Path(args.attributes).read_text()))
    if len(attributes) not in {38, 51, 58} or len(set(attributes)) != len(attributes):
        raise ValueError("requires38/51/58 unique permitted attributes")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cls = {
        38: ShortChunkEmulationRegressor,
        51: ShortChunkSchemaRegressor,
        58: ShortChunkAll58Regressor,
    }[len(attributes)]
    model = cls(attributes).to(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    tr = Recordings(read_inputs(args.train), attributes, args.cache, True, args.seed)
    va = Recordings(
        read_inputs(args.validation), attributes, args.cache, False, args.seed
    )
    if len(tr) < 2:
        raise ValueError("training requires at least two recordings for BatchNorm")
    overlap = set(r["track_id"] for r in tr.rows) & set(r["track_id"] for r in va.rows)
    if overlap:
        raise ValueError("train/validation memberships overlap")
    counts = np.isfinite(tr.labels).sum(axis=0)
    if (counts == 0).any():
        raise ValueError("training attribute has no observations")
    weights = torch.from_numpy(
        (len(tr) / (len(attributes) * counts)).astype(np.float32)
    ).to(args.device)
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, 1e-4), lr=args.learning_rate, betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.5,
        patience=5,
        threshold=1e-4,
        threshold_mode="abs",
        min_lr=1e-6,
    )
    best = float("inf")
    best_epoch = -1
    patience = 0
    start_epoch = 0
    if args.resume:
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        if tuple(saved["base_attributes"]) != attributes:
            raise ValueError("resume schema differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        restore_rng_state(saved["rng"])
        start_epoch = saved["epoch"] + 1
        best = saved["best"]
        best_epoch = saved["best_epoch"]
        patience = saved["patience"]
    amp = str(args.device).startswith("cuda")
    baseline = MacroRMSE(len(attributes))
    mean = np.nanmean(tr.labels, axis=0)
    baseline.update(
        torch.from_numpy(np.tile(mean, (len(va), 1))),
        torch.from_numpy(va.labels),
        torch.from_numpy(np.isfinite(va.labels)),
    )
    baseline_rmse = baseline.compute()[0]
    for epoch in range(start_epoch, args.epochs):
        tr.epoch = epoch
        model.train()
        if epoch < 5:
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate * (epoch + 1) / 5
        order = torch.randperm(
            len(tr), generator=torch.Generator().manual_seed(args.seed + epoch)
        ).tolist()
        batches = [
            order[i : i + args.batch_size]
            for i in range(0, len(order), args.batch_size)
        ]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2] += batches.pop()
        loader = torch.utils.data.DataLoader(
            tr, batch_sampler=batches, num_workers=args.workers
        )
        for audio, y, observed in loader:
            audio, y, observed = (
                audio.to(args.device),
                y.to(args.device),
                observed.to(args.device),
            )
            with torch.autocast(
                str(args.device).split(":")[0], dtype=torch.bfloat16, enabled=amp
            ):
                pred = model(audio)
                loss = masked_attribute_balanced_mse(pred, y, observed, weights)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            if not torch.isfinite(norm):
                raise ValueError("nonfinite training gradient")
            optimizer.step()
        model.eval()
        metric = MacroRMSE(len(attributes))
        loader = torch.utils.data.DataLoader(
            va, batch_size=max(1, args.batch_size // 10), num_workers=args.workers
        )
        with torch.inference_mode():
            for audio, y, observed in loader:
                n, c, w = audio.shape
                predictions = []
                for window in range(c):
                    with torch.autocast(
                        str(args.device).split(":")[0],
                        dtype=torch.bfloat16,
                        enabled=amp,
                    ):
                        predictions.append(model(audio[:, window].to(args.device)))
                pred = torch.stack(predictions).float().mean(dim=0)
                metric.update(pred.cpu(), y, observed)
        rmse, per_attribute = metric.compute()
        if epoch >= 5:
            scheduler.step(rmse)
        strict = rmse < best
        meaningful = rmse < best - 1e-4
        if strict:
            best = rmse
            best_epoch = epoch
        patience = 0 if meaningful else patience + 1
        checkpoint = {
            "model": model.state_dict(),
            "base_attributes": attributes,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": capture_rng_state(),
            "epoch": epoch,
            "best": best,
            "best_epoch": best_epoch,
            "patience": patience,
            "validation_rmse": rmse,
            "per_attribute_rmse": per_attribute,
            "train_mean_baseline_rmse": baseline_rmse,
            "config": vars(args),
        }
        torch.save(checkpoint, output / "last.pt")
        if strict:
            torch.save(checkpoint, output / "best.pt")
        with (output / "epochs.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"epoch": epoch, "validation_rmse": rmse, "best": best})
                + "\n"
            )
        print(f"epoch {epoch}: validation macro RMSE {rmse:.8g}", flush=True)
        if epoch >= 20 and patience >= 20:
            break
    (output / "summary.json").write_text(
        json.dumps(
            {
                "best_rmse": best,
                "best_epoch": best_epoch,
                "learning_rate": args.learning_rate,
                "qualified": best < baseline_rmse,
                "baseline_rmse": baseline_rmse,
                "config": vars(args),
            },
            indent=2,
        )
        + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["train", "validation", "attributes", "cache", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--learning-rate", type=float, choices=[1e-4, 3e-4], default=3e-4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
