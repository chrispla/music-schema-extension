"""Ordinary local entry points for optional paper baselines: python -m baselines.run."""

from __future__ import annotations
import argparse, csv, json, subprocess
from pathlib import Path
import numpy as np
from music_schema_extension.manifests import (
    benchmark_data,
    load_availability,
    make_manifest,
)
from baselines.reference import (
    CNN_RATE,
    CLAP_RATE,
    decode,
    file_hash,
    load_cnn,
    cnn_windows,
    load_clap,
    clap_windows,
    clap_text,
    clap_window_ratings,
    recording_means,
    similarity_features,
    fit_attribute_heads,
    validate_paper_membership,
    crop,
    ten_crop_starts,
    load_head,
    head_predictions,
)


def read_inputs(path):
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [str(r["track_id"]) for r in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("empty or duplicate input IDs")
    for r in rows:
        source = Path(r["audio_path"])
        r["audio_path"] = str(
            source if source.is_absolute() else Path(path).parent / source
        )
    return rows


def preflight(rows, rate, cap=None, report=None):
    failures = []
    waveforms = []
    for row in rows:
        try:
            waveforms.append(decode(row["audio_path"], rate, cap))
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            failures.append(
                {
                    "track_id": row["track_id"],
                    "audio_path": row["audio_path"],
                    "error": str(error),
                }
            )
    print(
        f"Audio coverage: {len(rows) - len(failures)}/{len(rows)} decoded; {len(failures)} failed",
        flush=True,
    )
    if failures:
        if report:
            Path(report).write_text(json.dumps(failures, indent=2) + "\n")
        raise ValueError(
            "required baseline audio failed; no recordings were excluded (see failure report)"
        )
    return waveforms


def prediction_model_id(args, attributes):
    if args.model_id:
        return args.model_id
    model = getattr(args, "model", None)
    if model == "cnn":
        if args.head:
            return "cnn-frozen"
        if args.scenario:
            return "cnn-deep"
        return "cnn-all58" if len(attributes) == 58 else "cnn-base"
    if model == "clap":
        if args.head:
            with np.load(args.head, allow_pickle=False) as head:
                return (
                    "clap-frozen"
                    if str(head["family"]) == "embedding"
                    else "clap-regression"
                )
        return "clap-zero-shot"
    if model == "mf":
        return "mf-" + args.candidate
    return args.command


def run_availability(args):
    path = getattr(args, "availability", None)
    if not path and getattr(args, "inputs", None):
        sidecar = Path(args.inputs).parent / "availability.json"
        if sidecar.is_file():
            path = sidecar
    if path:
        return load_availability(path)
    if args.command == "support-mean":
        original = load_availability()
        cells = json.loads(Path(args.supports).read_text())["cells"]
        if cells != original["cells"]:
            raise ValueError(
                "Changed support sets require --availability with their frozen preflight variant"
            )
    return None


def write_predictions(path, ids, attributes, predictions, args):
    fields = ["track_id", "attribute_id", "prediction"]
    extra = {
        public: str(getattr(args, k))
        for k, public in [
            ("scenario", "scenario_id"),
            ("budget", "budget"),
            ("draw", "draw_id"),
        ]
        if getattr(args, k, None) is not None
    }
    if "budget" in extra:
        extra["budget"] = int(extra["budget"])
    scenarios = json.loads(Path(args.scenarios).read_text())["scenarios"]
    if extra:
        if set(extra) != {"scenario_id", "budget", "draw_id"}:
            raise ValueError(
                "adapted prediction metadata requires scenario, budget and draw together"
            )
        scenarios = [s for s in scenarios if s["scenario_id"] == extra["scenario_id"]]
        if len(scenarios) != 1:
            raise ValueError("unknown adapted scenario")
    manifest = make_manifest(
        prediction_model_id(args, attributes),
        ids,
        scenarios,
        [extra] if extra else None,
        availability=run_availability(args),
        configuration=vars(args),
        checkpoint={
            "sha256": file_hash(args.checkpoint)
            if getattr(args, "checkpoint", None) and Path(args.checkpoint).is_file()
            else None
        },
    )
    manifest["attribute_order"] = list(map(str, attributes))
    if getattr(args, "head", None):
        manifest["head_sha256"] = file_hash(args.head)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + list(extra))
        writer.writeheader()
        for i, track in enumerate(ids):
            for j, attribute in enumerate(attributes):
                writer.writerow(
                    dict(
                        track_id=track,
                        attribute_id=attribute,
                        prediction=float(predictions[i, j]),
                        **extra,
                    )
                )
    Path(str(path) + ".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def infer(args):
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    rows = read_inputs(args.inputs)
    ids = [row["track_id"] for row in rows]
    if (args.features or args.head) and args.model == "mf":
        raise ValueError(
            "MF emits one recording answer, not window features or fitted-head outputs"
        )
    if args.features and args.head:
        raise ValueError("choose feature extraction or fitted-head prediction")
    head = load_head(args.head, file_hash(args.checkpoint)) if args.head else None
    bank = (
        json.loads(Path(args.prompt_bank).read_text())
        if args.model != "cnn" and head is None
        else None
    )
    if args.model == "cnn":
        model, attributes = load_cnn(args.checkpoint, args.device)
    elif args.model == "clap":
        model = load_clap(args.checkpoint, args.architecture, args.device)
        if head is None:
            attributes, text = clap_text(model, bank, args.style, args.anchors)
        else:
            attributes = head["attributes"]
    else:
        from baselines.music_flamingo import load_model, predict, _decimal_token_trie

        model, processor = load_model(args.checkpoint, args.device)
        attributes = tuple(row["attribute"] for row in bank["attributes"])
        trie = (
            _decimal_token_trie(processor.tokenizer)
            if args.candidate.startswith("numeric")
            else None
        )
    if head is not None:
        attributes = head["attributes"]
    rate = CLAP_RATE if args.model == "clap" else CNN_RATE
    cap = 600 if args.model == "mf" else None
    outputs, counts, failures = [], [], []
    for row in rows:
        try:
            wave = decode(row["audio_path"], rate, cap)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            failures.append(
                {
                    "track_id": row["track_id"],
                    "audio_path": row["audio_path"],
                    "error": str(error),
                }
            )
            continue
        if args.model == "cnn":
            windows = cnn_windows(
                model,
                wave,
                args.device,
                args.batch_size,
                features=args.features or head is not None,
            )
            output = windows if args.features else windows.mean(axis=0)
        elif args.model == "clap":
            windows = clap_windows(model, wave, args.batch_size)
            output = (
                windows
                if args.features or head is not None
                else clap_window_ratings(
                    windows,
                    text,
                    [0, 1] if args.anchors == 2 else [0, 0.25, 0.5, 0.75, 1],
                    args.temperature,
                )
            )
        else:
            output = np.asarray(
                [
                    predict(model, processor, wave, row, args.candidate, trie)
                    for row in bank["attributes"]
                ]
            )
        if head is not None:
            output = head_predictions(windows.mean(axis=0, keepdims=True), head)[0]
        outputs.append(output)
        if args.features:
            counts.append(len(windows))
    print(
        f"Audio coverage: {len(rows) - len(failures)}/{len(rows)} decoded; {len(failures)} failed",
        flush=True,
    )
    if failures:
        Path(str(args.output) + ".audio-failures.json").write_text(
            json.dumps(failures, indent=2) + "\n"
        )
        raise ValueError(
            "required baseline audio failed; no recordings were excluded (see failure report)"
        )
    if args.model == "clap" and args.text_output and head is None:
        np.savez(
            args.text_output,
            attributes=np.asarray(attributes),
            embeddings=text,
            checkpoint_sha256=file_hash(args.checkpoint),
        )
    if args.features:
        np.savez(
            args.output,
            track_ids=np.asarray(ids),
            features=np.concatenate(outputs),
            offsets=np.r_[0, np.cumsum(counts)],
            checkpoint_sha256=file_hash(args.checkpoint),
        )
    else:
        write_predictions(args.output, ids, attributes, np.stack(outputs), args)


def fit(args):
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    features = np.load(args.features, allow_pickle=False)
    ids = list(features["track_ids"].astype(str))
    means = recording_means(features["features"], features["offsets"])
    with open(args.labels, newline="") as stream:
        rows = list(csv.DictReader(stream))
    mapping = {r["track_id"]: r for r in rows}
    if len(mapping) != len(rows):
        raise ValueError("duplicate fitting label IDs")
    attributes = json.loads(Path(args.attributes).read_text())
    labels = np.asarray(
        [
            [
                float(mapping[i][a]) if mapping[i].get(a, "") else np.nan
                for a in attributes
            ]
            for i in ids
        ]
    )
    if args.text_embeddings:
        text_file = np.load(args.text_embeddings, allow_pickle=False)
        text_attributes = list(text_file["attributes"].astype(str))
        if len(text_attributes) != len(set(text_attributes)) or not set(
            attributes
        ) <= set(text_attributes):
            raise ValueError("text attribute binding differs")
        if str(text_file.get("checkpoint_sha256", "")) != str(
            features.get("checkpoint_sha256", "")
        ):
            raise ValueError("text/audio checkpoint differs")
        text = np.asarray(
            text_file["embeddings"][[text_attributes.index(a) for a in attributes]],
            dtype=np.float64,
        )
        norms = np.linalg.norm(text, axis=-1, keepdims=True)
        if not np.isfinite(text).all() or (norms == 0).any():
            raise ValueError("invalid text embeddings")
        text = text / norms
        means = similarity_features(means, text, args.family)
    weights, intercept = fit_attribute_heads(means, labels, args.penalty)
    np.savez(
        args.output,
        weights=weights,
        intercepts=intercept,
        attributes=np.asarray(attributes),
        penalty=args.penalty,
        feature_checkpoint_sha256=str(features["checkpoint_sha256"])
        if "checkpoint_sha256" in features
        else "unbound",
        family=args.family if args.text_embeddings else "embedding",
        text_embeddings=text if args.text_embeddings else np.empty((0,)),
    )


def predict_features(args):
    with np.load(args.features, allow_pickle=False) as features:
        head = load_head(args.head, str(features.get("checkpoint_sha256", "")))
        means = recording_means(features["features"], features["offsets"])
        predictions = head_predictions(means, head)
        write_predictions(
            args.output, features["track_ids"], head["attributes"], predictions, args
        )


def adapt(args):
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    import torch
    from baselines.adaptation import (
        CombinedAdaptedPredictor,
        configure_adaptation,
        trainable_optimizer_groups,
        CropStream,
        adaptation_loss,
    )

    base, old_attributes = load_cnn(args.checkpoint, args.device)
    head = np.load(args.head, allow_pickle=False)
    if args.initializer_kind == "paper-ten-crop":
        manifest = json.loads(Path(args.asset_manifest).read_text())
        assets = manifest["assets"] + manifest.get("adaptation_initializers", [])
        identity = f"{args.scenario}/budget-{len(read_inputs(args.support))}/draw-{args.draw}/target_head.npz"
        records = [r for r in assets if r["id"] == identity]
        if len(records) != 1 or file_hash(args.head) not in {
            records[0]["sha256"],
            records[0]["original_sha256"],
        }:
            raise ValueError(
                "paper initializer does not match released scenario/budget/draw hash"
            )
        base_records = [
            r
            for r in assets
            if file_hash(args.checkpoint) in {r["sha256"], r["original_sha256"]}
            and r["file"].endswith(".pt")
        ]
        if len(base_records) != 1:
            raise ValueError("base checkpoint is not a released asset")
        embedded = str(np.asarray(head["checkpoint_sha256"]).reshape(-1)[0])
        if embedded != base_records[0]["original_sha256"]:
            raise ValueError("initializer and base checkpoint do not match")
    model = CombinedAdaptedPredictor(
        base, tuple(head["attributes"].astype(str)), head["weights"], head["intercepts"]
    ).to(args.device)
    configure_adaptation(model, args.depth)
    frozen = {
        k: v.detach().clone()
        for k, v in model.named_parameters()
        if not v.requires_grad
    }
    frozen.update({k: v.detach().clone() for k, v in model.named_buffers()})
    support = read_inputs(args.support)
    replay = read_inputs(args.replay) if args.replay else []
    if args.initializer_kind == "paper-ten-crop":
        validate_paper_membership(
            [r["track_id"] for r in support],
            [r["track_id"] for r in replay],
            args.scenario,
            len(support),
            args.draw,
            json.loads(Path(args.supports).read_text()),
            json.loads(Path(args.memberships).read_text()),
        )
    if len(support) not in {8, 32, 128}:
        raise ValueError("support must contain exactly 8,32 or128 recordings")
    if len(replay) not in {0, 256}:
        raise ValueError("replay must contain 0 or256 recordings")
    if set(r["track_id"] for r in support) & set(r["track_id"] for r in replay):
        raise ValueError("support/replay overlap")
    waves = preflight(
        support + replay, CNN_RATE, report=str(args.output) + ".audio-failures.json"
    )
    banks = [np.stack([crop(w, s) for s in ten_crop_starts(len(w))]) for w in waves]
    with torch.inference_mode():
        old_before = (
            model(torch.from_numpy(banks[0][:2]).to(args.device))[0].detach().clone()
        )
    all_rows = support + replay

    def labels(rows, attrs):
        array = np.asarray(
            [[float(r[a]) if r.get(a, "") else np.nan for a in attrs] for r in rows],
            dtype=np.float32,
        )
        return torch.from_numpy(array).to(args.device)

    old = labels(all_rows, old_attributes)
    new = labels(support, head["attributes"])
    optimizer = torch.optim.AdamW(
        trainable_optimizer_groups(model, args.learning_rate), betas=(0.9, 0.999)
    )
    streams = [
        CropStream.create(len(support), args.draw, "support"),
        CropStream.create(len(replay), args.draw, "replay") if replay else None,
    ]
    for step in range(args.updates):
        index, crops = streams[0].next()
        x = torch.from_numpy(np.stack([banks[i][c] for i, c in zip(index, crops)])).to(
            args.device
        )
        old_p, new_p = model(x)
        old_y, new_y = old[index], new[index]
        replay_tuple = None
        if replay:
            ri, rc = streams[1].next()
            ri = ri + len(support)
            rx = torch.from_numpy(np.stack([banks[i][c] for i, c in zip(ri, rc)])).to(
                args.device
            )
            replay_p, _ = model(rx)
            replay_y = old[ri]
            replay_tuple = (replay_p, replay_y, torch.isfinite(replay_y))
        loss = adaptation_loss(
            (old_p, old_y, torch.isfinite(old_y)),
            (new_p, new_y, torch.isfinite(new_y)),
            replay_tuple,
        )["total"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        print(f"update {step + 1}: loss={float(loss.detach()):.8g}", flush=True)
        if args.save_every and (step + 1) % args.save_every == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "base_attributes": old_attributes,
                    "target_attributes": tuple(head["attributes"].astype(str)),
                    "initializer_sha256": file_hash(args.head),
                    "updates": step + 1,
                },
                Path(args.output).with_suffix(f".step{step + 1:03}.pt"),
            )
    state = model.state_dict()
    if any(not torch.equal(v, state[k]) for k, v in frozen.items()):
        raise RuntimeError("frozen adaptation state changed")
    with torch.inference_mode():
        old_after = model(torch.from_numpy(banks[0][:2]).to(args.device))[0]
    old_changed = not torch.equal(old_before, old_after)
    if args.updates and not old_changed:
        raise RuntimeError("shared adaptation did not change base predictions")
    torch.save(
        {
            "model": state,
            "base_attributes": old_attributes,
            "target_attributes": tuple(head["attributes"].astype(str)),
            "initializer_sha256": file_hash(args.head),
            "initializer_kind": args.initializer_kind,
            "updates": args.updates,
            "config": vars(args),
        },
        args.output,
    )
    Path(str(args.output) + ".checks.json").write_text(
        json.dumps(
            {
                "frozen_state_unchanged": True,
                "old_predictions_changed": old_changed,
                "support_count": len(support),
                "replay_count": len(replay),
            }
        )
    )
    reloaded, _ = load_cnn(args.output, args.device)
    a = cnn_windows(model, waves[0], args.device)
    b = cnn_windows(reloaded, waves[0], args.device)
    if not np.array_equal(a, b):
        raise RuntimeError("adapted save/reload differs")
    print("adapted save/reload exact", flush=True)


def support_mean(args):
    data = benchmark_data(
        args.index,
        args.scenarios,
        args.supports,
        args.memberships,
        availability=run_availability(args),
    )
    support = data.support(args.scenario, args.budget, args.draw)
    if not np.isfinite(support.labels).all():
        raise ValueError("original support mean requires complete support labels")
    inputs = data.prediction_inputs()
    mean = np.mean(np.asfortranarray(support.labels), axis=0)
    write_predictions(
        args.output,
        inputs.track_ids,
        support.attribute_ids,
        np.tile(mean, (len(inputs.track_ids), 1)),
        args,
    )


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("support-mean")
    p.add_argument("--index", required=True)
    p.add_argument("--supports", default="configs/paper/supports.json")
    p.add_argument("--memberships", default="configs/paper/memberships.json")
    p.add_argument("--output", required=True)
    p = commands.add_parser("infer")
    p.add_argument("--head", help="fitted head applied to recording-mean features")
    p.add_argument("--model", choices=["cnn", "clap", "mf"], required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--features", action="store_true")
    p.add_argument("--text-output")
    p.add_argument("--prompt-bank", default="configs/paper/prompts.json")
    p.add_argument("--architecture", default="HTSAT-base")
    p.add_argument("--style", default="V3")
    p.add_argument("--anchors", type=int, choices=[2, 5], default=5)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument(
        "--candidate",
        choices=[
            "numeric_definition",
            "numeric_anchors3",
            "probability_anchors2",
            "probability_anchors5",
        ],
        default="probability_anchors5",
    )
    p = commands.add_parser("fit")
    p.add_argument("--features", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--attributes", required=True)
    p.add_argument("--penalty", type=float, default=0)
    p.add_argument("--text-embeddings")
    p.add_argument(
        "--family",
        choices=["endpoint_difference", "two", "five"],
        default="endpoint_difference",
    )
    p.add_argument("--output", required=True)
    p = commands.add_parser("predict-features")
    p.add_argument("--features", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("adapt")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--head", required=True)
    p.add_argument(
        "--initializer-kind",
        choices=["paper-ten-crop", "simulation-ten-crop"],
        required=True,
    )
    p.add_argument("--supports", default="configs/paper/supports.json")
    p.add_argument("--memberships", default="configs/paper/memberships.json")
    p.add_argument("--asset-manifest", default="checkpoints/manifest.json")
    p.add_argument("--scenario")
    p.add_argument("--support", required=True)
    p.add_argument("--replay")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", required=True)
    p.add_argument("--depth", type=int, choices=[1, 4, 7], default=1)
    p.add_argument("--learning-rate", type=float, choices=[1e-5, 3e-5], default=1e-5)
    p.add_argument("--updates", type=int, default=25)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--draw", type=int, default=0)
    for p in commands.choices.values():
        if p.prog.endswith("adapt"):
            continue
        p.add_argument("--scenarios", default="configs/paper/scenarios.json")
        p.add_argument("--scenario")
        p.add_argument("--budget", type=int)
        p.add_argument("--draw", type=int)
        p.add_argument(
            "--availability",
            help="Saved preflight .variant.json; inferred from prepared inputs when present",
        )
        p.add_argument(
            "--model-id",
            help="Distinct result identity; defaults to the reference method",
        )
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    {
        "infer": infer,
        "fit": fit,
        "predict-features": predict_features,
        "adapt": adapt,
        "support-mean": support_mean,
    }[args.command](args)


if __name__ == "__main__":
    main()
