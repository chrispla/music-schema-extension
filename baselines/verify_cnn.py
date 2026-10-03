"""Check CNN predictions, fitting, adaptation and save/reload on local audio."""

import argparse, json
from pathlib import Path
import numpy as np
from baselines.reference import (
    load_cnn,
    cnn_windows,
    decode,
    crop,
    ten_crop_starts,
    file_hash,
    fit_attribute_heads,
)


def main():
    import torch
    from baselines.adaptation import (
        CombinedAdaptedPredictor,
        configure_adaptation,
        trainable_optimizer_groups,
    )

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--original-checkpoint")
    p.add_argument("--audio")
    p.add_argument("--waveform")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    model, attributes = load_cnn(args.checkpoint, args.device)
    wave = (
        np.load(args.waveform, allow_pickle=False)
        if args.waveform
        else decode(args.audio, 16000)
    )
    before = cnn_windows(model, wave, args.device, batch_size=2)
    result = {
        "checkpoint_sha256": file_hash(args.checkpoint),
        "windows": len(before),
        "samples": len(wave),
        "finite": bool(np.isfinite(before).all()),
    }
    if args.original_checkpoint:
        original, _ = load_cnn(args.original_checkpoint, args.device)
        expected = cnn_windows(original, wave, args.device, batch_size=2)
        difference = float(np.max(np.abs(expected - before)))
        if difference != 0:
            raise AssertionError(f"export predictions differ: {difference}")
        result["original_export_max_abs_difference"] = difference
        del original
    features = cnn_windows(model, wave, args.device, batch_size=2, features=True)
    rng = np.random.default_rng(17)
    x = np.tile(features.mean(axis=0), (8, 1)) + rng.normal(0, 0.001, (8, 512))
    y = rng.uniform(0, 1, (8, 7))
    weights, intercepts = fit_attribute_heads(x, y, 1)
    # Direct mean-prediction equivalence on real encoder outputs.
    direct = (features @ weights + intercepts).mean(axis=0)
    shortcut = features.mean(axis=0) @ weights + intercepts
    result["affine_max_abs_difference"] = float(np.max(np.abs(direct - shortcut)))
    np.testing.assert_allclose(direct, shortcut, rtol=0, atol=2e-6)
    targets = tuple(f"verification-target-{i}" for i in range(7))
    adapted = CombinedAdaptedPredictor(model, targets, weights, intercepts).to(
        args.device
    )
    configure_adaptation(adapted, 1)
    optimizer = torch.optim.AdamW(
        trainable_optimizer_groups(adapted, 1e-5), betas=(0.9, 0.999)
    )
    old_state = {k: v.detach().clone() for k, v in model.dense2.state_dict().items()}
    windows = np.stack([crop(wave, s) for s in ten_crop_starts(len(wave))])
    for step in range(2):
        tensor = torch.from_numpy(windows[[step, step + 1]]).to(args.device)
        old, new = adapted(tensor)
        loss = (new - 0.5).square().mean() + (old - 0.5).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapted.parameters(), 5.0)
        optimizer.step()
        if not torch.isfinite(loss):
            raise AssertionError("nonfinite adaptation loss")
    for k, v in model.dense2.state_dict().items():
        if not torch.equal(v, old_state[k]):
            raise AssertionError("base head changed")
    path = Path(args.output).with_suffix(".pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": adapted.state_dict(),
            "base_attributes": attributes,
            "target_attributes": targets,
        },
        path,
    )
    reloaded, _ = load_cnn(path, args.device)
    expected = cnn_windows(adapted, wave, args.device, 2)
    actual = cnn_windows(reloaded, wave, args.device, 2)
    np.testing.assert_array_equal(expected, actual)
    result.update(
        adaptation_updates=2,
        save_reload_max_abs_difference=0,
        base_head_unchanged=True,
        fit_finite=bool(np.isfinite(weights).all()),
    )
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
