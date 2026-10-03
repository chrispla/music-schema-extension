"""Paper inference and affine fitting primitives; heavy dependencies load on demand."""

from __future__ import annotations
import hashlib, subprocess
import numpy as np
from music_schema_extension.protocol import consecutive_windows, fit_ridge

CNN_RATE, CNN_WIDTH = 16000, 59049
CLAP_RATE, CLAP_WIDTH = 48000, 480000


def decode(path, sample_rate, maximum_seconds=None):
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
    ]
    if maximum_seconds is not None:
        command += ["-t", str(maximum_seconds)]
    result = subprocess.run(
        command + ["-f", "f32le", "pipe:1"], check=True, capture_output=True
    )
    value = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not len(value) or not np.isfinite(value).all():
        raise ValueError(f"unusable audio: {path}")
    return value


def file_hash(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def expected_rating(similarities, anchors, temperature=0.07):
    logits = np.asarray(similarities, dtype=np.float64) / temperature
    if temperature <= 0 or not np.isfinite(logits).all():
        raise ValueError("invalid similarities or temperature")
    values = np.asarray(anchors, dtype=np.float64)
    if logits.shape[-1] != len(values):
        raise ValueError("anchor count differs")
    probability = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probability /= probability.sum(axis=-1, keepdims=True)
    return probability @ values


def clap_window_ratings(embeddings, text_embeddings, anchors, temperature=0.07):
    """Normalize each window, map its logits to a rating, then average."""
    audio = np.asarray(embeddings, dtype=np.float64)
    text = np.asarray(text_embeddings, dtype=np.float64)
    norms = np.linalg.norm(audio, axis=-1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("zero audio embedding")
    audio = audio / norms
    text_norms = np.linalg.norm(text, axis=-1, keepdims=True)
    if (text_norms == 0).any():
        raise ValueError("zero text embedding")
    text = text / text_norms
    similarities = np.einsum("wd,akd->wak", audio, text)
    return expected_rating(similarities, anchors, temperature).mean(axis=0)


def similarity_features(audio, text, family="endpoint_difference"):
    similarities = np.einsum("nd,akd->nak", np.asarray(audio), np.asarray(text))
    if family == "endpoint_difference":
        return similarities[..., -1:] - similarities[..., :1]
    if family == "two":
        return similarities[..., [0, -1]]
    if family == "five":
        return similarities
    raise ValueError("unknown similarity family")


def fit_attribute_heads(features, labels, penalty=0):
    """One recording row, equal recording weight; each attribute has its own head."""
    x, y = np.asarray(features), np.asarray(labels)
    if y.ndim != 2 or len(x) != len(y):
        raise ValueError("feature/label rows differ")
    fits = []
    for a in range(y.shape[1]):
        valid = np.isfinite(y[:, a])
        if not valid.any():
            raise ValueError("attribute has no permitted observations")
        column_x = x[:, a] if x.ndim == 3 else x
        fits.append(fit_ridge(column_x[valid], y[valid, a : a + 1], penalty))
    return np.column_stack([np.asarray(f[0]).reshape(-1) for f in fits]), np.asarray(
        [np.asarray(f[1]).item() for f in fits]
    )


def apply_heads(features, weights, intercept):
    x = np.asarray(features)
    return (
        x @ weights + intercept
        if x.ndim == 2
        else np.einsum("nad,da->na", x, weights) + intercept
    )


def load_head(path, checkpoint_sha256):
    with np.load(path, allow_pickle=False) as source:
        head = {key: source[key] for key in source.files}
    expected = str(head.get("feature_checkpoint_sha256", "unbound"))
    if expected != "unbound" and expected != str(checkpoint_sha256):
        raise ValueError("head/feature checkpoint differs")
    return head


def head_predictions(features, head):
    if str(head["family"]) != "embedding":
        features = similarity_features(
            features, head["text_embeddings"], str(head["family"])
        )
    return apply_heads(features, head["weights"], head["intercepts"])


def recording_means(features, offsets):
    value = np.asarray(features)
    boundaries = np.asarray(offsets, dtype=int)
    if (
        boundaries[0] != 0
        or boundaries[-1] != len(value)
        or (np.diff(boundaries) <= 0).any()
    ):
        raise ValueError("invalid window offsets")
    return np.stack(
        [value[a:b].mean(axis=0) for a, b in zip(boundaries[:-1], boundaries[1:])]
    )


def load_cnn(path, device="cpu"):
    import torch
    from baselines.shortchunk import (
        ShortChunkSchemaRegressor,
        ShortChunkEmulationRegressor,
        ShortChunkAll58Regressor,
    )
    from baselines.adaptation import CombinedAdaptedPredictor

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    attributes = tuple(checkpoint["base_attributes"])
    cls = {
        51: ShortChunkSchemaRegressor,
        38: ShortChunkEmulationRegressor,
        58: ShortChunkAll58Regressor,
    }.get(len(attributes))
    if cls is None:
        raise ValueError("checkpoint must have 38, 51 or 58 base attributes")
    model = cls(attributes)
    state = checkpoint.get("model", checkpoint.get("state_dict"))
    if not isinstance(state, dict):
        raise ValueError("checkpoint has no model state")
    if any(k.startswith("base.") for k in state):
        targets = tuple(checkpoint["target_attributes"])
        model = CombinedAdaptedPredictor(
            model, targets, np.zeros((512, 7)), np.zeros(7)
        )
        attributes += targets
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, attributes


def cnn_windows(
    model, waveform, device="cpu", batch_size=64, features=False, starts=None
):
    import torch

    windows = (
        consecutive_windows(waveform, CNN_WIDTH)
        if starts is None
        else (crop(waveform, s) for s in starts)
    )
    result, batch = [], []

    def flush():
        tensor = torch.from_numpy(np.stack(batch)).to(device)
        with (
            torch.inference_mode(),
            torch.autocast(device_type=str(device).split(":")[0], enabled=False),
        ):
            if features:
                output = model.forward_features(tensor).regression_trunk
            else:
                output = model(tensor)
                if isinstance(output, tuple):
                    output = torch.cat(output, dim=1)
        result.append(output.detach().cpu().numpy())
        batch.clear()

    for window in windows:
        batch.append(window)
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    return np.concatenate(result)


def crop(waveform, start=0):
    value = np.asarray(waveform, dtype=np.float32)
    if len(value) < CNN_WIDTH:
        return np.tile(value, int(np.ceil(CNN_WIDTH / len(value))))[:CNN_WIDTH].copy()
    return value[start : start + CNN_WIDTH].copy()


def ten_crop_starts(length):
    return tuple(round(v) for v in np.linspace(0, max(0, length - CNN_WIDTH), 10))


def random_crop_start(track_id, epoch, samples, seed=17):
    if samples <= CNN_WIDTH:
        return 0
    integer = int.from_bytes(
        hashlib.sha256(f"{seed}:{epoch}:{track_id}".encode()).digest()[:8], "big"
    )
    return integer % (samples - CNN_WIDTH + 1)


def load_clap(path, architecture="HTSAT-base", device="cpu"):
    import torch, laion_clap

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = laion_clap.CLAP_Module(
        enable_fusion=False, amodel=architecture, device=device
    )
    model.load_ckpt(str(path), verbose=False)
    model.eval()
    return model


def clap_windows(model, waveform, batch_size=16):
    import torch

    result, batch = [], []

    def flush():
        with torch.inference_mode():
            embedding = model.get_audio_embedding_from_data(
                torch.from_numpy(np.stack(batch)), use_tensor=True
            )
            embedding = torch.nn.functional.normalize(
                embedding.detach().float(), dim=-1
            )
        result.append(embedding.cpu().numpy())
        batch.clear()

    for window in consecutive_windows(waveform, CLAP_WIDTH):
        batch.append(window)
        if len(batch) == batch_size:
            flush()
    if batch:
        flush()
    return np.concatenate(result)


def clap_text(model, bank, style="V3", anchors=5, attributes=None):
    rows = bank["attributes"]
    if attributes is not None:
        mapping = {r["attribute"]: r for r in rows}
        rows = [mapping[a] for a in attributes]
    key = "five_point" if anchors == 5 else "two_point"
    prompts = [point[style] for row in rows for point in row[key]]
    embedding = model.get_text_embedding(prompts, use_tensor=False)
    value = np.asarray(embedding, dtype=np.float64).reshape(len(rows), anchors, -1)
    value /= np.linalg.norm(value, axis=-1, keepdims=True)
    return tuple(r["attribute"] for r in rows), value


REPLAY_SALT = "cnn-deeper-replay-v1"


def replay_order(
    track_ids: list[str], support_union: set[str], seed: int = 17
) -> tuple[str, ...]:
    if len(track_ids) != len(set(track_ids)):
        raise ValueError("eligible replay IDs are duplicated")
    eligible = [track_id for track_id in track_ids if track_id not in support_union]
    ordered = sorted(
        eligible,
        key=lambda track_id: (
            hashlib.sha256(f"{REPLAY_SALT}|{seed}|{track_id}".encode()).digest(),
            track_id,
        ),
    )
    if len(ordered) < 256:
        raise ValueError("fewer than 256 eligible replay tracks remain")
    return tuple(ordered[:256])


def validate_paper_membership(
    support_ids,
    replay_ids,
    scenario,
    budget,
    draw,
    support_manifest,
    membership_manifest,
):
    cells = support_manifest["cells"]
    matching = [
        c
        for c in cells
        if c["scenario_id"] == scenario
        and int(c["budget"]) == budget
        and int(c["draw_id"]) == draw
    ]
    if len(matching) != 1 or list(support_ids) != matching[0]["track_ids"]:
        raise ValueError(
            "support IDs/order do not match paper scenario/budget/draw"
        )
    if replay_ids:
        union = set().union(
            *(
                set(c["track_ids"])
                for c in cells
                if c["scenario_id"] == scenario and int(c["budget"]) == 128
            )
        )
        expected = replay_order(list(membership_manifest["train"]), union)
        if tuple(replay_ids) != expected:
            raise ValueError("replay IDs/order differ from paper replay buffer")
