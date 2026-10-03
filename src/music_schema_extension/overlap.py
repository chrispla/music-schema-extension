"""Exact metadata matches and paired recording-bootstrap overlap sensitivity."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

import numpy as np


def normalize_text(value: str) -> str:
    ascii_value = (
        unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    )
    return " ".join(re.findall(r"[a-z0-9]+", ascii_value.casefold()))


def normalize_artist(value: str) -> str:
    value = re.sub(r"\b(feat|featuring|ft)\.?\b", " ", value, flags=re.IGNORECASE)
    return normalize_text(value.replace("&", " and "))


def normalize_title(value: str) -> str:
    # Exact policy: retain administrative title words (official, lyrics, etc.).
    return normalize_text(value)


def match_sources(tracks, sources):
    """Match caller-normalized training rows; never infer artists from uploaders.

    Track rows: track_id, youtube_id, main_artist, sidecar_artist, title.
    Source rows: model (mf/clap), source, subset, youtube_id, artist, title.
    Only confirmed train/all rows belong here. Metadata stays local.
    """
    tracks = list(tracks)
    ids = [str(row["track_id"]) for row in tracks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate track IDs")
    videos, pairs = defaultdict(set), defaultdict(set)
    for row in tracks:
        tid = str(row["track_id"])
        if row.get("youtube_id"):
            video = str(row["youtube_id"])
            if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video):
                raise ValueError("invalid YouTube ID")
            videos[video].add(tid)
        title = normalize_title(row.get("title") or "")
        for field in ("main_artist", "sidecar_artist"):
            artist = normalize_artist(row.get(field) or "")
            if artist and title:
                pairs[artist, title].add(tid)
    matched = {"mf": set(), "clap": set()}
    for row in sources:
        if row.get("subset") not in {"train", "all"}:
            raise ValueError("source rows must be confirmed training views (train/all)")
        model = row["model"]
        if model not in matched:
            raise ValueError("model must be mf or clap")
        video = row.get("youtube_id") or ""
        if video and not re.fullmatch(r"[A-Za-z0-9_-]{11}", video):
            raise ValueError("invalid source YouTube ID")
        matched[model].update(videos.get(video, ()))
        pair = (
            normalize_artist(row.get("artist") or ""),
            normalize_title(row.get("title") or ""),
        )
        if all(pair):
            matched[model].update(pairs.get(pair, ()))
    return [
        dict(
            track_id=tid,
            mf_excluded=tid in matched["mf"],
            clap_excluded=tid in matched["clap"],
            shared_excluded=tid in matched["mf"] | matched["clap"],
        )
        for tid in ids
    ]


def paired_changes(
    targets, mf, cnn, retained, groups, *, replicates=2000, seed=20260912
):
    """Filter the SAME full-N resamples for the retained cohort and both models.

    Inputs must already share recording/attribute order and recording-level
    clipping policy. groups maps names to attribute column indices.
    """
    y, a, b = (np.asarray(v, dtype=float) for v in (targets, mf, cnn))
    mask = np.asarray(retained, dtype=bool)
    if y.ndim != 2 or not y.size or a.shape != y.shape or b.shape != y.shape:
        raise ValueError(
            "targets and predictions must have matching nonempty 2D shapes"
        )
    if mask.shape != (len(y),) or not mask.any():
        raise ValueError("retained mask must match recordings and retain at least one")
    if not all(np.isfinite(v).all() for v in (y, a, b)) or replicates < 1:
        raise ValueError("finite inputs and positive replicates required")
    samples = np.random.default_rng(seed).integers(0, len(y), size=(replicates, len(y)))
    counts = np.array(
        [np.bincount(row, minlength=len(y)) for row in samples], dtype=float
    )
    retained_counts = counts * mask
    den = retained_counts.sum(axis=1)
    if (den == 0).any():
        raise ValueError("bootstrap sample has no retained recording; enlarge cohort")
    rows = []
    points, boots = [], []
    for pred in (a, b):
        se = (pred - y) ** 2
        points.append((np.sqrt(se.mean(0)), np.sqrt(se[mask].mean(0))))
        boots.append(
            (
                np.sqrt(counts @ se / len(y)),
                np.sqrt(retained_counts @ se / den[:, None]),
            )
        )
    for name, cols in groups.items():
        cols = list(cols)
        if (
            not cols
            or len(set(cols)) != len(cols)
            or any(c < 0 or c >= y.shape[1] for c in cols)
        ):
            raise ValueError("attribute groups must contain unique valid columns")
        row = dict(
            group=name,
            full_recordings=len(y),
            retained_recordings=int(mask.sum()),
            bootstrap_replicates=replicates,
            seed=seed,
        )
        changes = []
        for i, model in enumerate(("mf", "cnn")):
            full, retained_point = (float(p[cols].mean()) for p in points[i])
            change_boot = (boots[i][1][:, cols] - boots[i][0][:, cols]).mean(1)
            changes.append(change_boot)
            row.update(
                {
                    f"{model}_full": full,
                    f"{model}_retained": retained_point,
                    f"{model}_change": retained_point - full,
                    f"{model}_ci_lower": float(np.percentile(change_boot, 2.5)),
                    f"{model}_ci_upper": float(np.percentile(change_boot, 97.5)),
                }
            )
        row.update(
            difference_of_changes=row["mf_change"] - row["cnn_change"],
            difference_ci_lower=float(np.percentile(changes[0] - changes[1], 2.5)),
            difference_ci_upper=float(np.percentile(changes[0] - changes[1], 97.5)),
        )
        rows.append(row)
    return rows
