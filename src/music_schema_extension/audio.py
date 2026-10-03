"""Decode preflight with cached file identities; no dataset downloader."""

import hashlib
import json
import wave
from collections import Counter
from pathlib import Path
import numpy as np


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _decode_info(path):
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        frames, peak, finite = 0, 0.0, True
        with sf.SoundFile(path) as f:
            rate = f.samplerate
            channels = f.channels
            while True:
                data = f.read(65536, dtype="float32", always_2d=True)
                if len(data) == 0:
                    break
                frames += len(data)
                finite = finite and bool(np.isfinite(data).all())
                peak = max(peak, float(np.max(np.abs(data))))
        return frames, rate, channels, finite, peak
    # The minimal install decodes uncompressed PCM WAV. Other formats need [audio].
    with wave.open(str(path), "rb") as f:
        rate, channels, width, declared = (
            f.getframerate(),
            f.getnchannels(),
            f.getsampwidth(),
            f.getnframes(),
        )
        total, peak = 0, 0
        while True:
            data = f.readframes(65536)
            if not data:
                break
            total += len(data)
            peak = max(peak, int(any(data)))
        frames = total // (channels * width)
        if frames != declared:
            raise ValueError("Truncated PCM data")
    return frames, rate, channels, True, peak


def preflight(rows, audio_root=None, cache_path=None, duration_tolerance=0.05):
    """Rows require track_id/split/audio_path; duration_seconds and sha256 optional."""
    root = Path(audio_root or ".")
    cache = (
        json.loads(Path(cache_path).read_text())
        if cache_path and Path(cache_path).exists()
        else {}
    )
    results = []
    for row in rows:
        path = root / row["audio_path"]
        result = {
            "track_id": row["track_id"],
            "split": row["split"],
            "audio_path": str(path),
        }
        if not path.is_file():
            result["status"] = "absent"
            results.append(result)
            continue
        try:
            stat = path.stat()
            identity = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": file_hash(path),
            }
            old = cache.get(str(path.resolve()))
            if old and old["identity"] == identity:
                info = old["info"]
                result["cached"] = True
            else:
                frames, rate, channels, finite, peak = _decode_info(path)
                info = {
                    "frames": frames,
                    "sample_rate": rate,
                    "channels": channels,
                    "finite": finite,
                    "peak": peak,
                    "duration_seconds": frames / rate,
                }
                if frames > 0 and rate > 0 and finite:
                    cache[str(path.resolve())] = {"identity": identity, "info": info}
            result.update(info)
            result["status"] = (
                "ok" if info["frames"] > 0 and info["finite"] else "empty_or_unusable"
            )
            if row.get("sha256") and row["sha256"] != identity["sha256"]:
                result["status"] = "source_changed"
            if (
                row.get("duration_seconds")
                and abs(float(row["duration_seconds"]) - info["duration_seconds"])
                > duration_tolerance
            ):
                result["status"] = "duration_changed"
        except Exception as e:
            result.update(status="decode_failed", error=f"{type(e).__name__}: {e}")
        results.append(result)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(cache, indent=2) + "\n")
    coverage = {
        split: dict(Counter(r["status"] for r in results if r["split"] == split))
        for split in sorted({r["split"] for r in results})
    }
    return {
        "coverage": coverage,
        "recordings": results,
        "available_ids": [r["track_id"] for r in results if r["status"] == "ok"],
    }


def coverage_summary(report):
    return "\n".join(
        f"{split}: "
        + ", ".join(f"{count} {status}" for status, count in counts.items())
        for split, counts in report["coverage"].items()
    )
