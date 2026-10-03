"""Build the four checkpoint × two wording × three style CLAP selection caches."""

import argparse, json
from pathlib import Path
import numpy as np
from baselines.reference import load_clap, clap_windows, clap_text, decode, file_hash
from baselines.run import read_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["train", "validation", "checkpoint-dir", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument(
        "--checkpoint-manifest", default="configs/paper/clap-checkpoints.json"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    provenance = json.loads(Path(args.checkpoint_manifest).read_text())
    specs = []
    for checkpoint in provenance["checkpoints"]:
        path = Path(args.checkpoint_dir) / checkpoint["filename"]
        if file_hash(path) != checkpoint["checkpoint_digest"]:
            raise ValueError(f"checkpoint digest differs: {path}")
        model = load_clap(path, checkpoint["architecture"], args.device)
        files = {}
        for split, input_path in [
            ("train", args.train),
            ("validation", args.validation),
        ]:
            dest = root / f"{checkpoint['checkpoint_id']}-{split}.npz"
            files[split] = dest.name
            if not dest.exists():
                rows = read_inputs(input_path)
                ids = [r["track_id"] for r in rows]
                # Decoding is done per recording to keep the cache builder memory bounded.
                embeddings = []
                offsets = [0]
                failures = []
                for row in rows:
                    try:
                        audio = decode(row["audio_path"], 48000)
                        value = clap_windows(model, audio, args.batch_size)
                        embeddings.append(value)
                        offsets.append(offsets[-1] + len(value))
                    except Exception as error:
                        failures.append(
                            {"track_id": row["track_id"], "error": str(error)}
                        )
                print(
                    f"Audio coverage {split}: {len(rows) - len(failures)}/{len(rows)} decoded; {len(failures)} failed",
                    flush=True,
                )
                if failures:
                    (root / f"{split}-audio-failures.json").write_text(
                        json.dumps(failures, indent=2)
                    )
                    raise ValueError("required audio failed; no cohort changed")
                np.savez(
                    dest,
                    track_ids=np.asarray(ids),
                    features=np.concatenate(embeddings),
                    offsets=np.asarray(offsets),
                    checkpoint_sha256=file_hash(path),
                )
            elif str(
                np.load(dest, allow_pickle=False)["checkpoint_sha256"]
            ) != file_hash(path):
                raise ValueError("existing cache checkpoint differs")
        for bank_name, bank_path in [
            ("original", "configs/paper/prompts.json"),
            ("affirmative", "configs/paper/prompts-affirmative.json"),
        ]:
            bank = json.loads(Path(bank_path).read_text())
            for style in ["V1", "V2", "V3"]:
                identity = f"{checkpoint['checkpoint_id']}__{bank_name}__{style}"
                dest = root / (identity + "-text.npz")
                attributes, text = clap_text(model, bank, style, 5)
                np.savez(
                    dest,
                    attributes=np.asarray(attributes),
                    embeddings=text,
                    checkpoint_sha256=file_hash(path),
                )
                specs.append(
                    dict(
                        candidate_id=identity,
                        checkpoint_id=checkpoint["checkpoint_id"],
                        bank=bank_name,
                        style=style,
                        train_features=files["train"],
                        validation_features=files["validation"],
                        text_embeddings=dest.name,
                    )
                )
        del model
    (root / "candidates.json").write_text(
        json.dumps({"candidates": specs}, indent=2) + "\n"
    )
    (root / "frozen-candidates.json").write_text(
        json.dumps(
            {
                "candidates": [
                    s for s in specs if s["bank"] == "original" and s["style"] == "V1"
                ]
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
