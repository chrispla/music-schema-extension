"""Model code receives paths and stable IDs, without any test labels.

Replace model(audio_path, attribute_definition) with your own predictor.
"""

import csv
from pathlib import Path


def predict(view, attributes, definitions, model, output_csv):
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", "attribute_id", "prediction"])
        for track_id, audio_path in zip(view.track_ids, view.audio_paths):
            for attribute in attributes:
                writer.writerow(
                    [track_id, attribute, model(audio_path, definitions[attribute])]
                )
