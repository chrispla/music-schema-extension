# Prediction interface

Use a UTF-8 CSV with `track_id,attribute_id,prediction`, one row per recording and attribute.

Raw predictions can lie outside [0,1]. Set `prediction_semantics` to `raw` so the evaluator clips each recording-level prediction once. If you already clipped these predictions, use `clipped`. The scorer rejects duplicate rows, unknown recordings or attributes, nonfinite values and missing predictions.

The run manifest is a JSON file that describes the model and test recordings. For a zero-shot model:

```json
{"model_id":"your-model", "prediction_kind":"zero-shot", "prediction_semantics":"raw", "variant":"your-frozen-cohort", "track_ids":["track-a","track-b"], "scenarios":[{"scenario_id":"E1","target_attributes":["attribute-a"]}], "configuration":{}, "checkpoint_id":"your-checkpoint"}
```

For adaptation, use `prediction_kind: "adapted"` and add `scenario_id,budget,draw_id` columns to every prediction. Each entry in the manifest's `cells` list describes one run: its `scenario_id`, integer `budget` and `draw_id`.

Target evaluation needs only predictions for the new attributes. The same zero-shot predictions can serve both scenarios.

Use `music_schema_extension.manifests.make_manifest` to create this file, as shown in the [walkthrough](quickstart.md).

Original runs must use the paper's test ID order, scenario attributes and support sets. The scorer checks these against the files in `configs/paper/`. If you omit the original support hash, the scorer fills it in.

For availability variants, include the saved `.variant.json` file under `availability`. The run's `variant`, `support_hash` and `cohort_hash` must match that file. The scorer checks the hashes against the recording IDs and support sets. For fixtures or other protocols, use a custom variant name. An omitted variant defaults to `custom`.

To measure forgetting, include `base_attributes` with each scenario. Supply base predictions from before adaptation with `--before before.csv`. Before and after predictions must cover the same base attributes and recordings. A positive change in RMSE indicates forgetting.

Pass only a `DataView` to model code. Keep evaluator labels separate from model inputs.

Scoring writes `summary.txt`, `scores.json` and CSVs with results per attribute and support draw. Mean and sample standard deviation summarize the support draws. Zero-shot results and runs with fewer than two draws have no draw standard deviation.

The results record the protocol version, model, configuration, checkpoint and head hashes, prediction coverage, and data hashes. `label_hash` identifies evaluation ratings regardless of audio paths or CSV formatting. `data_hash` identifies the exact local index file.

Use `scores.json` to [plot your model beside the paper results](plotting.md).

Construct the data API from your local index and the frozen public protocol:

```python
from music_schema_extension.data import BenchmarkData
from examples.custom_predictions import predict
from pathlib import Path
Path("local-results").mkdir(exist_ok=True)

data = BenchmarkData.from_files(
    "local-data/index.csv", "configs/paper/scenarios.json",
    "configs/paper/supports.json",
    memberships_json="configs/paper/memberships.json",
)
scenario = "paper-v1-new-category-vocals"
inputs = data.prediction_inputs("test")  # no labels
attributes = data.scenario(scenario)["target_attributes"]
# Replace this example constant predictor with your model.
predict(inputs, attributes, data.definitions, lambda audio, definition: 0.5,
        "local-results/custom.csv")
```

Save the scoring manifest as `local-results/custom-run.json`:

```python
import json
from pathlib import Path
from music_schema_extension.manifests import make_manifest
manifest = make_manifest("example-constant", inputs.track_ids,
    [{"scenario_id": scenario, "target_attributes": list(attributes)}])
Path("local-results/custom-run.json").write_text(json.dumps(manifest))
```

For partial or resampled variants, load `audio-report.variant.json` with `music_schema_extension.manifests.load_availability`.
Pass that object to both `benchmark_data` and `make_manifest` through their `availability` argument.
These helpers use the saved test recordings and support sets. The [walkthrough](quickstart.md) shows the command-line equivalent.

Use `examples.external_adaptation.adapt_and_predict` with your own `fit` and `predict` functions.
For methods that also use base labels during adaptation, `adaptation_support` and `replay` provide the permitted views.
