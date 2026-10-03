# Run the benchmark on real data

This walkthrough runs the paper's support-mean baseline on your reconstructed MGPHot labels. Run commands from the repository root.

For a scoring check without real data, use `music-schema quickstart` as shown in the [README](../README.md#try-the-scoring-tool).

## Prepare the data

Follow [data preparation](data.md) to reconstruct the index and download audio. Set the paths to your local files:

```sh
python scripts/prepare_index.py --index /absolute/path/to/genome_index_split.json \
  --audio-root /absolute/path/to/genome_audio --output local-data/index.csv
python -m pip install '.[audio,plot]'
music-schema preflight --index local-data/index.csv --audio-root . \
  --supports configs/paper/supports.json --cohort configs/paper/memberships.json \
  --policy original --cache local-results/audio-cache.json \
  --output local-results/audio-report.json
```

Preflight checks the audio files and writes `audio-report.json`. It also saves the test recordings and support sets in `audio-report.variant.json` for use by all models.

If some required audio is missing, rerun preflight with `--policy partial`. This keeps available test recordings and complete original support sets.

If you need new support sets, use `--policy resampled`. This draws eight sets per size from available training recordings, using the same draws for both extensions. Each smaller set is part of the corresponding larger set. Compare models on the same saved variant.

## Predict, score and plot

```sh
scenario=paper-v1-new-category-vocals
python -m baselines.run support-mean --index local-data/index.csv \
  --scenario "$scenario" --budget 8 --draw 0 \
  --availability local-results/audio-report.variant.json \
  --output local-results/support-mean/predictions.csv
music-schema score --index local-data/index.csv \
  --predictions local-results/support-mean/predictions.csv \
  --manifest local-results/support-mean/predictions.csv.manifest.json \
  --output local-results/support-mean/scores
python scripts/plot_results.py --scores local-results/support-mean/scores/scores.json \
  --output local-results/support-mean/comparison.png
```

These commands use the first support draw with eight recordings for E1. Support mean needs no model downloads or audio decoding during prediction.

With the original test set, the predictions CSV contains 29,281 rows: 4,183 recordings × seven attributes. The manifest records the model, test recordings and support set.

Scoring writes `summary.txt`, `scores.json`, `per_draw.csv` and `per_attribute.csv`. For this original E1 run, expect target RMSE about `0.200691`. Use `results/paper/support_mean.csv` to check other support sets.

The plot writes `comparison.png` and `comparison.csv`. It marks your result `n=1`, since this run uses one support draw. All eight draws are needed for the paper's mean and sample standard deviation.

For partial or resampled variants, add `--no-paper` to the plot command. If partial preflight removed the requested support set, choose a retained set from `audio-report.variant.json`.

For the full comparison, repeat prediction and scoring for both scenario IDs, budgets 8/32/128 and draws 0–7. Use a separate output directory for each run. Pass all resulting `scores.json` files to the plot command. See the [plotting guide](plotting.md).

## Use your own model

The adapter example runs the same support-mean method through two functions, `fit` and `predict`:

```sh
python -m examples.external_adaptation --index local-data/index.csv \
  --availability local-results/audio-report.variant.json \
  --scenario "$scenario" --budget 8 --draw 0 \
  --output local-results/external-example
music-schema score --index local-data/index.csv \
  --predictions local-results/external-example/predictions.csv \
  --manifest local-results/external-example/run.json \
  --output local-results/external-example/scores
```

The example writes `predictions.csv`, `run.json` and `model.npz`. It reloads the model and checks that its predictions agree.

To use your own implementation, pass `--adapter your_package.your_module --model-id your-method`. Your module provides two functions:

- `fit(base_view, support_view)` returns the fitted model. Each `DataView` contains only the labels permitted by the benchmark.
- `predict(model, audio_path, attribute_ids)` returns one raw prediction per requested attribute for one recording. It receives no labels.

The evaluator clips recording-level predictions to [0,1]. If your module also provides `save(model, path)` and `load(path)`, the example saves to `model.npz` and checks reloaded predictions.

For zero-shot implementations, see [custom predictions](../examples/custom_predictions.py) and the [prediction interface](predictions.md). To run the other paper methods, see [baseline instructions](../baselines/README.md).
