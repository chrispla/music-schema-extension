# Music schema extension

A benchmark for adding new music annotation attributes to existing models, based on [MGPHot](https://transactions.ismir.net/articles/10.5334/tismir.236).

The benchmark has two extensions: one adds a new attribute category, and the other adds attributes from several categories. Each extension adds seven attributes to an existing set of 51.

Support sets contain 8, 32, or 128 recordings with ratings for both existing and new attributes. Models can learn from these ratings or predict without support labels (zero-shot).

You can evaluate your own model, or reproduce the reference methods from the paper (based on CLAP, Music Flamingo, and ShortChunkCNN).

![Two schema extensions on MGPHot: both add seven attributes to an existing set of 51](figures/schema-extension.png)

## Try the scoring tool

Use Python 3.10 or newer. The scoring tool only needs NumPy.

This example creates dummy labels and predictions for two recordings. It needs no audio or model downloads.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
music-schema quickstart --output local-results/example
music-schema score --index local-results/example/index.csv \
  --predictions local-results/example/predictions.csv \
  --manifest local-results/example/run.json --output local-results/rescored
```

The expected error is `0.1`. The last command scores the example predictions again and writes the results to `local-results/rescored`.

To score your own model, use the same command with your files:

| Argument | File contents |
| --- | --- |
| `--index` | Recording IDs and true attribute ratings |
| `--predictions` | Your model's predictions, one row per recording and attribute |
| `--manifest` | A JSON file that describes the model, recordings and support sets used |

See the [prediction format](docs/predictions.md) for the required columns and JSON fields.
The examples show how to use [your own predictor](examples/custom_predictions.py) or [a model that learns from support labels](examples/external_adaptation.py).
The [real-data walkthrough](docs/quickstart.md) runs support mean, scores its predictions and plots the result. It also shows how to use your own model.
For work with a coding agent, use [AGENTS.md](AGENTS.md).

## Prepare the real data

The benchmark uses MGPHot music attribute ratings. Use [MGPHot-audio](https://github.com/MTG/MGPHot-audio) to obtain audio and reconstruct the labels.
Follow the [data preparation guide](docs/data.md) to create `local-data/index.csv`.
The lists in `configs/paper/` identify the recordings and support sets used in the paper.

Before you run a model, check that the required audio files are available and can be decoded:

```sh
python -m pip install '.[audio]'
music-schema preflight --index local-data/index.csv --audio-root . \
  --supports configs/paper/supports.json --cohort configs/paper/memberships.json \
  --policy original --cache local-results/audio-cache.json \
  --output local-results/audio-report.json
```

The `--policy` argument controls how the tool handles missing audio:

| Policy | Behavior |
| --- | --- |
| `original` | Use the paper's recordings and support sets. If required audio is missing, stop. |
| `partial` | Use available test recordings and original support sets with all audio available. |
| `resampled` | Use available test recordings and eight new support sets per size, drawn from available training recordings. |

The tool saves an audio report and a `.variant.json` file that fixes the recordings and support sets for subsequent runs. Pass this file to prediction commands with `--availability`.
Compare models on the same test recordings and support sets.

## Run the paper's models

These methods use the paper's selected configurations.

| Method | How it predicts attribute ratings |
| --- | --- |
| CLAP anchors | Compares audio with text descriptions of five rating levels, then combines the ratings using their similarities. |
| CLAP regression | Fits a linear mapping from CLAP audio–text similarities to ratings. |
| Frozen CLAP head | Fits new heads on CLAP audio features. |
| Frozen CNN head | Fits new heads on CNN audio features. |
| CNN deep | Fits new heads and updates some existing CNN layers. |
| Music Flamingo probabilities | Combines five rating levels using the model's probabilities for their text descriptions. |
| Music Flamingo numeric | Asks the model for a number from 0 to 1, using the attribute definition. |
| Support mean | Uses the average rating in the support set. |
| Fully supervised CNN | Predicts all 58 attributes after training with all available training labels. |

CLAP anchors and both Music Flamingo methods need no support labels.

| Model | Weights |
| --- | --- |
| ShortChunkCNN | Download base models, frozen heads and adaptation initializers into `checkpoints/`. The 48 adapted models use the separate `cnn-deep-paper-v1.tar.gz` archive. |
| CLAP | Download fitted heads into `checkpoints/`. Obtain the CLAP model weights from their original provider. |
| Music Flamingo | Download the model weights separately. |

Download benchmark weights from the [v0.1.0 release](https://github.com/chrispla/music-schema-extension/releases/tag/v0.1.0).
The [checkpoint guide](docs/checkpoints.md) gives download commands and lists the files for every method, extension and support set.
The [model guide](baselines/README.md) gives installation and prediction commands.
For training and evaluation details, see the [benchmark rules](docs/protocol.md) and [paper reproduction guide](docs/reproduction.md).

## Paper results

![Prediction error for E1 and E2 with 8, 32 and 128 support recordings](figures/benchmark-results.png)

The figure compares prediction error (RMSE) on the seven new attributes across 4,183 test recordings. Lower error is better.
Points show the average across eight support sets. Bars show variation across those sets (one sample standard deviation).
The fully supervised CNN uses all training labels for all 58 attributes.
The figure uses the probability method for Music Flamingo. Direct numeric predictions are also available through the model guide.

The [result files](results/paper/) contain the figure values and results for each support set.
They also include RMSE per target attribute (`per_attribute.csv`) and the distribution of test ratings for each attribute (`target_distributions.csv`).
The [audio-overlap analysis](docs/audio-overlap.md) examines whether test songs appear in the models' training sources.
The [setup checks](docs/verification.md) cover scoring, audio handling and model predictions.

## Plot your results

Add your model to a figure with the same layout as the paper figure:

```sh
python -m pip install '.[plot]'
python scripts/plot_results.py --scores local-results/my-model/scores.json \
  --output local-results/comparison.png
```

Use the `scores.json` files from `music-schema score`. Pass multiple files after `--scores` to combine models, budgets or support draws.
The plot shows mean RMSE and sample standard deviation. It marks incomplete draw counts and saves the plotted values beside the figure.
Paper comparisons require the original test recordings and support sets. For other cohorts, add `--no-paper` to plot your results alone.
Use an `.svg` or `.pdf` output filename for a vector figure. See the [plotting guide](docs/plotting.md) for examples.

## License

The code uses the [MIT license](LICENSE). Dataset metadata, trained weights and third-party code have [separate terms](docs/checkpoints.md#terms).
