# Paper reference methods

These optional implementations reproduce the paper's ShortChunkCNN, CLAP and Music Flamingo methods.
For your own model, use the [prediction-file interface](../docs/predictions.md).

Run commands from the repository root. Keep data in `local-data/` and generated outputs in `local-results/`.
Install `.[cnn]` for CNN or `.[clap]` for CLAP. These models also need FFmpeg on PATH.
Music Flamingo uses a separate runtime, described below. Scoring needs only NumPy.

The selected configurations and search grids are in `configs/paper/baselines.json`.
CNN filenames, sizes and hashes are in `checkpoints/manifest.json`.
CLAP revisions, architectures and hashes are in `configs/paper/clap-checkpoints.json`.

Download the checkpoint files before model inference.
Base and reference CNN models and fitted CNN/CLAP heads use paths under `checkpoints/`.
CNN adaptation initializers use `checkpoints/cnn-initializers/`.
CNN deep models use `local-data/cnn-deep/`. CLAP/MF encoders come from their original providers.
See the [checkpoint guide](../docs/checkpoints.md#main-result-figure) for required files and their terms.

## Prepare model inputs

Create `local-data/index.csv` with the [data preparation guide](../docs/data.md).
Set the scenario ID, then export its model inputs:

```sh
scenario=paper-v1-new-category-vocals
python -m baselines.prepare_views --index local-data/index.csv \
  --scenarios configs/paper/scenarios.json --supports configs/paper/supports.json \
  --memberships configs/paper/memberships.json --audio-root local-data/audio \
  --scenario "$scenario" --budget 8 --draw 0 --output local-results/E1-b8-d0
```

The command writes:

- Training and stopping-validation inputs with base labels only.
- Support inputs with seven target labels, plus a separate file with all 58 labels for adaptation.
- Shared-base labels for model selection.
- Test inputs without labels and lists of attribute IDs.

Stopping validation and model selection use different recordings. The support budget counts recordings.
Add `--replay` to export the paper's replay buffer for CNN adaptation.
For the fully supervised reference, `--fully-supervised` exports all 58 training and stopping-validation labels.

Inference CSVs need only `track_id,audio_path`. Fitting CSVs also need one label column per fitted attribute.
An empty label is missing. A zero is an observed rating.
Audio preflight reports files that fail decoding. It keeps the requested recording IDs.

For partial or resampled variants, pass `--availability local-results/audio-report.variant.json` to preparation.
The command writes `availability.json` beside the test inputs. Inference reads it automatically.
The requested support set must appear in the variant. Missing sets from other runs do not block preparation.

For zero-shot or fully supervised inference, use `--inference-only` to export test inputs without loading training or support labels.
CNN adaptation with replay requires the original support sets.
If a partial variant retains its support set, the corresponding released CNN deep model can be used for inference.
Resampled support sets need new fitted predictors. Released heads and deep models use the original support sets.

## Support mean

`python -m baselines.run support-mean --index local-data/index.csv --scenario
"$scenario" --budget 8 --draw 0 --output local-results/support-mean.csv` uses
exact frozen support labels and equal recording weights. It needs no model or
audio decoding, and writes the usual adapted prediction CSV and manifest.

## Selected CNN inference, fitting and adaptation

```sh
python -m baselines.run infer --model cnn --checkpoint checkpoints/cnn-E1.pt \
  --inputs local-results/E1-b8-d0/test-inputs.csv --device cpu \
  --output local-results/base.csv
python -m baselines.run infer --model cnn --checkpoint checkpoints/cnn-E1.pt \
  --head checkpoints/cnn-frozen/$scenario/budget-8/draw-0/target_head.npz \
  --inputs local-results/E1-b8-d0/test-inputs.csv --scenario "$scenario" \
  --budget 8 --draw 0 --output local-results/frozen-targets.csv
python -m baselines.run infer --model cnn \
  --checkpoint local-data/cnn-deep/$scenario/budget-8/draw-0/model.pt \
  --inputs local-results/E1-b8-d0/test-inputs.csv --scenario "$scenario" \
  --budget 8 --draw 0 --output local-results/deep.csv
```

Extract the separate `cnn-deep-paper-v1.tar.gz` asset into `local-data/` before CNN deep inference. The frozen heads and deep networks provide the selected final predictors for all 48 cells.

To fit a frozen head from your support data:

```sh
python -m baselines.run infer --model cnn --checkpoint checkpoints/cnn-E1.pt \
  --inputs local-results/E1-b8-d0/support-targets.csv --features \
  --output local-results/support-features.npz
python -m baselines.run fit --features local-results/support-features.npz \
  --labels local-results/E1-b8-d0/support-targets.csv \
  --attributes local-results/E1-b8-d0/target-attributes.json --penalty 1 \
  --output local-results/frozen-head.npz
python -m baselines.run infer --model cnn --checkpoint checkpoints/cnn-E1.pt \
  --inputs local-results/E1-b8-d0/test-inputs.csv --features \
  --output local-results/test-features.npz
python -m baselines.run predict-features --features local-results/test-features.npz \
  --head local-results/frozen-head.npz --scenario "$scenario" --budget 8 --draw 0 \
  --output local-results/frozen-targets.csv
```

To rerun adaptation from the matching ten-crop initializer:

```sh
python -m baselines.prepare_views --index local-data/index.csv \
  --scenarios configs/paper/scenarios.json --supports configs/paper/supports.json \
  --memberships configs/paper/memberships.json --scenario "$scenario" \
  --budget 8 --draw 0 --replay --output local-results/E1-b8-d0
initializer_dir=checkpoints/cnn-initializers
python -m baselines.run adapt --checkpoint checkpoints/cnn-E1.pt \
  --head "$initializer_dir"/$scenario/budget-8/draw-0/target_head.npz \
  --initializer-kind paper-ten-crop --scenario "$scenario" \
  --support local-results/E1-b8-d0/support-adaptation.csv \
  --replay local-results/E1-b8-d0/replay.csv --updates 25 --draw 0 \
  --device cuda:0 --output local-results/adapted.pt
python -m baselines.run infer --model cnn --checkpoint local-results/adapted.pt \
  --inputs local-results/E1-b8-d0/test-inputs.csv --scenario "$scenario" \
  --budget 8 --draw 0 --device cuda:0 --output local-results/adapted.csv
```

Frozen fitting averages consecutive full-recording window features with equal
recording weights. For an affine head this is exactly the recording-average
prediction fitting objective. Penalties are 1/1/0.1 at budgets 8/32/128. Deeper
adaptation uses the matching ten-crop fitted initializer.
The command checks its hash and original base checkpoint before training.
The `checkpoints/cnn-initializers/` files match the filenames and hashes in `checkpoints/manifest.json`.
The selected adaptation is the last block plus dense 1 and
target head, replay 256, shared LR 1e-5, target LR 1e-4, and 25/25/200 updates.
BatchNorm state, dropout and old output weights remain frozen. Repeated visits
choose random crops from each recording's fixed ten-crop bank. Every adapted
save is checked by reload. For a short check, set `--updates 2`.

The base CNN predicts the 51 existing attributes. Use these predictions as the before-adaptation reference for forgetting.
Other prediction commands write raw recording-average CSVs and matching `.manifest.json` files for scoring.
These manifests record the method, test recordings, support sets and checkpoint hashes.
Use `--model-id` to give your own configuration a distinct name.
Adapted predictions require `--scenario`, `--budget` and `--draw`.

For a variant with `predict-features`, pass `--availability` explicitly. Feature archives do not contain the availability file from preparation.
Score the predictions and manifest with `music-schema score`. The evaluator clips predictions once at recording level.

## CLAP

CLAP anchors compare audio with text descriptions of rating levels. The prediction combines those ratings using their audio–text similarities.
This method needs no support labels. The selected settings use the music–speech–AudioSet checkpoint, original wording, V3, five anchors and temperature 0.07:

```sh
python -m baselines.run infer --model clap \
  --checkpoint local-data/clap/music_speech_audioset_epoch_15_esc_89.98.pt \
  --inputs local-results/E1-b8-d0/test-inputs.csv --device cuda:0 \
  --style V3 --anchors 5 --temperature 0.07 \
  --output local-results/clap-zero-shot.csv
```

Each native 10-second window embedding is normalized. Softmax and expected rating
are applied to each window before averaging. The recording-mean embedding is
never renormalized for learned heads. CNN uses 59,049 samples at 16 kHz. CLAP
uses 480,000 samples at 48 kHz. Both final evaluations cover consecutive windows
and one unique end-aligned tail, repeating short audio from its start.

Frozen CLAP heads fit ratings from audio features. CLAP regression fits ratings from audio–text similarities.
Both methods learn from support labels. The released heads provide the final selected fits:

```sh
python -m baselines.run infer --model clap --architecture HTSAT-tiny \
  --checkpoint local-data/clap/630k-audioset-best.pt \
  --head checkpoints/clap-frozen/$scenario/budget-8/draw-0/target_head.npz \
  --inputs local-results/E1-b8-d0/test-inputs.csv --device cuda:0 \
  --scenario "$scenario" --budget 8 --draw 0 --output local-results/clap-frozen.csv
python -m baselines.run infer --model clap \
  --checkpoint local-data/clap/music_audioset_epoch_15_esc_90.14.pt \
  --head checkpoints/clap-similarity/$scenario/budget-8/draw-0/target_head.npz \
  --inputs local-results/E1-b8-d0/test-inputs.csv --device cuda:0 \
  --scenario "$scenario" --budget 8 --draw 0 --output local-results/clap-regression.csv
```

The loader checks the encoder hash. Similarity heads use their stored endpoint text embeddings. Each method also includes a `base.npz` in the scenario directory for base-attribute predictions.

To fit your own frozen CLAP head, extract features with `630k-audioset-best.pt` and `--architecture HTSAT-tiny`. Use `fit` and `predict-features` as in the CNN example. The paper penalties are 0.1/0.01/0.01 at budgets 8/32/128.

For similarity regression, extract features with `music_audioset_epoch_15_esc_90.14.pt`, `--style V2` and `--text-output local-results/text.npz`. Fit with `--text-embeddings local-results/text.npz --family endpoint_difference --penalty 0`. Text rows align by attribute name. Text and audio encoder hashes must match. The `two` and `five` families use the other similarity inputs.

## Native Music Flamingo

Music Flamingo provides two ways to predict ratings without support labels.
The probability method combines five rating levels using the model's probabilities for their text descriptions.
The numeric method asks for a number from 0 to 1, using the attribute definition.
Both methods use the same model weights.

The separate pinned runtime is Python 3.10, Torch 2.5.1 and Transformers 5.15.1:

```sh
uv sync --project runtimes/music_flamingo --frozen
```

To run the probability method shown in the paper's result figure:

```sh
PYTHONPATH=src:. uv run --project runtimes/music_flamingo --frozen \
  python -m baselines.run infer --model mf \
  --checkpoint local-data/models/music-flamingo-hf-35a2c9071753ee075b0f7fc2fd81151c21389530 \
  --inputs local-results/E1-b8-d0/test-inputs.csv --device cuda:0 \
  --candidate probability_anchors5 --output local-results/mf.csv
```

To run direct numeric prediction:

```sh
PYTHONPATH=src:. uv run --project runtimes/music_flamingo --frozen \
  python -m baselines.run infer --model mf \
  --checkpoint local-data/models/music-flamingo-hf-35a2c9071753ee075b0f7fc2fd81151c21389530 \
  --inputs local-results/E1-b8-d0/test-inputs.csv --device cuda:0 \
  --candidate numeric_definition --output local-results/mf-numeric.csv
```

Obtain the original `nvidia/music-flamingo-hf` snapshot at revision
`35a2c9071753ee075b0f7fc2fd81151c21389530`. The loader uses local files only.
It checks native processor limits and the runtime version. The processor keeps
its original 30-second chunks over the first 600 seconds, with one recording-level
answer. Option-letter IDs are checked in the assistant answer context. The
five-option next-token logits use FP64 softmax at temperature 1.
The numeric command uses the selected `numeric_definition` prompt.
The other validation candidates, `numeric_anchors3` and `probability_anchors2`, are also available. Numeric decoding retains
the original four-decimal constrained greedy grammar. The native path recomputes
audio tokens through the native model.

## Training and optional validation selection

To evaluate the released models, use the checkpoints and commands above.
The following commands rerun training and model selection. They can require substantial compute.

CNN base training keeps random crops, seed 17, AdamW, five-epoch warmup,
plateau scheduling, attribute-balanced masked MSE, ten-crop stopping validation,
and the original 200-epoch/early-stop policy:

```sh
python -m baselines.training --train local-results/E1-b8-d0/train.csv \
  --validation local-results/E1-b8-d0/stopping_validation.csv \
  --attributes local-results/E1-b8-d0/base-attributes.json \
  --cache local-results/decoded-cnn --output local-results/cnn-lr3e-4 \
  --learning-rate 3e-4 --device cuda:0
```

Run both 1e-4 and 3e-4 candidates with the same seed per scenario. Supply
`{"low":"cnn-lr1e-4/summary.json","high":"cnn-lr3e-4/summary.json"}` as a JSON
file to `python -m baselines.select_predictions --method cnn-base --candidates
local-results/cnn-candidates.json --output local-results/cnn-selected.json`.
Within a 1e-4 RMSE tie, the original rule prefers LR 1e-4. The all-58 and 38-output
simulation bases use the same executable trainer with their permitted attributes.
Training checkpoints include resumable optimizer/RNG state. Exported inference
assets omit those fields. `--resume` restores the local training state.

Build the complete CLAP candidate cache from the four checkpoint files with matching hashes:

```sh
python -m baselines.prepare_clap_grid --train local-results/E1-b8-d0/train.csv \
  --validation local-results/E1-b8-d0/validation.csv --checkpoint-dir local-data/clap \
  --output local-results/clap-grid --device cuda:0
python -m baselines.selection --method zero-shot --index local-data/index.csv \
  --scenarios configs/paper/scenarios.json --supports configs/paper/supports.json \
  --memberships configs/paper/memberships.json \
  --candidates local-results/clap-grid/candidates.json --output local-results/clap-zero-selection.json
```

Zero-shot selection scans all 336 settings: four checkpoints × two banks ×
three styles × two/five anchors × seven original temperatures. Reuse the same
selection command with `--method similarity` for 24 configurations per each of
three input families and eight paired draws/three budgets. Use `--method frozen
--candidates local-results/clap-grid/frozen-candidates.json` for the original six-penalty CLAP search.
This selects base penalties separately and support penalties per checkpoint and budget.
It then ranks checkpoints by the mean selected support score across budgets. For CNN caches, use `--ridge-grid cnn`. Each candidate must include its `scenario_id`.
The command selects each scenario separately and uses the CNN penalty grid. The selected public values are already
frozen. These commands do not read test labels.

For MF, run all four prompt candidates on `validation.csv`. A candidate JSON
maps their four IDs to resulting prediction CSVs. Select the numeric and
probability families separately with `python -m baselines.select_predictions
--method mf --index local-data/index.csv --scenarios configs/paper/scenarios.json
--memberships configs/paper/memberships.json --candidates local-results/mf-candidates.json
--output local-results/mf-selected.json`.

For the full CNN adaptation simulation, a JSON maps `E1` and `E2` to the two
locally trained 38-output simulation checkpoint paths:

```sh
python -m baselines.select_deeper --index local-data/index.csv \
  --scenarios configs/paper/scenarios.json --supports configs/paper/supports.json \
  --memberships configs/paper/memberships.json --audio-root local-data/audio \
  --checkpoints local-results/simulation-checkpoints.json --device cuda:0 \
  --output local-results/deeper-selection
```

The command uses 38 old and seven simulated-new shared-base labels. It reconstructs the ten-crop initializers.
It runs 48 initial trials with 32 support recordings and applies the paper's four-cell replay check.
Then it selects two configurations and runs 16 refinement trials with 8 and 128 support recordings.
Selection uses the original 25/100/200-step choices, 1e-6 tolerance, 51:7 score weighting and preference for simpler configurations in ties.
Actual target validation and test labels are excluded. The command reuses completed scored trials in the output directory.

Run `python -m baselines.verify_cnn --checkpoint ... --waveform ... --output ...` for a small CNN check.
It checks checkpoint loading, fitting, two adaptation updates and save/reload predictions.
See the [setup checks](../docs/verification.md) for test commands and a CNN check on local audio.
