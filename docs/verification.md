# Check your setup

Run these commands from the repository root:

```sh
python -m pip install '.[test,plot]'
python -m pytest -q tests
python scripts/check_paper_results.py
music-schema quickstart --output local-results/setup-check
```

The quickstart uses synthetic labels and predictions. Its expected RMSE is `0.1`.
The aggregate check compares saved result hashes, support-draw means and sample standard deviations, and the paper's audio-overlap values.

The tests cover scoring, label access, audio windows, support membership, fitting and model interfaces.
They also check index conversion, missing audio, availability variants and plotting.
Torch tests run when Torch is installed. The scoring install needs only NumPy.

## Check a CNN on local audio

Install the CNN dependencies from the [model guide](../baselines/README.md).
Then run:

```sh
python -m baselines.verify_cnn --checkpoint checkpoints/cnn-E1.pt \
  --audio /absolute/path/to/recording.mp3 --device cpu \
  --output local-results/cnn-check.json
```

This checks finite predictions, affine head fitting, two adaptation updates and save/reload predictions.
It also checks that the base output head stays fixed.
The adaptation check uses synthetic labels. It does not train a benchmark predictor.

For evaluation on MGPHot labels, use the [real-data walkthrough](quickstart.md).
For model inference, training and selection, use the [reproduction guide](reproduction.md).
