# Reproduce the paper benchmark

Prepare the local index and check audio availability with the [data preparation guide](data.md).
For paper reproduction, use the recording IDs and support sets in `configs/paper/`.
If you use an availability variant, keep its saved `.variant.json` file with your results.
The [baseline instructions](../baselines/README.md) give installation and run commands.

Install `.[cnn]` for ShortChunkCNN or `.[clap]` for CLAP.
Music Flamingo uses the separate pinned `runtimes/music_flamingo` environment.
Use the pinned dependencies for paper reproduction. FFmpeg must be on PATH. The original audio decoder used FFmpeg 6.1.1.

Selected CLAP zero shot uses music–speech–AudioSet, original bank V3, five anchors, temperature .07. Selected similarity regression uses music–AudioSet, original V2 endpoint difference, OLS with intercept. Frozen CLAP uses general 630k-AudioSet with penalties .1/.01/.01. Frozen CNN uses separate E1/E2 base models with penalties 1/1/.1. Budgets are 8/32/128. MF selected five-option next-token scoring uses temperature 1 and its original pinned revision.

Music Flamingo also supports direct numeric prediction with the selected `numeric_definition` prompt. Both methods use the same model and need no support labels. The [baseline instructions](../baselines/README.md#native-music-flamingo) give commands for both methods.

Frozen fitting uses mean features of complete recordings (equal recording weights), an affine shortcut for recording-average predictions. CNN gradient training and adaptation keep their original random-crop policies. CNN adaptation trains the last convolution block, dense layer and target heads, with 256 replay recordings. Shared LR is 1e-5. Target-head LR is 1e-4. Update counts are 25/25/200 at budgets 8/32/128. Its initializer is the matching ten-crop initializer.

The optional validation recipes recreate the stated candidate grids with shared-base or simulated-extension labels. Inference with the released models does not run a search. The all-58 model is a full-label reference and must not be reported as a support-budget competitor.

[Checkpoint coverage](checkpoints.md#main-result-figure) maps every method in the main result figure to its assets. Frozen target heads and CNN deep networks each cover both extensions, all three budgets and all eight draws. Use the final CNN deep models directly for inference. Ten-crop initializers are needed only to rerun adaptation.

```sh
python scripts/check_paper_results.py
```

This checks aggregate hashes, checkpoint hashes, draw means and sample standard deviations, and the overlap claims in the paper. [Overlap reproduction](audio-overlap.md) reconstructs local exclusions separately from rescoring local aligned predictions. Aggregate checks do not rerun inference or training.

Use the [setup checks](verification.md) before a full run. Dataset audio, labels, individual predictions and source metadata corpora remain external.
