# Implement a method

Read `README.md`, `docs/protocol.md` and `docs/predictions.md`. Start with `examples/custom_predictions.py` or `examples/external_adaptation.py`.

## Data and evaluation

- Pass a `DataView` to model code. Keep `BenchmarkData` and evaluator labels outside the model.
- Use base labels for training, permitted support labels for adaptation and shared-base validation labels for selection.
- Keep test labels out of fitting and model selection.
- Use the fixed scenario, cohort and support IDs. If audio availability changes them, record a benchmark variant.
- Give each recording equal fitting weight. Average final window predictions before clipping once to `[0,1]`.
- Write the documented prediction CSV and run manifest. Use `music-schema score` for metrics.
- Keep annotations, audio, caches and experiment outputs in `local-data/` or `local-results/`.

## Code and checks

Implement the method as a script or module with explicit inputs and outputs. External methods need no trainer subclass or registry.

Keep the scoring install independent of model libraries. Add dependencies to an optional environment. Preserve the paper configurations, support draws and checkpoint files.

Run `python -m pytest tests/test_core.py` after changes to data or scoring. Run the relevant baseline or overlap tests after changes there. Add tests for changed behavior or numerical contracts; omit tests that repeat the implementation.

Before a full run, use a small fixture to check label access, prediction format, fitting and save/reload. Record the method, configuration, checkpoint hash and benchmark variant in the run manifest.
