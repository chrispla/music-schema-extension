# Plot results

Run these commands from the repository root:

```sh
python -m pip install '.[plot]'
python scripts/plot_results.py --output local-results/paper-results.png
```

The figure uses the saved paper results. It keeps the two scenario panels, support budgets, method colors and error bars.
Axis limits adjust to the plotted values.

## Add your model

First score your predictions with `music-schema score`. Give each model a distinct `model_id` in its run manifest.
For adapted models, use `make_manifest` or copy `support_hash` from the saved preflight variant before scoring.
Then pass its `scores.json` files to the plot command:

```sh
python scripts/plot_results.py \
  --scores local-results/my-model/E1/scores.json local-results/my-model/E2/scores.json \
  --output local-results/comparison.png
```

You can pass files for several models in one command. Files with the same `model_id` form one method.
Separate files can contain individual budgets or draws. Duplicate model, scenario, budget and draw combinations stop the command.

Points show the mean target RMSE across available support draws. Error bars show one sample standard deviation.
A single draw has no error bar. Labels such as `n=3` show draw counts that differ from eight.
Missing budgets or scenarios stay empty. Zero-shot methods appear as horizontal lines.

The command saves a CSV beside the figure with the plotted RMSE, standard deviation and draw count.
Use an `.svg` or `.pdf` output filename for a vector figure.

## Other test recordings or support sets

Paper comparisons require the original 4,183 test recordings, seven target attributes and original support sets.
The cohort hash must match the paper's recording order.
All added results must use the same test recordings, benchmark variant and evaluation labels.
New scores contain a `label_hash` that ignores audio paths and CSV row order.
The `data_hash` identifies the exact local index file.
If a score file lacks `label_hash`, the plot checks the full index hash instead.
Adapted results must also contain the same support hash.

For partial evaluation or resampled supports, plot your own results without the paper baselines:

```sh
python scripts/plot_results.py --no-paper \
  --scores local-results/model-a/scores.json local-results/model-b/scores.json \
  --output local-results/partial-comparison.svg
```

Use the same support draws for models that learn from support labels. When the run manifest declares `original`, keep the original support IDs.
The plot command reads existing scores. It does not run inference, training or model selection.
