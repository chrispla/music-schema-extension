# Checkpoints

Download the checkpoint archives from the [v0.1.0 release](https://github.com/chrispla/music-schema-extension/releases/tag/v0.1.0).
Scoring and support mean need neither archive. CLAP and Music Flamingo encoder weights come from their original providers.

| Archive | Contents | Download size |
| --- | --- | --- |
| `checkpoints-paper-v1.tar.gz` | Base and reference CNN models, fitted CNN/CLAP heads, and CNN adaptation initializers | 46 MB |
| `cnn-deep-paper-v1.tar.gz` | All 48 adapted CNN models | 657 MB |

## Base models, heads and initializers

Run these commands from the repository root:

```sh
mkdir -p local-data
curl -L --fail --output local-data/checkpoints-paper-v1.tar.gz \
  https://github.com/chrispla/music-schema-extension/releases/download/v0.1.0/checkpoints-paper-v1.tar.gz
echo 'e08c2c5fc398fd93d14a1fe20812e141640f0d8dd7a6b4d14063e75e4e80e08c  local-data/checkpoints-paper-v1.tar.gz' | shasum -a 256 -c -
tar -xzf local-data/checkpoints-paper-v1.tar.gz
```

The archive extracts into `checkpoints/`. It contains three selected CNN models, 48 frozen CNN heads and 100 fitted CLAP heads.
It also contains 48 ten-crop initializers for CNN adaptation. The extracted files occupy about 51 MB.

| Files under `checkpoints/` | Use |
| --- | --- |
| `cnn-E1.pt`, `cnn-E2.pt` | Scenario base models |
| `cnn-all58.pt` | Fully supervised reference |
| `cnn-frozen/<scenario>/budget-<K>/draw-<d>/target_head.npz` | Frozen CNN target predictions |
| `cnn-initializers/<scenario>/budget-<K>/draw-<d>/target_head.npz` | Starting heads for CNN adaptation |
| `clap-frozen/<scenario>/base.npz` | Frozen CLAP base predictions |
| `clap-frozen/<scenario>/budget-<K>/draw-<d>/target_head.npz` | Frozen CLAP target predictions |
| `clap-similarity/<scenario>/base.npz` | Similarity regression base predictions |
| `clap-similarity/<scenario>/budget-<K>/draw-<d>/target_head.npz` | Similarity regression target predictions |

[manifest.json](../checkpoints/manifest.json) records sizes, SHA-256 hashes and original artifact identities. The manifests describe the final selected models and heads, plus the matching initializers for CNN adaptation. CNN files contain inference state without optimizer or scheduler state. Fitted heads contain coefficients and inference metadata, without fitting IDs or predictions.

The E1/E2 CNNs already contain trained base-attribute outputs. Each frozen target head adds seven attributes for one scenario, budget and support draw. There are 48 final CNN fits: 2 scenarios × 3 budgets × 8 draws.

## Main result figure

Each support-dependent method has 48 final predictors: two extensions, three budgets and eight draws. Zero-shot methods use one predictor across both extensions and all budgets. The fully supervised reference is one 58-output model.

| Figure method | Final assets |
| --- | --- |
| Support mean | Computed from each of the 48 support sets |
| CLAP regression | 48 target heads and two base heads in `clap-similarity/`, plus external music–AudioSet encoder |
| CLAP head | 48 target heads and two base heads in `clap-frozen/`, plus external 630k-AudioSet encoder |
| CNN head | 48 target heads in `cnn-frozen/` and the E1/E2 base networks |
| CNN deep | 48 complete adapted networks in the separate CNN deep asset |
| Fully supervised CNN | `cnn-all58.pt` |
| CLAP zero-shot | External music–speech–AudioSet encoder and included selected prompts/settings |
| MF zero-shot | External pinned Music Flamingo model and included selected prompts/settings |

The figure uses Music Flamingo's probability method. Direct numeric prediction uses the same model weights, with no additional checkpoint.

## CNN deep inference

Download and extract the CNN deep archive from the repository root:

```sh
mkdir -p local-data
curl -L --fail --output local-data/cnn-deep-paper-v1.tar.gz \
  https://github.com/chrispla/music-schema-extension/releases/download/v0.1.0/cnn-deep-paper-v1.tar.gz
echo 'f410225c709fbf67facd19390b82984a55ab06daffdc9a3e130b4e611a3efd98  local-data/cnn-deep-paper-v1.tar.gz' | shasum -a 256 -c -
tar -xzf local-data/cnn-deep-paper-v1.tar.gz -C local-data
```

The expected SHA-256 is `f410225c709fbf67facd19390b82984a55ab06daffdc9a3e130b4e611a3efd98`, also recorded in [cnn-deep.json](../checkpoints/cnn-deep.json).
Each `cnn-deep/<scenario>/budget-<K>/draw-<d>/model.pt` contains the complete adapted network with 51 base and seven target outputs.
It needs no separate head, initializer or base checkpoint. The manifest lists filenames, hashes and training configurations.
See the [inference command](../baselines/README.md#selected-cnn-inference-fitting-and-adaptation).

## Rerun CNN adaptation

Adaptation needs the matching ten-crop fitted initializer from `checkpoints/cnn-initializers/`.
For example, E1 K=8 draw 0 uses `checkpoints/cnn-initializers/paper-v1-new-category-vocals/budget-8/draw-0/target_head.npz`.
The `adaptation_initializers` section in [manifest.json](../checkpoints/manifest.json) lists the expected filenames and hashes.

The adaptation command checks the initializer's hash, base model and support set.
Released CNN deep models do not need initializers for inference.

## CLAP and Music Flamingo encoders

Frozen CLAP heads require `630k-audioset-best.pt` with `HTSAT-tiny`. Similarity heads require `music_audioset_epoch_15_esc_90.14.pt` with `HTSAT-base`. Their encoder hashes are stored in each head. Prediction rejects features from another encoder. Similarity heads also include the exact endpoint text embeddings, so inference does not regenerate them.

Obtain CLAP encoders from [LAION's checkpoint repository](https://huggingface.co/lukewys/laion_clap). Use the filenames, revisions and hashes in `configs/paper/clap-checkpoints.json`. Music Flamingo uses [nvidia/music-flamingo-hf](https://huggingface.co/nvidia/music-flamingo-hf) at revision `35a2c9071753ee075b0f7fc2fd81151c21389530`. See [baseline commands](../baselines/README.md) for inference and fitting your own heads.

## Terms

The ShortChunkCNN architecture uses the MIT license. Its notice is in `baselines/notices/`. Dataset [licenses](data.md) and upstream encoder terms apply separately. The benchmark models and heads were trained with non-commercial MGPHot annotations. The source-code MIT license does not grant rights to the training data or upstream models.
