# Benchmark protocol

E1 adds seven vocal attributes. E2 adds one attribute from each category. Both have 51 base and seven target attributes. Their 45 shared base attributes supply validation labels for model selection.

Support budgets are 8, 32 and 128 recordings. Eight paired draws are nested across budgets and shared across scenarios and methods.

## Labels and cohorts

| Stage | Permitted labels |
| --- | --- |
| Base training | Scenario base attributes on training recordings |
| Support fitting | Target attributes on the selected support recordings |
| Adaptation | Base and target attributes on support recordings; base labels for replay |
| Model selection | Shared-base attributes on validation recordings |
| Prediction | No labels |

Adaptation selection simulates new attributes by withholding seven of the shared 45. It trains on the remaining 38. Validation combines old and simulated-new macro RMSE with a 51:7 weight. Target test results never select a configuration.

The paper uses 12,520 training, 4,140 selection-validation and 4,183 test recordings with available audio. CNN stopping validation uses a separate 3,293-recording subset. Exact ID lists are in `configs/paper/memberships.json`.

## Recording windows

| Method and stage | Audio view |
| --- | --- |
| CNN base training | One random crop per recording per epoch |
| CNN stopping validation | Average predictions over ten uniform crops |
| CNN adaptation | Random choices from each recording's fixed ten-crop bank |
| CNN adaptation selection | Ten-crop validation view |
| CNN frozen fitting and final evaluation | Consecutive 59,049-sample windows at 16 kHz |
| CLAP fitting and final evaluation | Consecutive 480,000-sample windows at 48 kHz |
| Music Flamingo | Native 30-second chunks over the first 600 seconds; one recording-level answer |

Consecutive windows include one unique end-aligned tail when needed. Short inputs repeat from the start to fill one window. CNN and CLAP final evaluation has no duration cap.

Frozen heads fit recording-average predictions with equal weight per recording. For affine heads, fitting arithmetic-mean features gives the same objective. The ridge loss uses mean recording-level squared error plus lambda times squared slope weights. Intercepts are unpenalized.

CLAP normalizes each window embedding. Learned heads use their arithmetic mean without renormalization. Zero-shot CLAP applies anchor softmax and expected rating to each window, then averages ratings. Learned regressors average raw predictions before clipping once to `[0,1]`.

CNN adaptation starts from the matching ten-crop fitted heads in `checkpoints/cnn-initializers/`.

## Scoring and missing audio

Scoring computes RMSE per attribute, then averages attribute RMSEs. Adapted models report per-draw results, the mean, sample SD (`ddof=1`) and actual draw count. A zero-shot model has one result. SD is unavailable with fewer than two draws.

Forgetting is after-minus-before base macro RMSE on identical attributes and recordings. Positive values mean worse performance.

The `original` policy fails an affected run if required audio is missing. The `partial` policy removes incomplete support cells and freezes available test recordings. The `resampled` policy freezes eight new nested draws and the available test cohort. An inference error remains a model failure.

Paired comparisons require identical test IDs, support membership and draw IDs.
