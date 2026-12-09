# Stage 6 forecast and entry timing checks

Source run `20261209T065559-1a169cbf`. The saved probabilities, test dates and audited quote snapshot are fixed. This diagnostic uses only development data and fits no model.

## Did the forecasts hold up across quarters?

AUC gauges how well the model ranks up moves above down moves. AUC of 0.5 corresponds to chance ranking. Positive loss gaps mean the forecasts scored worse than the constant up-rate from the corresponding training fold.

| Test block | Forecasts with labels | AUC | Model log loss | Constant log loss | Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2024-04-01 to 2024-06-30 | 359 | 0.497 | 0.698 | 0.690 | +0.008 |
| 2024-07-01 to 2024-09-30 | 366 | 0.337 | 0.751 | 0.697 | +0.054 |
| 2024-10-01 to 2024-12-31 | 299 | 0.431 | 0.703 | 0.693 | +0.010 |
| Pooled | 1024 | 0.423 | 0.718 | 0.694 | +0.025 |

## How much changed by the London entry?

Both labels end at the same New York cutoff five scheduled weekdays after the decision. The original label starts at the decision midpoint. The timing label starts at the next eligible London midpoint. Both columns use the same pair-date rows, omitting missing quotes and ties. Constant up-rates use matched training rows for each label. This checks price direction before costs. Five-day windows overlap.

| Test block | Paired labels | Direction flips | NY AUC | London AUC | NY loss gap | London loss gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024-04-01 to 2024-06-30 | 359 | 25 (7.0%) | 0.497 | 0.504 | +0.008 | +0.006 |
| 2024-07-01 to 2024-09-30 | 366 | 12 (3.3%) | 0.337 | 0.355 | +0.054 | +0.049 |
| 2024-10-01 to 2024-12-31 | 293 | 12 (4.1%) | 0.431 | 0.432 | +0.010 | +0.009 |
| Pooled | 1018 | 49 (4.8%) | 0.423 | 0.433 | +0.025 | +0.023 |

At a 50% cutoff, 20 forecasts were right only from New York and 29 were right only from London. The median absolute move to the London entry was 9.0 basis points. From entry to the label endpoint it was 64.2 basis points.

The preregistered trading verdict remains in the [Stage 6 findings](../findings.md#stage-6--ml-layer-verdict).
