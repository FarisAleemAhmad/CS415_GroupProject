# Plan for the final version

Written 2026-12-27, before any tuning run. Rules under "Fixed rules" should not change
once tuning has started. If one has to change, note the date and the reason here.

**Base:** this repository (its cleaning, 80/10/10 product split, models and code).
Ideas taken from the teammates' version are re-implemented here; none of their numbers are reused,
because their data split is different.

**Change on 2026-12-28:** Efe's later runs (`fixed_settings/`) use this repository's exact split and settings, so the
final report uses them. DistilBERT was not tuned.

## Fixed rules

| Topic | Rule |
|---|---|
| Data | Same cleaned data and split as the progress report (314,504 / 39,171 / 39,460) |
| Main settings | TextCNN and DistilBERT, each with CE, OLL, MLL |
| Extra control | Class-weighted CE (`wce`) on both models, weights n / (5 * n_class) from training labels |
| Selection | Validation Macro F1 picks both the epoch and the configuration |
| Tuning budget | Same number of trials for every loss within a model, all with seed 0 |
| Seeds | 0, 1, 2 for every final setting |
| Test set | Not computed in tuning runs; evaluated only for the chosen configurations |
| DistilBERT subset | If a subset is used, it is the same reviews for all seeds and losses |
| Prediction | Class with the highest probability; median decoding only as a separate check |
| Success check | As in the proposal: MAE -3%, large error rate -5%, Macro F1 drop <= 0.01, on 3-seed means vs. CE |

The test results of the six seed 0 runs are already known from the progress report. They must not
influence any choice below, and the final report should mention this.

## Tuning grid

TextCNN: 6 trials per loss, up to 15 epochs, stop after 3 epochs without improvement.
(In the progress report all three TextCNN runs were still improving at epoch 6.)

| Loss | Trials |
|---|---|
| CE, WCE | learning rate {5e-4, 1e-3, 2e-3} x weight decay {0.01, 0.1} |
| OLL | learning rate {5e-4, 1e-3, 2e-3} x alpha {1, 2} |
| MLL | learning rate {5e-4, 1e-3} x lambda {0.25, 0.5, 0.75}, alpha = 1 |

DistilBERT: 4 trials per loss. The entries marked * were already run for the progress report on
100k reviews and count as one of the four if that budget is kept.

| Loss | Trials |
|---|---|
| CE, WCE | learning rate {1e-5, 2e-5, 3e-5 (* CE), 5e-5} |
| OLL | learning rate {2e-5, 3e-5} x alpha {1, 2} (*: 3e-5, alpha 1) |
| MLL | 3e-5 with lambda {0.25, 0.5 *, 0.75}; 2e-5 with lambda 0.5 |

## Steps

### Phase 1: code (done 2026-12-28)
- [x] `train.py`: the test set is only used with `--test`, tuning runs never touch it
- [x] `train.py`: `--weight_decay` and `--patience` (early stopping)
- [x] `train.py`: `--subset_seed` (default 0, the subset of the progress report runs), independent of `--seed`
- [x] `losses.py`: class-weighted CE (`--loss wce`)
- [x] `src/evaluation/evaluate_test.py`: evaluates a saved checkpoint on the test set
- [x] `src/tune.py` with `configs/tuning.json`: runs the trials, picks the best one, runs seeds 1 and 2, evaluates test
- [x] Smoke test of the whole cycle on small subsets, both models

### Phase 2: analysis tools (done 2026-12-28, tried on the progress report runs)
- [x] `src/evaluation/bootstrap.py`: paired bootstrap intervals, resampling products *(teammates' idea)*
- [x] `src/evaluation/per_class.py`: precision, recall and F1 per rating *(teammates' idea)*
- [x] `src/evaluation/check_report.py` with `report/claims.txt`: report numbers against saved results *(teammates' idea)*
- [x] `src/data/manifest.py` with `data/split_manifest.json`: checksums of the split *(teammates' idea)*
- [x] `src/evaluation/median_decoding.py`: median decoding check (validation set by default)

### Phase 3: runs
- [x] TextCNN tuning, then seeds 1 and 2 (2026-12-28, 32 runs, test set not used).
      Every loss chose the lowest learning rate of the grid (5e-4), so a lower one might be better.
- [x] DistilBERT: three seeds at fixed settings, from Efe's branch (`fixed_settings/`). Tuning was dropped on
      2026-12-28 to avoid about 17 hours of training; the report states this as a limitation.

### Phase 4: evaluation and report
- [x] Test evaluation of the tuned TextCNN (2026-12-28), 3-seed tables, success check, bootstrap intervals
- [x] Error analysis: low ratings, review length, contrast words, negation, examples
- [x] Wang & Manning (2012) and Gutierrez et al. (2016) in related work
- [x] Limitation about identical reviews with conflicting ratings
- [x] Final report text and slides in `final/`
- [x] Compile the report in Overleaf (`final/final_report.pdf`)
- [ ] Review it as a group

Optional, only if time is left: one other product category (All Beauty), without retraining.

## Compute

Estimates made before the runs. The DistilBERT rows were not run.

| Work | Runs | Estimate on the RTX 3070 Ti laptop |
|---|---|---|
| TextCNN tuning | 24 | about 5 h |
| TextCNN seeds 1, 2 | 8 | about 2 h |
| DistilBERT tuning, 100k reviews, 2 epochs | 13 | about 10 h |
| DistilBERT seeds 1, 2, same budget | 8 | about 7 h |

These times were measured with a GPU that was probably throttled: on 2026-12-28 it ran at about
540 MHz instead of up to 1785 MHz under load, because it was at 89 C. Better cooling should make the runs faster.

With all 314,504 training reviews the DistilBERT times are roughly three times as long, and the
three existing runs could not be reused.

## Open points
- Deadline and guidelines of the final report
