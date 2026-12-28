# Project progress (updated 2026-12-28)

## Status: work on the final version

All experiments are done; the final report and slides are in `final/`. Left: compile the report in Overleaf and
review it as a group. The final results combine two experiments:
- **Fixed settings, three seeds, both models** (Efe's `fixed_settings/` plus the six progress report runs).
- **Tuned TextCNN, three seeds** (below). DistilBERT was not tuned, to avoid about 17 more hours of training.

On the test set both ordinal losses meet all three success criteria for TextCNN, with fixed and with tuned settings, and
neither does for DistilBERT. All tables: `python -m src.evaluation.final_report`.

### TextCNN after tuning (validation set, mean of seeds 0, 1, 2)

| Loss | Chosen setting | Acc | Macro F1 | MAE | Large err. |
|---|---|---|---|---|---|
| CE | lr 5e-4, weight decay 0.01 | 0.745 | 0.515 | 0.384 | 0.077 |
| CE, class-weighted | lr 5e-4, weight decay 0.01 | 0.693 | 0.539 | 0.421 | 0.070 |
| OLL | lr 5e-4, alpha 1 | 0.727 | 0.521 | 0.369 | 0.064 |
| MLL | lr 5e-4, lambda 0.25 | 0.735 | 0.534 | 0.365 | 0.064 |

- These are validation numbers from the data used to choose the settings; the test results are in `final/report/tables/tuned.tex`.
- Compared with CE, OLL lowers the MAE by 3.8% and large errors by 17.7%, MLL by 4.8% and 16.8%; Macro F1 does not drop.
- Class weights alone give the best Macro F1 but a 9.8% higher MAE than CE, so they do not explain the MAE gain.
- Predicting the median rating instead of the most likely one brings plain CE to MAE 0.364 and large errors 0.063, about
  the same as MLL. The final report has to discuss this.
- Every loss chose the lowest learning rate in the grid, so a lower one might be better.

All trials: `results/tuning/trials_textcnn.csv`.

---

# Progress report (state of 2026-11-22)

## Status then: progress report complete

The progress report (IEEE double-column, 9 pages) is written and compiled in Overleaf. All six settings
(TextCNN, DistilBERT x CE, OLL, MLL) have been run once with seed 0. No `\todo` markers remain.

## What was done
- **Data** (`src/data/`): 568,454 reviews, exact-text duplicates removed (393,135 left), split by product ID
  80/10/10 (seed 42): 314,504 train / 39,171 val / 39,460 test, no product in two splits. About 64% of reviews are 5 stars.
- **Losses** (`src/losses/`): CE, OLL (alpha=1), MLL = lambda*CE + (1-lambda)*OLL (lambda=0.5, from Kasa et al. 2024; not tuned).
- **Models**: TextCNN (frozen GloVe 840B, widths 3/4/5 x 100, 6 epochs, full train set); DistilBERT (full fine-tune,
  lr 3e-5, bs 32, fp16, 2 epochs on a random 100k training subsample).
- **Protocol**: best epoch by validation Macro F1, test set evaluated once. Metrics: accuracy, Macro F1, MAE, large error rate (|error| >= 2).
- **Runs** are stored in `results/runs/<model>_<loss>_s<seed>_v2/` (metrics, predictions, checkpoint). Tables and figures are built by
  `python -m src.evaluation.make_report_assets --tag _v2`.

## Results (seed 0, test set)

| Model | Loss | Acc | Macro F1 | MAE | Large err. |
|---|---|---|---|---|---|
| TextCNN | CE | 0.747 | 0.495 | 0.395 | 0.085 |
| TextCNN | OLL | 0.733 | 0.508 | 0.373 | 0.070 |
| TextCNN | MLL | 0.744 | 0.509 | 0.378 | 0.076 |
| DistilBERT | CE | 0.767 | 0.575 | 0.311 | 0.051 |
| DistilBERT | OLL | 0.746 | 0.556 | 0.320 | 0.048 |
| DistilBERT | MLL | 0.760 | 0.574 | 0.317 | 0.052 |

- TextCNN: both ordinal losses meet the proposal's success criteria (OLL: MAE -5.4%, large errors -17.4%, Macro F1 +0.013).
- DistilBERT: they do not (OLL: MAE +2.8%, large errors -6.7%, Macro F1 -0.018; MLL about equal to CE).
- All numbers are single-seed and preliminary.

## Remaining work (after the progress report)
- 3 seeds per setting, then repeat the success-criteria check on the means.
- Tune lambda, alpha, learning rate and epochs on the validation set with a comparable budget per loss (define the protocol in advance).
- Train DistilBERT on more training data / more epochs to remove the data-budget difference to TextCNN.
- Extended error analysis (mixed-opinion reviews). Optional: cross-category evaluation.
- Optional robustness checks: median decoding, bootstrap confidence intervals, class-weighted CE control.

## Known limitations (also stated in the report)
One seed; DistilBERT subsample and 2 epochs vs. TextCNN full data; loss parameters not tuned; TextCNN may be undertrained
(best epoch was the last); train times are not comparable between runs because the GPU was shared.

## Notes
- Python 3.12, torch 2.5.1+cu121, `transformers<5`, RTX 3070 Ti Laptop 8 GB.
- `results/archive/` holds earlier aggregate-only runs (no predictions saved).
- `overleaf_pkg/`, `overleaf_upload.zip` and `overleaf_upload.pdf` are the Overleaf upload package and the compiled PDF of the submitted report.
