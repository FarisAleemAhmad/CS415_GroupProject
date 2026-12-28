# CS415 Project: Product Review Rating Prediction

Compare cross entropy (CE), Ordinal Log Loss (OLL) and Multitask Log Loss (MLL)
for TextCNN and DistilBERT on Amazon Fine Food Reviews (1-5 star prediction).

Authors: Efe Han Keleş, Ege Aşan, Faris Aleem Ahmad (Sabancı University).

## Final version

The final report, slides, demo and a clean copy of the code are in [`final/`](final/README.md).

[`fixed_settings/`](fixed_settings/README.md) holds the 18 additional runs at the progress report settings, together
with an earlier report and slides about those runs only. The final version replaces them.

## Layout

```
PLAN.md          plan and fixed rules for the final version
configs/         tuning.json (settings of all tuning trials)
docs/            proposal PDF, progress report guidelines
data/raw/        original datasets and GloVe (not versioned)
data/processed/  cleaned data and product-ID splits (not versioned)
data/split_manifest.json  checksums of the split
src/data/        prepare.py (cleaning, split), eda.py, dataset.py, manifest.py
src/models/      textcnn.py, distilbert.py
src/losses/      losses.py (CE, class-weighted CE, OLL, MLL)
src/evaluation/  metrics.py, make_report_assets.py (tables and figures), evaluate_test.py,
                 bootstrap.py, per_class.py, median_decoding.py, check_report.py
src/train.py     training and validation of one run
src/tune.py      tuning, choice of settings, seeds, test evaluation
results/runs/    progress report runs, one folder each: metrics.json, val/test predictions, model.pt
results/tuning/  tuning trials and selected.json
results/final/   seeds 1 and 2 of the chosen settings
results/analysis/ bootstrap intervals, per-class results, median decoding
results/archive/ earlier aggregate-only results
results/logs/    console logs of the runs
results/tables/  LaTeX tables used by the report
results/figures/ figures used by the report
results/run_all.sh  runs the progress report settings
report/          IEEE LaTeX progress report (main.tex, sections/, references.bib)
```

## Reproducing the progress report results

```
python -m src.data.prepare                 # clean, deduplicate, split by product
python -m src.data.manifest                # confirm that the split is the same as ours
python -m src.data.eda                     # EDA figures, split table
bash results/run_all.sh                    # TextCNN, seed 0, tag _v2
MODELS=distilbert bash results/run_all.sh  # DistilBERT (100k subsample, 2 epochs)
SEEDS="0 1 2" bash results/run_all.sh      # more seeds; completed runs are skipped
python -m src.evaluation.make_report_assets --tag _v2
```

## Final runs

```
python -m src.tune run   --model textcnn   # all trials in configs/tuning.json, validation only
python -m src.tune pick  --model textcnn   # best trial per loss (validation Macro F1)
python -m src.tune seeds --model textcnn   # seeds 1 and 2 of the chosen settings
python -m src.tune test  --model textcnn   # test set, chosen settings only
```

The same for `--model distilbert`. Finished runs are skipped, so the commands can be stopped and
started again; `--dry_run` only lists the runs. After that:

```
python -m src.evaluation.make_report_assets --selected results/tuning/selected.json
python -m src.evaluation.bootstrap          --selected results/tuning/selected.json
python -m src.evaluation.per_class          --selected results/tuning/selected.json
python -m src.evaluation.median_decoding    --selected results/tuning/selected.json --split test
python -m src.evaluation.check_report       --selected results/tuning/selected.json
```

Without `--selected` these scripts use the progress report runs.

## Final report

`final/` has the report (`final/report`), slides and script. Its numbers combine the three-seed runs at fixed settings
(`--fixed`: six progress report runs plus `fixed_settings/`) with the tuned TextCNN (`--selected`):

```
python -m src.evaluation.bootstrap --fixed --out results/fixed
python -m src.evaluation.bootstrap --selected results/tuning/selected.json --out results/tuned
python -m src.evaluation.final_report            # tables of the report
python -m src.evaluation.check_report --final    # numbers in the report text
```

## Requirements

TextCNN needs `data/raw/glove/glove.840B.300d.txt`. See `requirements.txt` for
packages (`transformers` must stay below version 5 with PyTorch 2.5.1, and it needs
`huggingface-hub` below 1.0).

## Report

Build `report/main.tex` (IEEEtran, conference mode, pdfLaTeX + BibTeX). The report reads
`../results/tables/*.tex` and `../results/figures/*`, so on Overleaf upload both
`report/` and `results/` with the same relative layout and set `report/main.tex`
as the main document.
