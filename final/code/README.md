# CS415 Project: Product Review Rating Prediction

Compares cross entropy (CE), class-weighted CE (WCE), Ordinal Log Loss (OLL) and Multitask Log Loss
(MLL) for TextCNN and DistilBERT on Amazon Fine Food Reviews (1-5 star prediction).

Group 8: Efe Han Keleş, Mehmet Ege Aşan, Faris Aleem Ahmad (Sabancı University).

Run all commands from this `code/` folder.

## The two experiments

| | Fixed settings | Tuned settings |
|---|---|---|
| Models | TextCNN and DistilBERT | TextCNN |
| Runs | 24: four losses, two models, seeds 0-2 | 24 tuning trials, then seeds 1 and 2 of the four chosen settings |
| Where | seed 0 of CE, OLL and MLL: `results/runs/` (NVIDIA GPU); the other 18: `fixed_settings/results/runs/` (Apple M3 Pro) | `results/tuning/` and `results/final/` (NVIDIA GPU) |
| Analysis | `results/fixed/` | `results/tuned/` |

## Layout

```
configs/tuning.json       settings of all tuning trials
data/split_manifest.json  checksums of the split
fixed_settings/           Mac training code, 18 runs, near-duplicate check, demo (own README)
src/data/                 cleaning, product split, statistics
src/models/, src/losses/  TextCNN, DistilBERT and the four losses
src/baselines/            majority class and TF-IDF baselines
src/train.py              training and validation of one run
src/tune.py               tuning, choice of settings, seeds, test evaluation
src/evaluation/           metrics, bootstrap intervals, tables and figures
results/                  metrics and saved predictions of all runs
results/run_all.sh        seed 0 runs of the fixed settings
```

`results/tables`, `results/figures` and `results/analysis` hold the seed 0 results of the progress report.

## Setup

```
pip install -r requirements.txt
```

The dataset, the GloVe vectors and the trained models are not included because of their size. Put

- `Reviews.csv` of Amazon Fine Food Reviews (Kaggle) into `data/raw/`
- `glove.840B.300d.txt` (Stanford NLP) into `data/raw/glove/`

and prepare the data:

```
python -m src.data.prepare     # clean, remove duplicates, split by product
python -m src.data.manifest    # confirm that the split is the same as ours
```

## Check the results (no GPU, dataset or models needed)

```
python -m fixed_settings.verify                   # recalculates the 24 fixed-settings runs
python -m src.evaluation.median_decoding --selected results/tuning/selected.json --split test
python -m src.evaluation.check_report --final     # compares the numbers in ../report with the predictions
```

## Rebuild the tables of the report (needs the prepared data)

```
python -m src.evaluation.bootstrap --fixed --out results/fixed
python -m src.evaluation.bootstrap --selected results/tuning/selected.json --out results/tuned
python -m src.evaluation.final_report             # writes ../report/tables
```

## Train again

```
bash results/run_all.sh                    # fixed settings, TextCNN, seed 0
MODELS=distilbert bash results/run_all.sh  # fixed settings, DistilBERT, seed 0
python -m src.tune run   --model textcnn   # all tuning trials, validation only
python -m src.tune pick  --model textcnn   # best trial per loss (validation Macro F1)
python -m src.tune seeds --model textcnn   # seeds 1 and 2 of the chosen settings
python -m src.tune test  --model textcnn   # test set, chosen settings only
```

Finished runs are skipped, so move a run folder away before repeating it. The 18 Mac runs are described
in `fixed_settings/README.md`.
