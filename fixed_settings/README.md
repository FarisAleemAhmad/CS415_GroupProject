# Rating prediction with fixed training settings

We repeated the six progress-report configurations with two more random seeds.
We also ran class-weighted cross-entropy (WCE) with three seeds per model to
check which gains could come from correcting class imbalance.

[Four-page report](deliverables/CS415_Report.pdf) · [LaTeX](report/main.tex) ·
[Editable PowerPoint](deliverables/CS415_Presentation.pptx) · [Slide preview](deliverables/CS415_Slides.pdf) ·
[30-second demo](deliverables/Demo.mp4) · [Speaking notes](deliverables/Speaker_Script.md)

## Results on 39,460 held-out reviews

The table shows means over seeds 0, 1 and 2. All models predict the most probable
rating. A large error misses the true rating by at least two stars.

| Model | Loss | Accuracy | Macro-F1 | MAE (stars) | Large errors |
| --- | --- | ---: | ---: | ---: | ---: |
| TextCNN | CE | 74.55% | 0.502 | 0.396 | 8.30% |
| TextCNN | OLL | 72.83% | 0.505 | 0.374 | 6.81% |
| TextCNN | MLL | 74.44% | 0.511 | 0.380 | 7.55% |
| TextCNN | WCE | 67.65% | 0.523 | 0.454 | 8.02% |
| DistilBERT | CE | 77.17% | 0.567 | 0.311 | 5.31% |
| DistilBERT | OLL | 75.86% | 0.558 | 0.313 | 4.98% |
| DistilBERT | MLL | 76.63% | 0.569 | 0.312 | 5.19% |
| DistilBERT | WCE | 68.77% | 0.555 | 0.402 | 6.09% |

On TextCNN, OLL reduced large errors by 18.0% relative to CE, with a 1.72 percentage
point drop in accuracy. MLL reduced large errors by 9.1% and kept accuracy within
0.11 points of CE. Both met the original targets. Neither loss met all three targets
on DistilBERT. WCE reduced large errors on one- and two-star reviews for both
networks, but increased overall MAE.

- [Individual runs](analysis/verified_runs.csv), [means and sample standard deviations](analysis/paired_means.csv) and [paired bootstrap intervals](analysis/summary.json)
- [Split statistics](analysis/prep_stats.json) and [near-duplicate checks](analysis/near_pairs.csv)
- [Baseline results](../results/baselines/baselines.json) for majority class and two TF-IDF variants

## Which runs belong to this comparison?

The six original CE, OLL and MLL runs use seed 0 on an NVIDIA GPU and live in
[`../results/runs`](../results/runs) with the suffix `_s0_v2`. The [18 new runs](results/runs)
use Apple M3 Pro and end in `_mps`. They include seeds 1 and 2 for those losses and
all three WCE seeds. The report also compares seeds 1 and 2 on matching hardware.

TextCNN used 314,504 training reviews for six epochs. DistilBERT used a fixed sample
of 100,000 for two epochs. The loss parameters were fixed at alpha 1 and lambda 0.5.
The separate [tuning trials](../results/tuning) and [selected runs](../results/final)
do not enter these averages.

## Verify the saved predictions

From the repository root, with NumPy and scikit-learn installed, run

```sh
python -m fixed_settings.verify
```

This checks the validation and test scores, the chosen epochs, and the means and
sample standard deviations of the four metrics. It needs no GPU, raw data or weights.

## Reproduce the full analysis

Run the following from the repository root using a separate Python 3.13 environment.
The commands below use a macOS or Linux shell. The shared model and scoring modules
come from [src](../src). The preparation step downloads the SNAP archive with curl,
checks its digest and verifies that the label order matches all six reference runs.

```sh
cd fixed_settings
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mac.txt
export PYTHONPATH="$PWD/.."
python prepare_data.py
PYTHONHASHSEED=0 python audit.py
python evaluate.py
python paper.py
```

The last command uses Tectonic on PATH and writes `report/main.pdf`. To compile the
report alone, use the contents of [report](report) with `main.tex` as the main file.
The included IEEEtran class retains its original license and notices.

## Optional training and demo

Use a separate clone on Apple Silicon. Keep the original reference runs in place.
Move the new run folders you want to repeat out of `fixed_settings/results/runs`
before training. Checkpoints, raw reviews and embeddings stay local. From
`fixed_settings` with the environment above active, run

```sh
python build_vectors.py /path/to/glove.840B.300d.zip
python mac_run.py textcnn ce 1
python demo_mac.py
```

The demo uses the available seed 1 TextCNN checkpoints for CE, OLL and MLL.
For the full set of new runs, `python queue_mac.py` skips completed runs and
retrieves the DistilBERT resources as needed. Each run selects its checkpoint
by validation macro-F1. Hardware and numerical precision can affect the results.

## Presentation and recording

[Rehearsal](deliverables/Rehearsal_silent.mp4) is a silent timing guide.
[Timing](deliverables/Timing.txt) assigns slides to each speaker. Run
`python prepare_recording.py` from this directory to recover slide images and demo
frames from the included previews. Use `python video.py --test` to check assembly
or `python record.py` to open the local recording interface. Recordings stay local.
The optional [capture script](slides/capture.mjs) uses Node, Playwright and Chrome
to capture fresh demo frames if the trained checkpoints are available.
