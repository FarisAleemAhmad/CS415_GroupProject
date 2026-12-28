"""Tables of the final report, from the saved predictions of both experiments.

    python -m src.evaluation.final_report   # writes to final/report/tables, or ../report/tables in the package

Needs results/fixed/analysis/bootstrap_vs_ce.json and results/tuned/analysis/bootstrap_vs_ce.json
(src.evaluation.bootstrap with --fixed --out results/fixed and with --selected ... --out results/tuned).
"""
import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.evaluation.median_decoding import median_decode
from src.evaluation.metrics import compute_metrics
from src.evaluation.runs import METRICS, MODELS, load_runs, write_table

MID = chr(92) + "midrule"
L = [("ce", "CE"), ("oll", "OLL"), ("mll", "MLL"), ("wce", "WCE")]
ORDINAL = L[1:3]


def fixed_runs():
    return load_runs(SimpleNamespace(fixed=True, selected=None))


def tuned_runs():
    return load_runs(SimpleNamespace(fixed=False, selected="results/tuning/selected.json"))


def ms(rs, f=lambda r: r["p"]):
    """{metric: (mean, sample sd)} over the seeds."""
    v = [compute_metrics(r["y"], f(r)) for r in rs]
    return {k: (np.mean([x[k] for x in v]), np.std([x[k] for x in v], ddof=1)) for k in METRICS}


def cells(m):
    pm = " $" + chr(92) + "pm$ "
    out = []
    for k in METRICS:
        pct = k in ("accuracy", "large_error_rate")
        a, s = (100 * m[k][0], 100 * m[k][1]) if pct else m[k]
        out.append(f"{a:.2f}{pm}{s:.2f}" if pct else f"{a:.3f}{pm}{s:.3f}")
    return out


SLICES = [("All reviews", lambda t, n: n > 0),
          ("At most 30 words", lambda t, n: n <= 30),
          ("31--150 words", lambda t, n: (n > 30) & (n <= 150)),
          ("More than 150 words", lambda t, n: n > 150),
          ("Contrast word", lambda t, n: t.str.contains(r"\b(?:but|however|although|though)\b", flags=re.I)),
          ("Negation", lambda t, n: t.str.contains(r"\b(?:not|no|never|cannot)\b|n't\b", flags=re.I))]


def slices(runs, test):
    """[(name, n, {(model, loss): (mae, large error rate)})]"""
    out = []
    for name, f in SLICES:
        mask = f(test["text"], test["n_words"]).to_numpy()
        out.append((name, int(mask.sum()), {
            k: tuple(np.mean([[compute_metrics(r["y"][mask], r["p"][mask])[q] for q in ("mae", "large_error_rate")]
                              for r in rs], axis=0)) for k, rs in runs.items()}))
    return out


def report_dir():
    """final/report from the repository root, ../report from the code folder of the final package."""
    return "final/report" if Path("final/report").is_dir() else "../report"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{report_dir()}/tables")
    args = ap.parse_args()
    out = Path(args.out)
    fx, tu = fixed_runs(), tuned_runs()

    # main results: fixed settings and baselines
    b = json.loads(Path("results/baselines/baselines.json").read_text())
    mj = b["majority"]["test"]
    rows = [["Majority", "--", f"{100 * mj['accuracy']:.2f}", f"{mj['macro_f1']:.3f}", f"{mj['mae']:.3f}",
             f"{100 * mj['large_error_rate']:.2f}"]]
    for key, n1, n2 in [("tfidf_unweighted", "TF-IDF, linear", "CE"), ("tfidf_balanced", "", "WCE")]:
        rows.append([n1, n2, *cells({k: (np.mean([r["test"][k] for r in b[key]]),
                                        np.std([r["test"][k] for r in b[key]], ddof=1)) for k in METRICS})])
    for m, name in MODELS:
        rows += [MID] + [[name if l == "ce" else "", n, *cells(ms(fx[(m, l)]))] for l, n in L]
    head = ["Model", "Loss", "Accuracy (%)", "Macro F1", "MAE", "Large errors (%)"]
    write_table(out / "main.tex", "llcccc", head, rows)

    # tuned TextCNN
    sel = json.loads(Path("results/tuning/selected.json").read_text())["textcnn"]
    par = {"ce": "weight decay 0.01", "wce": "weight decay 0.01", "oll": "$" + chr(92) + "alpha=1$",
           "mll": "$" + chr(92) + "lambda=0.25$"}
    assert sel["mll"]["settings"]["lam"] == 0.25 and sel["oll"]["settings"]["alpha"] == 1
    assert all(sel[l]["settings"]["lr"] == 5e-4 for l in sel) and sel["ce"]["settings"]["weight_decay"] == 0.01 \
        and sel["wce"]["settings"]["weight_decay"] == 0.01
    write_table(out / "tuned.tex", "llcccc", ["Loss", "Chosen setting", *head[2:]],
                [[n, par[l], *cells(ms(tu[("textcnn", l)]))] for l, n in L])

    # success criteria with intervals
    rows = []
    for title, src, models in [("Fixed settings", "fixed", MODELS), ("Tuned", "tuned", MODELS[:1])]:
        bs = {(r["model"], r["loss"], r["metric"]): r
              for r in json.loads(Path(f"results/{src}/analysis/bootstrap_vs_ce.json").read_text())["results"]}
        rows += [MID] if rows else []
        for i, (m, name) in enumerate(models):
            for j, (l, n) in enumerate(ORDINAL):
                a, e, f = (bs[(m, l, k)] for k in ("mae", "large_error_rate", "macro_f1"))
                ok = a["rel_diff_pct"] <= -3 and e["rel_diff_pct"] <= -5 and f["diff"] >= -0.01
                rel = [f"${r['rel_diff_pct']:+.1f}$ [${r['rel_ci95_pct'][0]:+.1f}$, ${r['rel_ci95_pct'][1]:+.1f}$]"
                       for r in (a, e)]
                rows.append([title if i + j == 0 else "", name if j == 0 else "", n, *rel,
                             f"${f['diff']:+.3f}$ [${f['ci95'][0]:+.3f}$, ${f['ci95'][1]:+.3f}$]", "yes" if ok else "no"])
    write_table(out / "criteria.tex", "lllcccc",
                ["Settings", "Model", "Loss", "MAE change (%)", "Large error change (%)", "Macro F1 change", "All met"], rows)

    # most likely rating vs. median rating
    rows = []
    for name, runs, m in [("TextCNN, fixed", fx, "textcnn"), ("TextCNN, tuned", tu, "textcnn"),
                          ("DistilBERT, fixed", fx, "distilbert")]:
        rows += [MID] if rows else []
        for l, n in L[:3]:
            a, d = ms(runs[(m, l)]), ms(runs[(m, l)], lambda r: median_decode(r["probs"]))
            rows.append([name if l == "ce" else "", n] + [f"{x[k][0] * z:.{q}f}" for k, z, q in
                        [("mae", 1, 3), ("large_error_rate", 100, 2), ("macro_f1", 1, 3)] for x in (a, d)])
    bs = chr(92)
    write_table(out / "median.tex", "llcccccc", ["Model", "Loss", *["Top", "Med."] * 3], rows)
    p = out / "median.tex"
    p.write_text(p.read_text(encoding="utf8").replace(bs + "toprule\n", bs + "toprule\n & & " + " & ".join(
        f"{bs}multicolumn{{2}}{{c}}{{{x}}}" for x in ("MAE", "Large err. (%)", "Macro F1")) + f" {bs}{bs}\n"), encoding="utf8")

    # low ratings
    rows = []
    for m, name in MODELS:
        rows += [MID] if rows else []
        for l, n in L:
            v = np.mean([[100 * (r["p"][r["y"] == k] == k).mean() for k in (0, 1)]
                         + [100 * (np.abs(r["p"][r["y"] == k].astype(int) - k) >= 2).mean() for k in (0, 1)]
                         + [100 * (r["p"] == 4).mean()] for r in fx[(m, l)]], axis=0)
            rows.append([name if l == "ce" else "", n, *(f"{x:.1f}" for x in v)])
    write_table(out / "low_ratings.tex", "llccccc",
                ["Model", "Loss", "R1", "R2", "LE1", "LE2", "Pred.~5"], rows)

    # groups of reviews
    test = pd.read_csv("data/processed/test.csv")
    keys = [("textcnn", "ce"), ("textcnn", "oll"), ("distilbert", "ce"), ("distilbert", "oll")]
    rows = [[n, f"{c:,}".replace(",", "{,}"), *(f"{r[k][0]:.3f}" for k in keys), *(f"{100 * r[k][1]:.1f}" for k in keys)]
            for n, c, r in slices(fx, test)]
    write_table(out / "slices.tex", "lrcccccccc", ["Reviews", "Number", *["CE", "OLL"] * 4], rows)
    p = out / "slices.tex"
    two = " & ".join(f"{bs}multicolumn{{2}}{{c}}{{{x}}}" for x in ["TextCNN", "DistilBERT"] * 2)
    p.write_text(p.read_text(encoding="utf8").replace(bs + "toprule\n", f"{bs}toprule\n & & {bs}multicolumn{{4}}{{c}}{{MAE}} & "
                 f"{bs}multicolumn{{4}}{{c}}{{Large errors (%)}} {bs}{bs}\n & & {two} {bs}{bs}\n").replace("(%)", f"({bs}%)"), encoding="utf8")
    for p in out.glob("*.tex"):  # % starts a comment in LaTeX
        t = p.read_text(encoding="utf8")
        p.write_text(re.sub(r"(?<!\\)%", lambda _: bs + "%", t), encoding="utf8", newline="\n")
        print("==", p.name)
        print(p.read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
