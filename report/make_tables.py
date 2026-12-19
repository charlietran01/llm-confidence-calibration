"""Generate LaTeX tables for the report directly from the analysis CSVs (no hand-copied numbers)."""
import json
import sys

import pandas as pd

A = sys.argv[1]  # analysis root, e.g. results/analysis
OUT = sys.argv[2]
M2, M08 = "Qwen3.5-2B", "Qwen3.5-0.8B"
ORDER = ["verbal_num", "verbal_cat", "ptrue", "seq_prob", "mean_tok_prob", "lex_cons", "sem_cons", "neg_se", "combo"]
NAMES = {"verbal_num": "Verbalized (number)", "verbal_cat": "Verbalized (category)", "ptrue": "P(True)",
         "seq_prob": "Sequence prob.", "mean_tok_prob": "Mean token prob.", "lex_cons": "Lexical consistency",
         "sem_cons": "Semantic consistency", "neg_se": "Semantic entropy", "combo": "Combined (LR)$^\\dagger$"}
FAMILY = {"verbal_num": "Verbal", "ptrue": "Verbal", "seq_prob": "Prob.", "lex_cons": "Sampling", "combo": ""}
DS = ["triviaqa", "nq_open"]


def f3(x, lead=False):
    if pd.isna(x):
        return "--"
    s = f"{x:.3f}"
    return s if lead else s.replace("0.", ".", 1) if s.startswith("0.") else s


def bold_best(vals, higher=True):
    """Bold the best of the eight single methods (the fitted combination, last, is excluded)."""
    ok = [v for v in vals[:-1] if not pd.isna(v)]
    best = max(ok) if higher else min(ok)
    out = [(f"\\textbf{{{f3(v)}}}" if (not pd.isna(v) and round(v, 3) == round(best, 3)) else f3(v)) for v in vals[:-1]]
    return out + [f3(vals[-1])]


raw2 = pd.read_csv(f"{A}/{M2}/raw_metrics.csv").set_index(["dataset", "method"])
raw08 = pd.read_csv(f"{A}/{M08}/raw_metrics.csv").set_index(["dataset", "method"])
summ2 = json.load(open(f"{A}/{M2}/summary.json"))["datasets"]
summ08 = json.load(open(f"{A}/{M08}/summary.json"))["datasets"]

# ---------------------------------------------------------------- Table 1: main comparison
cols = {}
for ds in DS:
    cols[(ds, "auroc")] = bold_best([raw2.loc[(ds, m), "auroc"] for m in ORDER])
    cols[(ds, "ece")] = bold_best([raw2.loc[(ds, m), "ece"] for m in ORDER], higher=False)
    cols[(ds, "a08")] = bold_best([raw08.loc[(ds, m), "auroc"] for m in ORDER])
lines = []
for i, m in enumerate(ORDER):
    if m in ("ptrue", "seq_prob", "lex_cons", "combo"):
        lines.append("\\midrule")
    row = [NAMES[m]]
    for ds in DS:
        lo, hi = raw2.loc[(ds, m), "auroc_lo"], raw2.loc[(ds, m), "auroc_hi"]
        row.append(f"{cols[(ds, 'auroc')][i]}{{\\scriptsize\\,[{f3(lo)},{f3(hi)}]}}")
        row += [cols[(ds, "ece")][i], cols[(ds, "a08")][i]]
    lines.append(" & ".join(row) + " \\\\")
acc = " & ".join(
    [f"\\multicolumn{{3}}{{c}}{{acc.\\ {summ2[ds]['test_accuracy']:.3f} (2B) / {summ08[ds]['test_accuracy']:.3f} (0.8B)}}"
     for ds in DS])
t1 = r"""\begin{table}[t]
\centering
\caption{Raw (un-recalibrated) confidence on the test splits. AUROC (with 95\% bootstrap interval) measures how well confidence separates correct from incorrect answers (0.5 = chance); ECE measures calibration (lower is better). Main model Qwen3.5-2B; the ``0.8B'' column gives AUROC for Qwen3.5-0.8B. Best single method per column in bold. $^\dagger$The combined model is fitted on the calibration split, so its ECE is not raw.}
\label{tab:main}
\small
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{l ccc ccc}
\toprule
 & \multicolumn{3}{c}{TriviaQA ($n_\text{test}=582$)} & \multicolumn{3}{c}{NQ-Open ($n_\text{test}=600$)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & AUROC$\uparrow$ & ECE$\downarrow$ & 0.8B & AUROC$\uparrow$ & ECE$\downarrow$ & 0.8B \\
\midrule
""" + "\n".join(lines[0:]) + "\n\\midrule\n & " + acc + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
open(f"{OUT}/tab_main.tex", "w").write(t1)

# ---------------------------------------------------------------- Table 2: recalibration (2B), ECE
rc = pd.read_csv(f"{A}/{M2}/recalibration.csv")
lines = []
for m in ORDER:
    row = [NAMES[m].replace("$^\\dagger$", "")]
    for ds in DS:
        other = "nq_open" if ds == "triviaqa" else "triviaqa"
        raw = raw2.loc[(ds, m), "ece"]
        if m == "combo":
            pin = rc[(rc.dataset == ds) & (rc.method == m) & (rc.setting == "in-domain")].ece.iloc[0]
            iso = float("nan")
            cross = rc[(rc.dataset == ds) & (rc.method == m) & (rc.setting == f"from {other}")].ece.iloc[0]
            raw = float("nan")
        else:
            g = rc[(rc.dataset == ds) & (rc.method == m)]
            pin = g[(g.setting == "in-domain") & (g["map"] == "Platt")].ece.iloc[0]
            iso = g[(g.setting == "in-domain") & (g["map"] == "Isotonic")].ece.iloc[0]
            cross = g[(g.setting == f"from {other}") & (g["map"] == "Platt")].ece.iloc[0]
        auc = raw2.loc[(ds, m), "auroc"]
        row += [f3(raw), f3(pin), f3(iso), f3(cross), f3(auc)]
    lines.append(" & ".join(row) + " \\\\")
t2 = r"""\begin{table}[t]
\centering
\caption{ECE after recalibration (Qwen3.5-2B, test splits). \emph{In}: map fitted on the same dataset's calibration split (Platt or isotonic). \emph{Cross}: Platt map fitted on the \emph{other} dataset. AUROC is repeated because recalibration cannot change the ranking: a map that makes a useless signal calibrated (verbalized rows) only learns the base rate.}
\label{tab:recal}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l ccccc ccccc}
\toprule
 & \multicolumn{5}{c}{TriviaQA} & \multicolumn{5}{c}{NQ-Open} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Method & Raw & Platt & Iso. & Cross & AUROC & Raw & Platt & Iso. & Cross & AUROC \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f"{OUT}/tab_recal.tex", "w").write(t2)

# ---------------------------------------------------------------- Table 3: selective answering (2B)
se = pd.read_csv(f"{A}/{M2}/selective.csv")
show = ["ptrue", "seq_prob", "lex_cons", "sem_cons", "neg_se", "combo", "verbal_num"]
lines = []
allrow = ["Accept every answer"]
for ds in DS:
    r = se[(se.dataset == ds) & (se.method == "all")].iloc[0]
    allrow.append(f"\\multicolumn{{4}}{{c}}{{100\\% answered, acc.\\ {100 * r.accuracy:.1f}\\%}}")
lines.append(" & ".join(allrow) + " \\\\ \\midrule")
for m in show:
    row = [NAMES[m].replace("$^\\dagger$", "")]
    for ds in DS:
        for rule in ("conf >= 0.5", "target 80% (cal)"):
            r = se[(se.dataset == ds) & (se.method == m) & (se.rule == rule)].iloc[0]
            if r.accepted == 0:
                row += ["0\\%", "--"]
            else:
                row += [f"{100 * r.accepted:.1f}\\%", f"{100 * r.accuracy:.1f}\\%"]
    lines.append(" & ".join(row) + " \\\\")
t3 = r"""\begin{table}[t]
\centering
\caption{Selective answering with recalibrated confidence (Qwen3.5-2B, test splits): share of questions answered (Ans.) and accuracy of the answered ones (Acc.). Rule $\geq$0.5: answer when the model is more likely right than wrong. Rule 80\%: the lowest threshold that reached 80\% accuracy on the calibration split (``0\%'' = no threshold reached it).}
\label{tab:selective}
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l cccc cccc}
\toprule
 & \multicolumn{4}{c}{TriviaQA} & \multicolumn{4}{c}{NQ-Open} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
 & \multicolumn{2}{c}{$\geq$0.5} & \multicolumn{2}{c}{80\% target} & \multicolumn{2}{c}{$\geq$0.5} & \multicolumn{2}{c}{80\% target} \\
Rule / method & Ans. & Acc. & Ans. & Acc. & Ans. & Acc. & Ans. & Acc. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f"{OUT}/tab_selective.tex", "w").write(t3)

# ---------------------------------------------------------------- Table 4: cost (2B)
cost = pd.read_csv(f"{A}/{M2}/cost.csv")
c = cost.groupby("stage")[["sec_per_q", "gen_tokens_per_q", "nli_calls_per_q"]].mean()
g = c.loc["greedy", "sec_per_q"]


def s(stage):
    return c.loc[stage, "sec_per_q"]


rows = [
    ("Sequence / mean token prob.", "none (from the answer)", 0.0),
    ("P(True)", "1 forward pass", s("ptrue")),
    ("Verbalized (number)", f"1 generation ({c.loc['verbal_num', 'gen_tokens_per_q']:.1f} tok.)", s("verbal_num")),
    ("Verbalized (category)", f"1 generation ({c.loc['verbal_cat', 'gen_tokens_per_q']:.1f} tok.)", s("verbal_cat")),
    ("Lexical consistency", f"$K{{=}}10$ generations ({c.loc['sample', 'gen_tokens_per_q']:.0f} tok.)", s("sample")),
    ("Semantic consistency / entropy", f"$K{{=}}10$ gen.\\ + {c.loc['nli', 'nli_calls_per_q']:.0f} NLI pairs", s("sample") + s("nli")),
    ("Combined (LR)", "all of the above", s("ptrue") + s("verbal_num") + s("verbal_cat") + s("sample") + s("nli")),
]
body = "\n".join(f"{a} & {b} & {t:.2f} & {t / g:.1f}$\\times$ \\\\" for a, b, t in rows)
t4 = r"""\begin{table}[t]
\centering
\caption{Extra inference cost per question beyond producing the answer (Qwen3.5-2B, float32 on one T4 GPU, batched; averaged over both datasets). Producing the greedy answer itself takes """ + f"{g:.2f}" + r""" s/question.}
\label{tab:cost}
\small
\begin{tabular}{l l r r}
\toprule
Method & Extra computation & s/question & $\times$ answer \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f"{OUT}/tab_cost.tex", "w").write(t4)
print("tables written")
