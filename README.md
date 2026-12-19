# Does a Small LLM Know When It Is Wrong?

**Confidence estimation and calibration for open-domain question answering**

Charlie Tran · Final project, CS388 Natural Language Processing, The University of Texas at Austin, Fall 2026

[Report (PDF)](report/main.pdf?raw=true) · [Video presentation](https://youtu.be/asGOHtdmm5A) · [Colab notebook](notebooks/run_colab.ipynb)

---

Small open-weight language models run on a single GPU, but they get many factual questions wrong. They are only
useful if their confidence tells you which answers to trust. This project compares **eight ways of estimating
confidence** for **Qwen3.5-2B** and **Qwen3.5-0.8B** on 1,970 closed-book questions from **TriviaQA** and
**NQ-Open**. It then tests recalibration, combining the signals, and answering only when confident.

## Key findings

- **Asking the model fails.** Both models say they are 95–100% sure of almost every answer, while only 7–25% of
  answers are correct.
- **The cheapest signal is the best one.** The probability of the answer costs nothing extra. It has the best
  single-method AUROC (0.86 for the 2B model on both datasets) and is already roughly calibrated.
- **Sampling is not worth the cost here.** Consistency across 10 samples, including semantic entropy, ranks
  answers about as well but costs more than 10× the compute.
- **Recalibration doesn't transfer.** Platt and isotonic maps fix calibration on the dataset they are fitted to,
  but not on the other dataset.
- **Combining signals helps a little.** A logistic regression over all eight signals reaches AUROC 0.89 on
  TriviaQA.
- **Selective answering has a cost.** Answering only above a confidence threshold raises TriviaQA accuracy from
  22% to about 75%, but the model then declines about 85% of questions.

Qwen3.5-2B, held-out test split (60% of questions):

| Method | TriviaQA AUROC | TriviaQA ECE | NQ-Open AUROC | NQ-Open ECE |
|---|---|---|---|---|
| Verbalized (number) | 0.67 | 0.77 | 0.68 | 0.89 |
| Verbalized (category) | 0.48 | 0.49 | 0.49 | 0.61 |
| P(True) | 0.80 | 0.38 | 0.75 | 0.48 |
| **Sequence probability** | **0.86** | **0.06** | **0.86** | **0.13** |
| Mean token probability | 0.85 | 0.29 | 0.85 | 0.40 |
| Lexical consistency | 0.85 | 0.08 | 0.84 | 0.14 |
| Semantic consistency | 0.85 | 0.09 | 0.84 | 0.17 |
| Semantic entropy | 0.84 | n/a | 0.85 | n/a |
| Combined (logistic regression) | 0.89 | 0.06 | 0.87 | 0.03 |

AUROC: higher is better (how well confidence separates right from wrong answers). ECE: lower is better (how far
stated confidence is from actual accuracy). Bootstrap confidence intervals, the 0.8B model, and paired tests are
in the report and in `results/analysis/`.

<p align="center">
  <img src="results/analysis/Qwen3.5-2B/reliability.png" width="85%" alt="Reliability diagrams for Qwen3.5-2B">
</p>
<p align="center">
  <img src="results/analysis/Qwen3.5-2B/coverage.png" width="85%" alt="Accuracy versus share of questions answered">
</p>

## The eight confidence estimates

| Method | How it is obtained | Extra model calls |
|---|---|---|
| Verbalized (number) | Follow-up turn: "how likely is your answer correct? reply 0.0–1.0" | 1 generation |
| Verbalized (category) | Follow-up turn: very low / low / medium / high / very high (mapped to .1/.3/.5/.7/.9) | 1 generation |
| P(True) | P("True") / (P("True") + P("False")) for "Is the proposed answer correct?" (Kadavath et al., 2022) | 1 forward pass |
| Sequence probability | Product of the answer's token probabilities | 0 |
| Mean token probability | Geometric mean of token probabilities (length-normalized) | 0 |
| Lexical consistency | Share of K=10 samples (T=1) with the same normalized string as the answer | K generations |
| Semantic consistency | Share of samples in the answer's meaning cluster (bidirectional NLI) | K generations + NLI |
| Semantic entropy | Entropy over meaning clusters of the samples (Kuhn et al., 2023; Farquhar et al., 2024) | K generations + NLI |

The analysis measures calibration (ECE, Brier score, reliability diagrams) and discrimination (AUROC with bootstrap
CIs). It also covers recalibration (Platt and isotonic, fitted in-domain or cross-dataset), a combined logistic
regression over all signals, selective answering, subgroup analysis, the effect of K, and compute cost per method.

## Repository layout

```
src/
  answer_utils.py    answer normalization, correctness criterion, parsing of verbal confidence
  data.py            TriviaQA (rc.nocontext) and NQ-Open validation sampling
  prompts.py         every prompt (few-shot examples are hand-written, not taken from the test sets)
  lm.py              batched generation and exact token log-probs (teacher-forced recomputation)
  generate.py        generation stages with resumable JSONL outputs
  nli.py             meaning clusters with microsoft/deberta-large-mnli; consistency and entropy features
  analyze.py         all metrics, CSV tables and figures
notebooks/
  run_colab.ipynb    one-click Colab runner (T4 GPU)
  build_notebook.py  script that generates the notebook, so it stays in sync with the code
report/
  main.pdf           the final report (NeurIPS 2026 format)
  main.tex, references.bib, neurips_2026.sty
  make_tables.py     builds the report's LaTeX tables from the analysis CSVs
results/
  Qwen3.5-2B/, Qwen3.5-0.8B/   saved generations per dataset (JSONL)
  analysis/<model>/            metrics CSVs, summary.json, figures, and the manual-audit example lists
MANUAL_ANALYSIS.md   human judgments behind the correctness audit and error analysis
```

## Reproducing the results

**Analysis only (CPU, about 2 minutes).** The saved generations are included, so every table and figure can be
rebuilt without a GPU:

```bash
pip install numpy pandas scikit-learn matplotlib
python -m src.analyze --results results
python report/make_tables.py results/analysis report/tables
```

**Full pipeline (GPU).** Open `notebooks/run_colab.ipynb` in Colab with a T4 GPU and choose Run all (set
`FRESH = True` to regenerate from scratch). Or run locally:

```bash
pip install -r requirements.txt
python -m src.generate --model Qwen/Qwen3.5-2B --dataset triviaqa --n 1000 --out results
python -m src.generate --model Qwen/Qwen3.5-2B --dataset nq_open  --n 1000 --out results
python -m src.nli --dir results/Qwen3.5-2B/triviaqa
python -m src.nli --dir results/Qwen3.5-2B/nq_open
python -m src.analyze --results results
```

Repeat with `Qwen/Qwen3.5-0.8B` for the second model. Seeds: question sampling 0, answer sampling 1234,
calibration/test split 0 (40/60). All metrics are computed on the held-out 60% test split; the 40% calibration
split is used only to fit recalibration maps, the combined model, and acceptance thresholds.

## Correctness criterion

`src/answer_utils.is_correct` applies SQuAD normalization, maps number words (zero–twenty) to digits, does crude
singularization, and adds paren-free and trailing-acronym variants of gold aliases. An answer is correct on an
exact match, or if it has at most 10 tokens and contains a gold alias as a whole-token span. The extra rules were
added after a manual audit of 100 random answers per dataset; the original criterion is kept as
`is_correct_strict`, and AUROC is reported under both labelings. See [MANUAL_ANALYSIS.md](MANUAL_ANALYSIS.md).

TriviaQA `rc.nocontext` lists some questions more than once. The seed-0 sample of 1,000 rows has 970 distinct
questions; duplicates are dropped, and each question is counted once.

## Tools and references

Models: Qwen3.5-2B and Qwen3.5-0.8B (Apache-2.0), microsoft/deberta-large-mnli. Datasets: TriviaQA
(Joshi et al., 2017), NQ-Open (Lee et al., 2019; Kwiatkowski et al., 2019). Libraries: PyTorch, Hugging Face
Transformers and Datasets, scikit-learn, pandas, matplotlib. Answer normalization follows the SQuAD evaluation
script. Full citations are in the report.
