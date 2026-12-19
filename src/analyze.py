"""Compute every table and figure in the report from the generation outputs.

  python -m src.analyze --results results --out results/analysis

Layout expected: results/<model_tag>/<dataset>/{greedy,verbal_num,verbal_cat,ptrue,sample,semantic}.jsonl
All metrics are computed on a held-out TEST split (60%); the CALIBRATION split (40%) is used only to fit
recalibration maps, the combined model, and acceptance thresholds.
"""
import argparse
import json
import math
import os
import random
import re

import numpy as np
import pandas as pd

from .answer_utils import VERBAL_CATEGORIES, is_correct, is_correct_strict

# ---------------------------------------------------------------- method registry
METHODS = {  # key -> (display name, is_probability)
    "verbal_num": ("Verbalized (number)", True),
    "verbal_cat": ("Verbalized (category)", True),
    "ptrue": ("P(True)", True),
    "seq_prob": ("Sequence prob.", True),
    "mean_tok_prob": ("Mean token prob.", True),
    "lex_cons": ("Lexical consistency", True),
    "sem_cons": ("Semantic consistency", True),
    "neg_se": ("Semantic entropy", False),
}
PANEL_TITLES = {"verbal_num": "Verbalized\n(number)", "verbal_cat": "Verbalized\n(category)", "ptrue": "P(True)\n",
                "seq_prob": "Sequence\nprob.", "mean_tok_prob": "Mean token\nprob.", "lex_cons": "Lexical\nconsistency",
                "sem_cons": "Semantic\nconsistency"}
COMBO = "combo"
COMBO_NAME = "Combined (LR)"
COMBO_FEATURES = ["verbal_num", "verbal_cat", "ptrue", "seq_prob", "mean_tok_prob", "lex_cons", "sem_cons", "neg_se"]
CAL_FRAC = 0.4
SPLIT_SEED = 0
N_BOOT = 1000
EPS = 1e-4

# reference categorical palette (fixed order) + line styles as secondary encoding
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1)), (0, (8, 2))]
DS_NAMES = {"triviaqa": "TriviaQA", "nq_open": "NQ-Open"}
DS_ORDER = ["triviaqa", "nq_open"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"


# ---------------------------------------------------------------- loading
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def is_numeric_answer(golds):
    return any(re.fullmatch(r"[\d,.\s]+", g.strip()) for g in golds if g.strip())


def load_run(d):
    g = pd.DataFrame(read_jsonl(os.path.join(d, "greedy.jsonl"))).drop_duplicates("id").set_index("id")
    df = pd.DataFrame(index=g.index)
    df["question"] = g["question"]
    df["answers"] = g["answers"]
    df["pred"] = g["pred"]
    # Re-score from the saved predictions with the current criterion (generation-time flags may come
    # from an older version); keep the original strict criterion for a robustness check.
    df["correct"] = [int(is_correct(p, a)) for p, a in zip(g["pred"], g["answers"])]
    df["correct_strict"] = [int(is_correct_strict(p, a)) for p, a in zip(g["pred"], g["answers"])]
    df["em"] = g["em"].astype(int)
    lp = g["token_logprobs"]
    df["n_tokens"] = lp.apply(len)
    empty = df["pred"].str.strip() == ""
    df["seq_prob"] = lp.apply(lambda x: math.exp(sum(x)) if x else 0.0)
    df["mean_tok_prob"] = lp.apply(lambda x: math.exp(sum(x) / len(x)) if x else 0.0)
    df.loc[empty, ["seq_prob", "mean_tok_prob"]] = 0.0

    vn = pd.DataFrame(read_jsonl(os.path.join(d, "verbal_num.jsonl"))).drop_duplicates("id").set_index("id")
    df["verbal_num_raw"] = vn["raw"]
    df["verbal_num_parsed"] = vn["conf"].notna()
    df["verbal_num"] = vn["conf"]
    vc = pd.DataFrame(read_jsonl(os.path.join(d, "verbal_cat.jsonl"))).drop_duplicates("id").set_index("id")
    df["verbal_cat_raw"] = vc["raw"]
    df["verbal_cat_label"] = vc["category"]
    df["verbal_cat_parsed"] = vc["category"].notna()
    df["verbal_cat"] = vc["category"].map(VERBAL_CATEGORIES)
    pt = pd.DataFrame(read_jsonl(os.path.join(d, "ptrue.jsonl"))).drop_duplicates("id").set_index("id")
    df["ptrue"] = pt["conf"]
    df["ptrue_mass"] = pt["mass"]
    sem = pd.DataFrame(read_jsonl(os.path.join(d, "semantic.jsonl"))).drop_duplicates("id").set_index("id")
    for c in ["sem_consistency", "sem_entropy", "sem_entropy_w", "n_clusters", "lex_consistency",
              "sample_accuracy", "greedy_in_majority", "cluster_ids"]:
        df[c] = sem[c]
    df["sem_cons"] = df["sem_consistency"]
    df["lex_cons"] = df["lex_consistency"]
    df["neg_se"] = -df["sem_entropy"]
    df["neg_se_w"] = -df["sem_entropy_w"]
    samp = pd.DataFrame(read_jsonl(os.path.join(d, "sample.jsonl"))).drop_duplicates("id").set_index("id")
    df["samples"] = samp["samples"]
    df["sample_accuracy"] = [np.mean([is_correct(x["pred"], a) for x in smp]) if isinstance(smp, list) else np.nan
                             for smp, a in zip(df["samples"], df["answers"])]
    df = df.dropna(subset=["ptrue", "sem_cons"])  # keep only fully processed examples
    # Unparseable verbal answers fall back to the uninformative midpoint (counted and reported).
    df["verbal_num"] = df["verbal_num"].fillna(0.5)
    df["verbal_cat"] = df["verbal_cat"].fillna(0.5)
    df["numeric_answer"] = df["answers"].apply(is_numeric_answer)
    df["q_len"] = df["question"].str.split().apply(len)
    return df


def split(df):
    ids = sorted(df.index)
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(ids)
    k = int(len(ids) * CAL_FRAC)
    return df.loc[ids[:k]], df.loc[ids[k:]]


# ---------------------------------------------------------------- metrics
def ece(conf, y, bins=15):
    conf, y = np.asarray(conf, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - conf[m].mean())
    return tot


def brier(conf, y):
    return float(np.mean((np.asarray(conf, float) - np.asarray(y, float)) ** 2))


def auroc(score, y):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, score))


def risk_coverage(score, y):
    """Accuracy of the top-c fraction (by score) for every coverage c. Tied scores are treated as one
    block whose accuracy is spread evenly (the expected value under random tie-breaking), so methods
    with discrete confidences (verbalized, consistency) are not helped or hurt by an arbitrary order."""
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    ys = np.asarray(y, float)[order].copy()
    ss = score[order]
    start = 0
    for i in range(1, len(ss) + 1):
        if i == len(ss) or ss[i] != ss[start]:
            ys[start:i] = ys[start:i].mean()
            start = i
    cov = np.arange(1, len(ys) + 1) / len(ys)
    acc = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    return cov, acc


def aurc(score, y):
    """Area under the risk-coverage curve (lower is better), Geifman & El-Yaniv style."""
    _, acc = risk_coverage(score, y)
    return float(np.mean(1 - acc))


def acc_at_cov(score, y, c=0.5):
    cov, acc = risk_coverage(score, y)
    return float(acc[max(0, int(math.ceil(c * len(acc))) - 1)])


PAIRS = [("combo", "seq_prob"), ("seq_prob", "sem_cons"), ("sem_cons", "lex_cons"), ("seq_prob", "ptrue"),
         ("ptrue", "verbal_num"), ("seq_prob", "mean_tok_prob")]


def paired_auroc_diff(s1, s2, y, n=N_BOOT, seed=0):
    """AUROC(s1) - AUROC(s2) on the same examples, with a paired bootstrap 95% CI and the share of
    resamples in which the difference is <= 0 (a one-sided bootstrap p-value)."""
    rng = np.random.default_rng(seed)
    s1, s2, y = np.asarray(s1, float), np.asarray(s2, float), np.asarray(y)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(auroc(s1[i], y[i]) - auroc(s2[i], y[i]))
    diffs = np.array(diffs)
    return (auroc(s1, y) - auroc(s2, y), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)),
            float((diffs <= 0).mean()))


def bootstrap_ci(fn, score, y, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    score, y = np.asarray(score, float), np.asarray(y)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(score[i], y[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------- recalibration
def _feat(x, is_prob):
    x = np.asarray(x, float)
    if is_prob:
        x = np.clip(x, EPS, 1 - EPS)
        return np.log(x / (1 - x))
    return x


def fit_platt(x, y, is_prob):
    """Platt scaling / temperature scaling with bias on the logit of the confidence."""
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e4, max_iter=1000)
    lr.fit(_feat(x, is_prob).reshape(-1, 1), y)
    return lambda z: lr.predict_proba(_feat(z, is_prob).reshape(-1, 1))[:, 1]


def fit_isotonic(x, y):
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    ir.fit(np.asarray(x, float), y)
    return lambda z: ir.predict(np.asarray(z, float))


def combo_matrix(df):
    cols = []
    for m in COMBO_FEATURES:
        cols.append(_feat(df[m], METHODS[m][1]))
    return np.column_stack(cols)


def fit_combo(df_cal):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = combo_matrix(df_cal)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), df_cal["correct"])
    coefs = dict(zip(COMBO_FEATURES, lr.coef_[0].tolist()))
    return (lambda d: lr.predict_proba(sc.transform(combo_matrix(d)))[:, 1]), coefs


def pick_threshold(conf_cal, y_cal, target):
    """Lowest threshold whose accepted set on the calibration split reaches `target` accuracy."""
    conf_cal, y_cal = np.asarray(conf_cal, float), np.asarray(y_cal)
    for t in np.unique(conf_cal):
        m = conf_cal >= t
        if m.sum() >= 5 and y_cal[m].mean() >= target:
            return float(t)
    return float("inf")


# ---------------------------------------------------------------- analysis per model
def analyze_model(model, runs, out):
    """runs: dict dataset -> df (one model)."""
    os.makedirs(out, exist_ok=True)
    summary = {"model": model, "datasets": {}}
    splits = {ds: split(df) for ds, df in runs.items()}
    for ds, (cal, test) in splits.items():
        if cal["correct"].nunique() < 2 or test["correct"].nunique() < 2:
            raise SystemExit(f"{model}/{ds}: all answers are scored the same (all right or all wrong); "
                             "check greedy.jsonl - the model or prompt is not working.")
    rows_raw, rows_recal, rows_sel, rows_sub, rows_k, rows_pair = [], [], [], [], [], []
    calibrated = {}  # (ds, method) -> calibrated test confidences (in-domain Platt)

    for ds, df in runs.items():
        cal, test = splits[ds]
        y = test["correct"].values
        summary["datasets"][ds] = {
            "n": len(df), "n_cal": len(cal), "n_test": len(test),
            "accuracy": float(df["correct"].mean()), "em": float(df["em"].mean()),
            "accuracy_strict": float(df["correct_strict"].mean()),
            "test_accuracy": float(y.mean()),
            "verbal_num_parse_rate": float(df["verbal_num_parsed"].mean()),
            "verbal_cat_parse_rate": float(df["verbal_cat_parsed"].mean()),
            "ptrue_mass_mean": float(df["ptrue_mass"].mean()),
            "mean_answer_tokens": float(df["n_tokens"].mean()),
            "verbal_num_distinct_values": int(df.loc[df["verbal_num_parsed"], "verbal_num"].nunique()),
            "verbal_num_value_counts": df.loc[df["verbal_num_parsed"], "verbal_num"].round(2).value_counts().head(8).to_dict(),
            "verbal_cat_label_counts": df["verbal_cat_label"].fillna("unparsed").value_counts().to_dict(),
        }
        other = [o for o in runs if o != ds]
        combo_fn, coefs = fit_combo(cal)
        summary["datasets"][ds]["combo_coefs"] = coefs
        for m, (name, is_prob) in list(METHODS.items()) + [(COMBO, (COMBO_NAME, True))]:
            if m == COMBO:
                s_test = combo_fn(test)
                s_cal = combo_fn(cal)
            else:
                s_test, s_cal = test[m].values, cal[m].values
            lo, hi = bootstrap_ci(auroc, s_test, y)
            r = {"dataset": ds, "method": m, "name": name, "auroc": auroc(s_test, y),
                 "auroc_strict_labels": auroc(s_test, test["correct_strict"].values), "auroc_lo": lo,
                 "auroc_hi": hi, "aurc": aurc(s_test, y), "acc@50": acc_at_cov(s_test, y, 0.5),
                 "mean_conf": float(np.mean(s_test)) if is_prob else float("nan"),
                 "accuracy": float(y.mean())}
            if is_prob:
                elo, ehi = bootstrap_ci(ece, s_test, y)
                r.update({"ece": ece(s_test, y), "ece_lo": elo, "ece_hi": ehi, "brier": brier(s_test, y)})
            else:
                r.update({"ece": float("nan"), "ece_lo": float("nan"), "ece_hi": float("nan"), "brier": float("nan")})
            rows_raw.append(r)

            # recalibration: in-domain and cross-domain (fit on the other dataset's calibration split)
            fits = [("in-domain", cal)] + [(f"from {o}", splits[o][0]) for o in other]
            for setting, fit_df in fits:
                if m == COMBO:
                    if setting == "in-domain":
                        conf_t = s_test
                    else:
                        fn, _ = fit_combo(fit_df)
                        conf_t = fn(test)
                    rows_recal.append({"dataset": ds, "method": m, "name": name, "setting": setting,
                                       "map": "LR", "ece": ece(conf_t, y), "brier": brier(conf_t, y),
                                       "auroc": auroc(conf_t, y)})
                    if setting == "in-domain":
                        calibrated[(ds, m)] = (conf_t, s_cal)
                    continue
                for mapname, fitter in (("Platt", lambda x, t: fit_platt(x, t, is_prob)),
                                        ("Isotonic", lambda x, t: fit_isotonic(x, t))):
                    if mapname == "Isotonic" and not is_prob:
                        fn = fit_isotonic(_feat(fit_df[m].values, False), fit_df["correct"].values)
                        conf_t = fn(s_test)
                    else:
                        fn = fitter(fit_df[m].values, fit_df["correct"].values)
                        conf_t = fn(s_test)
                    rows_recal.append({"dataset": ds, "method": m, "name": name, "setting": setting,
                                       "map": mapname, "ece": ece(conf_t, y), "brier": brier(conf_t, y),
                                       "auroc": auroc(conf_t, y)})
                    if setting == "in-domain" and mapname == "Platt":
                        calibrated[(ds, m)] = (conf_t, fn(s_cal))

        # paired comparisons of AUROC on the test split
        test_scores = {m: test[m].values for m in METHODS}
        test_scores[COMBO] = calibrated[(ds, COMBO)][0]
        for a, b in PAIRS:
            d, lo, hi, p = paired_auroc_diff(test_scores[a], test_scores[b], y)
            rows_pair.append({"dataset": ds, "a": a, "b": b, "diff": d, "lo": lo, "hi": hi, "p_le_0": p})

        # selective answering on calibrated (in-domain Platt / LR) confidence
        rows_sel.append({"dataset": ds, "method": "all", "name": "Accept all", "rule": "-",
                         "threshold": 0.0, "accepted": 1.0, "accuracy": float(y.mean())})
        for m, (name, _) in list(METHODS.items()) + [(COMBO, (COMBO_NAME, True))]:
            conf_t, conf_c = calibrated[(ds, m)]
            for rule, thr in (("conf >= 0.5", 0.5),
                              ("target 80% (cal)", pick_threshold(conf_c, cal["correct"].values, 0.8))):
                acc_m = conf_t >= thr
                rows_sel.append({"dataset": ds, "method": m, "name": name, "rule": rule, "threshold": thr,
                                 "accepted": float(acc_m.mean()),
                                 "accuracy": float(y[acc_m].mean()) if acc_m.any() else float("nan")})

        # subgroup analysis on the full dataset (raw scores; AUROC is threshold-free)
        groups = {
            "numeric answer": df["numeric_answer"],
            "non-numeric answer": ~df["numeric_answer"],
        }
        qt = df["q_len"].quantile([1 / 3, 2 / 3]).values
        groups["short question"] = df["q_len"] <= qt[0]
        groups["long question"] = df["q_len"] > qt[1]
        groups["1 meaning cluster"] = df["n_clusters"] == 1
        groups["2-3 clusters"] = df["n_clusters"].between(2, 3)
        groups["4+ clusters"] = df["n_clusters"] >= 4
        for gname, mask in groups.items():
            sub = df[mask]
            if len(sub) == 0:
                continue
            r = {"dataset": ds, "group": gname, "n": int(len(sub)), "accuracy": float(sub["correct"].mean())}
            for m in ["verbal_num", "ptrue", "seq_prob", "sem_cons"]:
                r[f"{m}_auroc"] = auroc(sub[m], sub["correct"])
                r[f"{m}_gap"] = float(sub[m].mean() - sub["correct"].mean())
            rows_sub.append(r)

        # ablation: number of samples K for semantic consistency (subsample the K clustered samples)
        K = len(df["cluster_ids"].iloc[0]) - 1
        rng = np.random.default_rng(0)
        for k in range(1, K + 1):
            vals = []
            for _ in range(20 if k < K else 1):
                cons = []
                for cid in df["cluster_ids"]:
                    pick = rng.choice(np.arange(1, K + 1), size=k, replace=False)
                    cons.append(np.mean([cid[p] == cid[0] for p in pick]))
                vals.append(auroc(np.array(cons), df["correct"].values))
            rows_k.append({"dataset": ds, "k": k, "auroc": float(np.mean(vals))})

        # examples for manual inspection
        insp = df.copy()
        insp["answers"] = insp["answers"].apply(lambda a: " | ".join(a[:6]))
        insp["samples"] = insp["samples"].apply(lambda s: " | ".join(x["pred"] for x in s))
        keep = ["question", "answers", "pred", "correct", "verbal_num", "verbal_cat_label", "ptrue",
                "seq_prob", "sem_cons", "n_clusters", "samples"]
        wrong = insp[insp["correct"] == 0]
        wrong.sort_values(["sem_cons", "ptrue"], ascending=False).head(40)[keep].to_csv(
            os.path.join(out, f"{ds}_confident_errors.csv"))
        right = insp[insp["correct"] == 1]
        right.sort_values(["sem_cons", "ptrue"]).head(40)[keep].to_csv(os.path.join(out, f"{ds}_unconfident_correct.csv"))
        insp.sample(min(100, len(insp)), random_state=0)[keep].to_csv(os.path.join(out, f"{ds}_grader_audit.csv"))

        # signal correlations
        cols = list(METHODS)
        summary["datasets"][ds]["spearman"] = df[cols].corr(method="spearman").round(3).to_dict()

    raw = pd.DataFrame(rows_raw)
    recal = pd.DataFrame(rows_recal)
    sel = pd.DataFrame(rows_sel)
    sub = pd.DataFrame(rows_sub)
    kab = pd.DataFrame(rows_k)
    pd.DataFrame(rows_pair).to_csv(os.path.join(out, "paired_auroc.csv"), index=False)
    raw.to_csv(os.path.join(out, "raw_metrics.csv"), index=False)
    recal.to_csv(os.path.join(out, "recalibration.csv"), index=False)
    sel.to_csv(os.path.join(out, "selective.csv"), index=False)
    sub.to_csv(os.path.join(out, "subgroups.csv"), index=False)
    kab.to_csv(os.path.join(out, "k_ablation.csv"), index=False)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    figures(runs, splits, calibrated, kab, out)
    return raw, recal, sel, sub, kab, summary


# ---------------------------------------------------------------- figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=TEXT2, labelsize=7, width=0.6)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def figures(runs, splits, calibrated, kab, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelcolor": TEXT, "text.color": TEXT})

    # 1) reliability diagrams of the raw probability-valued methods (test split), one row per dataset
    prob_methods = [m for m, (_, p) in METHODS.items() if p]
    dss = sorted(runs, key=lambda d: DS_ORDER.index(d) if d in DS_ORDER else len(DS_ORDER))
    fig, axes = plt.subplots(len(dss), len(prob_methods), figsize=(1.0 * len(prob_methods) + 0.4, 1.25 * len(dss) + 0.3),
                             sharex=True, sharey=True, squeeze=False)
    bins = np.linspace(0, 1, 11)
    for i, ds in enumerate(dss):
        test = splits[ds][1]
        for j, m in enumerate(prob_methods):
            ax = axes[i, j]
            _style(ax)
            c, y = test[m].values, test["correct"].values
            idx = np.clip(np.digitize(c, bins[1:-1], right=True), 0, 9)
            centers, accs, counts = [], [], []
            for b in range(10):
                mm = idx == b
                if mm.sum() >= 5:  # hide bins with too few examples to estimate accuracy
                    centers.append((bins[b] + bins[b + 1]) / 2)
                    accs.append(y[mm].mean())
                    counts.append(mm.sum())
            ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=0.7, linestyle=":")
            ax.bar(centers, accs, width=0.1 - 0.012, color=PALETTE[0], edgecolor="white", linewidth=0.5)
            ax.text(0.04, 0.93, f"ECE {ece(c, y):.2f}", fontsize=6, color=TEXT, va="top",
                    transform=ax.transAxes)
            if i == 0:
                ax.set_title(PANEL_TITLES[m], fontsize=6.5, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{DS_NAMES.get(ds, ds)}\naccuracy", fontsize=7)
            if i == len(dss) - 1:
                ax.set_xlabel("confidence", fontsize=7)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
            ax.set_yticks([0, 0.5, 1], ["0", ".5", "1"])
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
    fig.savefig(os.path.join(out, "reliability.pdf"))
    fig.savefig(os.path.join(out, "reliability.png"), dpi=200)
    plt.close(fig)

    # 2) accuracy-coverage curves (test split): five representative methods + combined
    show = ["verbal_num", "ptrue", "seq_prob", "sem_cons", "neg_se", COMBO]
    names = {**{m: v[0] for m, v in METHODS.items()}, COMBO: COMBO_NAME}
    fig, axes = plt.subplots(1, len(dss), figsize=(2.75 * len(dss), 2.2), squeeze=False)
    for i, ds in enumerate(dss):
        ax = axes[0, i]
        _style(ax)
        test = splits[ds][1]
        y = test["correct"].values
        for j, m in enumerate(show):
            s = calibrated[(ds, m)][0] if m == COMBO else test[m].values
            cov, acc = risk_coverage(s, y)
            keep = cov >= 0.05  # the first few points are too noisy to read
            cov, acc = cov[keep], acc[keep]
            ax.plot(cov, acc, color=PALETTE[j], linestyle=STYLES[j], linewidth=1.4, label=names[m])
        ax.axhline(y.mean(), color=TEXT2, linewidth=0.8, linestyle=":")
        ax.text(0.06, y.mean() - 0.02, f"accept all ({y.mean():.2f})", fontsize=6, color=TEXT2, ha="left", va="top")
        ax.set_title(DS_NAMES.get(ds, ds), fontsize=8)
        ax.set_xlabel("coverage (fraction answered)", fontsize=7)
        if i == 0:
            ax.set_ylabel("accuracy of answered", fontsize=7)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(os.path.join(out, "coverage.pdf"))
    fig.savefig(os.path.join(out, "coverage.png"), dpi=200)
    plt.close(fig)

    # 3) AUROC of semantic consistency vs number of samples K
    fig, ax = plt.subplots(figsize=(2.6, 1.9))
    _style(ax)
    for j, ds in enumerate(dss):
        d = kab[kab["dataset"] == ds]
        ax.plot(d["k"], d["auroc"], color=PALETTE[j], linestyle=STYLES[j], marker="o", markersize=3,
                linewidth=1.4, label=DS_NAMES.get(ds, ds))
    ax.set_xlabel("samples K", fontsize=7)
    ax.set_ylabel("AUROC (semantic consistency)", fontsize=7)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "k_ablation.pdf"))
    fig.savefig(os.path.join(out, "k_ablation.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- cost
def cost_table(results_root, model, datasets):
    rows = []
    calls = {"greedy": "1 gen.", "verbal_num": "+1 gen.", "verbal_cat": "+1 gen.", "ptrue": "+1 fwd.",
             "sample": "+K gen.", "nli": "NLI pairs"}
    for ds in datasets:
        st = pd.DataFrame(read_jsonl(os.path.join(results_root, model, ds, "stats.jsonl")))
        if st.empty:
            continue
        if "nli_calls" not in st:
            st["nli_calls"] = 0
        agg = st.groupby("stage")[["n", "seconds", "generated_tokens", "nli_calls"]].sum()
        for stage, r in agg.iterrows():
            rows.append({"dataset": ds, "stage": stage, "calls": calls.get(stage, ""),
                         "sec_per_q": r["seconds"] / max(1, r["n"]),
                         "gen_tokens_per_q": r["generated_tokens"] / max(1, r["n"]),
                         "nli_calls_per_q": r["nli_calls"] / max(1, r["n"])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_root = args.out or os.path.join(args.results, "analysis")
    for model in sorted(os.listdir(args.results)):
        mdir = os.path.join(args.results, model)
        if model == "analysis" or not os.path.isdir(mdir):
            continue
        runs = {}
        for ds in sorted(os.listdir(mdir)):
            d = os.path.join(mdir, ds)
            if os.path.exists(os.path.join(d, "semantic.jsonl")):
                runs[ds] = load_run(d)
        if not runs:
            continue
        out = os.path.join(out_root, model)
        print(f"== {model}: {', '.join(f'{k} (n={len(v)})' for k, v in runs.items())}")
        raw, recal, sel, sub, kab, summ = analyze_model(model, runs, out)
        cost = cost_table(args.results, model, list(runs))
        cost.to_csv(os.path.join(out, "cost.csv"), index=False)
        pd.set_option("display.width", 200)
        print(raw[["dataset", "name", "auroc", "ece", "brier", "aurc", "acc@50", "mean_conf", "accuracy"]].round(3))
        print(recal[recal["map"].isin(["Platt", "LR"])].round(3))
        print(sel.round(3))
        print(cost.round(3))


if __name__ == "__main__":
    main()
