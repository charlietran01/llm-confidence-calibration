"""Group the greedy answer and the K sampled answers into meaning clusters with bidirectional
entailment (Kuhn et al., 2023), then compute consistency and semantic-entropy confidences.

Two answers a, b to question q are equivalent if an NLI model predicts ENTAILMENT for both
"q a" => "q b" and "q b" => "q a". Answers with the same normalized string are equivalent without
calling the NLI model. Clustering is greedy: each answer joins the first cluster whose
representative it is equivalent to.

Example:
  python -m src.nli --dir results/Qwen3.5-2B/triviaqa
"""
import argparse
import json
import math
import os
from collections import Counter

from .answer_utils import normalize_answer
from .generate import read_jsonl


def entropy(weights):
    tot = sum(weights)
    if tot <= 0:
        return 0.0
    return -sum((w / tot) * math.log(w / tot) for w in weights if w > 0)


class NLIJudge:
    def __init__(self, model_id="microsoft/deberta-large-mnli", device=None, batch_size=64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail_idx = labels["entailment"]
        self.batch_size = batch_size
        self.calls = 0

    def entails(self, pairs):
        """pairs: list of (premise, hypothesis). Returns list of bools (argmax == entailment)."""
        out = []
        self.calls += len(pairs)
        with self.torch.inference_mode():
            for b in range(0, len(pairs), self.batch_size):
                batch = pairs[b:b + self.batch_size]
                enc = self.tok([p for p, _ in batch], [h for _, h in batch], return_tensors="pt",
                               padding=True, truncation=True, max_length=256).to(self.device)
                pred = self.model(**enc).logits.argmax(-1).tolist()
                out.extend(p == self.entail_idx for p in pred)
        return out


def cluster_all(records, judge):
    """records: list of dicts with question, answers (list of strings; index 0 = greedy).
    Returns list of cluster-id lists (one id per answer)."""
    # 1) collect every directed pair of distinct normalized answers we might need
    needed = {}
    for ri, rec in enumerate(records):
        norms = sorted({normalize_answer(a) for a in rec["answers"] if normalize_answer(a)})
        for i, a in enumerate(norms):
            for b in norms[i + 1:]:
                for p, h in ((a, b), (b, a)):
                    needed[(ri, p, h)] = None
    keys = list(needed)
    text_pairs = [(f"{records[ri]['question']} {p}", f"{records[ri]['question']} {h}") for ri, p, h in keys]
    results = judge.entails(text_pairs) if text_pairs else []
    ent = dict(zip(keys, results))

    # 2) greedy clustering per record
    all_ids = []
    for ri, rec in enumerate(records):
        reps, ids = [], []
        for a in rec["answers"]:
            na = normalize_answer(a)
            if not na:
                ids.append(-1)  # empty answer: its own singleton, never equivalent to anything
                continue
            cid = None
            for c, rep in enumerate(reps):
                if na == rep or (ent.get((ri, na, rep)) and ent.get((ri, rep, na))):
                    cid = c
                    break
            if cid is None:
                reps.append(na)
                cid = len(reps) - 1
            ids.append(cid)
        # give empty answers distinct ids after the real clusters
        nxt = len(reps)
        for i, c in enumerate(ids):
            if c == -1:
                ids[i] = nxt
                nxt += 1
        all_ids.append(ids)
    return all_ids


def features(greedy_pred, samples, cluster_ids):
    """cluster_ids[0] is the greedy answer, cluster_ids[1:] the samples."""
    K = len(samples)
    g = cluster_ids[0]
    s_ids = cluster_ids[1:]
    counts = Counter(s_ids)
    # probability-weighted semantic entropy over unique sampled strings (Kuhn et al., 2023)
    uniq = {}
    for s, c in zip(samples, s_ids):
        key = normalize_answer(s["pred"]) or f"<empty{c}>"
        uniq[key] = (c, math.exp(s["logprob"]))
    w = Counter()
    for c, p in uniq.values():
        w[c] += p
    g_norm = normalize_answer(greedy_pred)
    lex_counts = Counter(normalize_answer(s["pred"]) for s in samples)
    return {
        "sem_consistency": sum(1 for c in s_ids if c == g) / K,
        "sem_entropy": entropy(list(counts.values())),
        "sem_entropy_w": entropy(list(w.values())),
        "n_clusters": len(counts),
        "greedy_in_majority": bool(counts.get(g, 0) == max(counts.values())),
        "lex_consistency": sum(1 for s in samples if g_norm and normalize_answer(s["pred"]) == g_norm) / K,
        "lex_entropy": entropy(list(lex_counts.values())),
        "sample_accuracy": sum(s["correct"] for s in samples) / K,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="results/<model>/<dataset>")
    ap.add_argument("--nli_model", default="microsoft/deberta-large-mnli")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    greedy = {r["id"]: r for r in read_jsonl(os.path.join(args.dir, "greedy.jsonl"))}
    samples = read_jsonl(os.path.join(args.dir, "sample.jsonl"))
    out_path = os.path.join(args.dir, "semantic.jsonl")
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [s for s in samples if s["id"] not in done and s["id"] in greedy]
    print(f"{len(todo)} examples to cluster ({len(done)} done)")
    if not todo:
        return
    import time
    t0 = time.time()
    judge = NLIJudge(args.nli_model, batch_size=args.batch_size)
    records = [{"question": greedy[s["id"]]["question"],
                "answers": [greedy[s["id"]]["pred"]] + [x["pred"] for x in s["samples"]]} for s in todo]
    ids = cluster_all(records, judge)
    with open(out_path, "a") as f:
        for s, cid in zip(todo, ids):
            row = {"id": s["id"], "cluster_ids": cid, **features(greedy[s["id"]]["pred"], s["samples"], cid)}
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(args.dir, "stats.jsonl"), "a") as f:
        f.write(json.dumps({"stage": "nli", "n": len(todo), "seconds": time.time() - t0,
                            "generated_tokens": 0, "prompt_tokens": 0, "nli_calls": judge.calls}) + "\n")
    print(f"wrote {out_path} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
