"""Run all generation stages for one (model, dataset) pair. Resumable: each stage appends to its own
JSONL file in chunks, and examples already present are skipped on re-run.

Stages
  greedy      greedy answer + token log-probs  -> sequence-probability confidences
  verbal_num  follow-up turn asking for a probability in [0,1]
  verbal_cat  follow-up turn asking for a confidence category
  ptrue       P(True) of the greedy answer (Kadavath et al., 2022)
  sample      K samples at temperature 1 (with log-probs) -> consistency / semantic entropy (see nli.py)

Example:
  python -m src.generate --model Qwen/Qwen3.5-2B --dataset triviaqa --n 1000 --out results
"""
import argparse
import json
import os
import re
import time

from . import prompts as P
from .answer_utils import (clean_prediction, exact_match, is_correct, parse_verbal_category,
                           parse_verbal_prob)
from .data import load_examples

ALL_STAGES = ["greedy", "verbal_num", "verbal_cat", "ptrue", "sample"]


def model_tag(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.split("/")[-1])


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_stage(stage, lm, examples, greedy_by_id, args, out_dir):
    path = os.path.join(out_dir, f"{stage}.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    todo = [ex for ex in examples if ex["id"] not in done]
    if not todo:
        print(f"[{stage}] already complete ({len(done)} examples)")
        return
    if stage != "greedy":
        missing = [ex["id"] for ex in todo if ex["id"] not in greedy_by_id]
        if missing:
            raise RuntimeError(f"[{stage}] needs greedy answers first; {len(missing)} missing")
    print(f"[{stage}] {len(todo)} to do ({len(done)} done)")
    t_start = time.time()
    for c in range(0, len(todo), args.chunk):
        chunk = todo[c:c + args.chunk]
        rows, stats = _run_chunk(stage, lm, chunk, greedy_by_id, args)
        append_jsonl(path, rows)
        append_jsonl(os.path.join(out_dir, "stats.jsonl"), [{"stage": stage, "n": len(chunk), **stats}])
        if stage == "greedy":
            for r in rows:
                greedy_by_id[r["id"]] = r
        el = time.time() - t_start
        print(f"[{stage}] {c + len(chunk)}/{len(todo)}  elapsed {el / 60:.1f} min")


def _run_chunk(stage, lm, chunk, greedy_by_id, args):
    if stage == "greedy":
        prompts = [lm.render(P.qa_messages(ex["question"])) for ex in chunk]
        res, st = lm.generate(prompts, n=1, do_sample=False, max_new_tokens=args.max_answer_tokens,
                              batch_size=args.batch_size, fwd_batch_size=args.fwd_batch_size)
        rows = []
        for ex, r in zip(chunk, res):
            r = r[0]
            pred = clean_prediction(r["text"])
            rows.append({"id": ex["id"], "question": ex["question"], "answers": ex["answers"],
                         "raw": r["text"], "pred": pred, "token_logprobs": r["token_logprobs"],
                         "correct": bool(is_correct(pred, ex["answers"])),
                         "em": bool(exact_match(pred, ex["answers"]))})
        return rows, st

    if stage in ("verbal_num", "verbal_cat"):
        kind = "num" if stage == "verbal_num" else "cat"
        prompts = [lm.render(P.verbal_messages(ex["question"], greedy_by_id[ex["id"]]["pred"], kind))
                   for ex in chunk]
        res, st = lm.generate(prompts, n=1, do_sample=False, max_new_tokens=12, batch_size=args.batch_size,
                              with_logprobs=False)
        rows = []
        for ex, r in zip(chunk, res):
            text = r[0]["text"]
            if kind == "num":
                val = parse_verbal_prob(text)
                rows.append({"id": ex["id"], "raw": text, "conf": val})
            else:
                cat = parse_verbal_category(text)
                rows.append({"id": ex["id"], "raw": text, "category": cat})
        return rows, st

    if stage == "ptrue":
        groups = {"true": lm.first_token_ids(["True", " True", "true", " true", "TRUE"]),
                  "false": lm.first_token_ids(["False", " False", "false", " false", "FALSE"])}
        prompts = [lm.render(P.ptrue_messages(ex["question"], greedy_by_id[ex["id"]]["pred"])) for ex in chunk]
        res, st = lm.next_token_probs(prompts, groups, batch_size=args.batch_size)
        rows = []
        for ex, r in zip(chunk, res):
            mass = r["true"] + r["false"]
            rows.append({"id": ex["id"], "p_true_raw": r["true"], "p_false_raw": r["false"],
                         "mass": mass, "conf": r["true"] / mass if mass > 0 else 0.5})
        return rows, st

    if stage == "sample":
        prompts = [lm.render(P.qa_messages(ex["question"])) for ex in chunk]
        bs = max(1, args.batch_size // max(1, args.k // 2))
        res, st = lm.generate(prompts, n=args.k, do_sample=True, max_new_tokens=args.max_answer_tokens,
                              batch_size=bs, fwd_batch_size=args.fwd_batch_size)
        rows = []
        for ex, group in zip(chunk, res):
            samples = [{"pred": clean_prediction(s["text"]), "logprob": float(sum(s["token_logprobs"])),
                        "n_tokens": s["n_tokens"]} for s in group]
            for s in samples:
                s["correct"] = bool(is_correct(s["pred"], ex["answers"]))
            rows.append({"id": ex["id"], "samples": samples})
        return rows, st

    raise ValueError(stage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, help="triviaqa | nq_open | jsonl:<path>")
    ap.add_argument("--dataset_tag", default=None, help="folder name for the dataset (default: --dataset)")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--k", type=int, default=10, help="samples per question")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--fwd_batch_size", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=64, help="examples per saved chunk")
    ap.add_argument("--max_answer_tokens", type=int, default=24)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--sample_seed", type=int, default=1234)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.sample_seed)

    from .lm import LM
    dtag = args.dataset_tag or args.dataset
    out_dir = os.path.join(args.out, model_tag(args.model), dtag)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "qa_system": P.QA_SYSTEM, "qa_fewshot": P.QA_FEWSHOT,
                   "verbal_num": P.VERBAL_NUM_FOLLOWUP, "verbal_cat": P.VERBAL_CAT_FOLLOWUP}, f, indent=2)

    examples = load_examples(args.dataset, args.n, args.seed)
    print(f"Loaded {len(examples)} examples from {args.dataset}")
    lm = LM(args.model, dtype=args.dtype)
    print(f"Model {args.model} on {lm.device} ({lm.dtype}); eos ids {lm.eos_ids}")

    greedy_by_id = {r["id"]: r for r in read_jsonl(os.path.join(out_dir, "greedy.jsonl"))}
    for stage in args.stages.split(","):
        run_stage(stage.strip(), lm, examples, greedy_by_id, args, out_dir)
    print("done:", out_dir)


if __name__ == "__main__":
    main()
