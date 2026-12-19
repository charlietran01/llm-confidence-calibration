"""Dataset loading. Every example becomes {"id", "question", "answers"}."""
import json
import random


def _load_triviaqa():
    from datasets import load_dataset
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    out = []
    for ex in ds:
        a = ex["answer"]
        golds = list(dict.fromkeys([a["value"]] + list(a["aliases"]) + list(a["normalized_aliases"])))
        out.append({"id": ex["question_id"], "question": ex["question"].strip(), "answers": golds})
    return out


def _load_nq_open():
    from datasets import load_dataset
    ds = load_dataset("google-research-datasets/nq_open", split="validation")
    out = []
    for i, ex in enumerate(ds):
        q = ex["question"].strip()
        q = q[0].upper() + q[1:]
        if not q.endswith("?"):
            q += "?"
        out.append({"id": f"nq_{i}", "question": q, "answers": list(ex["answer"])})
    return out


def load_examples(name: str, n: int, seed: int = 0):
    """Load `n` examples sampled uniformly (fixed seed) from the validation split.

    `name` is "triviaqa", "nq_open", or "jsonl:<path>" for a local file (used for testing).
    """
    if name == "triviaqa":
        data = _load_triviaqa()
    elif name == "nq_open":
        data = _load_nq_open()
    elif name.startswith("jsonl:"):
        with open(name[len("jsonl:"):]) as f:
            data = [json.loads(line) for line in f if line.strip()]
    else:
        raise ValueError(f"unknown dataset {name}")
    rng = random.Random(seed)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    picked = [data[i] for i in idx[:n]]
    # TriviaQA rc.nocontext lists some questions more than once (same id and text); keep the first copy.
    seen, out = set(), []
    for ex in picked:
        if ex["id"] not in seen:
            seen.add(ex["id"])
            out.append(ex)
    return out
