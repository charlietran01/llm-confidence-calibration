"""Builds run_colab.ipynb (kept as a script so the notebook stays in sync with the code)."""
import json
import sys

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# Does a small LLM know when it is wrong?
Confidence estimation and calibration for open-domain QA · Charlie Tran · UT Austin CS388 (NLP), Fall 2026
""")

code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")

md("""
## 1. Setup
""")

code("""
import os
REPO = 'https://github.com/charlietran01/llm-confidence-calibration'
PROJECT = '/content/llm-confidence-calibration'
if not os.path.exists(f'{PROJECT}/src'):
    !git clone -q {REPO} {PROJECT}
%cd {PROJECT}
RESULTS = f'{PROJECT}/results'
# The repo ships the saved generations, so the stages below skip finished work and go
# straight to the analysis. Set FRESH = True to delete them and regenerate on the GPU.
FRESH = False
if FRESH:
    !rm -rf {RESULTS}/Qwen3.5-2B {RESULTS}/Qwen3.5-0.8B
!ls
""")

code("""
!pip install -q -U "transformers>=5.3" accelerate datasets scikit-learn
import transformers, torch
print('transformers', transformers.__version__, '| torch', torch.__version__, '| GPU', torch.cuda.get_device_name(0))
""")

md("""
## 2. Settings
""")

code("""
MODELS = ['Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-0.8B']   # main model first
DATASETS = ['triviaqa', 'nq_open']
N = 1000          # questions per dataset
K = 10            # sampled answers per question
BATCH = 32        # lower to 16 if you see 'CUDA out of memory'
""")

md("""
## 3. Smoke test (about 1–3 minutes)
Check the printed answers: they should be short (a name, number or phrase), and some should be correct.
""")

code("""
!rm -rf /content/smoke
!python -m src.generate --model {MODELS[0]} --dataset triviaqa --n 8 --k 4 --out /content/smoke --batch_size 8
import json, glob
for path in glob.glob('/content/smoke/*/triviaqa/greedy.jsonl'):
    for line in open(path):
        r = json.loads(line)
        print(f"{'OK ' if r['correct'] else 'X  '} {r['question'][:70]!r:75} -> {r['pred']!r}   gold: {r['answers'][0]!r}")
for name in ['verbal_num', 'verbal_cat', 'ptrue']:
    for path in glob.glob(f'/content/smoke/*/triviaqa/{name}.jsonl'):
        print(name, [json.loads(l).get('raw', round(json.loads(l).get('conf', 0), 3)) for l in open(path)])
!cat /content/smoke/*/triviaqa/stats.jsonl
""")

md("""
## 4. Full run
""")

code("""
for ds in DATASETS:
    !python -m src.generate --model {MODELS[0]} --dataset {ds} --n {N} --k {K} --batch_size {BATCH} --out {RESULTS}
""")

code("""
for ds in DATASETS:
    !python -m src.generate --model {MODELS[1]} --dataset {ds} --n {N} --k {K} --batch_size {BATCH} --out {RESULTS}
""")

md("""
## 5. Meaning clusters (entailment model)
""")

code("""
import glob
for d in sorted(glob.glob(f'{RESULTS}/*/*/')):
    if os.path.exists(d + 'sample.jsonl'):
        !python -m src.nli --dir {d}
""")

md("""
## 6. Analysis: tables and figures
""")

code("""
!python -m src.analyze --results {RESULTS}
""")

code("""
from IPython.display import Image, display
for f in sorted(glob.glob(f'{RESULTS}/analysis/*/*.png')):
    print(f); display(Image(f, width=900))
""")

md("""
## 7. Download
""")

code("""
!cd {PROJECT} && zip -q -r /content/cs388_results.zip results
from google.colab import files
files.download('/content/cs388_results.zip')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", sys.argv[1])
