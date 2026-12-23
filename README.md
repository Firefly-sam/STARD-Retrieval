# When Do Similar Questions Help Retrieve Chinese Statutes?

CSC5051 Natural Language Processing · CUHK-Shenzhen · Fall 2026

Can previous legal questions help a dense retriever find relevant statutes? On a custom split of [STARD](https://aclanthology.org/2024.findings-emnlp.625/), transferring votes from the eight nearest training questions raised **Recall@10 from 55.10% to 62.53%**. The paired gain was **7.43 percentage points** (95% interval 5.28 to 9.72). Most of it came from questions whose target articles had already appeared in training labels.

## Results

All methods rank against a corpus of 55,348 Chinese statutory articles. The evaluation uses 308 questions from the official development set. Tuned models use seeds 42, 137 and 2026.

| Method | Recall@10 | Recall@50 | nDCG@10 |
|---|---:|---:|---:|
| BM25 | 41.06% | 56.78% | 0.3201 |
| Original BGE | 46.00% | 65.46% | 0.3628 |
| Tuned BGE | 55.10% | 75.38% | 0.4221 |
| Tuned BGE + BM25 | 56.69% | 75.38% | 0.4285 |
| Tuned BGE + global label frequencies | 58.15% | 77.44% | 0.4567 |
| Tuned BGE + shuffled labels | 57.73% | 76.91% | 0.4522 |
| Tuned BGE + article votes | 59.74% | 76.79% | 0.4707 |
| Tuned BGE + law votes | 60.05% | 78.08% | 0.4772 |
| **Tuned BGE + both votes** | **62.53%** | **79.31%** | **0.5087** |

The original encoder finds similar questions using cosine similarity. A softmax with temperature 0.05 weights each neighbor. Each neighbor splits its weight across cited articles and separately across the laws containing those articles. The final score adds 0.08 times the sum of the two square roots of vote mass to the fine-tuned text similarity. Validation selected the coefficient from 0.04, 0.08 and 0.16.

The gain was 12.76 points on 154 fully covered questions and 0.41 on 96 questions with no previously cited target. For the remaining 58 questions, the same ranking improved recall by 9.58 points on seen targets and 1.63 on unseen ones. These are exploratory comparisons. Baseline results were known before we developed the voting extension. Confidence intervals resample questions with the three models fixed. The benchmark measures agreement with annotations and does not establish legal correctness.

## Rebuild the paper table without a GPU

Run this from the repository root with Python 3.11.

```powershell
python report/rebuild.py
```

This prints the main table and within-question results from [saved numerical evidence](report/evidence.json) and writes `report/main_rows.tex`. No model or network access is required. This step regenerates the table from saved numbers. The next section covers training and scoring from the source data.

## Reproduce the experiments

The original environment was Windows x64 with an NVIDIA RTX 5060 Laptop GPU, PyTorch 2.10.0 (CUDA 12.8) and Transformers 4.57.6. Use a compatible NVIDIA driver and sufficient disk space for 12 checkpoints and their corpus caches. Create the environment once in Anaconda PowerShell.

```powershell
conda create -n stard --file conda-win-64.lock.txt
conda run -n stard python -m pip install -r requirements-win-64.lock.txt
```

Run the full pipeline in that environment.

```powershell
conda run --no-capture-output -n stard python reproduce.py
```

- `reproduce.py --check` fetches and verifies the inputs, recreates the split, and checks the 47 reviewed pairs and matched sampling without training. Supply `--local PATH` to use a pre-existing snapshot with the same `raw/` and `models/` layout.
- `prepare_data.py` separates 1,049 training questions and 185 validation questions, with one duplicate excluded. It records the four cross-split review decisions.
- `evaluate_baselines.py`, `run_stage5.py` and `run_final_test.py` run the lexical and dense baselines and four training conditions. Each seed has 526 parameter updates per training condition. Voting uses the random-negative baseline checkpoints.
- `experiment_query_memory.py` selects the vote weight on validation and measures the gain on the held-out questions. `check_query_memory_controls.py` tests rank fusion, label frequency and the article-disjoint five-fold split.
- Raw scores and paired intervals appear in `results/query_memory/`. The final step checks the saved rankings and writes a new table and evidence to `results/recomputed/`. Software and hardware differences can affect exact rankings.

After training, try a free-text query.

```powershell
conda run -n stard python search_with_query_memory.py "公共走廊安装抽烟管道，造成空气污染，可以要求拆掉吗？" --top-k 3
```

## Data, credits and disclosure

[STARD](https://github.com/oneal2000/STARD/tree/bae10e1f358685446c3af4b15e7b94724f83bc9e) and [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) are fetched from pinned revisions. [Source hashes](inputs/sources.json) verify downloaded files. The [upstream MIT license](inputs/STARD-LICENSE) accompanies the STARD-derived material. The repository includes reviewed paraphrases and negative examples for the matched training study. Only original training questions and labels enter the voting index.

This project was developed for CSC5051. ChatGPT and Codex assisted with planning, code, experiments, synthetic examples, analysis and writing. Human review informed duplicate adjudication and example selection.
