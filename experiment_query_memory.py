"""Score all STARD articles using a dense retriever and training-question neighbours."""

import argparse
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from evaluate_baselines import bge_scores, evaluate, load_data, sha256
from gpu_smoke import MODEL_DIR, WEIGHTS_SHA256
from prepare_data import ROOT, write_json
from run_final_test import METRICS, SEEDS, STAGE5, read, test_data


OUT = ROOT / "results/query_memory"
SCALE_GRID = (0.04, 0.08, 0.16)
K = 8
TEMPERATURE = 0.05
NUMBER = "[零〇一二三四五六七八九十百千万两0-9]+"
ARTICLE = re.compile(f"第{NUMBER}条(?:之{NUMBER})?$")


def encode_questions(texts):
    """Symmetric question-to-question cosine, no passage-retrieval prefix."""
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True, attn_implementation="sdpa"
    ).cuda().eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            batch = tokenizer(texts[start:start + 64], padding=True, truncation=True,
                              max_length=512, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                cls = model(**batch).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(cls.float(), dim=1).cpu().numpy())
    return np.concatenate(vectors)


def law_index(corpus):
    if any(ARTICLE.search(a["name"]) is None for a in corpus):
        raise ValueError("Unrecognized article title")
    names = [ARTICLE.sub("", a["name"]) for a in corpus]
    _, index = np.unique(names, return_inverse=True)
    return index


def memory_features(train, scores, ids, laws, permutation):
    neighbours = np.argsort(-scores, kind="stable")[:K]
    weights = np.exp((scores[neighbours] - scores[neighbours[0]]) / TEMPERATURE)
    weights /= weights.sum()

    def vote(indices):
        article_vote = np.zeros(len(ids), dtype=np.float32)
        law_vote = np.zeros(laws.max() + 1, dtype=np.float32)
        for row_index, weight in zip(indices, weights, strict=True):
            docs = np.searchsorted(ids, sorted(set(train[row_index]["match_id"])))
            acts = np.unique(laws[docs])
            article_vote[docs] += weight / len(docs)
            law_vote[acts] += weight / len(acts)
        return np.sqrt(article_vote), np.sqrt(law_vote)[laws]

    articles, acts = vote(neighbours)
    shuffled_articles, shuffled_acts = vote(permutation[neighbours])
    return {"article": articles, "law": acts, "combined": articles + acts,
            "shuffled": shuffled_articles + shuffled_acts}, neighbours


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Existing protocol differs: {path}")
    write_json(path, value)


def run(split):
    if Path(sys.prefix).name.lower() != "stard":
        raise RuntimeError("Use the stard conda environment")
    frozen = read(STAGE5 / "frozen_config.json")
    corpus, train, ids, corpus_hash, _, splits_hash = load_data("train")
    if sha256(MODEL_DIR / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Unexpected question encoder")
    if corpus_hash != frozen["corpus_sha256"] or splits_hash != frozen["splits_sha256"]:
        raise ValueError("Training data changed")
    protocol = {
        "script_sha256": sha256(Path(__file__)), "split_sha256": splits_hash,
        "corpus_sha256": corpus_hash, "question_encoder_sha256": WEIGHTS_SHA256,
        "memory_query_ids": [q["query_id"] for q in train], "seeds": list(SEEDS),
        "dense_weights_sha256": {str(s): sha256(STAGE5 / f"baseline-seed{s}/checkpoint/model.safetensors")
                                 for s in SEEDS},
        "k": K, "temperature": TEMPERATURE, "scale_grid": list(SCALE_GRID),
        "primary": "combined minus frozen supervised baseline, macro Recall@10",
        "selection": "maximize three-seed validation mean Recall@10 for combined; ties prefer smaller scale; all ablations use its scale",
        "other_comparisons": "article-only, law-only, fixed shuffled training labels, previous reviewed-negative rewrite arm",
        "bootstrap": "20000 query resamples after averaging fixed seeds, RNG 42",
        "scope": "exploratory extension after original stage-five test results were known",
    }
    freeze(OUT / "design.json", protocol)
    if split == "test":
        selection = read(OUT / "selection.json")
        if selection["design_sha256"] != sha256(OUT / "design.json") or selection["validation_sha256"] != sha256(OUT / "validation.json"):
            raise ValueError("Validation selection changed")
        scales = [selection["scale"]]
        corpus, queries, ids, _ = test_data(frozen)
    else:
        _, queries, _, _, _, _ = load_data("validation")
        scales = SCALE_GRID
    if {q["query_id"] for q in queries} & set(protocol["memory_query_ids"]):
        raise ValueError("Evaluation questions in memory")
    laws = law_index(corpus)
    texts = [q["问题"].strip() for q in queries]
    question_vectors = encode_questions([q["问题"].strip() for q in train])
    similarities = encode_questions(texts) @ question_vectors.T
    permutation = np.random.default_rng(2026).permutation(len(train))
    train_articles = set().union(*(set(q["match_id"]) for q in train))
    rows = []
    for i, query in enumerate(queries):
        gold = set(query["match_id"])
        neighbours = np.argsort(-similarities[i], kind="stable")[:K]
        rows.append(dict(query_id=query["query_id"], gold=sorted(gold),
                         seen_gold_count=len(gold & train_articles),
                         neighbour_query_ids=[train[j]["query_id"] for j in neighbours],
                         max_question_cosine=float(similarities[i, neighbours[0]]), runs={}))

    for seed in SEEDS:
        directory = STAGE5 / f"baseline-seed{seed}"
        if protocol["dense_weights_sha256"][str(seed)] != read(directory / "training.json")["checkpoint_sha256"]:
            raise ValueError("Unexpected supervised model")
        saved_path = (directory / "bge_rankings.json" if split == "validation"
                      else STAGE5 / f"final_test/baseline-seed{seed}/rankings.json")
        saved = {r["query_id"]: r for r in read(saved_path)}
        scores, _ = bge_scores([a["content"].strip() for a in corpus], texts, corpus_hash,
                               directory, False, model_dir=directory / "checkpoint")
        for i, (row, dense) in enumerate(zip(rows, scores, strict=True)):
            top, _, metrics = evaluate(dense, ids, set(row["gold"]))
            if top != saved[row["query_id"]]["top_50_article_ids"]:
                raise ValueError("Dense baseline failed exact Top-50 replay")
            runs = row["runs"][str(seed)] = {"baseline": metrics}
            features, _ = memory_features(train, similarities[i], ids, laws, permutation)
            for scale in scales:
                for channel, feature in features.items():
                    top, _, metrics = evaluate(dense + scale * feature, ids, set(row["gold"]))
                    runs[f"{channel}@{scale}"] = metrics
                    if split == "test" and channel == "combined":
                        runs["combined_top50"] = top
        print(split, "completed seed", seed, flush=True)
    names = [key for key in rows[0]["runs"][str(SEEDS[0])] if key != "combined_top50"]
    means = {name: {metric: np.mean([[r["runs"][str(s)][name][metric] for r in rows]
                                      for s in SEEDS]).item() for metric in METRICS} for name in names}
    if split == "validation":
        scale = max(scales, key=lambda v: means[f"combined@{v}"]["Recall@10"])
    else:
        scale = scales[0]
    main = f"combined@{scale}"
    def per_query(name, metric):
        return np.array([np.mean([r["runs"][str(s)][name][metric] for s in SEEDS]) for r in rows])

    group = np.array([r["seen_gold_count"] for r in rows])
    sizes = np.array([len(r["gold"]) for r in rows])
    groups = {"all": np.ones(len(rows), dtype=bool), "all_gold_seen": group == sizes,
              "mixed_gold": (group > 0) & (group < sizes), "no_gold_seen": group == 0}
    comparisons = {}
    def compare(other, metric, mask):
        first = per_query(main, metric)[mask]
        second = other[mask]
        diff = first - second
        draws = np.random.default_rng(42).integers(len(diff), size=(20000, len(diff)))
        return {"queries": len(diff), "main": first.mean().item(), "control": second.mean().item(),
                "delta": diff.mean().item(),
                "ci95": np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist(),
                "win_tie_loss": [int((diff > 1e-10).sum()), int((abs(diff) <= 1e-10).sum()),
                                 int((diff < -1e-10).sum())]}
    for group_name, mask in groups.items():
        if mask.any():
            comparisons[group_name] = {m: compare(per_query("baseline", m), m, mask) for m in METRICS}
    for other in ("article", "law", "shuffled"):
        comparisons[f"vs_{other}"] = compare(per_query(f"{other}@{scale}", "Recall@10"), "Recall@10", groups["all"])
    for arm in ("source", "negative"):
        prior = []
        for s in SEEDS:
            earlier = (STAGE5 / f"{arm}-seed{s}/bge_rankings.json" if split == "validation"
                       else STAGE5 / f"final_test/{arm}-seed{s}/rankings.json")
            previous = {r["query_id"]: r for r in read(earlier)}
            prior.append([previous[r["query_id"]]["Recall@10"] for r in rows])
        comparisons[f"vs_{arm}"] = compare(np.mean(prior, axis=0), "Recall@10", groups["all"])
    by_seed = {str(s): {name: np.mean([r["runs"][str(s)][name]["Recall@10"] for r in rows]).item()
                        for name in ("baseline", main)} for s in SEEDS}
    output = {"split": split, "design_sha256": sha256(OUT / "design.json"), "query_count": len(rows),
              "candidate_count": len(ids), "chosen_scale": scale, "means": means,
              "paired": comparisons, "recall10_by_seed": by_seed}
    write_json(OUT / f"{split}_queries.json", rows)
    write_json(OUT / f"{split}.json", output)
    if split == "validation":
        freeze(OUT / "selection.json", {"scale": scale, "design_sha256": output["design_sha256"],
                                       "validation_sha256": sha256(OUT / "validation.json")})
    print(split, scale, comparisons["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("validation", "test"))
    run(parser.parse_args().split)
