"""Lexical fusion control and article-disjoint stress test for the query-memory experiment."""

import argparse
from collections import defaultdict
import math

import numpy as np

from evaluate_baselines import bge_scores, evaluate, load_data, sha256
from experiment_query_memory import OUT, SCALE_GRID, encode_questions, freeze, law_index, memory_features
from prepare_data import ROOT, write_json
from run_final_test import METRICS, SEEDS, STAGE5, read, test_data


def rrf(lexical, dense, weight):
    scores = defaultdict(float)
    for ranking, multiplier in ((dense, 1.0), (lexical, weight)):
        for rank, article in enumerate(ranking, 1):
            scores[article] += multiplier / (60 + rank)
    return sorted(scores, key=lambda a: (-scores[a], a))[:50]


def top_metrics(top, labels):
    hits = [index for index, a in enumerate(top, 1) if a in labels]
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(10, len(labels)) + 1))
    return [sum(i <= 10 for i in hits) / len(labels), len(hits) / len(labels),
            sum(1 / math.log2(i + 1) for i in hits if i <= 10) / ideal]


def lexical_control(split):
    selected_path = OUT / "rrf_selection.json"
    weights = (0.25, 0.5, 1.0) if split == "validation" else (read(selected_path)["weight"],)
    questions = read(OUT / f"{split}_queries.json")
    scale = read(OUT / "selection.json")["scale"]
    lexical = (ROOT / "results/stage2/bm25_rankings.json" if split == "validation"
               else STAGE5 / "final_test/bm25/rankings.json")
    sparse = {r["query_id"]: r["top_50_article_ids"] for r in read(lexical)}
    results = defaultdict(list)
    for seed in SEEDS:
        path = (STAGE5 / f"baseline-seed{seed}/bge_rankings.json" if split == "validation"
                else STAGE5 / f"final_test/baseline-seed{seed}/rankings.json")
        dense = {r["query_id"]: r["top_50_article_ids"] for r in read(path)}
        for weight in weights:
            values = []
            for q in questions:
                qid = q["query_id"]
                top = rrf(sparse[qid], dense[qid], weight)
                values.append(top_metrics(top, set(q["gold"])))
            results[weight].append(values)
    means = {w: dict(zip(METRICS, np.mean(v, axis=(0, 1)).tolist())) for w, v in results.items()}
    weight = max(weights, key=lambda w: means[w]["Recall@10"])
    if split == "validation":
        freeze(selected_path, {"weight": weight, "grid": list(weights), "k": 60,
                               "input_depth": 50, "metric": "mean validation Recall@10"})
    memory = np.array([[q["runs"][str(s)][f"combined@{scale}"]["Recall@10"] for q in questions]
                       for s in SEEDS])
    diff = (memory - np.asarray(results[weight])[:, :, 0]).mean(axis=0)
    draws = np.random.default_rng(42).integers(len(diff), size=(20000, len(diff)))
    result = {"split": split, "weight": weight, "means": means, "memory_minus_rrf": diff.mean().item(),
              "ci95": np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist()}
    write_json(OUT / f"{split}_rrf.json", result)
    print(split, result, flush=True)


def article_disjoint_folds(train):
    parents = list(range(len(train)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owner = {}
    for i, q in enumerate(train):
        for article in q["match_id"]:
            parents[root(i)] = root(owner.setdefault(article, i))
    groups = defaultdict(list)
    for i in range(len(train)):
        groups[root(i)].append(i)
    components = list(groups.values())
    np.random.default_rng(42).shuffle(components)
    folds = [[] for _ in range(5)]
    for group in sorted(components, key=len, reverse=True):
        min(folds, key=len).extend(group)
    return folds, components


def global_prior(train, ids, laws):
    articles = np.zeros(len(ids))
    acts = np.zeros(laws.max() + 1)
    for q in train:
        docs = np.searchsorted(ids, sorted(set(q["match_id"])))
        titles = np.unique(laws[docs])
        articles[docs] += 1 / len(docs)
        acts[titles] += 1 / len(titles)
    return np.asarray(np.sqrt(articles / len(train)) + np.sqrt(acts[laws] / len(train)), dtype=np.float32)


def popularity_control(split):
    corpus, train, ids, digest, _, _ = load_data("train")
    prior = global_prior(train, ids, law_index(corpus))
    selection = OUT / "popularity_selection.json"
    if split == "validation":
        _, qs, _, _, _, _ = load_data("validation")
        scales = SCALE_GRID
    else:
        _, qs, _, _ = test_data(read(STAGE5 / "frozen_config.json"))
        scales = [read(selection)["scale"]]
    saved = read(OUT / f"{split}_queries.json")
    if [r["query_id"] for r in saved] != [r["query_id"] for r in qs]:
        raise ValueError("Unaligned query metrics")
    measured = defaultdict(list)
    for seed in SEEDS:
        directory = STAGE5 / f"baseline-seed{seed}"
        scores, _ = bge_scores([a["content"].strip() for a in corpus], [q["问题"].strip() for q in qs],
                               digest, directory, False, model_dir=directory / "checkpoint")
        for base, q in zip(scores, qs, strict=True):
            for scale in scales:
                measured[scale].append(evaluate(base + scale * prior, ids, set(q["match_id"]))[2])
    means = {scale: {m: float(np.mean([r[m] for r in values])) for m in METRICS}
             for scale, values in measured.items()}
    chosen = max(scales, key=lambda v: means[v]["Recall@10"])
    if split == "validation":
        freeze(selection, {"scale": chosen, "grid": list(scales), "metric": "mean validation Recall@10"})
    name = "combined@" + str(read(OUT / "selection.json")["scale"])
    memory = np.array([[r["runs"][str(s)][name]["Recall@10"] for r in saved] for s in SEEDS])
    diff = (memory - np.array([r["Recall@10"] for r in measured[chosen]]).reshape(memory.shape)).mean(axis=0)
    draws = np.random.default_rng(42).integers(len(diff), size=(20000, len(diff)))
    summary = {"split": split, "chosen": chosen, "means": means, "memory_minus_popularity": float(diff.mean()),
               "ci95": np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist(),
               "scope": "additional frequency control after first exploratory memory evaluation"}
    write_json(OUT / f"{split}_popularity.json", summary)
    print(split, summary, flush=True)


def stress():
    corpus, train, ids, digest, _, _ = load_data("train")
    scale = read(OUT / "selection.json")["scale"]
    folds, components = article_disjoint_folds(train)
    fold_by_q = {i: f for f, indices in enumerate(folds) for i in indices}
    all_indices = set(range(len(train)))
    banks = [sorted(all_indices - set(fold)) for fold in folds]
    labels = [set(q["match_id"]) for q in train]
    for fold, bank in zip(folds, banks, strict=True):
        if set.union(*(labels[i] for i in fold)) & set.union(*(labels[i] for i in bank)):
            raise ValueError("Overlapping gold article across stress-test partitions")
    texts = [q["问题"].strip() for q in train]
    vectors = encode_questions(texts)
    sims = vectors @ vectors.T
    laws = law_index(corpus)
    priors = [global_prior([train[j] for j in bank], ids, laws) for bank in banks]
    dense, _ = bge_scores([a["content"].strip() for a in corpus], texts, digest,
                          ROOT / "results/stage2", False)
    rows = []
    for i, base in enumerate(dense):
        fold = fold_by_q[i]
        bank = banks[fold]
        features, _ = memory_features([train[j] for j in bank], sims[i, bank], ids, laws,
                                      np.random.default_rng(2026).permutation(len(bank)))
        scores = {"base": base, **{k: base + scale * v for k, v in features.items()}}
        scores["global_prior"] = base + scale * priors[fold]
        rows.append({"query_id": train[i]["query_id"], "fold": fold,
                     "metrics": {k: evaluate(v, ids, labels[i])[2] for k, v in scores.items()}})
    means = {name: {m: float(np.mean([r["metrics"][name][m] for r in rows])) for m in METRICS}
             for name in rows[0]["metrics"]}
    # Resample whole connected components, then compute the query-weighted effect.
    component_sizes = np.array([len(c) for c in components])
    intervals = {}
    for name in ("law", "combined"):
        sums = np.array([sum(rows[i]["metrics"][name]["Recall@10"] -
                             rows[i]["metrics"]["base"]["Recall@10"] for i in c) for c in components])
        rng = np.random.default_rng(42)
        bootstrap = []
        for _ in range(20):
            sample = rng.integers(len(components), size=(1000, len(components)))
            bootstrap.extend(sums[sample].sum(axis=1) / component_sizes[sample].sum(axis=1))
        intervals[name] = np.quantile(bootstrap, [.025, .975]).tolist()
    result = {"model": "frozen original BGE, no STARD fine-tuning", "query_count": len(train),
              "fold_sizes": [len(fold) for fold in folds], "components": len(components),
              "max_component_size": int(component_sizes.max()), "scale": scale, "means": means,
              "recall10_delta_vs_base_cluster_ci95": intervals,
              "selection_sha256": sha256(OUT / "selection.json"), "rows": rows}
    write_json(OUT / "article_disjoint.json", result)
    print("stress", means, intervals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validation", "test", "stress", "prior-validation", "prior-test"))
    args = parser.parse_args()
    if args.mode == "stress":
        stress()
    elif args.mode.startswith("prior-"):
        popularity_control(args.mode.split("-")[1])
    else:
        lexical_control(args.mode)
