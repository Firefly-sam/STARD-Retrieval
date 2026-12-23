"""Evaluate all frozen stage-five checkpoints and retrieval baselines on final test queries."""

import argparse
import json
import math
import statistics
import subprocess
import sys

import numpy as np

from evaluate_baselines import ROOT, bge_scores, bm25_scores, evaluate, load_data, sha256
from gpu_smoke import MODEL_DIR, WEIGHTS_SHA256
from prepare_data import write_json

STAGE5 = ROOT / "results" / "stage5"
OUTPUT = STAGE5 / "final_test"
SEEDS = (42, 137, 2026)
ARMS = ("baseline", "positive", "source", "negative")
METRICS = ("Recall@10", "Recall@50", "nDCG@10")
JOBS = ("bm25", "original-bge", *(f"{arm}-seed{seed}" for seed in SEEDS for arm in ARMS))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_protocol():
    frozen_path = STAGE5 / "frozen_config.json"
    frozen = read(frozen_path)
    validation = read(STAGE5 / "validation_summary.json")
    if validation["frozen_config_sha256"] != sha256(frozen_path) or len(validation["runs"]) != 12:
        raise ValueError("Incomplete or inconsistent stage-five validation")
    for name, digest in frozen["code_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Frozen training/evaluation code changed: {name}")
    for name, digest in frozen["dependencies_sha256"].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f"Dependency lock changed: {name}")
    if (frozen["seeds"] != list(SEEDS) or frozen["arms"] != list(ARMS)
            or frozen["evaluation_split"] != "validation"
            or sha256(ROOT / "splits.json") != frozen["splits_sha256"]):
        raise ValueError("Frozen seed, arm or split differs from final test protocol")
    weights = {"original-bge": sha256(MODEL_DIR / "model.safetensors")}
    if weights["original-bge"] != WEIGHTS_SHA256:
        raise ValueError("Unexpected original model weights")
    for job in JOBS[2:]:
        training = read(STAGE5 / job / "training.json")
        weights[job] = sha256(STAGE5 / job / "checkpoint" / "model.safetensors")
        if (weights[job] != training["checkpoint_sha256"]
                or training["config"]["synthesis_pairs_sha256"] != frozen["manifest_sha256"]
                or training["update_count"] != 526):
            raise ValueError(f"Checkpoint provenance mismatch: {job}")
    protocol = {
        "split": "test", "jobs": list(JOBS), "seeds": list(SEEDS), "arms": list(ARMS),
        "frozen_config_sha256": sha256(frozen_path),
        "validation_summary_sha256": sha256(STAGE5 / "validation_summary.json"),
        "evaluation_script_sha256": sha256(ROOT / "run_final_test.py"),
        "weights_sha256": weights, "splits_sha256": frozen["splits_sha256"],
        "corpus_sha256": frozen["corpus_sha256"],
        "primary_comparison": "negative minus source Recall@10, paired by seed",
    }
    path = OUTPUT / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Final test protocol changed after its first execution")
    write_json(path, protocol)
    return protocol


def test_data(protocol):
    # Reuse snapshot and corpus checks, then select the officially reserved dev queries.
    corpus, _, ids, corpus_hash, _, splits_hash = load_data("validation")
    split = read(ROOT / "splits.json")
    test_ids = set(split["test"])
    if (test_ids & set(split["train"] + split["validation"] + split["excluded_test_overlap"])
            or len(test_ids) != read(ROOT / "data_audit.json")["counts"]["test"]
            or corpus_hash != protocol["corpus_sha256"] or splits_hash != protocol["splits_sha256"]):
        raise ValueError("Test partition or snapshot changed")
    queries = sorted(
        (q for q in read(ROOT / "raw" / "data" / "queries.json") if q["query_id"] in test_ids),
        key=lambda q: q["query_id"],
    )
    if len(queries) != len(test_ids) or len(test_ids) != 308:
        raise ValueError("Expected all 308 unique reserved test queries")
    for query in queries:
        if not query["match_id"] or not set(query["match_id"]) <= set(ids.tolist()):
            raise ValueError("Invalid test relevance labels")
    return corpus, queries, ids, corpus_hash


def verify_result(job, protocol, corpus, queries):
    path = OUTPUT / job
    report = read(path / "metrics.json")
    ranking = read(path / "rankings.json")
    gold = {q["query_id"]: set(q["match_id"]) for q in queries}
    articles = {a["id"] for a in corpus}
    if (report["protocol_sha256"] != sha256(OUTPUT / "protocol.json")
            or report["split"] != "test" or report["job"] != job
            or report["query_count"] != len(gold) or report["candidate_count"] != len(articles)
            or len(ranking) != len(gold) or {r["query_id"] for r in ranking} != gold.keys()):
        raise ValueError(f"Inconsistent test result: {job}")
    if job != "bm25" and report["config"]["model_files_sha256"]["model.safetensors"] != protocol["weights_sha256"][job]:
        raise ValueError(f"Unexpected evaluated weights: {job}")
    discounts = [1 / math.log2(i + 2) for i in range(10)]
    for row in ranking:
        top, labels = row["top_50_article_ids"], gold[row["query_id"]]
        if len(top) != len(set(top)) or len(top) != 50 or not set(top) <= articles:
            raise ValueError("Invalid full-corpus ranking")
        values = (len(set(top[:10]) & labels) / len(labels), len(set(top) & labels) / len(labels),
                  sum(d for aid, d in zip(top[:10], discounts, strict=True) if aid in labels)
                  / sum(discounts[:len(labels)]))
        if any(not math.isclose(row[key], value) for key, value in zip(METRICS, values, strict=True)):
            raise ValueError("Saved per-query metrics differ from retrieval")
    if any(not math.isclose(report["metrics"][key], statistics.mean(r[key] for r in ranking)) for key in METRICS):
        raise ValueError("Aggregate metrics do not match saved rankings")
    return report, ranking


def evaluate_job(job):
    protocol = read(OUTPUT / "protocol.json")
    corpus, queries, ids, corpus_hash = test_data(protocol)
    path = OUTPUT / job
    if (path / "metrics.json").exists():
        verify_result(job, protocol, corpus, queries)
        print(f"Verified completed test evaluation {job}", flush=True)
        return
    path.mkdir(parents=True, exist_ok=True)
    texts = [a["content"].strip() for a in corpus]
    questions = [q["问题"].strip() for q in queries]
    if job == "bm25":
        scores, config = bm25_scores(texts, questions, path)
    else:
        cache_dir = ROOT / "results" / "stage2" if job == "original-bge" else STAGE5 / job
        model_dir = None if job == "original-bge" else STAGE5 / job / "checkpoint"
        scores, config = bge_scores(texts, questions, corpus_hash, cache_dir, False, model_dir=model_dir)
    names = {a["id"]: a["name"] for a in corpus}
    rows, failures = [], []
    for query, score in zip(queries, scores, strict=True):
        top, ranks, metrics = evaluate(score, ids, set(query["match_id"]))
        row = {"query_id": query["query_id"], "top_50_article_ids": top, "gold_ranks": ranks, **metrics}
        rows.append(row)
        if metrics["Recall@10"] < 1:
            failures.append({
                **row, "query": query["问题"],
                "missing_at_10": [{"id": key, "name": names[key], "rank": rank}
                                  for key, rank in ranks.items() if rank > 10],
                "top_10_names": [names[key] for key in top[:10]],
            })
    report = {
        "job": job, "split": "test", "protocol_sha256": sha256(OUTPUT / "protocol.json"),
        "query_count": len(queries), "candidate_count": len(corpus), "config": config,
        "metrics": {key: statistics.mean(r[key] for r in rows) for key in METRICS},
    }
    write_json(path / "rankings.json", rows)
    write_json(path / "failures.json", failures)
    write_json(path / "metrics.json", report)
    verify_result(job, protocol, corpus, queries)
    print(job, report["metrics"], flush=True)


def summarize(protocol):
    corpus, queries, _, _ = test_data(protocol)
    reports, ranked = {}, {}
    for job in JOBS:
        reports[job], ranked[job] = verify_result(job, protocol, corpus, queries)
    paired = []
    for seed in SEEDS:
        scores = {arm: reports[f"{arm}-seed{seed}"]["metrics"]["Recall@10"] for arm in ARMS}
        paired.append({
            "seed": seed,
            "negative_minus_source_pp": 100 * (scores["negative"] - scores["source"]),
            "source_minus_baseline_pp": 100 * (scores["source"] - scores["baseline"]),
            "negative_minus_baseline_pp": 100 * (scores["negative"] - scores["baseline"]),
            "negative_minus_positive_pp": 100 * (scores["negative"] - scores["positive"]),
        })
    averages = {
        arm: {key: {"mean": statistics.mean(reports[f"{arm}-seed{s}"]["metrics"][key] for s in SEEDS),
                    "sample_stdev": statistics.stdev(reports[f"{arm}-seed{s}"]["metrics"][key] for s in SEEDS)}
              for key in METRICS}
        for arm in ARMS
    }
    # Compare identical query IDs, averaging the three model seeds for each query.
    query_rows = []
    by_query = {job: {row["query_id"]: row for row in rows} for job, rows in ranked.items()}
    for query in queries:
        qid = query["query_id"]
        recalls = {arm: statistics.mean(by_query[f"{arm}-seed{s}"][qid]["Recall@10"] for s in SEEDS)
                   for arm in ARMS}
        query_rows.append({"query_id": qid, "query": query["问题"], **recalls,
                           "negative_minus_source_pp": 100 * (recalls["negative"] - recalls["source"]),
                           "source_minus_baseline_pp": 100 * (recalls["source"] - recalls["baseline"])})
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(queries), size=(20000, len(queries)))
    intervals = {}
    for key in ("negative_minus_source_pp", "source_minus_baseline_pp"):
        values = np.array([row[key] for row in query_rows])
        intervals[key] = {
            "mean_pp": float(values.mean()),
            "query_bootstrap_95_interval_pp": np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist(),
        }
    summary = {
        "split": "test", "query_count": len(queries), "candidate_count": len(corpus),
        "protocol_sha256": sha256(OUTPUT / "protocol.json"),
        "retrieval_baselines": {job: reports[job]["metrics"] for job in JOBS[:2]},
        "across_seed_metrics": averages,
        "per_seed_metrics": {job: reports[job]["metrics"] for job in JOBS[2:]},
        "paired_recall_at_10_deltas": paired,
        "paired_query_comparisons": intervals,
        "bootstrap": {"seed": 42, "replicates": 20000,
                      "scope": "resample test queries conditional on the fixed three trained seeds"},
    }
    write_json(OUTPUT / "query_comparisons.json", query_rows)
    write_json(OUTPUT / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", choices=JOBS)
    args = parser.parse_args()
    if args.job:
        evaluate_job(args.job)
    else:
        if sys.prefix.casefold().split("\\")[-1] != "stard":
            raise RuntimeError("Use the stard Python environment")
        protocol = verify_protocol()
        for job in JOBS:
            subprocess.run([sys.executable, "-B", "-u", str(ROOT / "run_final_test.py"), "--job", job],
                           cwd=ROOT, check=True)
        summarize(protocol)
