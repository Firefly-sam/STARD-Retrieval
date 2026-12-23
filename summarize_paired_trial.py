"""Verify and summarize the three-seed stage-four comparison."""

import argparse
import math
import statistics

from build_synthesis_pilot import PILOT, read_json
from evaluate_baselines import load_data, sha256
from mine_negatives import OUTPUT as STAGE3
from prepare_data import write_json

SEEDS = (42, 137, 2026)
ARMS = ("baseline", "positive", "negative")
METRICS = ("Recall@10", "Recall@50", "nDCG@10")
SYNTHESIS_FIELDS = {"synthesis_arm", "synthesis_pair_count", "synthesis_pairs_sha256"}


def inspect_run(path, seed, arm, manifest_hash, manifest, gold, articles):
    training = read_json(path / "training.json")
    config = training["config"]
    report = read_json(path / "bge_metrics.json")
    ranking = read_json(path / "bge_rankings.json")
    steps = read_json(path / "steps.json")
    if (config["seed"] != seed or config["mode"] != "random"
            or config["learning_rate"] != 1e-5 or config["epochs"] != 2
            or len(steps) != training["update_count"] or len(steps) != 526
            or sum(step["query_count"] for step in steps) != 2098
            or sum(step["mined_negatives"] for step in steps) != 0
            or sum(step["tokens"] for step in steps) != training["tokens"]):
        raise ValueError(f"Training budget differs: {path}")
    if arm != "baseline" or seed == 42:
        if (config["synthesis_arm"] != arm or config["synthesis_pairs_sha256"] != manifest_hash
                or config["synthesis_pair_count"] != manifest["pair_count"]):
            raise ValueError(f"Incorrect synthesis cohort or arm: {path}")
    replacements = manifest["pair_count"] * config["epochs"]
    exposures = {
        "synthetic_inputs": replacements if arm in {"positive", "negative"} else 0,
        "source_inputs": replacements if arm == "source" else 0,
    }
    for name, expected in exposures.items():
        if training.get(name, 0) != expected or sum(step.get(name, 0) for step in steps) != expected:
            raise ValueError(f"Incorrect {name} exposure count: {path}")
    if (report["split"] != "validation" or report["candidate_count"] != len(articles)
            or report["query_count"] != len(gold) or len(ranking) != len(gold)
            or {row["query_id"] for row in ranking} != gold.keys()
            or any(obj[key] != manifest[key] for obj in (config, report)
                   for key in ("dataset_commit", "splits_sha256", "corpus_sha256"))
            or sha256(path / "checkpoint" / "model.safetensors") != training["checkpoint_sha256"]
            or training["checkpoint_sha256"] != report["config"]["model_files_sha256"]["model.safetensors"]):
        raise ValueError(f"Invalid validation or checkpoint provenance: {path}")

    values = {key: [] for key in METRICS}
    discounts = [1 / math.log2(rank + 1) for rank in range(1, 11)]
    for row in ranking:
        top = row["top_50_article_ids"]
        labels = gold[row["query_id"]]
        if len(top) != 50 or len(set(top)) != 50 or not set(top) <= articles:
            raise ValueError(f"Invalid ranking: {path}, query {row['query_id']}")
        values["Recall@10"].append(len(labels.intersection(top[:10])) / len(labels))
        values["Recall@50"].append(len(labels.intersection(top)) / len(labels))
        gain = sum(d for article, d in zip(top[:10], discounts, strict=True) if article in labels)
        values["nDCG@10"].append(gain / sum(discounts[:len(labels)]))
    metrics = {key: statistics.mean(samples) for key, samples in values.items()}
    if any(not math.isclose(value, report["metrics"][key]) for key, value in metrics.items()):
        raise ValueError(f"Stored metrics do not match validation ranking: {path}")
    comparable = {key: value for key, value in config.items() if key not in SYNTHESIS_FIELDS}
    comparable.setdefault("target_mined_negatives_per_query", 0)
    run = {
        "seed": seed, "arm": arm, "run_directory": path.relative_to(PILOT.parent).as_posix(),
        "metrics": metrics, "synthetic_inputs": exposures["synthetic_inputs"],
        "tokens": training["tokens"], "train_seconds": training["train_seconds"],
    }
    if arm == "source":
        run["source_inputs"] = exposures["source_inputs"]
    return comparable, run


def describe(values):
    return {"mean": statistics.mean(values), "sample_stdev": statistics.stdev(values)}


def main(include_source):
    arms = (*ARMS, "source") if include_source else ARMS
    manifest_path = PILOT / "paired_training_manifest.json"
    manifest = read_json(manifest_path)
    manifest_hash = sha256(manifest_path)
    _, queries, ids, corpus_hash, commit, split_hash = load_data("validation")
    if (manifest["corpus_sha256"], manifest["dataset_commit"], manifest["splits_sha256"]) != (
        corpus_hash, commit, split_hash
    ):
        raise ValueError("Paired manifest does not match the validation snapshot")
    gold = {row["query_id"]: set(row["match_id"]) for row in queries}
    articles = set(ids.tolist())
    runs = []
    paired = []
    for seed in SEEDS:
        comparable = {}
        scores = {}
        for arm in arms:
            path = (STAGE3 / f"random-1e-5-seed{seed}"
                    if arm == "baseline" and seed != 42 else PILOT / f"trial-{arm}-seed{seed}")
            comparable[arm], run = inspect_run(path, seed, arm, manifest_hash, manifest, gold, articles)
            runs.append(run)
            scores[arm] = run["metrics"]["Recall@10"]
        if any(comparable["baseline"] != comparable[arm] for arm in arms):
            raise ValueError(f"Reused baseline configuration differs for seed {seed}")
        paired.append({
            "seed": seed,
            "positive_minus_baseline_pp": 100 * (scores["positive"] - scores["baseline"]),
            "negative_minus_baseline_pp": 100 * (scores["negative"] - scores["baseline"]),
            "negative_minus_positive_pp": 100 * (scores["negative"] - scores["positive"]),
        })
        if include_source:
            paired[-1].update(
                source_minus_baseline_pp=100 * (scores["source"] - scores["baseline"]),
                negative_minus_source_pp=100 * (scores["negative"] - scores["source"]),
            )

    summary = {
        "synthesis_pairs_sha256": manifest_hash, "pair_count": manifest["pair_count"],
        "split": "validation", "query_count": len(gold), "candidate_count": len(articles),
        "runs": runs,
        "across_seed_metrics": {
            arm: {key: describe([run["metrics"][key] for run in runs if run["arm"] == arm])
                  for key in METRICS}
            for arm in arms
        },
        "paired_recall_at_10_deltas": paired,
        "across_seed_deltas_pp": {
            key: describe([row[key] for row in paired]) for key in paired[0] if key != "seed"
        },
    }
    name = "paired_source_control_summary.json" if include_source else "paired_trial_three_seed_summary.json"
    write_json(PILOT / name, summary)
    for row in paired:
        print(row)
    print(summary["across_seed_metrics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-source", action="store_true")
    main(parser.parse_args().include_source)
