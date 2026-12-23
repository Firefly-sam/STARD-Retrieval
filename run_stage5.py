"""Run the frozen 47-query, four-arm comparison on the fixed validation set."""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from evaluate_baselines import load_data, sha256
from mine_negatives import text_key
from prepare_data import ROOT, write_json
from summarize_paired_trial import describe, inspect_run
from train_retriever import load_synthesis_pairs, retrieval_inputs, sample

OUTPUT = ROOT / "results" / "stage5"
MANIFEST = ROOT / "results" / "stage4" / "paired_training_manifest_47.json"
MANIFEST_HASH = "d6e70d3e56469760bc6ed40186462cb9f89dfdee4b46431cc48af2be9cea1d2f"
SEEDS = (42, 137, 2026)
ARMS = ("baseline", "positive", "source", "negative")
METRICS = ("Recall@10", "Recall@50", "nDCG@10")


def preflight():
    if Path(sys.prefix).name.casefold() != "stard":
        raise RuntimeError("Run with the stard environment Python")
    if sha256(MANIFEST) != MANIFEST_HASH:
        raise ValueError("The approved 47-query manifest has changed")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    corpus, queries, ids, corpus_hash, _, split_hash = load_data("train")
    texts = {row["id"]: row["content"].strip() for row in corpus}
    keys = {key: text_key(text) for key, text in texts.items()}
    positive = {row["query_id"]: {keys[key] for key in row["match_id"]} for row in queries}
    pairs = load_synthesis_pairs(MANIFEST, queries, texts, corpus_hash, split_hash)
    article_ids = ids.tolist()
    if len(pairs) != 47:
        raise ValueError("Expected 47 paired training queries")
    for seed in SEEDS:
        count = 0
        for epoch in range(2):
            ordered = queries.copy()
            random.Random(f"{seed}:order:{epoch}").shuffle(ordered)
            rng = random.Random(f"{seed}:negatives:{epoch}")
            for query in ordered:
                (_, pos, neg), _ = sample(
                    query, epoch, seed, rng, article_ids, keys, positive, ()
                )
                base, paraphrase, source, rewrite = (
                    retrieval_inputs(query, pos, neg, texts, pairs, arm) for arm in ARMS
                )
                if query["query_id"] in pairs:
                    if (base[1:] != paraphrase[1:] or base[0] == paraphrase[0]
                            or not base[:-1] == source[:-1] == rewrite[:-1]
                            or len({base[-1], source[-1], rewrite[-1]}) != 3):
                        raise ValueError("Unexpected differences between paired training arms")
                    count += 1
                elif not base == paraphrase == source == rewrite:
                    raise ValueError("An unpaired training query was modified")
        if count != 94:
            raise ValueError("Expected 94 matched replacements per intervention")
    code = ("run_stage5.py", "train_retriever.py", "evaluate_baselines.py",
            "prepare_data.py", "gpu_smoke.py", "mine_negatives.py", "summarize_paired_trial.py")
    config = {
        "protocol": "stard-stage5-four-arm-47-v1", "seeds": list(SEEDS), "arms": list(ARMS),
        "manifest_sha256": MANIFEST_HASH, "pair_count": 47,
        "splits_sha256": split_hash, "corpus_sha256": corpus_hash,
        "epochs": 2, "learning_rate": 1e-5, "batch_queries": 4,
        "negatives_per_query": 4, "max_length": 512, "temperature": 0.05,
        "updates_per_run": 526, "intervention_replacements_per_run": 94,
        "primary_comparison": "negative minus source, paired by seed",
        "primary_metric": "Recall@10", "evaluation_split": "validation",
        "code_sha256": {name: sha256(ROOT / name) for name in code},
        "dependencies_sha256": {
            name: sha256(ROOT / name)
            for name in ("requirements-win-64.lock.txt", "conda-win-64.lock.txt")
        },
    }
    config_path = OUTPUT / "frozen_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("The current code or configuration differs from the frozen stage-five run")
    print("Preflight passed: 47 pairs, 3 seeds, 4 arms, 526 updates, 94 matched replacements.", flush=True)
    return manifest, config


def check_run(path, seed, arm, manifest, gold, articles):
    comparable, result = inspect_run(path, seed, arm, MANIFEST_HASH, manifest, gold, articles)
    result["run_directory"] = path.relative_to(ROOT).as_posix()
    return comparable, result


def run(manifest, config):
    write_json(OUTPUT / "frozen_config.json", config)
    _, queries, article_ids, _, _, _ = load_data("validation")
    gold = {row["query_id"]: set(row["match_id"]) for row in queries}
    articles = set(article_ids.tolist())
    runs, differences = [], []
    for seed in SEEDS:
        configurations, values = {}, {}
        for arm in ARMS:
            path = OUTPUT / f"{arm}-seed{seed}"
            if (path / "bge_metrics.json").exists():
                configurations[arm], result = check_run(path, seed, arm, manifest, gold, articles)
                print(f"Verified completed run {arm} seed {seed}", flush=True)
            else:
                if (path / "training.json").exists():
                    training = json.loads((path / "training.json").read_text(encoding="utf-8"))
                    expected = {"seed": seed, "mode": "random", "learning_rate": 1e-5,
                                "epochs": 2, "synthesis_arm": arm,
                                "synthesis_pairs_sha256": MANIFEST_HASH}
                    if (any(training["config"].get(key) != value for key, value in expected.items())
                            or training["update_count"] != 526
                            or sha256(path / "checkpoint" / "model.safetensors") != training["checkpoint_sha256"]):
                        raise ValueError(f"Partial run is inconsistent: {path}")
                    from evaluate_baselines import run as evaluate_validation
                    evaluate_validation("bge", path, False, model_dir=path / "checkpoint")
                else:
                    if path.exists() and any(path.iterdir()):
                        raise ValueError(f"Incomplete training files require inspection: {path}")
                    command = [
                        sys.executable, "-B", "-u", str(ROOT / "train_retriever.py"),
                        "--mode", "random", "--lr", "1e-5", "--epochs", "2",
                        "--seed", str(seed), "--synthesis-arm", arm,
                        "--synthesis-pairs", str(MANIFEST), "--output", str(path),
                    ]
                    subprocess.run(command, cwd=ROOT, check=True)
                configurations[arm], result = check_run(path, seed, arm, manifest, gold, articles)
            runs.append(result)
            values[arm] = result["metrics"]["Recall@10"]
        if any(configurations[arm] != configurations["baseline"] for arm in ARMS):
            raise ValueError(f"Training configurations differ for seed {seed}")
        differences.append({
            "seed": seed,
            "negative_minus_source_pp": 100 * (values["negative"] - values["source"]),
            "negative_minus_positive_pp": 100 * (values["negative"] - values["positive"]),
            "negative_minus_baseline_pp": 100 * (values["negative"] - values["baseline"]),
            "source_minus_baseline_pp": 100 * (values["source"] - values["baseline"]),
        })
    summary = {
        "frozen_config_sha256": sha256(OUTPUT / "frozen_config.json"),
        "split": "validation", "pair_count": 47, "query_count": len(gold),
        "candidate_count": len(articles), "runs": runs,
        "across_seed_metrics": {
            arm: {key: describe([row["metrics"][key] for row in runs if row["arm"] == arm])
                  for key in METRICS}
            for arm in ARMS
        },
        "paired_recall_at_10_deltas": differences,
        "across_seed_deltas_pp": {
            key: describe([row[key] for row in differences]) for key in differences[0] if key != "seed"
        },
    }
    write_json(OUTPUT / "validation_summary.json", summary)
    print(json.dumps(summary["across_seed_metrics"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check inputs and paired sampling")
    args = parser.parse_args()
    frozen_manifest, configuration = preflight()
    if not args.check:
        run(frozen_manifest, configuration)
