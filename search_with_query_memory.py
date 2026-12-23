"""Search STARD for a free-text question with the validation-selected memory scorer."""

import argparse
from pathlib import Path
import sys

import numpy as np

from evaluate_baselines import bge_scores, load_data, sha256
from experiment_query_memory import OUT, encode_questions, law_index, memory_features
from prepare_data import ROOT
from run_final_test import SEEDS, STAGE5, read


def search(question, top_k, seed):
    if Path(sys.prefix).name.lower() != "stard":
        raise RuntimeError("Use the stard conda environment")
    corpus, train, ids, digest, _, splits_hash = load_data("train")
    if not question.strip() or not 1 <= top_k <= len(corpus):
        raise ValueError("Provide a non-empty question and a valid number of results")
    design = read(OUT / "design.json")
    selected = read(OUT / "selection.json")
    checkpoint = STAGE5 / f"baseline-seed{seed}"
    if (digest != design["corpus_sha256"] or splits_hash != design["split_sha256"]
            or selected["design_sha256"] != sha256(OUT / "design.json")
            or design["script_sha256"] != sha256(ROOT / "experiment_query_memory.py")
            or design["memory_query_ids"] != [q["query_id"] for q in train]
            or design["question_encoder_sha256"] != sha256(ROOT / "models/bge-small-zh-v1.5/model.safetensors")
            or design["dense_weights_sha256"][str(seed)] != sha256(checkpoint / "checkpoint/model.safetensors")):
        raise ValueError("Search inputs differ from the evaluation protocol")
    bank = encode_questions([q["问题"].strip() for q in train])
    similarities = (encode_questions([question.strip()]) @ bank.T)[0]
    features, neighbours = memory_features(train, similarities, ids, law_index(corpus),
                                          np.arange(len(train)))
    rows, _ = bge_scores([a["content"].strip() for a in corpus], [question.strip()], digest,
                         checkpoint, False, model_dir=checkpoint / "checkpoint")
    scores = next(rows) + selected["scale"] * features["combined"]
    print("相似训练问题")
    for i in neighbours[:3]:
        print(f'  {train[i]["query_id"]}  {train[i]["问题"]}')
    print("STARD 法条检索结果")
    for rank, i in enumerate(np.argsort(-scores, kind="stable")[:top_k], 1):
        print(f'{rank:2}. [{ids[i]}] {corpus[i]["name"]}  {scores[i]:.4f}')
        print("    " + " ".join(corpus[i]["content"].replace("\\n", " ").split()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    args = parser.parse_args()
    search(args.question, args.top_k, args.seed)
