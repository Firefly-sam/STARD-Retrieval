"""Mine and audit training-only candidates from both frozen stage-two retrievers."""

import argparse
import unicodedata
from collections import Counter

import numpy as np

from evaluate_baselines import OUTPUT as BASELINES, bge_scores, bm25_scores, load_data, sha256
from prepare_data import ROOT, write_json

OUTPUT = ROOT / "results" / "stage3"
TOP_K = 50
REVIEW_TOP_K = 5


def text_key(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def run():
    corpus, queries, article_ids, corpus_hash, commit, split_hash = load_data("train")
    texts = [row["content"].strip() for row in corpus]
    questions = [row["问题"].strip() for row in queries]
    by_id = dict(zip(article_ids.tolist(), map(text_key, texts), strict=True))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dense_scores, dense_config = bge_scores(texts, questions, corpus_hash, BASELINES, False)
    sparse_scores, sparse_config = bm25_scores(texts, questions, OUTPUT)
    rows = []
    counts = Counter()
    for query, dense, sparse in zip(queries, dense_scores, sparse_scores, strict=True):
        ranks = {}
        for source, scores in (("bge", dense), ("bm25", sparse)):
            if scores.shape != article_ids.shape or not np.isfinite(scores).all():
                raise ValueError(f"Invalid {source} scores for {query['query_id']}")
            top = np.argsort(-scores, kind="stable")[:TOP_K]
            for rank, index in enumerate(top, 1):
                article_id = int(article_ids[index])
                ranks.setdefault(article_id, {})[source] = rank
        positive_ids = set(query["match_id"])
        positive_text = {by_id[key] for key in positive_ids}
        entries = []
        used_texts = set()
        for key in sorted(ranks, key=lambda k: (min(ranks[k].values()), -len(ranks[k]), k)):
            if key in positive_ids:
                status = "known_positive"
            elif by_id[key] in positive_text:
                status = "positive_text_duplicate"
            elif min(ranks[key].values()) <= REVIEW_TOP_K:
                status = "held_for_review"
            elif by_id[key] in used_texts:
                status = "candidate_text_duplicate"
            else:
                status = "unjudged_candidate"
                used_texts.add(by_id[key])
            entries.append({"article_id": key, "ranks": ranks[key], "status": status})
            counts[status] += 1
        rows.append({"query_id": query["query_id"], "candidates": entries})
        if len(rows) % 200 == 0:
            print(f"Mined {len(rows)}/{len(queries)} training queries", flush=True)

    candidates = OUTPUT / "mined_candidates.json"
    write_json(candidates, rows)
    write_json(OUTPUT / "mining_report.json", {
        "dataset_commit": commit, "splits_sha256": split_hash, "corpus_sha256": corpus_hash,
        "candidates_sha256": sha256(candidates), "query_count": len(rows),
        "source_top_k": TOP_K, "hold_top_k_for_review": REVIEW_TOP_K,
        "status_counts": dict(sorted(counts.items())),
        "configs": {"bm25": sparse_config, "bge": dense_config},
    })
    print(dict(counts), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
