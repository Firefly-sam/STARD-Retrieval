"""Run full-corpus STARD retrieval on the fixed validation queries."""

import argparse
import hashlib
import json
import math
import os
import unicodedata
from pathlib import Path

import numpy as np

from prepare_data import ROOT, describe, write_json

MAX_LENGTH = 512
ENCODE_BATCH = 64
ARTICLE_BLOCK = 8192
QUERY_BLOCK = 32
OUTPUT = ROOT / "results" / "stage2"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def bm25_scores(texts, queries, output):
    import jieba
    from rank_bm25 import BM25Okapi

    tokenizer = jieba.Tokenizer()
    cache_name = "jieba-" + sha256(Path(jieba.__file__).with_name("dict.txt"))[:16]
    tokenizer.cache_file = str(output.resolve() / cache_name)

    def tokenize(text):
        text = unicodedata.normalize("NFKC", text).casefold()
        return [
            token for token in tokenizer.cut(text, HMM=False)
            if any(char.isalnum() for char in token)
        ]

    config = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
    index = BM25Okapi([tokenize(text) for text in texts], **config)
    metadata = dict(config, tokenizer="jieba", jieba_version=jieba.__version__,
                    dictionary=cache_name, hmm=False, stopwords=False, truncation=False)
    return (index.get_scores(tokenize(query)) for query in queries), metadata


def token_lengths(tokenizer, texts):
    return np.asarray([
        length
        for start in range(0, len(texts), 256)
        for length in tokenizer(
            texts[start:start + 256], truncation=False, verbose=False, return_length=True
        )["length"]
    ], dtype=np.int32)


def length_stats(lengths):
    count = int(np.count_nonzero(lengths > MAX_LENGTH))
    return dict(describe(lengths.tolist()), total=len(lengths), truncated=count,
                truncated_fraction=count / len(lengths))


def bge_scores(texts, queries, corpus_hash, output, rebuild, *, model_dir=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    from gpu_smoke import MODEL_DIR, MODEL_ID, MODEL_REVISION, QUERY_PREFIX, WEIGHTS_SHA256

    if not torch.cuda.is_available():
        raise RuntimeError("BGE encoding requires CUDA")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    directory = MODEL_DIR if model_dir is None else model_dir
    model_files = {
        p.name: sha256(p) for p in sorted(directory.iterdir())
        if p.suffix in {".json", ".safetensors", ".txt"} and p.name != "provenance.json"
    }
    if model_dir is None and model_files["model.safetensors"] != WEIGHTS_SHA256:
        raise ValueError("Unexpected BGE weights")
    config = {
        "model": MODEL_ID, "model_revision": MODEL_REVISION, "model_files_sha256": model_files,
        "max_length": MAX_LENGTH, "encode_batch_size": ENCODE_BATCH,
        "pooling": "CLS", "normalize": "L2", "encoding": "cuda fp16 autocast",
        "attention": "sdpa", "embedding_dtype": "float32",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    if model_dir is not None:
        config["checkpoint"] = model_dir.name
    cache_config = dict(config, corpus_sha256=corpus_hash, document_text="content.strip()",
                        document_order="article_id_ascending")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, attn_implementation="sdpa"
    ).to("cuda").eval()

    @torch.inference_mode()
    def encode(inputs, lengths):
        vectors = np.empty((len(inputs), model.config.hidden_size), dtype=np.float32)
        order = np.argsort(lengths, kind="stable")
        for start in range(0, len(order), ENCODE_BATCH):
            indices = order[start:start + ENCODE_BATCH]
            encoded = tokenizer([inputs[index] for index in indices], padding=True,
                                truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            encoded = {key: value.to("cuda") for key, value in encoded.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pooled = model(**encoded).last_hidden_state[:, 0]
            vectors[indices] = torch.nn.functional.normalize(pooled.float(), dim=1).cpu().numpy()
            if len(inputs) > 1000 and start % (ENCODE_BATCH * 100) == 0:
                print(f"BGE corpus encoded {min(start + ENCODE_BATCH, len(inputs))}/{len(inputs)}", flush=True)
        return vectors

    cache_path = output / "bge_corpus.npz"
    cache_key = json.dumps(cache_config, sort_keys=True)
    corpus_vectors = None
    if cache_path.exists() and not rebuild:
        with np.load(cache_path, allow_pickle=False) as cache:
            if cache["key"].item() == cache_key:
                corpus_vectors = cache["vectors"]
                corpus_lengths = cache["lengths"]
    if corpus_vectors is None:
        corpus_lengths = token_lengths(tokenizer, texts)
        corpus_vectors = encode(texts, corpus_lengths)
        temporary = cache_path.with_suffix(".tmp.npz")
        np.savez(temporary, key=cache_key, vectors=corpus_vectors, lengths=corpus_lengths)
        temporary.replace(cache_path)
    if (corpus_vectors.shape != (len(texts), model.config.hidden_size)
            or corpus_lengths.shape != (len(texts),)):
        raise ValueError("Invalid corpus embedding cache dimensions")

    prefixed = [QUERY_PREFIX + query for query in queries]
    query_lengths = token_lengths(tokenizer, prefixed)
    query_vectors = encode(prefixed, query_lengths)
    metadata = dict(config, query_prefix=QUERY_PREFIX, scoring="blocked exact float32 dot product",
                    article_block_size=ARTICLE_BLOCK, query_block_size=QUERY_BLOCK,
                    query_lengths=length_stats(query_lengths),
                    article_lengths=length_stats(corpus_lengths))

    def score_rows():
        articles = torch.from_numpy(corpus_vectors).to("cuda")
        with torch.inference_mode():
            for start in range(0, len(queries), QUERY_BLOCK):
                block = torch.from_numpy(query_vectors[start:start + QUERY_BLOCK]).to("cuda")
                scores = np.empty((len(block), len(articles)), dtype=np.float32)
                for offset in range(0, len(articles), ARTICLE_BLOCK):
                    chunk = articles[offset:offset + ARTICLE_BLOCK]
                    scores[:, offset:offset + len(chunk)] = (block @ chunk.T).cpu().numpy()
                yield from scores

    return score_rows(), metadata


def evaluate(scores, article_ids, gold):
    if scores.shape != article_ids.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per corpus article")
    # The corpus is in ascending article ID order. Stable sorting specifies tie handling.
    order = np.argsort(-scores, kind="stable")
    top = article_ids[order[:50]].tolist()
    ranks = np.empty(len(order), dtype=np.int32)
    ranks[order] = np.arange(1, len(order) + 1)
    gold_ranks = {key: int(ranks[np.searchsorted(article_ids, key)]) for key in sorted(gold)}
    dcg = sum(1 / math.log2(rank + 1) for rank in gold_ranks.values() if rank <= 10)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(gold)) + 1))
    metrics = {
        "Recall@10": sum(rank <= 10 for rank in gold_ranks.values()) / len(gold),
        "Recall@50": sum(rank <= 50 for rank in gold_ranks.values()) / len(gold),
        "nDCG@10": dcg / ideal,
    }
    return top, gold_ranks, metrics


def load_data(split):
    data = ROOT / "raw" / "data"
    corpus_path = data / "corpus.jsonl"
    split_path = ROOT / "splits.json"
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "data_audit.json").read_text(encoding="utf-8"))
    corpus_hash = sha256(corpus_path)
    queries_path = data / "queries.json"
    if (corpus_hash != audit["raw_sha256"]["data/corpus.jsonl"]
            or sha256(queries_path) != audit["raw_sha256"]["data/queries.json"]
            or manifest["dataset_commit"] != audit["commit"]):
        raise ValueError("Data snapshot does not match the audit")
    query_ids = set(manifest[split])
    queries = sorted(
        (row for row in json.loads(queries_path.read_text(encoding="utf-8"))
         if row["query_id"] in query_ids),
        key=lambda row: row["query_id"],
    )
    with corpus_path.open(encoding="utf-8") as handle:
        corpus = sorted(map(json.loads, handle), key=lambda row: row["id"])
    article_ids = np.array([row["id"] for row in corpus])
    available = set(article_ids.tolist())
    if (len(available) != len(corpus) or len(corpus) != audit["counts"]["articles"]
            or len(queries) != len(query_ids) or len(queries) != audit["counts"][split]
            or query_ids.intersection(manifest["test"])):
        raise ValueError(f"Unexpected corpus or {split} coverage")
    for query in queries:
        if not query["match_id"] or not set(query["match_id"]) <= available:
            raise ValueError(f"Invalid relevance labels for {query['query_id']}")
    return corpus, queries, article_ids, corpus_hash, manifest["dataset_commit"], sha256(split_path)


def run(method, output, rebuild, *, model_dir=None):
    corpus, queries, article_ids, corpus_hash, commit, splits_hash = load_data("validation")

    output.mkdir(parents=True, exist_ok=True)
    texts = [row["content"].strip() for row in corpus]
    questions = [row["问题"].strip() for row in queries]
    if method == "bm25":
        score_rows, config = bm25_scores(texts, questions, output)
    else:
        score_rows, config = bge_scores(texts, questions, corpus_hash, output, rebuild, model_dir=model_dir)
    by_id = {row["id"]: row["name"] for row in corpus}
    rankings, failures = [], []
    for query, scores in zip(queries, score_rows, strict=True):
        gold = set(query["match_id"])
        top, gold_ranks, metrics = evaluate(scores, article_ids, gold)
        rankings.append({
            "query_id": query["query_id"], "top_50_article_ids": top,
            "gold_ranks": gold_ranks, **metrics,
        })
        if metrics["Recall@10"] < 1:
            failures.append({
                "query_id": query["query_id"], "query": query["问题"], **metrics,
                "missing_at_10": [
                    {"id": key, "name": by_id[key], "rank": rank}
                    for key, rank in gold_ranks.items() if rank > 10
                ],
                "retrieved_at_10": [
                    {"id": key, "name": by_id[key], "labeled_relevant": key in gold}
                    for key in top[:10]
                ],
            })
    failures.sort(key=lambda row: (row["Recall@10"], row["nDCG@10"], row["query_id"]))
    aggregate = {
        key: math.fsum(row[key] for row in rankings) / len(rankings)
        for key in ("Recall@10", "Recall@50", "nDCG@10")
    }
    report = {
        "method": method, "split": "validation", "dataset_commit": commit,
        "splits_sha256": splits_hash, "corpus_sha256": corpus_hash,
        "candidate_count": len(corpus), "query_count": len(queries),
        "tie_break": "ascending article ID", "metrics": aggregate,
        "queries_with_any_miss_at_10": len(failures),
        "queries_with_no_hit_at_10": sum(row["Recall@10"] == 0 for row in failures),
        "config": config,
    }
    write_json(output / f"{method}_rankings.json", rankings)
    write_json(output / f"{method}_failures.json", failures)
    write_json(output / f"{method}_metrics.json", report)
    print(json.dumps(aggregate, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("bm25", "bge"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--rebuild-corpus", action="store_true")
    args = parser.parse_args()
    run(args.method, args.output, args.rebuild_corpus)
