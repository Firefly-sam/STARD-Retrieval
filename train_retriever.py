"""Train the shared STARD bi-encoder with within-query InfoNCE."""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from evaluate_baselines import load_data, run as evaluate_validation, sha256
from gpu_smoke import MODEL_DIR, MODEL_ID, MODEL_REVISION, QUERY_PREFIX, WEIGHTS_SHA256
from mine_negatives import OUTPUT, text_key
from prepare_data import SEED, write_json

BATCH_SIZE = 4
NEGATIVE_COUNT = 4
MAX_LENGTH = 512
TEMPERATURE = 0.05


def candidate_pools(corpus_hash, splits_hash, query_ids):
    report = json.loads((OUTPUT / "mining_report.json").read_text(encoding="utf-8"))
    path = OUTPUT / "mined_candidates.json"
    if (corpus_hash != report["corpus_sha256"] or splits_hash != report["splits_sha256"]
            or sha256(path) != report["candidates_sha256"]):
        raise ValueError("Mined candidate provenance differs from the training data")
    rows = json.loads(path.read_text(encoding="utf-8"))
    pools = {
        row["query_id"]: [cand["article_id"] for cand in row["candidates"]
                          if cand["status"] == "unjudged_candidate"]
        for row in rows
    }
    if pools.keys() != query_ids or len(pools) != len(rows):
        raise ValueError("Mined candidate query IDs differ from training query IDs")
    return pools, report["candidates_sha256"]


def sample(query, epoch, seed, rng, article_ids, keys, positive_text, pool):
    query_id = query["query_id"]
    positives = sorted(set(query["match_id"]))
    offset = random.Random(f"{seed}:{query_id}").randrange(len(positives))
    positive = positives[(offset + epoch) % len(positives)]
    used_text = set(positive_text[query_id])
    # Prefer stronger ranks but vary selection across epochs.
    eligible = [key for key in pool if keys[key] not in used_text][:24]
    hard = rng.sample(eligible, min(NEGATIVE_COUNT, len(eligible)))
    negatives = []
    for key in hard:
        if keys[key] not in used_text:
            negatives.append(key)
            used_text.add(keys[key])
    mined_count = len(negatives)
    while len(negatives) < NEGATIVE_COUNT:
        key = rng.choice(article_ids)
        if keys[key] not in used_text:
            negatives.append(key)
            used_text.add(keys[key])
    return (query, positive, negatives), mined_count


def sample_mixed(query, epoch, seed, rng, article_ids, keys, positive_text, pool):
    # Match the pure-random run, then replace one slot using a separate RNG.
    (query, positive, negatives), _ = sample(
        query, epoch, seed, rng, article_ids, keys, positive_text, ()
    )
    query_id = query["query_id"]
    blocked = positive_text[query_id] | {keys[key] for key in negatives}
    eligible = [key for key in pool if keys[key] not in blocked][:24]
    if not eligible:
        return (query, positive, negatives), 0
    mined_rng = random.Random(f"{seed}:mixed:{epoch}:{query_id}")
    negatives[-1] = mined_rng.choice(eligible)
    return (query, positive, negatives), 1


def load_synthesis_pairs(path, queries, texts, corpus_hash, splits_hash):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["corpus_sha256"], data["splits_sha256"]) != (corpus_hash, splits_hash):
        raise ValueError("Paired manifest does not match the training snapshot")
    train = {row["query_id"]: row for row in queries}
    pairs = {}
    for row in data["pairs"]:
        qid = row["query_id"]
        source = row["negative_source_article_id"]
        labels = set(train[qid]["match_id"])
        positive_keys = {text_key(texts[key].replace(r"\n", "\n")) for key in labels}
        source_key = text_key(texts[source].replace(r"\n", "\n"))
        draft = text_key(row["negative_text"])
        paraphrase = text_key(row["positive_query"])
        if (qid in pairs or qid in {item["query_id"] for item in data["held"]}
                or set(row["article_ids"]) != labels or source_key in positive_keys
                or not draft or draft in positive_keys or draft == source_key
                or not paraphrase or paraphrase == text_key(train[qid]["问题"])):
            raise ValueError(f"Invalid synthesis pair: {qid}")
        pairs[qid] = row
    if not pairs or len(pairs) != data["pair_count"]:
        raise ValueError("Missing or inconsistent synthesis pairs")
    return pairs


def retrieval_inputs(query, positive, negatives, texts, pairs, arm):
    question = query["问题"].strip()
    documents = [texts[key] for key in (positive, *negatives)]
    pair = pairs.get(query["query_id"])
    if pair is not None:
        if arm == "positive":
            question = pair["positive_query"]
        elif arm in {"negative", "source"}:
            replacement = (pair["negative_text"] if arm == "negative"
                           else texts[pair["negative_source_article_id"]].replace(r"\n", "\n").strip())
            if text_key(replacement) in {text_key(text.replace(r"\n", "\n")) for text in documents}:
                raise ValueError(f"Negative replacement duplicates a sampled document: {query['query_id']}")
            documents[-1] = replacement
    return [QUERY_PREFIX + question, *documents]


def run(args):
    if Path(sys.prefix).name.lower() != "stard" or not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA-enabled stard environment")
    if sha256(MODEL_DIR / "model.safetensors") != WEIGHTS_SHA256:
        raise ValueError("Unexpected initial BGE weights")
    corpus, queries, article_ids, corpus_hash, commit, splits_hash = load_data("train")
    article_ids = article_ids.tolist()
    texts = {row["id"]: row["content"].strip() for row in corpus}
    keys = {key: text_key(text) for key, text in texts.items()}
    pairs = {}
    if args.synthesis_pairs is not None:
        pairs = load_synthesis_pairs(args.synthesis_pairs, queries, texts, corpus_hash, splits_hash)
    substitution_field = "source_inputs" if args.synthesis_arm == "source" else "synthetic_inputs"
    positive_text = {
        query["query_id"]: {keys[key] for key in query["match_id"]} for query in queries
    }
    if len(set(keys.values())) - max(map(len, positive_text.values())) < NEGATIVE_COUNT:
        raise ValueError("Too few distinct non-positive article texts")
    pools, mining_hash = {}, None
    if args.mode in {"mined", "mixed"}:
        pools, mining_hash = candidate_pools(corpus_hash, splits_hash, set(positive_text))
    if args.mode == "overfit":
        queries = random.Random(args.seed).sample(queries, 8)

    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True, attn_implementation="sdpa"
    ).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def batch_forward(samples):
        inputs = []
        for query, positive, negatives in samples:
            inputs.extend(retrieval_inputs(query, positive, negatives, texts, pairs, args.synthesis_arm))
        batch = tokenizer(inputs, padding=True, truncation=True,
                          max_length=MAX_LENGTH, return_tensors="pt")
        tokens = int(batch["attention_mask"].sum())
        padded = batch["input_ids"].numel()
        batch = {key: value.to("cuda") for key, value in batch.items()}
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=dtype != torch.float32):
            pooled = model(**batch).last_hidden_state[:, 0]
        vectors = F.normalize(pooled.float(), dim=1).reshape(len(samples), 2 + NEGATIVE_COUNT, -1)
        logits = (vectors[:, 0, None, :] * vectors[:, 1:, :]).sum(-1) / TEMPERATURE
        labels = torch.zeros(len(samples), device="cuda", dtype=torch.long)
        return F.cross_entropy(logits, labels), logits, tokens, padded

    def make_samples(rows, epoch):
        rng = random.Random(f"{args.seed}:negatives:{epoch}")
        sampler = sample_mixed if args.mode == "mixed" else sample
        return zip(*(sampler(query, epoch, args.seed, rng, article_ids, keys, positive_text,
                             pools.get(query["query_id"], ())) for query in rows), strict=True)

    @torch.inference_mode()
    def measure_fixed(samples):
        model.eval()
        losses, hits = [], 0
        for start in range(0, len(samples), BATCH_SIZE):
            loss, logits, _, _ = batch_forward(samples[start:start + BATCH_SIZE])
            losses.append(loss.item() * len(logits))
            hits += (logits.argmax(dim=1) == 0).sum().item()
        return {"loss": math.fsum(losses) / len(samples), "positive_top1": hits / len(samples)}

    fixed = None
    initial = None
    if args.mode == "overfit":
        samples, _ = make_samples(queries, 0)
        fixed = dict(zip((q["query_id"] for q in queries), samples, strict=True))
        initial = measure_fixed(list(fixed.values()))

    history, epoch_reports = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    model.train()
    for epoch in range(args.epochs):
        ordered = queries.copy()
        random.Random(f"{args.seed}:order:{epoch}").shuffle(ordered)
        if fixed is None:
            samples, mined = make_samples(ordered, epoch)
        else:
            samples = tuple(fixed[q["query_id"]] for q in ordered)
            mined = (0,) * len(samples)
        start_step = len(history)
        for start in range(0, len(samples), BATCH_SIZE):
            current = samples[start:start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss, _, tokens, padded = batch_forward(current)
            loss.backward()
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Non-finite loss at step {len(history) + 1}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            history.append({
                "step": len(history) + 1, "epoch": epoch + 1, "loss": loss_value,
                "query_count": len(current), "tokens": tokens, "padded_tokens": padded,
                "mined_negatives": sum(mined[start:start + len(current)]),
            })
            if args.synthesis_pairs is not None:
                history[-1][substitution_field] = sum(
                    args.synthesis_arm != "baseline" and query["query_id"] in pairs
                    for query, _, _ in current
                )
        steps = history[start_step:]
        epoch_loss = math.fsum(row["loss"] * row["query_count"] for row in steps) / len(queries)
        epoch_reports.append({"epoch": epoch + 1, "loss": epoch_loss})
        print(f"{args.mode} lr={args.lr:g}, epoch {epoch + 1}, loss={epoch_loss:.6f}", flush=True)

    torch.cuda.synchronize()
    seconds = perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    config = {
        "mode": args.mode, "seed": args.seed, "learning_rate": args.lr,
        "epochs": args.epochs, "batch_queries": BATCH_SIZE, "negatives_per_query": NEGATIVE_COUNT,
        "max_length": MAX_LENGTH, "temperature": TEMPERATURE, "autocast_dtype": str(dtype),
        "target_mined_negatives_per_query": {"mined": NEGATIVE_COUNT, "mixed": 1}.get(args.mode, 0),
        "optimizer": "AdamW", "weight_decay": 0.01, "max_grad_norm": 1.0,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "initial_model": MODEL_ID, "initial_revision": MODEL_REVISION,
        "initial_weights_sha256": WEIGHTS_SHA256, "dataset_commit": commit,
        "splits_sha256": splits_hash, "corpus_sha256": corpus_hash, "mining_sha256": mining_hash,
    }
    report = {
        "config": config,
        "query_count": len(queries), "update_count": len(history), "epochs": epoch_reports,
        "train_seconds": seconds, "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        **{field: sum(row[field] for row in history)
           for field in ("tokens", "padded_tokens", "mined_negatives")},
    }
    if args.synthesis_pairs is not None:
        config.update(synthesis_arm=args.synthesis_arm, synthesis_pair_count=len(pairs),
                      synthesis_pairs_sha256=sha256(args.synthesis_pairs))
        report[substitution_field] = sum(row[substitution_field] for row in history)
        expected = 0 if args.synthesis_arm == "baseline" else len(pairs) * args.epochs
        if report[substitution_field] != expected:
            raise RuntimeError("Replacement count differs from the fixed schedule")
    if fixed is not None:
        final = measure_fixed(list(fixed.values()))
        report["fixed_examples"] = [
            {"query_id": query_id, "positive": positive, "negatives": negatives}
            for query_id, (_, positive, negatives) in fixed.items()
        ]
        report["before"] = initial
        report["after"] = final
        report["passed"] = final["loss"] < initial["loss"] * 0.5 and final["positive_top1"] == 1
    else:
        checkpoint = args.output / "checkpoint"
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        report["checkpoint_sha256"] = sha256(checkpoint / "model.safetensors")
    write_json(args.output / "steps.json", history)
    write_json(args.output / "training.json", report)
    print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    if fixed is not None and not report["passed"]:
        raise RuntimeError("Small-sample overfit failed")
    if fixed is None:
        del model, optimizer
        torch.cuda.empty_cache()
        evaluate_validation("bge", args.output, False, model_dir=checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("overfit", "random", "mined", "mixed"), required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--synthesis-arm", choices=("baseline", "positive", "negative", "source"))
    parser.add_argument("--synthesis-pairs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs and learning rate must be positive")
    if bool(args.synthesis_pairs) != bool(args.synthesis_arm) or (
        args.synthesis_arm is not None and args.mode != "random"
    ):
        parser.error("synthesis comparisons require both synthesis options and --mode random")
    run(args)
