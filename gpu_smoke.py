import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from prepare_data import ROOT, SEED, training_query_ids, write_json

MODEL_ID = "BAAI/bge-small-zh-v1.5"
MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
WEIGHTS_SHA256 = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
MODEL_DIR = ROOT / "models" / "bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def main(output):
    if Path(sys.prefix).name.lower() != "stard":
        raise RuntimeError("Run this check with conda run -n stard.")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA.")
    with (MODEL_DIR / "model.safetensors").open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"Unexpected model weights SHA-256: {digest}")

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    data = ROOT / "raw" / "data"
    queries = json.loads((data / "queries.json").read_text(encoding="utf-8"))
    with (data / "corpus.jsonl").open(encoding="utf-8") as handle:
        articles = {row["id"]: row["content"].strip() for row in map(json.loads, handle)}
    train_ids = training_query_ids()
    query = min((row for row in queries if row["query_id"] in train_ids),
                key=lambda row: row["query_id"])
    positive_ids = set(query["match_id"])
    positive_texts = {articles[key] for key in positive_ids}
    candidates = [key for key in sorted(articles) if articles[key] not in positive_texts]
    article_ids = [min(positive_ids), *rng.sample(candidates, 4)]
    texts = [QUERY_PREFIX + query["问题"], *(articles[key] for key in article_ids)]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True, use_safetensors=True)
    model = model.to("cuda").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    batch = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    batch = {key: value.to("cuda") for key, value in batch.items()}
    parameter = model.embeddings.word_embeddings.weight
    initial = parameter.detach().clone()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)
    vectors = F.normalize(model(**batch).last_hidden_state[:, 0], dim=-1)
    scores = (vectors[:1] @ vectors[1:].T) / 0.05
    loss = F.cross_entropy(scores, torch.zeros(1, device="cuda", dtype=torch.long))
    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite CUDA loss.")
    loss.backward()
    if not torch.isfinite(parameter.grad).all().item() or not torch.count_nonzero(parameter.grad).item():
        raise RuntimeError("Missing, zero or non-finite gradient.")
    optimizer.step()
    delta = (parameter.detach() - initial).abs().max().item()
    if not 0 < delta < float("inf"):
        raise RuntimeError("Optimizer failed to produce a finite parameter update.")

    result = {
        "status": "passed",
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "compiled_architectures": torch.cuda.get_arch_list(),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "weights_sha256": digest,
        "seed": SEED,
        "query_id": query["query_id"],
        "article_ids_positive_first": article_ids,
        "padded_sequence_length": batch["input_ids"].shape[1],
        "loss": loss.item(),
        "max_weight_delta": delta,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }
    write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "gpu_smoke.json")
    main(parser.parse_args().output)
