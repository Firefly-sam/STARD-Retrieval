"""Assemble draft synthesis records with source provenance and mechanical checks."""

import json
import random
import re
import unicodedata
from collections import Counter

from evaluate_baselines import load_data, sha256
from mine_negatives import OUTPUT as MINING, text_key
from prepare_data import ROOT, write_json

PILOT = ROOT / "results" / "stage4"
GENERATION = {
    "generator": "Codex assistant in the project conversation",
    "exact_model_identifier": None,
    "instructions_version": "stard-synthesis-pilot-v1",
    "external_api_calls": 0,
    "external_api_charge": 0,
    "conversation_platform_cost": None,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(text):
    return text.replace(r"\n", "\n").strip()


def bigrams(text):
    text = re.sub(r"[^\w]|_", "", unicodedata.normalize("NFKC", clean(text)).casefold())
    return set(zip(text, text[1:]))


def overlap(query, text):
    query_pairs = bigrams(query)
    return len(query_pairs & bigrams(text))


def write_review_packet(positives, negatives, by_article):
    positive_order = sorted(positives, key=lambda row: row["query_id"])
    examples = sorted(
        random.Random(20261116).sample(positive_order, 20), key=lambda row: row["query_id"]
    )
    lines = [
        "# STARD 阶段四改写试点复核",
        "",
        "请按数据集快照的题面和法条正文判断。每条可以填写「通过 / 退回 / 无法确定」及一句理由。",
        "",
        "- 正例：主体、事实、关键条件、请求事项和子问题是否保留，原标注法条是否仍适用。",
        "- 负例：原条文与改写是否同义，包括主体、范围、条件、例外和后果。原条文与改写是否均无法为题面提供具体依据。",
        "",
        "## 含词面重合增量的难负例草稿",
    ]
    for row in negatives:
        if row["state"] != "pending_independent_review":
            continue
        lines.extend([
            "", f"### 负例 {row['query_id']} / {row['source_article_id']}", "",
            f"**问题**　{row['original_query']}", "",
            f"**来源法条**　{row['source_article_name']}", "",
            row["source_text"], "", f"**改写**　{row['text']}", "",
            "**改写是否保留原义｜来源与改写是否都不相关｜理由**",
        ])
    lines.extend(["", "## 正例抽查（20 条）"])
    for row in examples:
        lines.extend([
            "", f"### 正例 {row['query_id']}", "",
            f"**原问题**　{row['original_query']}", "",
            f"**改写**　{row['text']}", "",
            "**数据集原标注法条**", "",
        ])
        for article_id in row["article_ids"]:
            article = by_article[article_id]
            lines.extend([f"**{article['name']}**（{article_id}）", "", clean(article["content"]), ""])
        lines.append("**判定及理由**")
    (PILOT / "pilot_review_packet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    corpus, queries, _, corpus_hash, commit, split_hash = load_data("train")
    selection = read_json(PILOT / "pilot_query_ids.json")
    by_query = {row["query_id"]: row for row in queries}
    by_article = {row["id"]: row for row in corpus}
    pilot_ids = set(selection["query_ids"])
    if (selection["dataset_commit"] != commit or selection["splits_sha256"] != split_hash
            or len(pilot_ids) != 100 or not pilot_ids <= by_query.keys()):
        raise ValueError("Pilot selection differs from current training split")
    draft = read_json(PILOT / "pilot_drafts.json")
    review_path = MINING / "candidate_review.json"
    review = read_json(review_path)
    mining_hash = sha256(MINING / "mined_candidates.json")
    if review["mined_candidates_sha256"] != mining_hash or review["splits_sha256"] != split_hash:
        raise ValueError("Source screening differs from current mining or split")
    source_rows = {row["sample_id"]: row for row in review["rows"]}
    expert_path = PILOT / "expert_source_review.json"
    expert = read_json(expert_path)["rows"]
    expert_pairs = set()
    for row in expert:
        source = source_rows[row["sample_id"]]
        pair = (row["query_id"], row["article_id"])
        if (pair != (source["query_id"], source["article_id"])
                or row["normalized_label"] != "unrelated"):
            raise ValueError("Expert review does not match the source pair")
        expert_pairs.add(pair)
    if len(expert_pairs) != len(expert) or len(expert) != 9:
        raise ValueError("Expected nine distinct expert judgments")

    positives = []
    for item in draft["positive"]:
        query = by_query[item["query_id"]]
        original = clean(query["问题"])
        if not item["text"].strip() or text_key(item["text"]) == text_key(original):
            raise ValueError(f"Empty or unchanged positive draft {item['query_id']}")
        positives.append({
            **item, "original_query": original, "article_ids": query["match_id"],
            "article_names": query["match_name"], "state": "pending_independent_review",
        })
    if {row["query_id"] for row in positives} != pilot_ids or len(positives) != len(pilot_ids):
        raise ValueError("Positive drafts do not cover the fixed pilot exactly")

    negatives = []
    for item in draft["negative"]:
        source = source_rows[item["source_sample_id"]]
        qid, aid = source["query_id"], source["article_id"]
        query, article = by_query[qid], by_article[aid]
        original = clean(query["问题"])
        source_text = clean(article["content"])
        gold_texts = {text_key(clean(by_article[k]["content"])) for k in query["match_id"]}
        if (qid not in pilot_ids or source["judgment"] != "unrelated"
                or aid in query["match_id"] or text_key(source_text) in gold_texts
                or text_key(item["text"]) in gold_texts or text_key(item["text"]) == text_key(source_text)
                or not all(item[k].strip() for k in ("text", "preserved_conditions", "irrelevance_reason"))):
            raise ValueError(f"Invalid source or draft {qid}/{aid}")
        before, after = overlap(original, source_text), overlap(original, item["text"])
        negatives.append({
            **item, "query_id": qid, "original_query": original,
            "source_article_id": aid, "source_article_name": article["name"], "source_text": source_text,
            "source_review": "legal_peer" if (qid, aid) in expert_pairs else "assistant_text_screening",
            "source_review_reason": source["reason"], "mining_ranks": source["ranks"],
            "shared_query_character_bigrams_before": before,
            "shared_query_character_bigrams_after": after,
            "state": "pending_independent_review" if after > before else "held_no_lexical_gain",
        })
    if len({row["query_id"] for row in negatives}) != len(negatives):
        raise ValueError("Expected no more than one negative draft per query")

    metadata = {
        "dataset_commit": commit, "corpus_sha256": corpus_hash, "splits_sha256": split_hash,
        "mined_candidates_sha256": mining_hash, "screening_sha256": sha256(review_path),
        "expert_source_review_sha256": sha256(expert_path), "generation": GENERATION,
    }
    write_json(PILOT / "pilot_samples.json", {**metadata, "positive": positives, "negative": negatives})
    report = {
        **metadata,
        "pilot_query_count": len(pilot_ids),
        "expert_source_decisions": dict(Counter(row["normalized_label"] for row in expert)),
        "expert_source_queries_in_fixed_pilot": sorted({qid for qid, _ in expert_pairs} & pilot_ids),
        "positive_states": dict(Counter(row["state"] for row in positives)),
        "negative_states": dict(Counter(row["state"] for row in negatives)),
        "approved_for_training_count": 0,
    }
    write_json(PILOT / "pilot_report.json", report)
    write_review_packet(positives, negatives, by_article)
    print(json.dumps({k: report[k] for k in (
        "expert_source_decisions", "expert_source_queries_in_fixed_pilot",
        "positive_states", "negative_states", "approved_for_training_count",
    )}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
