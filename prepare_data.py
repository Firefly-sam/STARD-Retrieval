import argparse
import hashlib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/oneal2000/STARD"
COMMIT = "bae10e1f358685446c3af4b15e7b94724f83bc9e"
SEED = 42
SIMILARITY = 0.85
# 原始跨集合候选经用户提供的法律专业意见复核。键为升序查询 ID。
MANUAL_REVIEWS = {
    (63, 64): {
        "decision": "distinct",
        "reason": "销售者和生产者是不同的责任主体，两题指向不同的标注条文。",
    },
    (423, 425): {
        "decision": "distinct",
        "reason": "经济补偿金与赔偿金是不同的请求事项，两题分别指向《劳动合同法》第四十六条与第四十八条。",
    },
    (1102, 1103): {
        "decision": "distinct",
        "reason": "两题都比较盗窃，另一比较对象分别是抢劫和抢夺，各自对应不同的标注条文。",
    },
    (1218, 1221): {
        "decision": "duplicate",
        "reason": "在四倍 LPR 上限适用的语境中，两题对网络贷款和网络贷款平台的问法指向同一问题，标注正例 ID 均为 25375。",
    },
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def describe(values):
    values = sorted(values)
    return {
        "min": values[0],
        "median": statistics.median(values),
        "p95": values[(95 * len(values) + 99) // 100 - 1],
        "max": values[-1],
        "mean": round(statistics.mean(values), 3),
    }


def unique_index(rows, id_field, text_fields):
    index = {}
    for row in rows:
        row_id = row[id_field]
        if type(row_id) is not int or row_id in index:
            raise ValueError(f"Invalid or duplicate {id_field}: {row_id!r}")
        for field in text_fields:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Empty or invalid {field} for {id_field}={row_id}")
        index[row_id] = row
    return index


def read_upstream_split(data, split):
    query_ids = set()
    qrels = defaultdict(list)
    for line in (data / "example" / f"{split}.query.txt").read_text(encoding="utf-8").splitlines():
        query_id, text = line.split("\t", 1)
        query_id = int(query_id)
        if query_id in query_ids or not text.strip():
            raise ValueError(f"Invalid query row in {split}: {query_id}")
        query_ids.add(query_id)
    for line in (data / "example" / f"qrels.{split}.tsv").read_text(encoding="utf-8").splitlines():
        fields = list(map(int, line.split("\t")))
        if split == "train":
            query_id, _, article_id, relevance = fields
            if relevance != 1:
                raise ValueError(f"Unexpected upstream training relevance: {line}")
        else:
            query_id, article_id = fields
        qrels[query_id].append(article_id)
    if query_ids != qrels.keys():
        raise ValueError(f"Query/qrels ID mismatch in {split}")
    return query_ids, qrels


def duplicate_counts(texts):
    counts = Counter(texts)
    return {
        "groups": sum(count > 1 for count in counts.values()),
        "extra_rows": sum(count - 1 for count in counts.values()),
    }


def normalized(text):
    return re.sub(r"[^\w]|_", "", unicodedata.normalize("NFKC", text).casefold())


def duplicate_pairs(queries):
    texts = {key: normalized(row["问题"]) for key, row in queries.items()}
    ids = sorted(texts)
    pairs = []
    for position, left in enumerate(ids):
        a = texts[left]
        matcher = SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(a)
        for right in ids[position + 1:]:
            b = texts[right]
            if a == b:
                pairs.append((left, right, 1.0))
                continue
            if 2 * min(len(a), len(b)) < SIMILARITY * (len(a) + len(b)):
                continue
            matcher.set_seq1(b)
            if matcher.quick_ratio() >= SIMILARITY:
                score = matcher.ratio()
                if score >= SIMILARITY:
                    pairs.append((left, right, round(score, 6)))
    return pairs


def make_split(pairs, upstream_train, test, fixed_validation=None):
    parent = {key: key for key in upstream_train | test}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for left, right, _ in pairs:
        parent[root(right)] = root(left)

    test_roots = {root(key) for key in test}
    groups = defaultdict(list)
    excluded = []
    for key in sorted(upstream_train):
        group = root(key)
        if group in test_roots:
            excluded.append(key)
        else:
            groups[group].append(key)

    if fixed_validation is None:
        ordered_groups = list(groups.values())
        random.Random(SEED).shuffle(ordered_groups)
        target = round(len(upstream_train) * 0.15)
        validation = set()
        for group in ordered_groups:
            if len(validation) + len(group) <= target:
                validation.update(group)
            if len(validation) == target:
                break
    else:
        validation = set(fixed_validation)
        if validation - (upstream_train - set(excluded)):
            raise ValueError("Fixed validation queries must remain eligible for validation")
    splits = {
        "train": sorted(upstream_train - validation - set(excluded)),
        "validation": sorted(validation),
        "test": sorted(test),
        "excluded_test_overlap": excluded,
    }
    membership = {key: split for split, ids in splits.items() for key in ids}
    active_pairs = [
        (left, right) for left, right, _ in pairs
        if membership[left] != membership[right]
        and "excluded_test_overlap" not in (membership[left], membership[right])
    ]
    if set(membership) != upstream_train | test or active_pairs:
        raise RuntimeError("Split coverage or duplicate isolation failed")
    return splits, membership


def training_query_ids():
    """Use this allowlist to select source queries for synthetic data."""
    return frozenset(json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))["train"])


def main(output):
    data = ROOT / "raw" / "data"
    query_rows = json.loads((data / "queries.json").read_text(encoding="utf-8"))
    with (data / "corpus.jsonl").open(encoding="utf-8") as handle:
        corpus = unique_index(map(json.loads, handle), "id", ("name", "content"))
    queries = unique_index(query_rows, "query_id", ("问题",))
    train, train_qrels = read_upstream_split(data, "train")
    test, test_qrels = read_upstream_split(data, "dev")
    if train & test or train | test != queries.keys():
        raise ValueError("Upstream splits are not a disjoint partition of queries.json")

    qrels = train_qrels | test_qrels
    duplicated_labels = 0
    duplicated_qrels = 0
    name_mismatches = []
    for key, row in queries.items():
        positive_ids = row["match_id"]
        names = row["match_name"]
        if not positive_ids or any(type(article) is not int for article in positive_ids):
            raise ValueError(f"Invalid positive labels for query {key}")
        missing = set(positive_ids) - corpus.keys()
        if missing or set(positive_ids) != set(qrels[key]):
            raise ValueError(f"Unresolved labels or qrels mismatch for query {key}: {sorted(missing)}")
        duplicated_labels += len(positive_ids) - len(set(positive_ids))
        duplicated_qrels += len(qrels[key]) - len(set(qrels[key]))
        if Counter(names) != Counter(corpus[article]["name"] for article in positive_ids):
            name_mismatches.append(key)

    candidates = duplicate_pairs(queries)
    cross_test_candidates = {
        (left, right) for left, right, _ in candidates
        if (left in test) != (right in test)
    }
    if not MANUAL_REVIEWS.keys() <= cross_test_candidates:
        raise ValueError("Manual reviews must match detected upstream train/dev pairs")
    distinct_pairs = {
        pair for pair, review in MANUAL_REVIEWS.items() if review["decision"] == "distinct"
    }
    pairs = [(left, right, score) for left, right, score in candidates
             if (left, right) not in distinct_pairs]
    # Reproduce the original validation IDs before applying the reviewed decisions.
    original_splits, _ = make_split(candidates, train, test)
    splits, membership = make_split(pairs, train, test, original_splits["validation"])
    write_json(output / "splits.json", {
        "dataset_commit": COMMIT, "seed": SEED, "validation_target_fraction": 0.15, **splits,
    })
    write_json(output / "near_duplicates.json", [
        {"query_ids": [left, right], "similarity": score,
         "splits": [membership[left], membership[right]],
         "manual_review": MANUAL_REVIEWS.get((left, right))}
        for left, right, score in candidates
    ])
    files = {}
    for path in sorted((ROOT / "raw").rglob("*")):
        if path.is_file():
            with path.open("rb") as handle:
                files[path.relative_to(ROOT / "raw").as_posix()] = hashlib.file_digest(handle, "sha256").hexdigest()
    write_json(output / "data_audit.json", {
        "upstream": UPSTREAM,
        "commit": COMMIT,
        "raw_sha256": files,
        "counts": {
            "queries": len(queries),
            "articles": len(corpus),
            "upstream_train": len(train),
            "upstream_dev": len(test),
            **{split: len(ids) for split, ids in splits.items()},
        },
        "positives_per_query": describe([len(set(row["match_id"])) for row in query_rows]),
        "positives_per_query_histogram": dict(sorted(Counter(
            len(set(row["match_id"])) for row in query_rows
        ).items())),
        "query_chars": describe([len(row["问题"].strip()) for row in query_rows]),
        "article_chars": describe([len(row["content"].strip()) for row in corpus.values()]),
        "duplicate_queries_exact": duplicate_counts(row["问题"] for row in query_rows),
        "duplicate_article_text": duplicate_counts(row["content"].strip() for row in corpus.values()),
        "duplicate_article_names": duplicate_counts(row["name"].strip() for row in corpus.values()),
        "duplicate_match_id_entries": duplicated_labels,
        "duplicate_upstream_qrels_entries": duplicated_qrels,
        "match_name_mismatch_query_ids": sorted(name_mismatches),
        "missing_required_texts": 0,
        "missing_positive_ids": 0,
        "near_duplicate_threshold": SIMILARITY,
        "near_duplicate_candidate_pairs": len(candidates),
        "manual_review_counts": dict(sorted(Counter(
            review["decision"] for review in MANUAL_REVIEWS.values()
        ).items())),
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_pairs_by_split": dict(sorted(Counter(
            "/".join(sorted((membership[left], membership[right]))) for left, right, _ in pairs
        ).items())),
        "active_cross_split_near_duplicate_pairs": 0,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    main(parser.parse_args().output)
