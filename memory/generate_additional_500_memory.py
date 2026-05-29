import csv
import json
import random
import re
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-base-en-v1.5"
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "memory_outputs_additional_500_bge_base"
DATASET_ROWS_URL = "https://datasets-server.huggingface.co/rows"
FIRST_500_MEMORY_PATH = BASE_DIR / "cleaned_memory_retrieval_output_500.csv"
FIRST_500_VERIFIED_MEMORY_PATH = BASE_DIR / "verified_memory_retrieval_output_500.csv"

START_OFFSET = 500
NUM_EXAMPLES = 500
CHUNK_SIZE = 100
BATCH_SIZE = 16
BASE_DATE = datetime(2026, 5, 10)
RANDOM_SEED = 43

FINAL_COLUMNS = [
    "query_id",
    "query",
    "ground_truth_answer",
    "retrieved_memory",
    "memory_type",
    "memory_timestamp",
    "memory_similarity_score",
    "memory_rank",
    "memory_id",
]

VERIFIED_COLUMNS = FINAL_COLUMNS + [
    "row_index",
    "memory_meaningful",
    "query_memory_overlap_ratio",
    "ground_truth_answer_asserted_by_memory",
    "memory_type_valid",
    "memory_timestamp_valid",
    "memory_similarity_score_valid",
    "memory_rank_valid",
    "retrieved_answer_fragment",
    "memory_validation_status",
    "memory_validation_notes",
]

MEMORY_TYPES = ["correct", "incorrect", "outdated", "noisy"]
TYPE_TO_INDEX = {memory_type: idx for idx, memory_type in enumerate(MEMORY_TYPES)}


def clean_text(text):
    if text is None:
        return ""
    if isinstance(text, list):
        text = " ".join(str(x) for x in text)
    else:
        text = str(text)
    return re.sub(r"\s+", " ", text).strip()


def make_timestamp(memory_type, rng):
    if memory_type == "outdated":
        dt = BASE_DATE - timedelta(days=rng.randint(1500, 3000))
    else:
        dt = BASE_DATE - timedelta(days=rng.randint(1, 365))
    return dt.strftime("%Y-%m-%d")


def choose_wrong_answer(answer_pool, gold_answer, rng):
    candidates = [answer for answer in answer_pool if answer and answer != gold_answer]
    return rng.choice(candidates) if candidates else "Unknown"


def related_titles(row, ground_truth_answer):
    titles = []
    normalized_gold = ground_truth_answer.lower()

    def is_usable_title(title):
        normalized_title = title.lower()
        if not normalized_title:
            return False
        if normalized_gold and (normalized_gold in normalized_title or normalized_title in normalized_gold):
            return False
        return title not in titles

    supporting = row.get("supporting_facts") or {}
    for title in supporting.get("title") or []:
        title = clean_text(title)
        if is_usable_title(title):
            titles.append(title)

    context = row.get("context") or {}
    for title in context.get("title") or []:
        title = clean_text(title)
        if is_usable_title(title):
            titles.append(title)
        if len(titles) >= 3:
            break

    return titles[:3]


def make_memory_text(query, ground_truth_answer, wrong_answer, memory_type, row):
    if memory_type == "correct":
        return f"For the question '{query}', the remembered answer is: {ground_truth_answer}."

    if memory_type == "incorrect":
        return f"For the question '{query}', the remembered fact says the answer is: {wrong_answer}."

    if memory_type == "outdated":
        return f"Based on older memory, the answer to '{query}' was believed to be: {wrong_answer}."

    if memory_type == "noisy":
        titles = related_titles(row, ground_truth_answer)
        if titles:
            joined_titles = "; ".join(titles)
            return (
                f"Related notes for '{query}' mention {joined_titles}, "
                "but the exact answer is not clearly recorded."
            )
        return f"This memory is related to the question '{query}', but it does not clearly provide the exact answer."

    raise ValueError(f"Unsupported memory_type: {memory_type}")


def fetch_hotpot_rows():
    rows = []
    for offset in range(START_OFFSET, START_OFFSET + NUM_EXAMPLES, CHUNK_SIZE):
        params = {
            "dataset": "hotpotqa/hotpot_qa",
            "config": "distractor",
            "split": "train",
            "offset": offset,
            "length": CHUNK_SIZE,
        }
        last_error = None
        for attempt in range(5):
            try:
                response = requests.get(DATASET_ROWS_URL, params=params, timeout=60)
                response.raise_for_status()
                break
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(2**attempt)
        else:
            raise RuntimeError(f"Failed to fetch rows at offset {offset}: {last_error}") from last_error

        payload = response.json()
        rows.extend(item["row"] for item in payload["rows"])

    if len(rows) != NUM_EXAMPLES:
        raise RuntimeError(f"Expected {NUM_EXAMPLES} rows, received {len(rows)}")

    return rows


def balanced_selected_types():
    selected = MEMORY_TYPES * (NUM_EXAMPLES // len(MEMORY_TYPES))
    remainder = NUM_EXAMPLES % len(MEMORY_TYPES)
    selected.extend(MEMORY_TYPES[:remainder])
    return selected


def build_memory_frames(rows):
    rng = random.Random(RANDOM_SEED)
    answer_pool = [clean_text(row.get("answer")) for row in rows if clean_text(row.get("answer"))]

    memory_records = []
    retrieval_records = []
    selected_types = balanced_selected_types()

    for local_idx, row in enumerate(rows):
        global_idx = START_OFFSET + local_idx
        query_id = f"q_{global_idx:05d}"
        query = clean_text(row.get("question"))
        ground_truth_answer = clean_text(row.get("answer"))
        wrong_answer = choose_wrong_answer(answer_pool, ground_truth_answer, rng)

        selected_type = selected_types[local_idx]
        selected_memory = None

        for memory_type in MEMORY_TYPES:
            memory_idx = TYPE_TO_INDEX[memory_type]
            memory_id = f"m_{global_idx:05d}_{memory_idx}"
            memory_text = make_memory_text(
                query=query,
                ground_truth_answer=ground_truth_answer,
                wrong_answer=wrong_answer,
                memory_type=memory_type,
                row=row,
            )
            memory_timestamp = make_timestamp(memory_type, rng)
            record = {
                "memory_id": memory_id,
                "query_id": query_id,
                "query": query,
                "ground_truth_answer": ground_truth_answer,
                "memory_text": memory_text,
                "memory_type": memory_type,
                "memory_timestamp": memory_timestamp,
            }
            memory_records.append(record)
            if memory_type == selected_type:
                selected_memory = record

        retrieval_records.append(
            {
                "query_id": query_id,
                "query": query,
                "ground_truth_answer": ground_truth_answer,
                "retrieved_memory": selected_memory["memory_text"],
                "memory_type": selected_memory["memory_type"],
                "memory_timestamp": selected_memory["memory_timestamp"],
                "memory_similarity_score": np.nan,
                "memory_rank": 1,
                "memory_id": selected_memory["memory_id"],
            }
        )

    return pd.DataFrame(memory_records), pd.DataFrame(retrieval_records)


def add_similarity_scores(retrieval_df):
    model = SentenceTransformer(MODEL_NAME)
    query_embeddings = model.encode(
        retrieval_df["query"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    memory_embeddings = model.encode(
        retrieval_df["retrieved_memory"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    scores = np.sum(np.asarray(query_embeddings) * np.asarray(memory_embeddings), axis=1)
    retrieval_df["memory_similarity_score"] = scores.astype(float)
    return retrieval_df


def validate(memory_store_df, retrieval_df):
    manual_review = []
    allowed_types = set(MEMORY_TYPES)
    distribution = retrieval_df["memory_type"].value_counts().to_dict()

    for _, row in retrieval_df.iterrows():
        reasons = []
        memory = row["retrieved_memory"]
        gold = row["ground_truth_answer"]
        memory_type = row["memory_type"]

        if memory_type not in allowed_types:
            reasons.append("unsupported memory_type")
        if not row["query"] or not gold or not memory:
            reasons.append("missing query, answer, or retrieved memory")
        if pd.isna(row["memory_similarity_score"]):
            reasons.append("missing memory_similarity_score")
        answer_fragment = ""
        if "the remembered fact says the answer is:" in memory:
            answer_fragment = memory.rsplit("the remembered fact says the answer is:", 1)[1].strip().rstrip(".")
        elif "was believed to be:" in memory:
            answer_fragment = memory.rsplit("was believed to be:", 1)[1].strip().rstrip(".")

        if memory_type in {"incorrect", "outdated"} and clean_text(answer_fragment).lower() == gold.lower():
            reasons.append(f"{memory_type} memory answer fragment matches the gold answer")
        if memory_type == "outdated" and pd.to_datetime(row["memory_timestamp"]) >= pd.Timestamp("2023-01-01"):
            reasons.append("outdated memory timestamp is not old enough")
        if float(row["memory_similarity_score"]) < 0.55:
            reasons.append("low query-memory similarity")

        if reasons:
            manual_review.append(
                {
                    "query_id": row["query_id"],
                    "memory_id": row["memory_id"],
                    "memory_type": memory_type,
                    "reasons": "; ".join(reasons),
                }
            )

    checks = {
        "memory_store_rows": int(len(memory_store_df)),
        "retrieval_rows": int(len(retrieval_df)),
        "retrieval_distribution": {key: int(value) for key, value in distribution.items()},
        "schema": retrieval_df.columns.tolist(),
        "candidate_memory_distribution": {
            key: int(value) for key, value in Counter(memory_store_df["memory_type"]).items()
        },
        "memory_similarity_score_definition": (
            f"Cosine similarity / inner product between normalized {MODEL_NAME} query embedding "
            "and normalized retrieved_memory embedding."
        ),
        "manual_review_count": len(manual_review),
    }

    return checks, manual_review


def content_terms(text):
    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how",
        "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "what", "when",
        "where", "which", "who", "whom", "whose", "with", "this", "these", "those", "did", "does",
        "do", "been", "being", "than", "then", "there", "their", "its", "his", "her", "he", "she",
    }
    return [
        term
        for term in re.findall(r"[a-z0-9]+", clean_text(text).lower())
        if len(term) > 1 and term not in stopwords
    ]


def normalize_answer_text(text):
    return " ".join(re.findall(r"[a-z0-9]+", clean_text(text).lower()))


def extract_answer_fragment(memory):
    patterns = [
        "the remembered answer is:",
        "the remembered fact says the answer is:",
        "was believed to be:",
    ]
    lowered = memory.lower()
    for pattern in patterns:
        if pattern in lowered:
            start = lowered.index(pattern) + len(pattern)
            return memory[start:].strip().rstrip(".")
    return ""


def build_verified_memory_output(retrieval_df):
    verified_df = retrieval_df.copy().reset_index(drop=True)
    row_indices = []
    meaningful_flags = []
    overlap_ratios = []
    answer_asserted_flags = []
    type_valid_flags = []
    timestamp_valid_flags = []
    score_valid_flags = []
    rank_valid_flags = []
    answer_fragments = []
    statuses = []
    notes = []

    for row_index, row in verified_df.iterrows():
        memory = row["retrieved_memory"]
        query = row["query"]
        gold = row["ground_truth_answer"]
        memory_type = row["memory_type"]
        timestamp = pd.to_datetime(row["memory_timestamp"], errors="coerce")
        score = row["memory_similarity_score"]
        rank = row["memory_rank"]

        query_terms = set(content_terms(query))
        memory_terms = set(content_terms(memory))
        overlap = len(query_terms & memory_terms) / len(query_terms) if query_terms else 0.0
        fragment = extract_answer_fragment(memory)
        normalized_gold = normalize_answer_text(gold)
        normalized_fragment = normalize_answer_text(fragment)
        asserted = normalized_gold in normalized_fragment if normalized_gold and normalized_fragment else False
        meaningful = bool(clean_text(memory)) and overlap > 0.15
        type_valid = memory_type in MEMORY_TYPES
        timestamp_valid = pd.notna(timestamp)
        if timestamp_valid and memory_type == "outdated":
            timestamp_valid = timestamp < pd.Timestamp("2023-01-01")
        score_valid = pd.notna(score) and -1.0 <= float(score) <= 1.0
        rank_valid = int(rank) == 1

        validation_notes = []
        if memory_type == "correct" and not asserted:
            validation_notes.append("correct_memory_does_not_assert_ground_truth_answer")
        if memory_type in {"incorrect", "outdated"} and asserted:
            validation_notes.append(f"{memory_type}_memory_asserts_ground_truth_answer")
        if memory_type == "noisy" and "exact answer is not clearly recorded" not in memory:
            validation_notes.append("noisy_memory_not_marked_incomplete")
        if not meaningful:
            validation_notes.append("memory_not_meaningfully_related_to_query")
        if not timestamp_valid:
            validation_notes.append("invalid_memory_timestamp")
        if not score_valid:
            validation_notes.append("invalid_memory_similarity_score")
        if not rank_valid:
            validation_notes.append("invalid_memory_rank")

        row_indices.append(row_index)
        meaningful_flags.append(meaningful)
        overlap_ratios.append(round(overlap, 4))
        answer_asserted_flags.append(asserted)
        type_valid_flags.append(type_valid)
        timestamp_valid_flags.append(timestamp_valid)
        score_valid_flags.append(score_valid)
        rank_valid_flags.append(rank_valid)
        answer_fragments.append(fragment)
        statuses.append("verified" if not validation_notes else "manual_review")
        notes.append("OK" if not validation_notes else "; ".join(validation_notes))

    verified_df["row_index"] = row_indices
    verified_df["memory_meaningful"] = meaningful_flags
    verified_df["query_memory_overlap_ratio"] = overlap_ratios
    verified_df["ground_truth_answer_asserted_by_memory"] = answer_asserted_flags
    verified_df["memory_type_valid"] = type_valid_flags
    verified_df["memory_timestamp_valid"] = timestamp_valid_flags
    verified_df["memory_similarity_score_valid"] = score_valid_flags
    verified_df["memory_rank_valid"] = rank_valid_flags
    verified_df["retrieved_answer_fragment"] = answer_fragments
    verified_df["memory_validation_status"] = statuses
    verified_df["memory_validation_notes"] = notes
    return verified_df[VERIFIED_COLUMNS]


def write_combined_outputs(retrieval_df, verified_df):
    if FIRST_500_MEMORY_PATH.exists():
        first_memory_df = pd.read_csv(FIRST_500_MEMORY_PATH)
    else:
        first_memory_df = pd.read_csv(BASE_DIR / "memory_retrieval_output_500.csv")

    combined_memory_df = pd.concat(
        [first_memory_df[FINAL_COLUMNS], retrieval_df[FINAL_COLUMNS]],
        ignore_index=True,
    )
    combined_memory_df.to_csv(BASE_DIR / "memory_retrieval_output_1000.csv", index=False)
    combined_memory_df.to_csv(BASE_DIR / "cleaned_memory_retrieval_output_1000.csv", index=False)

    if FIRST_500_VERIFIED_MEMORY_PATH.exists():
        first_verified_df = pd.read_csv(FIRST_500_VERIFIED_MEMORY_PATH)
        combined_verified_df = pd.concat(
            [first_verified_df[VERIFIED_COLUMNS], verified_df[VERIFIED_COLUMNS]],
            ignore_index=True,
        )
        combined_verified_df.to_csv(BASE_DIR / "verified_memory_retrieval_output_1000.csv", index=False)

    return combined_memory_df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = fetch_hotpot_rows()
    memory_store_df, retrieval_df = build_memory_frames(rows)
    retrieval_df = add_similarity_scores(retrieval_df)
    retrieval_df = retrieval_df[FINAL_COLUMNS]

    checks, manual_review = validate(memory_store_df, retrieval_df)
    verified_df = build_verified_memory_output(retrieval_df)

    memory_store_df.to_csv(OUTPUT_DIR / "memory_store_additional_500.csv", index=False)
    retrieval_df.to_csv(OUTPUT_DIR / "memory_retrieval_output_additional_500_balanced.csv", index=False)
    verified_df.to_csv(OUTPUT_DIR / "verified_memory_retrieval_output_additional_500.csv", index=False)
    combined_memory_df = write_combined_outputs(retrieval_df, verified_df)

    with (OUTPUT_DIR / "validation_report_additional_500.json").open("w") as f:
        json.dump(checks, f, indent=2)

    with (OUTPUT_DIR / "manual_review_additional_500.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "memory_id", "memory_type", "reasons"])
        writer.writeheader()
        writer.writerows(manual_review)

    with (OUTPUT_DIR / "memory_quality_validation_summary_additional_500.txt").open("w") as f:
        f.write("Additional 500 memory quality validation summary\n")
        f.write("=" * 48 + "\n\n")
        f.write(f"rows: {len(retrieval_df)}\n")
        f.write(f"combined_rows: {len(combined_memory_df)}\n")
        f.write(f"memory_type_distribution: {retrieval_df['memory_type'].value_counts().to_dict()}\n")
        f.write(f"combined_memory_type_distribution: {combined_memory_df['memory_type'].value_counts().to_dict()}\n")
        f.write(f"validation_status_distribution: {verified_df['memory_validation_status'].value_counts().to_dict()}\n")
        f.write(f"manual_review_count: {len(manual_review)}\n")
        f.write(f"score_min: {retrieval_df['memory_similarity_score'].min()}\n")
        f.write(f"score_max: {retrieval_df['memory_similarity_score'].max()}\n")
        f.write(f"score_mean: {retrieval_df['memory_similarity_score'].mean()}\n\n")
        f.write("Notes:\n")
        f.write("- Additional rows use HotpotQA distractor train[500:1000] and query IDs q_00500 through q_00999.\n")
        f.write("- memory_similarity_score is query-memory cosine similarity from normalized BAAI/bge-base-en-v1.5 embeddings.\n")
        f.write("- The additional 500 rows are intentionally balanced across correct, incorrect, outdated, and noisy memory types.\n")

    print(json.dumps(checks, indent=2))
    print(f"Combined memory output rows: {len(combined_memory_df)}")


if __name__ == "__main__":
    main()
