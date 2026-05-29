import json
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-base-en-v1.5"
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "rag_outputs_additional_500_bge_base"
DATASET_ROWS_URL = "https://datasets-server.huggingface.co/rows"

FIRST_500_TOP1_PATH = BASE_DIR / "rag_top1_retrieval_output_500.csv"
FIRST_500_VERIFIED_PATH = BASE_DIR / "verified_rag_retrieval_output_500.csv"
FIRST_500_FAILURE_NOTES_PATH = BASE_DIR / "rag_retrieval_failure_notes_500.csv"

START_OFFSET = 500
NUM_EXAMPLES = 500
CHUNK_FETCH_SIZE = 100
TOP_K = 5
CHUNK_SIZE_WORDS = 300
CHUNK_OVERLAP_WORDS = 60
BATCH_SIZE = 16

TOP1_COLUMNS = [
    "query_id",
    "query",
    "ground_truth_answer",
    "retrieved_document",
    "document_title",
    "document_similarity_score",
    "document_rank",
    "source",
    "chunk_id",
    "doc_id",
    "retrieved_from_same_query_context",
]

VERIFIED_COLUMNS = TOP1_COLUMNS + [
    "answer_supported_by_document",
    "query_document_overlap_ratio",
    "query_document_overlap_terms",
    "query_content_terms",
    "document_similarity_score_valid",
    "document_rank_valid",
    "metadata_consistent",
    "retrieval_validation_status",
    "retrieval_failure_notes",
]

FAILURE_COLUMNS = [
    "query_id",
    "query",
    "ground_truth_answer",
    "document_title",
    "document_similarity_score",
    "retrieval_validation_status",
    "retrieval_failure_notes",
    "retrieved_document",
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "what", "when",
    "where", "which", "who", "whom", "whose", "with", "this", "these", "those", "did", "does",
    "do", "been", "being", "than", "then", "there", "their", "its", "his", "her", "he", "she",
    "both", "more", "less", "many", "much", "also", "into", "about", "after", "before",
}


def clean_text(text):
    if text is None:
        return ""
    if isinstance(text, list):
        text = " ".join(str(x) for x in text)
    else:
        text = str(text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_dedup(text):
    return re.sub(r"\s+", " ", clean_text(text).lower()).strip()


def content_terms(text):
    return [
        term
        for term in re.findall(r"[a-z0-9]+", clean_text(text).lower())
        if len(term) > 1 and term not in STOPWORDS
    ]


def chunk_text(text, chunk_size=CHUNK_SIZE_WORDS, overlap=CHUNK_OVERLAP_WORDS):
    words = clean_text(text).split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


def fetch_hotpot_rows():
    rows = []
    for offset in range(START_OFFSET, START_OFFSET + NUM_EXAMPLES, CHUNK_FETCH_SIZE):
        params = {
            "dataset": "hotpotqa/hotpot_qa",
            "config": "distractor",
            "split": "train",
            "offset": offset,
            "length": CHUNK_FETCH_SIZE,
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
            raise RuntimeError(f"Failed to fetch HotpotQA rows at offset {offset}: {last_error}") from last_error

        rows.extend(item["row"] for item in response.json()["rows"])

    if len(rows) != NUM_EXAMPLES:
        raise RuntimeError(f"Expected {NUM_EXAMPLES} rows, received {len(rows)}")
    return rows


def build_queries_and_docs(rows):
    query_records = []
    doc_records = []

    for local_idx, row in enumerate(rows):
        global_idx = START_OFFSET + local_idx
        query_id = f"q_{global_idx:05d}"
        query = clean_text(row["question"])
        answer = clean_text(row["answer"])
        query_records.append(
            {
                "query_id": query_id,
                "query": query,
                "ground_truth_answer": answer,
            }
        )

        context = row.get("context") or {}
        titles = context.get("title") or []
        sentence_lists = context.get("sentences") or []
        for doc_idx, (title, sentences) in enumerate(zip(titles, sentence_lists)):
            doc_text = clean_text(sentences)
            if not doc_text:
                continue
            doc_records.append(
                {
                    "query_id": query_id,
                    "doc_id": f"{query_id}_doc_{doc_idx:03d}",
                    "document_title": clean_text(title),
                    "document_text": doc_text,
                    "source": "HotpotQA/Wikipedia",
                }
            )

    queries_df = pd.DataFrame(query_records)
    docs_df = pd.DataFrame(doc_records)

    docs_df["document_text"] = docs_df["document_text"].apply(clean_text)
    docs_df = docs_df[docs_df["document_text"].str.len() > 0].copy()
    docs_df["dedup_key"] = (
        docs_df["document_title"].fillna("").str.lower().str.strip()
        + " || "
        + docs_df["document_text"].apply(normalize_for_dedup)
    )
    docs_df = docs_df.drop_duplicates(subset=["dedup_key"]).drop(columns=["dedup_key"]).reset_index(drop=True)
    return queries_df, docs_df


def build_chunks(docs_df):
    chunk_records = []
    for _, row in docs_df.iterrows():
        chunks = chunk_text(row["document_text"])
        for chunk_idx, chunk in enumerate(chunks):
            chunk_records.append(
                {
                    "query_id": row["query_id"],
                    "doc_id": row["doc_id"],
                    "chunk_id": f"{row['doc_id']}_chunk_{chunk_idx:03d}",
                    "document_title": row["document_title"],
                    "chunk_text": chunk,
                    "source": row["source"],
                    "chunk_word_count": len(chunk.split()),
                }
            )
    return pd.DataFrame(chunk_records)


def retrieve_documents(queries_df, chunks_df):
    model = SentenceTransformer(MODEL_NAME)
    doc_embeddings = model.encode(
        chunks_df["chunk_text"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    doc_embeddings = np.asarray(doc_embeddings, dtype="float32")

    index = faiss.IndexFlatIP(doc_embeddings.shape[1])
    index.add(doc_embeddings)

    query_embeddings = model.encode(
        queries_df["query"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    query_embeddings = np.asarray(query_embeddings, dtype="float32")

    scores, indices = index.search(query_embeddings, TOP_K)
    retrieval_records = []
    for q_idx, query_row in queries_df.iterrows():
        for rank in range(TOP_K):
            chunk_index = int(indices[q_idx][rank])
            chunk_row = chunks_df.iloc[chunk_index]
            retrieval_records.append(
                {
                    "query_id": query_row["query_id"],
                    "query": query_row["query"],
                    "ground_truth_answer": query_row["ground_truth_answer"],
                    "retrieved_document": chunk_row["chunk_text"],
                    "document_title": chunk_row["document_title"],
                    "document_similarity_score": float(scores[q_idx][rank]),
                    "document_rank": rank + 1,
                    "source": chunk_row["source"],
                    "chunk_id": chunk_row["chunk_id"],
                    "doc_id": chunk_row["doc_id"],
                    "retrieved_from_same_query_context": bool(chunk_row["query_id"] == query_row["query_id"]),
                }
            )

    return pd.DataFrame(retrieval_records), doc_embeddings, query_embeddings


def answer_supported(answer, document, title):
    answer_norm = normalize_for_dedup(answer)
    haystack = normalize_for_dedup(f"{title} {document}")
    if answer_norm and answer_norm in haystack:
        return True
    answer_terms = set(content_terms(answer))
    haystack_terms = set(content_terms(haystack))
    return bool(answer_terms) and answer_terms.issubset(haystack_terms)


def build_verified_rag_output(top1_df):
    verified_df = top1_df.copy().reset_index(drop=True)
    supported_flags = []
    overlap_ratios = []
    overlap_terms_joined = []
    query_terms_joined = []
    score_valid_flags = []
    rank_valid_flags = []
    metadata_flags = []
    statuses = []
    failure_notes = []

    for _, row in verified_df.iterrows():
        query_terms = set(content_terms(row["query"]))
        doc_terms = set(content_terms(f"{row['document_title']} {row['retrieved_document']}"))
        overlap_terms = sorted(query_terms & doc_terms)
        overlap_ratio = len(overlap_terms) / len(query_terms) if query_terms else 0.0
        supported = answer_supported(row["ground_truth_answer"], row["retrieved_document"], row["document_title"])
        score_valid = pd.notna(row["document_similarity_score"]) and -1.0 <= float(row["document_similarity_score"]) <= 1.0
        rank_valid = int(row["document_rank"]) == 1
        metadata_consistent = all(
            bool(clean_text(row[col])) for col in ["source", "chunk_id", "doc_id", "document_title"]
        )
        relevant = bool(row["retrieved_from_same_query_context"]) and overlap_ratio >= 0.15

        notes = []
        if not row["retrieved_from_same_query_context"]:
            notes.append("retrieved_from_different_query_context")
        if overlap_ratio < 0.15:
            notes.append("low_query_document_overlap")
        if not supported:
            notes.append("ground_truth_answer_not_found_in_retrieved_document")
        if not score_valid:
            notes.append("invalid_document_similarity_score")
        if not rank_valid:
            notes.append("invalid_document_rank")
        if not metadata_consistent:
            notes.append("missing_or_inconsistent_metadata")

        if supported and relevant and score_valid and rank_valid and metadata_consistent:
            status = "verified"
            note_text = "ok"
        elif relevant and score_valid and rank_valid and metadata_consistent:
            status = "weak_or_incomplete_retrieval"
            note_text = "; ".join(notes)
        else:
            status = "retrieval_failure"
            note_text = "; ".join(notes)

        supported_flags.append(supported)
        overlap_ratios.append(round(overlap_ratio, 4))
        overlap_terms_joined.append(" ".join(overlap_terms))
        query_terms_joined.append(" ".join(sorted(query_terms)))
        score_valid_flags.append(score_valid)
        rank_valid_flags.append(rank_valid)
        metadata_flags.append(metadata_consistent)
        statuses.append(status)
        failure_notes.append(note_text)

    verified_df["answer_supported_by_document"] = supported_flags
    verified_df["query_document_overlap_ratio"] = overlap_ratios
    verified_df["query_document_overlap_terms"] = overlap_terms_joined
    verified_df["query_content_terms"] = query_terms_joined
    verified_df["document_similarity_score_valid"] = score_valid_flags
    verified_df["document_rank_valid"] = rank_valid_flags
    verified_df["metadata_consistent"] = metadata_flags
    verified_df["retrieval_validation_status"] = statuses
    verified_df["retrieval_failure_notes"] = failure_notes
    return verified_df[VERIFIED_COLUMNS]


def write_outputs(queries_df, docs_df, chunks_df, retrieval_df, doc_embeddings, query_embeddings):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    top1_df = retrieval_df[retrieval_df["document_rank"] == 1].copy().reset_index(drop=True)
    verified_df = build_verified_rag_output(top1_df)
    failure_notes_df = verified_df[
        verified_df["retrieval_validation_status"].isin(["weak_or_incomplete_retrieval", "retrieval_failure"])
    ][FAILURE_COLUMNS].copy()

    queries_df.to_csv(OUTPUT_DIR / "queries_additional_500.csv", index=False)
    docs_df.to_csv(OUTPUT_DIR / "clean_rag_corpus_additional_500.csv", index=False)
    chunks_df.to_csv(OUTPUT_DIR / "chunked_documents_additional_500.csv", index=False)
    retrieval_df.to_csv(OUTPUT_DIR / "rag_topk_retrieval_output_additional_500.csv", index=False)
    top1_df.to_csv(OUTPUT_DIR / "rag_top1_retrieval_output_additional_500.csv", index=False)
    verified_df.to_csv(OUTPUT_DIR / "verified_rag_retrieval_output_additional_500.csv", index=False)
    failure_notes_df.to_csv(OUTPUT_DIR / "rag_retrieval_failure_notes_additional_500.csv", index=False)
    np.save(OUTPUT_DIR / "doc_embeddings_additional_500_bge_base.npy", doc_embeddings)
    np.save(OUTPUT_DIR / "query_embeddings_additional_500_bge_base.npy", query_embeddings)

    first_top1_df = pd.read_csv(FIRST_500_TOP1_PATH)
    combined_top1_df = pd.concat(
        [first_top1_df[TOP1_COLUMNS], top1_df[TOP1_COLUMNS]],
        ignore_index=True,
    )
    combined_top1_df.to_csv(BASE_DIR / "rag_top1_retrieval_output_1000.csv", index=False)

    first_verified_df = pd.read_csv(FIRST_500_VERIFIED_PATH)
    combined_verified_df = pd.concat(
        [first_verified_df[VERIFIED_COLUMNS], verified_df[VERIFIED_COLUMNS]],
        ignore_index=True,
    )
    combined_verified_df.to_csv(BASE_DIR / "verified_rag_retrieval_output_1000.csv", index=False)

    if FIRST_500_FAILURE_NOTES_PATH.exists():
        first_failure_df = pd.read_csv(FIRST_500_FAILURE_NOTES_PATH)
        combined_failure_df = pd.concat(
            [first_failure_df[FAILURE_COLUMNS], failure_notes_df[FAILURE_COLUMNS]],
            ignore_index=True,
        )
        combined_failure_df.to_csv(BASE_DIR / "rag_retrieval_failure_notes_1000.csv", index=False)

    summary = {
        "embedding_model": MODEL_NAME,
        "num_additional_examples": int(len(top1_df)),
        "combined_top1_rows": int(len(combined_top1_df)),
        "combined_verified_rows": int(len(combined_verified_df)),
        "num_clean_documents": int(len(docs_df)),
        "num_chunks": int(len(chunks_df)),
        "top_k": TOP_K,
        "chunk_size_words": CHUNK_SIZE_WORDS,
        "chunk_overlap_words": CHUNK_OVERLAP_WORDS,
        "additional_status_counts": {
            key: int(value) for key, value in verified_df["retrieval_validation_status"].value_counts().items()
        },
        "additional_failure_or_weak_count": int(len(failure_notes_df)),
        "source_counts": {key: int(value) for key, value in top1_df["source"].value_counts().items()},
        "document_similarity_score_definition": (
            f"Cosine similarity / inner product between normalized {MODEL_NAME} query embedding "
            "and normalized retrieved document chunk embedding."
        ),
    }
    with (OUTPUT_DIR / "validation_report_additional_500.json").open("w") as f:
        json.dump(summary, f, indent=2)

    with (OUTPUT_DIR / "rag_retrieval_validation_summary_additional_500.txt").open("w") as f:
        f.write("Additional 500 RAG retrieval quality validation summary\n")
        f.write("=" * 56 + "\n\n")
        f.write(f"rows: {len(top1_df)}\n")
        f.write(f"combined_rows: {len(combined_top1_df)}\n")
        f.write(f"rank_counts: {top1_df['document_rank'].value_counts().to_dict()}\n")
        f.write(f"score_min: {top1_df['document_similarity_score'].min()}\n")
        f.write(f"score_max: {top1_df['document_similarity_score'].max()}\n")
        f.write(f"score_mean: {top1_df['document_similarity_score'].mean()}\n")
        f.write(f"source_counts: {top1_df['source'].value_counts().to_dict()}\n")
        f.write(f"same_context_counts: {top1_df['retrieved_from_same_query_context'].value_counts().to_dict()}\n")
        f.write(f"status_counts: {verified_df['retrieval_validation_status'].value_counts().to_dict()}\n")
        f.write(f"answer_supported_count: {int(verified_df['answer_supported_by_document'].sum())}\n\n")
        f.write("Notes:\n")
        f.write("- Additional rows use HotpotQA distractor train[500:1000] and query IDs q_00500 through q_00999.\n")
        f.write("- Retrieval setup matches the first 500: BAAI/bge-base-en-v1.5, FAISS IndexFlatIP, TOP_K=5, 300-word chunks, 60-word overlap.\n")
        f.write("- document_similarity_score is query-document cosine similarity from normalized BGE embeddings.\n")
        f.write("- Weak/failure cases are listed in rag_retrieval_failure_notes_additional_500.csv.\n")

    return summary


def main():
    rows = fetch_hotpot_rows()
    queries_df, docs_df = build_queries_and_docs(rows)
    chunks_df = build_chunks(docs_df)
    retrieval_df, doc_embeddings, query_embeddings = retrieve_documents(queries_df, chunks_df)
    summary = write_outputs(queries_df, docs_df, chunks_df, retrieval_df, doc_embeddings, query_embeddings)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
