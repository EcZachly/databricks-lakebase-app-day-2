"""Generate and store Lakebase embeddings for weather documents.

Run from the repository root:
    python notebooks/ingest_weather_embeddings.py --limit 500
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer

# Allow this plain script to import lakebase.py from the repository root.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from lakebase import ensure_weather_tables, get_connection  # noqa: E402

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
DEFAULT_LIMIT = 500
MAX_LIMIT = 5_000


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character windows."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(cleaned), step):
        chunk = cleaned[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def fetch_unembedded_documents(limit: int) -> list[dict]:
    """Return weather documents with no chunks for the configured model."""
    sql = """
        SELECT d.id, d.narrative_text
        FROM weather_documents AS d
        WHERE d.narrative_text IS NOT NULL
          AND btrim(d.narrative_text) <> ''
          AND NOT EXISTS (
              SELECT 1
              FROM weather_embeddings AS e
              WHERE e.document_id = d.id
                AND e.model_name = %s
          )
        ORDER BY d.synced_at, d.id
        LIMIT %s
    """
    with get_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(sql, (MODEL_NAME, limit))
            return cursor.fetchall()


def stable_embedding_id(document_id: str, chunk_index: int) -> str:
    """Create a deterministic ID so reruns update rather than duplicate chunks."""
    value = f"{document_id}:{chunk_index}:{MODEL_NAME}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def vector_literal(vector: list[float]) -> str:
    """Serialize a vector in the text format accepted by pgvector."""
    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, received {len(vector)}"
        )
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


def build_chunks(documents: list[dict]) -> list[tuple[str, int, str]]:
    """Return (document_id, chunk_index, chunk_text) records."""
    records: list[tuple[str, int, str]] = []
    for document in documents:
        for chunk_index, chunk in enumerate(chunk_text(document["narrative_text"])):
            records.append((document["id"], chunk_index, chunk))
    return records


def write_embeddings(
    chunks: list[tuple[str, int, str]], vectors: list[list[float]]
) -> int:
    """Upsert chunk vectors into Lakebase in one psycopg2 batch."""
    if len(chunks) != len(vectors):
        raise ValueError("Chunk and vector counts must match")
    if not chunks:
        return 0

    rows = [
        (
            stable_embedding_id(document_id, chunk_index),
            document_id,
            chunk_index,
            chunk,
            vector_literal(vector),
            MODEL_NAME,
        )
        for (document_id, chunk_index, chunk), vector in zip(chunks, vectors)
    ]

    sql = """
        INSERT INTO weather_embeddings (
            id, document_id, chunk_index, chunk_text, embedding, model_name
        ) VALUES %s
        ON CONFLICT (document_id, chunk_index, model_name) DO UPDATE SET
            id = EXCLUDED.id,
            chunk_text = EXCLUDED.chunk_text,
            embedding = EXCLUDED.embedding,
            created_at = now()
    """
    template = "(%s, %s, %s, %s, %s::vector, %s)"

    with get_connection() as conn:
        try:
            with conn.cursor() as cursor:
                execute_values(cursor, sql, rows, template=template, page_size=100)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return len(rows)


def ingest(limit: int) -> tuple[int, int]:
    """Embed one batch and return (document_count, chunk_count)."""
    ensure_weather_tables()
    documents = fetch_unembedded_documents(limit)
    chunks = build_chunks(documents)
    if not chunks:
        return len(documents), 0

    model = SentenceTransformer(MODEL_NAME)
    encoded = model.encode(
        [chunk_text_value for _, _, chunk_text_value in chunks],
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    vectors = [vector.tolist() for vector in encoded]
    return len(documents), write_embeddings(chunks, vectors)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Maximum documents to process (1-{MAX_LIMIT})",
    )
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_LIMIT:
        parser.error(f"--limit must be between 1 and {MAX_LIMIT}")
    return args


def main() -> None:
    args = parse_args()
    document_count, chunk_count = ingest(args.limit)
    if chunk_count == 0:
        print("No unembedded weather documents were found.")
        return
    print(f"Embedded {document_count} documents into {chunk_count} chunks.")


if __name__ == "__main__":
    main()
