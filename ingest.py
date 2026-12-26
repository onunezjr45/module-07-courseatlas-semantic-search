"""Load course documents, generate configurable overlapping chunks, and index them."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
DB_DIR = ROOT / "chroma_data"
MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_SIZE = 500
DEFAULT_OVERLAP = 50


def load_documents(directory=DOCS_DIR):
    """Read non-empty .txt and .md files; normalize whitespace for stable offsets."""
    docs = []
    for path in sorted(Path(directory).iterdir()):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            text = " ".join(path.read_text(encoding="utf-8-sig").split())
            if text:
                docs.append({"source": path.name, "text": text})
    return docs


def chunk_text(text, size=DEFAULT_SIZE, overlap=DEFAULT_OVERLAP):
    """Return (start, end, text) windows without dropping the final passage."""
    if not isinstance(size, int) or not isinstance(overlap, int):
        raise ValueError("Chunk size and overlap must be integers.")
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require a positive chunk size and 0 <= overlap < size.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if text[start:end].strip():
            chunks.append((start, end, text[start:end]))
        if end == len(text):
            break
        start = end - overlap
    return chunks


def make_records(documents, size, overlap):
    """Prepare stable identifiers, source metadata, and normalized text offsets."""
    records = []
    for doc in documents:
        for index, (start, end, text) in enumerate(chunk_text(doc["text"], size, overlap), 1):
            digest = hashlib.sha256(
                json.dumps([doc["source"], start, end, text], ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            records.append({
                "id": digest,
                "text": text,
                "metadata": {"source": doc["source"], "chunk_index": index,
                             "start": start, "end": end},
            })
    return records


def corpus_fingerprint(documents, size, overlap):
    """Name an index by corpus contents, embedding model, metric, and chunk settings."""
    payload = json.dumps(
        ["courseatlas-v1", MODEL_NAME, "normalized-l2", size, overlap, documents],
        ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def get_model():
    """Load the same sentence-transformer for ingestion and queries."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def get_client(path=DB_DIR):
    """Open/create the persistent ChromaDB storage directory."""
    import chromadb
    return chromadb.PersistentClient(path=str(path))


def validate_token_lengths(model, texts):
    """Reject text that would exceed the encoder's configured token limit."""
    limit = model.max_seq_length
    lengths = [len(model.tokenizer(t, truncation=False, add_special_tokens=True)["input_ids"])
               for t in texts]
    if any(length > limit for length in lengths):
        raise ValueError(f"A chunk exceeds the model's {limit}-token limit. Reduce chunk size.")


def index_documents(client, model, documents, size=DEFAULT_SIZE,
                    overlap=DEFAULT_OVERLAP, force=False):
    """Create/reuse a dedicated persistent index; force re-embedding when requested."""
    records = make_records(documents, size, overlap)
    if not records:
        raise ValueError("No non-empty .txt or .md documents found.")
    fingerprint = corpus_fingerprint(documents, size, overlap)
    collection = client.get_or_create_collection(
        name=f"courseatlas_{fingerprint}", embedding_function=None
    )
    expected_ids = {r["id"] for r in records}
    existing_ids = set(collection.get(include=[])["ids"])
    to_write = records if force else [r for r in records if r["id"] not in existing_ids]
    if to_write:
        validate_token_lengths(model, [r["text"] for r in to_write])
        # Batch the writes. Unit normalization permits cosine conversion from L2.
        for offset in range(0, len(to_write), 64):
            batch = to_write[offset:offset + 64]
            texts = [r["text"] for r in batch]
            collection.upsert(
                ids=[r["id"] for r in batch], documents=texts,
                metadatas=[r["metadata"] for r in batch],
                embeddings=model.encode(texts, normalize_embeddings=True,
                                        show_progress_bar=False).tolist(),
            )
    stale = sorted(existing_ids - expected_ids)
    if stale:
        collection.delete(ids=stale)
    return collection, records


def main():
    """Command-line indexing for a configurable chunk size and overlap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    docs = load_documents()
    collection, rows = index_documents(get_client(), get_model(), docs,
                                       args.size, args.overlap, args.force)
    print(f"Indexed {len(docs)} source files, {len(rows)} chunks.")
    print(f"Collection: {collection.name} | Stored at: {DB_DIR}")


if __name__ == "__main__":
    main()
