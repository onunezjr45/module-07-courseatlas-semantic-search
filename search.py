"""Rank text chunks in ChromaDB with configurable source, score, and count filters."""
import math


def distance_to_similarity(distance):
    """Convert squared Euclidean distance between unit vectors to cosine similarity."""
    value = float(distance)
    if not math.isfinite(value):
        raise ValueError("Non-finite distance from the index.")
    return max(-1.0, min(1.0, 1.0 - value / 2.0))


def relevance(score):
    """Return an illustrative relevance indicator (not a probability)."""
    if score >= 0.65:
        return "green", "High"
    if score >= 0.35:
        return "orange", "Moderate"
    return "red", "Low"


def search(collection, model, query, n_results=5, threshold=0.25, sources=None):
    """Return ranked chunks meeting the cosine similarity threshold."""
    query = query.strip()
    if not query:
        return []
    if n_results < 1 or not -1 <= threshold <= 1:
        raise ValueError("Use positive n_results and a threshold from -1 to 1.")
    # Avoid silent truncation of a long query.
    tokens = model.tokenizer(query, truncation=False, add_special_tokens=True)["input_ids"]
    if len(tokens) > model.max_seq_length:
        raise ValueError("Search query exceeds the model's input limit. Shorten the question.")

    options = {}
    if sources:
        options["where"] = {"source": {"$in": list(sources)}}
    eligible = collection.get(include=[], **options)["ids"]
    if not eligible:
        return []

    results = collection.query(
        query_embeddings=model.encode([query], normalize_embeddings=True,
                                      show_progress_bar=False).tolist(),
        n_results=min(n_results, len(eligible)),
        include=["documents", "metadatas", "distances"], **options
    )
    ranked = []
    for doc_id, text, meta, distance in zip(
        results["ids"][0], results["documents"][0],
        results["metadatas"][0], results["distances"][0]
    ):
        score = distance_to_similarity(distance)
        if score >= threshold:
            ranked.append({"id": doc_id, "text": text, "metadata": meta,
                           "similarity": score, "distance": float(distance)})
    return sorted(ranked, key=lambda result: result["similarity"], reverse=True)
