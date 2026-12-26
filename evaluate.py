"""Run a reproducible chunk-size experiment and update README with measured results."""
import json
from statistics import mean
from pathlib import Path

from ingest import ROOT, load_documents, get_client, get_model, index_documents
from search import search

SIZES = [200, 500]
OVERLAP = 50
TOP_K = 3

# Independently authored gold evidence: exact phrases in named source files.
# A chunk is relevant if it fully contains at least one of the query's spans.
EVAL_SET = [
    {"query": "How can a backend reject requests with incorrect field types?",
     "evidence": [
         ("05_fastapi_and_authentication.md", "Pydantic models validate incoming request fields and enforce expected data types."),
         ("04_http_and_rest.md", "A 422 response from FastAPI can describe validation problems with submitted data."),
     ]},
    {"query": "How can a chatbot remember a conversation after a script runs again?",
     "evidence": [
         ("07_streamlit_state.md", "Streamlit session state preserves conversation history across script reruns within a session."),
         ("07_streamlit_state.md", "A chat interface can append new user and assistant messages to a persistent list"),
     ]},
    {"query": "How do I find passages with related meaning instead of identical words?",
     "evidence": [
         ("08_embeddings_similarity.md", "An embedding model converts text into a numerical vector that represents semantic information."),
         ("08_embeddings_similarity.md", "Cosine similarity compares the angle between two vectors rather than their magnitude."),
     ]},
    {"query": "How do I keep important information from being cut when text is split?",
     "evidence": [
         ("09_chunking_and_chromadb.md", "Overlap helps preserve ideas that cross chunk boundaries."),
         ("09_chunking_and_chromadb.md", "Chunking splits long documents into focused passages that fit the model's input limit."),
     ]},
    {"query": "How do I measure how many relevant search results were returned and missed?",
     "evidence": [
         ("10_evaluation_and_rag_security.md", "Precision measures the fraction of retrieved results that are relevant."),
         ("10_evaluation_and_rag_security.md", "Recall measures the fraction of all relevant results that were retrieved."),
     ]},
]


def matching_evidence(record, evidence):
    """Return the indexes of complete gold phrases present in a source-specific chunk."""
    return {i for i, (source, phrase) in enumerate(evidence)
            if record["metadata"]["source"] == source and phrase.casefold() in record["text"].casefold()}


def validate_gold(documents):
    """Ensure all manually chosen evaluation phrases still exist in the corpus."""
    by_source = {doc["source"]: doc["text"].casefold() for doc in documents}
    for item in EVAL_SET:
        for source, phrase in item["evidence"]:
            if source not in by_source or phrase.casefold() not in by_source[source]:
                raise ValueError(f"Evaluation evidence missing: {source}: {phrase}")


def evaluate(collection, records, model, size, overlap):
    """Evaluate top-three retrieval with both chunk and unique-evidence metrics."""
    queries = []
    for item in EVAL_SET:
        evidence = item["evidence"]
        gold_chunks = {r["id"] for r in records if matching_evidence(r, evidence)}
        index_evidence = set().union(*(matching_evidence(r, evidence) for r in records))
        # No threshold in experiment: isolates chunk size and avoids confounding.
        hits = search(collection, model, item["query"], TOP_K, -1)
        found = set()
        labeled = []
        for hit in hits:
            spans = matching_evidence(hit, evidence)
            found.update(spans)
            labeled.append({**hit, "relevant": bool(spans), "evidence_ids": sorted(spans)})
        relevant_hits = sum(hit["relevant"] for hit in labeled)
        p = relevant_hits / len(hits) if hits else 0
        r = relevant_hits / len(gold_chunks) if gold_chunks else 0
        er = len(found) / len(evidence)
        # Evidence recall is comparable across sizes; duplicate chunks cannot increase it.
        f1 = 2 * p * er / (p + er) if p + er else 0
        queries.append({
            "query": item["query"], "precision": p, "chunk_recall": r,
            "evidence_recall": er, "evidence_f1": f1,
            "gold_chunk_count": len(gold_chunks),
            "index_evidence_coverage": len(index_evidence) / len(evidence),
            "missed_evidence": [phrase for i, (_, phrase) in enumerate(evidence) if i not in found],
            "results": labeled,
        })
    return {
        "size": size, "overlap": overlap, "chunks": len(records), "queries": queries,
        **{key: mean(q[key] for q in queries) for key in
           ("precision", "chunk_recall", "evidence_recall", "evidence_f1", "index_evidence_coverage")},
    }


def report_markdown(runs, source_count, word_count):
    """Create a report from actual retrieval data, without assuming a winning size."""
    lines = [
        "## Chunking experiment — measured results",
        "",
        f"Corpus: {source_count} files, {word_count:,} words. Model: all-MiniLM-L6-v2. "
        f"Same {len(EVAL_SET)} manually labeled questions, top {TOP_K}, no score cutoff, "
        f"fixed {OVERLAP}-character overlap. Only chunk size varies.",
        "",
        "A returned chunk is labeled relevant when it contains a complete manually selected "
        "evidence phrase from the expected source. Chunk recall uses all relevant indexed chunks. "
        "Evidence recall counts distinct gold phrases retrieved, preventing overlap from inflating recall. "
        "Evidence F1 combines chunk precision and evidence recall; it is not ordinary chunk F1. "
        "The exact-phrase gold standard is conservative and does not capture every useful paraphrase.",
        "",
        "| Size | Chunks | Precision | Chunk recall | Evidence recall | Evidence F1 | Index evidence coverage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        lines.append(
            f"| {run['size']} chars | {run['chunks']} | {run['precision']:.1%} | "
            f"{run['chunk_recall']:.1%} | {run['evidence_recall']:.1%} | "
            f"{run['evidence_f1']:.1%} | {run['index_evidence_coverage']:.1%} |"
        )
    best = max(runs, key=lambda r: (r["evidence_f1"], r["evidence_recall"], r["precision"]))
    tied = [r["size"] for r in runs if abs(r["evidence_f1"] - best["evidence_f1"]) < 1e-9]
    lines += ["", "### Per-query comparison", "",
              "| Query | " + " | ".join(f"{r['size']} chars P / evidence R" for r in runs) + " | Better evidence F1 |",
              "| --- | " + " | ".join("---" for _ in runs) + " | --- |"]
    largest_gap = (-1, "")
    for i in range(len(EVAL_SET)):
        qs = [run["queries"][i] for run in runs]
        scores = [q["evidence_f1"] for q in qs]
        winners = [str(r["size"]) for r, q in zip(runs, qs) if abs(q["evidence_f1"] - max(scores)) < 1e-9]
        lines.append("| " + qs[0]["query"] + " | " +
                     " | ".join(f"{q['precision']:.1%} / {q['evidence_recall']:.1%}" for q in qs)
                     + " | " + (", ".join(winners) + " (tie)" if len(winners)>1 else winners[0]) + " |")
        gap = max(scores) - min(scores)
        if gap > largest_gap[0]:
            largest_gap = (gap, qs[0]["query"])
    lines += ["", "### Interpretation", ""]
    if len(tied) > 1:
        lines.append(f"The sizes {', '.join(map(str, tied))} tied on mean evidence F1; "
                     "no unique winner on this small evaluation.")
    else:
        lines.append(f"The {best['size']}-character size performed best overall under the chosen "
                     f"metric (evidence F1 {best['evidence_f1']:.1%}).")
    lines.append(f"The largest per-query evidence F1 difference was {largest_gap[0]:.1%} "
                 f"for: {largest_gap[1]}")
    lines.append("A plausible explanation is the balance between focused semantics and surrounding context. "
                 "Inspect the matched passages and index evidence coverage to distinguish lost evidence "
                 "at a chunk boundary from ranking errors. These are hypotheses, not proven causes.")
    lines.append("Next steps: use more manually reviewed questions, evaluate on a held-out set, "
                 "compare paragraph chunking and overlap, then tune an independent similarity threshold.")
    lines += ["", "### Top-three results", ""]
    for run in runs:
        lines += [f"#### {run['size']} characters", ""]
        for q in run["queries"]:
            lines += [f"**Query:** {q['query']}", ""]
            for rank, hit in enumerate(q["results"], 1):
                meta = hit["metadata"]
                label = "Relevant" if hit["relevant"] else "Not labeled relevant"
                excerpt = hit["text"].replace("\n", " ")
                # Escape Markdown table/HTML characters in excerpts.
                excerpt = excerpt.replace("<", "&lt;").replace(">", "&gt;")
                lines.append(f"{rank}. {meta['source']} · chunk {meta['chunk_index']} · "
                             f"cosine {hit['similarity']:.4f} · **{label}** — {excerpt}")
            lines += ["", f"Missed evidence: {'; '.join(q['missed_evidence']) or 'None'}", ""]
    return "\n".join(lines) + "\n"


def save_report(runs, docs, root=ROOT):
    """Write detailed JSON/Markdown and replace README's experiment block atomically."""
    root = Path(root)
    report = report_markdown(runs, len(docs), sum(len(d["text"].split()) for d in docs))
    readme = root / "README.md"
    start, end = "<!-- EXPERIMENT_START -->", "<!-- EXPERIMENT_END -->"
    original = readme.read_text(encoding="utf-8")
    if original.count(start) != 1 or original.count(end) != 1 or original.index(start) > original.index(end):
        raise ValueError("README experiment markers missing or invalid.")
    before = original.split(start, 1)[0]
    after = original.split(end, 1)[1]
    outputs = {
        root / "experiment_results.json": json.dumps(
            {"model": "all-MiniLM-L6-v2", "top_k": TOP_K, "runs": runs}, indent=2, ensure_ascii=False),
        root / "experiment_results.md": report,
        readme: before + start + "\n" + report + end + after,
    }
    for path, content in outputs.items():
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(path)
    print("Saved experiment_results.json, experiment_results.md, and updated README.md.")


def main():
    """Re-index the same corpus at two sizes and record measured results."""
    docs = load_documents()
    validate_gold(docs)
    print("Loading embedding model...")
    model, client = get_model(), get_client()
    runs = []
    for size in SIZES:
        print(f"\nRe-indexing: {size} characters, overlap={OVERLAP}")
        collection, records = index_documents(client, model, docs, size, OVERLAP, force=True)
        run = evaluate(collection, records, model, size, OVERLAP)
        runs.append(run)
        for i, q in enumerate(run["queries"], 1):
            print(f"Q{i}: P={q['precision']:.1%} | chunk R={q['chunk_recall']:.1%} | "
                  f"evidence R={q['evidence_recall']:.1%}")
        print(f"AVERAGE: P={run['precision']:.1%} | chunk R={run['chunk_recall']:.1%} | "
              f"evidence R={run['evidence_recall']:.1%} | evidence F1={run['evidence_f1']:.1%}")
    save_report(runs, docs)
    print("\nOpen README.md for the measured comparison and top-three passages.")


if __name__ == "__main__":
    main()
