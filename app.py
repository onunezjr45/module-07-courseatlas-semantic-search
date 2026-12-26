"""CourseAtlas Streamlit frontend for semantic course document search."""
import streamlit as st
from ingest import (ROOT, DB_DIR, DEFAULT_SIZE, DEFAULT_OVERLAP,
                    load_documents, get_client, get_model, index_documents)
from search import search, relevance

st.set_page_config(page_title="CourseAtlas | Semantic Search", page_icon="🔎",
                   layout="wide", initial_sidebar_state="expanded")


@st.cache_resource
def cached_model():
    """Reuse the encoder across Streamlit reruns."""
    return get_model()


@st.cache_resource
def cached_client():
    """Reuse the local database client across reruns."""
    return get_client(DB_DIR)


def display_hit(rank, hit):
    """Display a ranked passage with its source and relevance indicator."""
    meta = hit["metadata"]
    color, label = relevance(hit["similarity"])
    with st.container(border=True):
        left, right = st.columns([3, 1])
        with left:
            st.markdown(f"**{rank}. {meta['source']}**")
            st.caption(f"Chunk {meta['chunk_index']} · characters {meta['start']}–{meta['end']}")
        with right:
            st.markdown(f":{color}[● {label} relevance]")
            st.metric("Cosine similarity", f"{hit['similarity']:.3f}")
        st.write(hit["text"])
        st.caption(f"Squared L2 distance: {hit['distance']:.4f} · Higher cosine similarity is closer")


def main():
    """Render search controls, index statistics, results, and experiment report."""
    if "indexed_size" not in st.session_state:
        st.session_state["indexed_size"] = DEFAULT_SIZE
        st.session_state["indexed_overlap"] = DEFAULT_OVERLAP
    if "query" not in st.session_state:
        st.session_state["query"] = ""

    st.title("CourseAtlas")
    st.caption("Semantic search across AI engineering course notes")

    try:
        docs = load_documents()
    except Exception as error:
        st.error(f"Unable to load docs/: {error}")
        return
    if not docs:
        st.warning("No documents found. Add .txt or .md files to docs/ and rerun.")
        return

    sources = [doc["source"] for doc in docs]
    with st.sidebar:
        st.header("Search")
        selected_sources = st.multiselect("Source files", sources,
                                          help="Leave empty to search all files.")
        top_k = st.slider("Maximum results", 1, 15, 5)
        threshold = st.slider("Minimum cosine similarity", -1.0, 1.0, 0.25, 0.05)
        st.divider()
        st.header("Index settings")
        size = st.number_input("Chunk size (characters)", min_value=100, max_value=800,
                               value=DEFAULT_SIZE, step=50)
        overlap = st.number_input("Overlap (characters)", min_value=0, max_value=799,
                                  value=DEFAULT_OVERLAP, step=10)
        reindex = st.button("Re-index documents", type="primary", use_container_width=True)
        if reindex:
            if overlap >= size:
                st.error("Overlap must be smaller than the chunk size.")
                reindex = False
            # Validate and apply only after successful indexing below.
        st.divider()
        st.metric("Source files", len(sources))
        st.caption("Model: all-MiniLM-L6-v2")

    active_size = st.session_state["indexed_size"]
    active_overlap = st.session_state["indexed_overlap"]
    try:
        with st.spinner("Preparing local search index..."):
            model, client = cached_model(), cached_client()
            if reindex:
                collection, rows = index_documents(client, model, docs, int(size), int(overlap), force=True)
                st.session_state["indexed_size"] = active_size = int(size)
                st.session_state["indexed_overlap"] = active_overlap = int(overlap)
            else:
                collection, rows = index_documents(client, model, docs, active_size, active_overlap)
    except Exception as error:
        st.error(f"Could not prepare the index: {error}")
        st.info("Check dependencies, model availability, and chunk size; then rerun.")
        return

    with st.sidebar:
        st.metric("Indexed chunks", collection.count())
        st.caption(f"Active index: {active_size} chars · {active_overlap} overlap")
        if (int(size), int(overlap)) != (active_size, active_overlap):
            st.caption("Click Re-index documents to apply the pending chunk settings.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Documents", len(docs))
    col2.metric("Words indexed", f"{sum(len(doc['text'].split()) for doc in docs):,}")
    col3.metric("Searchable chunks", len(rows))

    tab_search, tab_eval = st.tabs(["Search documents", "Chunking experiment"])
    with tab_search:
        st.text_input("Search your course notes", key="query",
                      placeholder="How can a chatbot remember earlier messages?")
        query = st.session_state["query"].strip()
        if not query:
            st.info("Enter a question or phrase to find relevant course passages.")
        else:
            try:
                with st.spinner("Searching..."):
                    results = search(collection, model, query, top_k, threshold, selected_sources)
                st.subheader(f"Showing {len(results)} of up to {top_k} results")
                st.caption(f"Searching {len(selected_sources) or len(sources)} of {len(sources)} sources · "
                           f"minimum cosine similarity {threshold:.2f}")
                if not results:
                    st.warning("No results meet the current threshold and source filters. "
                               "Try lowering the threshold, clearing filters, or changing the question.")
                for i, hit in enumerate(results, 1):
                    display_hit(i, hit)
            except Exception as error:
                st.error(f"Search failed: {error}")
    with tab_eval:
        report = ROOT / "experiment_results.md"
        if report.exists():
            st.markdown(report.read_text(encoding="utf-8"))
        else:
            st.info("No measured experiment results yet. Run python evaluate.py in the project terminal, "
                    "then rerun the app to view your findings.")
            st.code("python evaluate.py", language="powershell")


if __name__ == "__main__":
    main()
