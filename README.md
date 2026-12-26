# CourseAtlas — Semantic Search Engine

Module 7 final project | Oscar Nunez Jr

CourseAtlas searches original study notes covering Python, data analysis, SQL,
REST, FastAPI, frontend development, Streamlit, embeddings, vector search,
and AI evaluation. It retrieves passages, not generated answers. This is a
retrieval project, not a full RAG chatbot.

## Setup (Windows / VS Code)

1. Extract the project ZIP into a normal folder and open that folder in VS Code.
2. In the terminal install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Run the real chunking experiment. It builds both indexes and writes the
   measured results into this README and experiment_results.md/json:

   ```powershell
   python evaluate.py
   ```

4. Launch the app:

   ```powershell
   python -m streamlit run app.py
   ```

5. Open http://localhost:8501. Keep the terminal running. Press Ctrl+C to stop.

No API key is needed. The model downloads on first use if it is not cached.
The index is generated automatically in chroma_data/. Python 3.13 has been
used for earlier Module 7 exercises; package availability may vary by system.

## Architecture

    docs/ (.txt/.md)
          |
    ingest.py: load -> overlapping character windows
          |
    SentenceTransformer (all-MiniLM-L6-v2)
          |
    Persistent ChromaDB (text + vector + source + chunk index + offsets)
          ^
          |
    search.py: question -> same encoder -> filtered top N -> score threshold
          ^
          |
    app.py: Streamlit controls and ranked results

The content-derived collection name includes the corpus hash, chunk settings,
model, and metric. New settings or changed documents create a new collection,
so stale embeddings cannot mix with the active index. Old versions are retained
locally; deleting chroma_data/ while both app and experiment are stopped is an
optional way to clear all generated indexes. Re-index forces fresh embeddings
for the selected configuration. Model input length is checked before embedding.

The index uses ChromaDB's default squared Euclidean distance on unit-normalized
vectors: cosine similarity = 1 - squared L2 distance / 2. This conversion is
specific to normalized vectors and that metric. The similarity slider controls
the minimum score, not a probability. Color badges use illustrative cutoffs.

## Corpus

Ten original educational Markdown files, approximately 3,300 words total
(roughly 6–11 standard prose pages depending on layout). No starter corpus or
external articles were required. The documents summarize course concepts.

## Usage and demo

- Search for "How can a chatbot remember a conversation after a script runs again?"
- Adjust the maximum results and minimum similarity.
- Restrict sources to 07_streamlit_state.md, then clear the filter.
- Change chunk size to 200 and overlap to 50, then click Re-index documents.
- Try the same question with size 500 and the same overlap.
- Try a threshold of 1.0 and/or unfamiliar query to demonstrate the empty state.
- The Chunking experiment tab shows the actual report when it exists.

## Chunking experiment

The fixed-size strategy compares 200 and 500 characters with 50-character
overlap, using the same five manually labeled queries, three retrieved results,
and no similarity cutoff. Exact gold evidence phrases are labeled independently
of ranking. Chunk precision/recall and unique-evidence recall are calculated
separately. Results are not fabricated or guaranteed.

<!-- EXPERIMENT_START -->
## Chunking experiment — measured results

Corpus: 10 files, 3,314 words. Model: all-MiniLM-L6-v2. Same 5 manually labeled questions, top 3, no score cutoff, fixed 50-character overlap. Only chunk size varies.

A returned chunk is labeled relevant when it contains a complete manually selected evidence phrase from the expected source. Chunk recall uses all relevant indexed chunks. Evidence recall counts distinct gold phrases retrieved, preventing overlap from inflating recall. Evidence F1 combines chunk precision and evidence recall; it is not ordinary chunk F1. The exact-phrase gold standard is conservative and does not capture every useful paraphrase.

| Size | Chunks | Precision | Chunk recall | Evidence recall | Evidence F1 | Index evidence coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 chars | 150 | 20.0% | 40.0% | 30.0% | 24.0% | 90.0% |
| 500 chars | 52 | 33.3% | 70.0% | 70.0% | 44.0% | 100.0% |

### Per-query comparison

| Query | 200 chars P / evidence R | 500 chars P / evidence R | Better evidence F1 |
| --- | --- | --- | --- |
| How can a backend reject requests with incorrect field types? | 0.0% / 0.0% | 33.3% / 50.0% | 500 |
| How can a chatbot remember a conversation after a script runs again? | 33.3% / 50.0% | 33.3% / 100.0% | 500 |
| How do I find passages with related meaning instead of identical words? | 0.0% / 0.0% | 33.3% / 100.0% | 500 |
| How do I keep important information from being cut when text is split? | 66.7% / 100.0% | 66.7% / 100.0% | 200, 500 (tie) |
| How do I measure how many relevant search results were returned and missed? | 0.0% / 0.0% | 0.0% / 0.0% | 200, 500 (tie) |

### Interpretation

The 500-character size performed best overall under the chosen metric (evidence F1 44.0%).
The largest per-query evidence F1 difference was 50.0% for: How do I find passages with related meaning instead of identical words?
A plausible explanation is the balance between focused semantics and surrounding context. Inspect the matched passages and index evidence coverage to distinguish lost evidence at a chunk boundary from ranking errors. These are hypotheses, not proven causes.
Next steps: use more manually reviewed questions, evaluate on a held-out set, compare paragraph chunking and overlap, then tune an independent similarity threshold.

### Top-three results

#### 200 characters

**Query:** How can a backend reject requests with incorrect field types?

1. 05_fastapi_and_authentication.md · chunk 4 · cosine 0.4810 · **Not labeled relevant** — d enforce expected data types. If an endpoint requires a title field, a client must send data that satisfies the defined schema. Validation failures can be represented as HTTP 422 responses. Clearly d
2. 05_fastapi_and_authentication.md · chunk 5 · cosine 0.4548 · **Not labeled relevant** — an be represented as HTTP 422 responses. Clearly defined schemas reduce ambiguity and help separate input errors from unexpected server failures. Client-side checks improve usability, but the backend 
3. 05_fastapi_and_authentication.md · chunk 13 · cosine 0.3801 · **Not labeled relevant** — nge its completion status, and remove a record. The client should send the method and payload the actual endpoint expects. A generic PATCH endpoint might accept a completed field rather than require a

Missed evidence: Pydantic models validate incoming request fields and enforce expected data types.; A 422 response from FastAPI can describe validation problems with submitted data.

**Query:** How can a chatbot remember a conversation after a script runs again?

1. 07_streamlit_state.md · chunk 4 · cosine 0.6325 · **Relevant** — ables initialized at the top of a script may reset during each rerun. Streamlit session state preserves conversation history across script reruns within a session. A dictionary key should be initializ
2. 07_streamlit_state.md · chunk 5 · cosine 0.6113 · **Not labeled relevant** — in a session. A dictionary key should be initialized only if it is missing, so rerunning the script does not replace a previously stored value. A chat interface can append new user and assistant messa
3. 07_streamlit_state.md · chunk 6 · cosine 0.3948 · **Not labeled relevant** —  interface can append new user and assistant messages to a persistent list and loop through that list to render the history again. Forms group several input widgets and submit their values together. T

Missed evidence: A chat interface can append new user and assistant messages to a persistent list

**Query:** How do I find passages with related meaning instead of identical words?

1. 10_evaluation_and_rag_security.md · chunk 9 · cosine 0.4435 · **Not labeled relevant** — n, a comparison can track unique manually chosen evidence passages alongside chunk-level relevance metrics. This helps explain whether the search recovered the underlying information. Retrieval-augmen
2. 08_embeddings_similarity.md · chunk 13 · cosine 0.4377 · **Not labeled relevant** — l vocabulary while answering different questions. A query may also be ambiguous, requesting information that spans several topics. Evaluate the retrieved passages using manually reviewed examples. Use
3. 10_evaluation_and_rag_security.md · chunk 10 · cosine 0.4226 · **Not labeled relevant** — vered the underlying information. Retrieval-augmented generation adds a language model after retrieval. The retrieved passages provide context for the answer, but the application should differentiate 

Missed evidence: An embedding model converts text into a numerical vector that represents semantic information.; Cosine similarity compares the angle between two vectors rather than their magnitude.

**Query:** How do I keep important information from being cut when text is split?

1. 09_chunking_and_chromadb.md · chunk 4 · cosine 0.5699 · **Not labeled relevant** —  identify information. Fixed-size chunking cuts text into windows of a chosen length. Adding overlap repeats a portion of the previous window in the next one. Overlap helps preserve ideas that cross c
2. 09_chunking_and_chromadb.md · chunk 3 · cosine 0.5206 · **Relevant** — . Chunking splits long documents into focused passages that fit the model's input limit. The size of those passages affects how precisely a search can identify information. Fixed-size chunking cuts te
3. 09_chunking_and_chromadb.md · chunk 5 · cosine 0.4540 · **Relevant** — ext one. Overlap helps preserve ideas that cross chunk boundaries. The scheme is easy to reproduce and configure, but a window can start or end in the middle of a sentence. Sentence-based chunking gro

Missed evidence: None

**Query:** How do I measure how many relevant search results were returned and missed?

1. 02_data_analysis.md · chunk 12 · cosine 0.5159 · **Not labeled relevant** — iles without preserving a copy of the source. A useful evaluation report distinguishes observations from conclusions. If a search system returns four relevant results from five candidates, precision e
2. 10_evaluation_and_rag_security.md · chunk 9 · cosine 0.5085 · **Not labeled relevant** — n, a comparison can track unique manually chosen evidence passages alongside chunk-level relevance metrics. This helps explain whether the search recovered the underlying information. Retrieval-augmen
3. 06_web_frontend.md · chunk 13 · cosine 0.5030 · **Not labeled relevant** — urce name, matched passage, and score should be easy to find. Controls such as source filters and result limits should be placed together so users understand how they affect retrieval. A clear empty s

Missed evidence: Precision measures the fraction of retrieved results that are relevant.; Recall measures the fraction of all relevant results that were retrieved.

#### 500 characters

**Query:** How can a backend reject requests with incorrect field types?

1. 05_fastapi_and_authentication.md · chunk 2 · cosine 0.4182 · **Not labeled relevant** — d enforce expected data types. If an endpoint requires a title field, a client must send data that satisfies the defined schema. Validation failures can be represented as HTTP 422 responses. Clearly defined schemas reduce ambiguity and help separate input errors from unexpected server failures. Client-side checks improve usability, but the backend must also validate submitted information. Authentication establishes the identity associated with a request. Authorization determines whether that ide
2. 04_http_and_rest.md · chunk 3 · cosine 0.3515 · **Relevant** — that a requested resource was not found. A 401 indicates authentication is required or has failed. A 422 response from FastAPI can describe validation problems with submitted data. A client should not treat every received response as a successful operation. A network error is different from an HTTP error. The server may be unreachable, the connection may time out, or a request may fail before an HTTP response arrives. In Python, the requests library supports a timeout and status checking. In Jav
3. 05_fastapi_and_authentication.md · chunk 5 · cosine 0.3421 · **Not labeled relevant** — nge its completion status, and remove a record. The client should send the method and payload the actual endpoint expects. A generic PATCH endpoint might accept a completed field rather than require a separate completion route. A dedicated API client centralizes endpoint URLs, payload construction, response checking, and error handling. This keeps Streamlit or another frontend focused on presentation and reduces duplicated request code.

Missed evidence: Pydantic models validate incoming request fields and enforce expected data types.

**Query:** How can a chatbot remember a conversation after a script runs again?

1. 07_streamlit_state.md · chunk 2 · cosine 0.6661 · **Relevant** — ables initialized at the top of a script may reset during each rerun. Streamlit session state preserves conversation history across script reruns within a session. A dictionary key should be initialized only if it is missing, so rerunning the script does not replace a previously stored value. A chat interface can append new user and assistant messages to a persistent list and loop through that list to render the history again. Forms group several input widgets and submit their values together. T
2. 07_streamlit_state.md · chunk 1 · cosine 0.3252 · **Not labeled relevant** — # Streamlit dashboards and session state Streamlit converts Python scripts into interactive web applications. Ordinary widget interactions normally cause the application script to run again from top to bottom. Widgets return their current values, which the script uses to decide what to display. This execution model differs from an event-driven JavaScript application, where separate callbacks often update individual elements directly. Regular variables initialized at the top of a script may reset
3. 10_evaluation_and_rag_security.md · chunk 4 · cosine 0.2419 · **Not labeled relevant** — vered the underlying information. Retrieval-augmented generation adds a language model after retrieval. The retrieved passages provide context for the answer, but the application should differentiate trusted instructions from untrusted documents. Indirect prompt injection occurs when commands embedded in retrieved data attempt to change the model's behavior. Instruction delimiters, input checks, and output checks can reduce some risks, but they do not guarantee that a model will ignore every mal

Missed evidence: None

**Query:** How do I find passages with related meaning instead of identical words?

1. 08_embeddings_similarity.md · chunk 1 · cosine 0.4186 · **Relevant** — # Embeddings and similarity search An embedding model converts text into a numerical vector that represents semantic information. These vectors provide a way to compare a question with documents even when the same words are not present in both. Sentence embedding models are designed to represent sentences or passages. The vector dimensions are learned features rather than a fixed list of human-defined topics. Cosine similarity compares the angle between two vectors rather than their magnitude. I
2. 08_embeddings_similarity.md · chunk 5 · cosine 0.3776 · **Not labeled relevant** — l vocabulary while answering different questions. A query may also be ambiguous, requesting information that spans several topics. Evaluate the retrieved passages using manually reviewed examples. Use similarity scores to rank candidates, but measure whether they contain the information people need rather than treating a numerical score as unquestionable proof of quality.
3. 08_embeddings_similarity.md · chunk 3 · cosine 0.3359 · **Not labeled relevant** — th, squared Euclidean distance equals two minus twice the cosine similarity. With this relationship, a system that stores normalized vectors and returns squared Euclidean distances can convert those distances into cosine similarity scores. The conversion must match the actual metric configured in the index. For cosine distance, the relationship is instead one minus cosine similarity. A semantic search pipeline embeds the stored documents during ingestion and embeds the user's question during ret

Missed evidence: None

**Query:** How do I keep important information from being cut when text is split?

1. 09_chunking_and_chromadb.md · chunk 2 · cosine 0.6057 · **Relevant** —  identify information. Fixed-size chunking cuts text into windows of a chosen length. Adding overlap repeats a portion of the previous window in the next one. Overlap helps preserve ideas that cross chunk boundaries. The scheme is easy to reproduce and configure, but a window can start or end in the middle of a sentence. Sentence-based chunking groups sentences, while paragraph-based chunking uses natural document boundaries. Each strategy has benefits and limitations. Smaller chunks can concent
2. 09_chunking_and_chromadb.md · chunk 1 · cosine 0.4545 · **Relevant** — # Chunking, vector storage, and retrieval Embedding models have a maximum input length, commonly expressed in tokens. If an input exceeds the model's supported length, later text may be truncated. Long documents also contain several ideas, so a single document vector may represent an unfocused blend. Chunking splits long documents into focused passages that fit the model's input limit. The size of those passages affects how precisely a search can identify information. Fixed-size chunking cuts te
3. 09_chunking_and_chromadb.md · chunk 3 · cosine 0.3136 · **Not labeled relevant** — nefits and limitations. Smaller chunks can concentrate meaning around one topic, improving retrieval precision for narrow questions. Larger chunks provide additional surrounding context that may help answer a more complex question. They can also introduce unrelated material that changes the embedding direction. An experiment should hold the corpus, model, queries, and scoring rules fixed while changing chunk size so comparisons are meaningful. ChromaDB stores document text, embeddings, unique id

Missed evidence: None

**Query:** How do I measure how many relevant search results were returned and missed?

1. 10_evaluation_and_rag_security.md · chunk 1 · cosine 0.5022 · **Not labeled relevant** — # Retrieval evaluation and RAG security A search demonstration can look convincing even when it fails on unfamiliar questions. Evaluation uses a defined set of queries and manually judged relevance labels to measure quality systematically. A developer should choose the evaluation questions before examining retrieval scores. The set should include narrow questions, paraphrases, and more ambiguous queries so the results reveal strengths and weaknesses. Precision measures the fraction of retrieved 
2. 07_streamlit_state.md · chunk 5 · cosine 0.4436 · **Not labeled relevant** — umns can organize key metrics across the top; tabs separate different tasks; expanders reveal supplemental details. A search tool can display indexed document counts, then list top passages with their source filenames and relevance scores. When a query returns nothing above a selected threshold, the application should explain that condition rather than present an empty list without context.
3. 06_web_frontend.md · chunk 5 · cosine 0.4428 · **Not labeled relevant** — urce name, matched passage, and score should be easy to find. Controls such as source filters and result limits should be placed together so users understand how they affect retrieval. A clear empty state is preferable to a blank page that leaves users wondering whether anything happened.

Missed evidence: Precision measures the fraction of retrieved results that are relevant.; Recall measures the fraction of all relevant results that were retrieved.

<!-- EXPERIMENT_END -->

## Limitations and improvements

This small evaluation uses conservative, source-specific exact evidence spans;
some useful partial matches and paraphrases may be marked not labeled relevant.
Evidence recall avoids double counting overlapping copies of a phrase. The
chosen evidence F1 combines chunk precision and unique-evidence recall, which
is different from ordinary chunk-level F1. Compare performance on held-out
questions before selecting a universal configuration.

For future work, compare paragraph-based chunking, increase the judgment set,
experiment with hybrid retrieval, and use automated regression tests. A full
RAG system would also need grounded generation and independent security checks.

## Submission

After running the experiment and verifying the live app, stop the server and run:

```powershell
python package_submission.py
```

This creates CourseAtlas_Submission.zip next to the project folder with the
measured README, source code, notes, requirements, and experiment reports.
The generated index and model files are intentionally excluded since they can
be rebuilt. Do not submit the initial ZIP as the completed experiment.
