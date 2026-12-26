# Five-minute presentation — CourseAtlas

## 0:00–2:00 — Live demo
I built CourseAtlas, a semantic search tool for my AI engineering course notes.
It contains ten original notes covering multiple modules.
Search for "How can a chatbot remember a conversation after a script runs again?"
Show source names, chunk text, cosine similarity, and relevance. Change result
count, restrict to 07_streamlit_state.md, then clear the
filter. Demonstrate a high threshold that returns no matches.

## 2:00–4:00 — Chunking experiment
Open the Chunking experiment tab or the measured README report. Explain that
both versions use the same model, corpus, five queries, top-three results,
and a 50-character overlap. Only the chunk size changes between 200 and 500.
Read the actual measured precision, evidence recall, and evidence F1 from the
report. Show one query with a difference between sizes, comparing results and
sources. Explain what the report says about the best setting (or a tie), and
why focused chunks and surrounding context can affect retrieval. Do not claim
an unmeasured or universal improvement.

## 4:00–5:00 — Challenge and improvement
Suggested challenge to discuss after testing: retaining complete evidence
when chunk boundaries split a sentence and evaluating duplicated overlap.
Explain how exact evidence matching can miss useful paraphrases, and how
unique-evidence recall avoids counting the same phrase twice. A future
improvement would be paragraph-aware chunking plus more held-out queries with
human relevance labels.
